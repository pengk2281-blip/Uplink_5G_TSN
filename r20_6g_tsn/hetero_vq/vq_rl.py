"""Single-pass Virtual-Queue-Guided Neural RL Policy (VQ-RL) & Zero-Teacher CEM-ES Trainer.

Designed for strict causal execution (zero transition model or multi-step rollout at inference time)
and clean VQ ablation (`use_vq=True` -> `vq_rl` vs `use_vq=False` -> `rl_no_vq` under identical
architecture, seed, training episodes, and Lagrangian return).
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
from typing import Dict, List, Sequence, Tuple

from r20_6g_tsn.hetero_vq.baselines import _order_slot_pair
from r20_6g_tsn.hetero_vq.config import CellConfig, MS, PERIOD_NS, SeedSplitConfig
from r20_6g_tsn.hetero_vq.env import EpisodeResult, GrantSpec, run_episode
from r20_6g_tsn.hetero_vq.physics import InFCorrelatedChannel, keyed_normal
from r20_6g_tsn.hetero_vq.vq_ledger import HeteroVQLedger


INPUT_DIM = 18
HIDDEN_DIM = 10
OUTPUT_DIM = 3  # (logit_U0, logit_U1, skip_threshold)


def num_policy_params(in_dim: int = INPUT_DIM, hid_dim: int = HIDDEN_DIM, out_dim: int = OUTPUT_DIM) -> int:
    # W1 (hid * in) + b1 (hid) + W2 (out * hid) + b2 (out) + 1 global PRB cost weight
    return hid_dim * in_dim + hid_dim + out_dim * hid_dim + out_dim + 1


VALID_ABLATION_MODES = (
    "full",
    "no_vq",
    "vq_sla_only",
    "no_tsn_gate_feat",
    "no_fade_feat",
)


def extract_causal_features(
    u: int,
    elig_count: int,
    next_tscai_count: int,
    batch: int,
    cut_ns: int,
    ledger: HeteroVQLedger,
    channel: InFCorrelatedChannel,
    cfg: CellConfig,
    use_vq: bool = True,
    ablation_mode: str = "full",
) -> List[float]:
    """Extract 18 strictly causal normalized features for UE `u` at `cut_ns`."""
    if ablation_mode not in VALID_ABLATION_MODES:
        raise ValueError(f"unknown ablation_mode={ablation_mode!r}")
    eff_mode = "no_vq" if (not use_vq and ablation_mode == "full") else ablation_mode

    st = ledger.ues[u]
    est_b, _ = st.estimate()
    rem_ms = st.estimated_remaining_ns(cut_ns) / float(MS)
    m_now = channel.public_mcs(u, batch)
    m_bar = channel.public_mean_mcs(u)
    cap_51 = channel.width_table(m_now)[cfg.channel.prbs_per_slot]

    is_plc = 1.0 if st.spec.name == "motion_plc" else 0.0
    is_vis = 1.0 if st.spec.name == "vision_sensor" else 0.0
    is_asy = 1.0 if st.spec.name == "async_event" else 0.0

    completable_1slot = 1.0 if cap_51 >= est_b else 0.0
    rel_fade = 0.0 if eff_mode == "no_fade_feat" else (m_now - m_bar) / 5.0

    if eff_mode == "no_tsn_gate_feat":
        uncompletable_periodic = 0.0
        needs_u0_gate = 0.0
        sunk_fragment_trap = 0.0
        two_batch_cliff = 0.0
    else:
        uncompletable_periodic = 1.0 if (st.spec.is_periodic and rem_ms < 4.65) else 0.0
        needs_u0_gate = 1.0 if (completable_1slot > 0.5 and 4.65 <= rem_ms < 9.70) else 0.0
        sunk_fragment_trap = 1.0 if (st.spec.is_periodic and completable_1slot < 0.5 and rem_ms < 9.65) else 0.0
        two_batch_cliff = 1.0 if (completable_1slot < 0.5 and 9.65 <= rem_ms <= 15.2) else 0.0

    vq_sla = 0.0 if eff_mode == "no_vq" else min(2.5, st.vq_sla_debt)
    vq_fair = 0.0 if eff_mode in ("no_vq", "vq_sla_only") else min(2.5, st.vq_starvation / 3.0)

    return [
        is_plc,
        is_vis,
        is_asy,
        min(1.5, est_b / 1000.0),
        max(-0.5, min(1.5, rem_ms / 20.0)),
        (m_now - 5.0) / 11.0,
        rel_fade,
        completable_1slot,
        min(1.5, cap_51 / float(max(1, est_b))),
        st.completion_ratio(),
        1.0 if st.retry_debt_bytes > 0 else 0.0,
        uncompletable_periodic,
        needs_u0_gate,
        sunk_fragment_trap,
        two_batch_cliff,
        vq_sla,
        vq_fair,
        0.5 * min(2.0, elig_count / 8.0) + 0.5 * (next_tscai_count / 4.0),
    ]


class VQGuidedNeuralPolicy:
    """Equivariant single-pass MLP policy scoring (UE, U0/U1, skip) in O(N) without rollouts."""

    def __init__(
        self,
        theta: Sequence[float],
        use_vq: bool = True,
        name: str | None = None,
        ablation_mode: str = "full",
    ):
        expected = num_policy_params()
        if len(theta) != expected:
            raise ValueError(f"expected {expected} parameters, got {len(theta)}")
        if ablation_mode not in VALID_ABLATION_MODES:
            raise ValueError(f"unknown ablation_mode={ablation_mode!r}")
        self.theta: Tuple[float, ...] = tuple(float(x) for x in theta)
        self.use_vq = use_vq
        self.ablation_mode = "no_vq" if (not use_vq and ablation_mode == "full") else ablation_mode
        self.name = name or ("vq_rl" if self.ablation_mode == "full" else f"rl_{self.ablation_mode}")
        self._unpack()

    def _unpack(self) -> None:
        idx = 0
        self.w1: List[Tuple[float, ...]] = []
        for _ in range(HIDDEN_DIM):
            self.w1.append(self.theta[idx : idx + INPUT_DIM])
            idx += INPUT_DIM
        self.b1 = self.theta[idx : idx + HIDDEN_DIM]
        idx += HIDDEN_DIM
        self.w2: List[Tuple[float, ...]] = []
        for _ in range(OUTPUT_DIM):
            self.w2.append(self.theta[idx : idx + HIDDEN_DIM])
            idx += HIDDEN_DIM
        self.b2 = self.theta[idx : idx + OUTPUT_DIM]
        idx += OUTPUT_DIM
        # Smooth non-negative PRB cost weight via softplus
        raw_prb = max(-10.0, min(10.0, self.theta[idx]))
        self.prb_weight = 0.08 * math.log1p(math.exp(raw_prb))

    def reset(self, cfg: CellConfig) -> None:
        pass

    def _forward_ue(self, feat: List[float]) -> Tuple[float, float, float]:
        hid = [0.0] * HIDDEN_DIM
        for h in range(HIDDEN_DIM):
            row = self.w1[h]
            s = self.b1[h]
            for i in range(INPUT_DIM):
                s += row[i] * feat[i]
            hid[h] = math.tanh(s)

        out = [0.0] * OUTPUT_DIM
        for o in range(OUTPUT_DIM):
            row2 = self.w2[o]
            s2 = self.b2[o]
            for h in range(HIDDEN_DIM):
                s2 += row2[h] * hid[h]
            out[o] = s2
        return out[0], out[1], out[2]

    def _count_next_tscai(self, cut_ns: int, ledger: HeteroVQLedger, cfg: CellConfig) -> int:
        cut_next = cut_ns + PERIOD_NS
        cnt = 0
        for u in range(cfg.num_ues):
            st = ledger.ues[u]
            if not st.spec.is_periodic or st.phase_anchor_ns is None:
                continue
            if cut_next < st.phase_anchor_ns + 400_000:
                continue
            k = (cut_next - 400_000 - st.phase_anchor_ns) // st.spec.period_ns
            rel_k = st.phase_anchor_ns + k * st.spec.period_ns
            if 0 <= rel_k < cfg.episode_duration_ns and cut_ns < rel_k + 400_000 <= cut_next:
                cnt += 1
        return cnt

    def select_grants(
        self,
        batch: int,
        cut_ns: int,
        ledger: HeteroVQLedger,
        channel: InFCorrelatedChannel,
        cfg: CellConfig,
    ) -> List[GrantSpec]:
        elig = ledger.eligible_ues(batch, set())
        if not elig:
            return []

        next_tscai = self._count_next_tscai(cut_ns, ledger, cfg)
        n_elig = len(elig)

        # Single forward pass per eligible UE -> O(N_elig)
        ue_logits: Dict[int, Tuple[float, float, float, int, int]] = {}
        for u in elig:
            feat = extract_causal_features(
                u,
                n_elig,
                next_tscai,
                batch,
                cut_ns,
                ledger,
                channel,
                cfg,
                use_vq=self.use_vq,
                ablation_mode=self.ablation_mode,
            )
            l_u0, l_u1, l_skip = self._forward_ue(feat)
            est_b, _ = ledger.ues[u].estimate()
            m_now = channel.public_mcs(u, batch)
            ue_logits[u] = (l_u0, l_u1, l_skip, est_b, m_now)

        chosen: List[GrantSpec] = []
        used: set[int] = set()
        free = [cfg.channel.prbs_per_slot, cfg.channel.prbs_per_slot]
        cnt = [0, 0]

        for _ in range(cfg.channel.max_grants_per_batch):
            best_sc = 0.0
            best_pick: Tuple[int, int, int] | None = None
            for pos in (0, 1):
                if cnt[pos] >= cfg.channel.max_grants_per_slot or free[pos] <= 0:
                    continue
                for u in elig:
                    if u in used:
                        continue
                    l_u0, l_u1, l_skip, est_b, m_now = ue_logits[u]
                    w = channel.min_width_for_bytes(m_now, est_b, free[pos])
                    cap_b = channel.width_table(m_now)[w]
                    if cap_b <= 0:
                        continue
                    frac = min(1.0, cap_b / float(max(1, est_b)))
                    raw_l = l_u0 if pos == 0 else l_u1
                    # Net utility above learned skip threshold minus learned PRB cost
                    sc = (raw_l - l_skip) * (0.35 + 0.65 * frac) - self.prb_weight * (w / 51.0)
                    if sc > best_sc:
                        best_sc = sc
                        best_pick = (u, pos, w)
            if best_pick is None:
                break
            u, pos, w = best_pick
            chosen.append((u, pos))
            used.add(u)
            cnt[pos] += 1
            free[pos] -= w

        u0_l = [u for u, p in chosen if p == 0]
        u1_l = [u for u, p in chosen if p == 1]
        return _order_slot_pair(u0_l, 0, batch, ledger, channel, cfg) + _order_slot_pair(
            u1_l, 1, batch, ledger, channel, cfg
        )


@dataclass(frozen=True)
class RLTrainConfig:
    seed: int = 42
    generations: int = 24
    pop_size: int = 16  # 8 antithetic pairs with common random numbers
    elite_frac: float = 0.25
    train_episode_ms: int = 1_500  # 300 TDD batches (60 Vision / 75 PLC cycles) per training rollout
    episodes_per_gen: int = 2
    init_sigma: float = 0.40
    min_sigma: float = 0.06
    lr_mean: float = 0.65
    sla_penalty_weight: float = 0.16
    fair_bonus_weight: float = 0.10
    prb_cost_weight: float = 0.04


def lagrangian_episode_objective(res: EpisodeResult, tcfg: RLTrainConfig) -> float:
    """Unified scalar Lagrangian objective used identically by `vq_rl` and `rl_no_vq`."""
    return (
        res.overall_timely_rate
        - tcfg.sla_penalty_weight * res.sla_shortfall_sum
        + tcfg.fair_bonus_weight * res.class_worst_ue_rate["async_event"]
        - tcfg.prb_cost_weight * res.prb_utilization
    )


def train_zero_teacher_cem_es(
    use_vq: bool,
    base_cfg: CellConfig,
    tcfg: RLTrainConfig = RLTrainConfig(),
    seed_cfg: SeedSplitConfig = SeedSplitConfig(),
) -> Tuple[VQGuidedNeuralPolicy, List[dict]]:
    """Train `vq_rl` or `rl_no_vq` from scratch strictly on `train` split [0, 1000)."""
    dim = num_policy_params()
    ns = f"cem_es_seed_{tcfg.seed}_{'vq' if use_vq else 'novq'}"

    # Small random initialization (zero teacher / zero heuristic cloning!)
    mean = [0.08 * keyed_normal(ns, 0, "init", d) for d in range(dim)]
    # Start skip_threshold bias slightly negative (-0.6) so initial random policies actually transmit
    mean[-2] = -0.60
    sigma = [tcfg.init_sigma] * dim

    train_cfg = CellConfig(
        episode_duration_ns=tcfg.train_episode_ms * MS,
        drain_duration_ns=100 * MS,
        classes=base_cfg.classes,
        channel=base_cfg.channel,
        tsn=base_cfg.tsn,
        drop_expired_at_ue=base_cfg.drop_expired_at_ue,
    )

    n_elite = max(2, int(round(tcfg.pop_size * tcfg.elite_frac)))
    half_pop = tcfg.pop_size // 2
    history: List[dict] = []

    best_ever_score = -1e18
    best_ever_theta = list(mean)

    for gen in range(tcfg.generations):
        # Strictly sample from `train` split [0, 1000) — never `dev` or `cert`!
        ep_ids = [
            (gen * tcfg.episodes_per_gen + k) % seed_cfg.train_episodes[1]
            for k in range(tcfg.episodes_per_gen)
        ]
        sinr_offsets = [0.0 if (k % 2 == 0) else -1.5 for k in range(tcfg.episodes_per_gen)]

        candidates: List[List[float]] = []
        for p_idx in range(half_pop):
            eps_vec = [keyed_normal(ns, gen + 1, p_idx, d) for d in range(dim)]
            cand_pos = [mean[d] + sigma[d] * eps_vec[d] for d in range(dim)]
            cand_neg = [mean[d] - sigma[d] * eps_vec[d] for d in range(dim)]
            candidates.append(cand_pos)
            candidates.append(cand_neg)

        scored: List[Tuple[float, float, float, List[float]]] = []
        for cand in candidates:
            pol = VQGuidedNeuralPolicy(cand, use_vq=use_vq)
            objs = []
            rates = []
            shorts = []
            for ep_id, s_off in zip(ep_ids, sinr_offsets):
                res = run_episode(
                    split="train",
                    episode_id=ep_id,
                    cfg=train_cfg,
                    policy=pol,
                    seed_cfg=seed_cfg,
                    allow_cert=False,
                    sinr_offset_db=s_off,
                )
                objs.append(lagrangian_episode_objective(res, tcfg))
                rates.append(res.overall_timely_rate)
                shorts.append(res.sla_shortfall_sum)
            scored.append((sum(objs) / len(objs), sum(rates) / len(rates), sum(shorts) / len(shorts), cand))

        scored.sort(key=lambda x: -x[0])
        elites = scored[:n_elite]

        # Recompute CEM elite mean & std with smooth momentum
        new_mean = [sum(e[3][d] for e in elites) / float(n_elite) for d in range(dim)]
        for d in range(dim):
            var_d = sum((e[3][d] - new_mean[d]) ** 2 for e in elites) / float(n_elite)
            target_sig = max(tcfg.min_sigma, math.sqrt(var_d + 1e-6))
            sigma[d] = 0.65 * sigma[d] + 0.35 * target_sig
            mean[d] = (1.0 - tcfg.lr_mean) * mean[d] + tcfg.lr_mean * new_mean[d]

        # Evaluate current mean on a fixed `train` validation slice (episodes 900..903) every 7 gens or final gen
        if gen % 7 == 0 or gen == tcfg.generations - 1:
            mean_pol = VQGuidedNeuralPolicy(mean, use_vq=use_vq)
            val_objs = []
            val_rates = []
            val_shorts = []
            for v_ep in (900, 901, 902, 903):
                r_v = run_episode("train", v_ep, train_cfg, mean_pol, seed_cfg=seed_cfg, allow_cert=False)
                val_objs.append(lagrangian_episode_objective(r_v, tcfg))
                val_rates.append(r_v.overall_timely_rate)
                val_shorts.append(r_v.sla_shortfall_sum)
            v_score = sum(val_objs) / len(val_objs)
            if v_score > best_ever_score:
                best_ever_score = v_score
                best_ever_theta = list(mean)
        else:
            v_score = elites[0][0]
            val_rates = [elites[0][1]]
            val_shorts = [elites[0][2]]

        history.append(
            {
                "generation": gen,
                "elite_top_obj": round(elites[0][0], 5),
                "elite_mean_obj": round(sum(e[0] for e in elites) / len(elites), 5),
                "train_val_obj": round(v_score, 5),
                "train_val_timely": round(sum(val_rates) / len(val_rates), 5),
                "train_val_shortfall": round(sum(val_shorts) / len(val_shorts), 5),
                "mean_sigma": round(sum(sigma) / len(sigma), 5),
            }
        )

    final_pol = VQGuidedNeuralPolicy(
        best_ever_theta, use_vq=use_vq, name="vq_rl" if use_vq else "rl_no_vq"
    )
    return final_pol, history
