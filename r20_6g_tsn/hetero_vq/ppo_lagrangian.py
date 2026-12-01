"""Exact analytical-gradient On-Policy Clipped PPO-Lagrangian for hetero_vq (pure stdlib).

Shares the EXACT same 18 -> 10 -> 3 equivariant Actor architecture (224 params), causal feature
extractor, action constraints, and TRAIN -> DEV split isolation as CEM-ES `VQGuidedNeuralPolicy`.
Uses stochastic sequential softmax sampling (Plackett-Luce over valid (ue, pos) + STOP choices)
during training with exact analytical backpropagation, GAE(lambda), Clipped PPO surrogate loss,
Adam optimizer, and outer Lagrangian dual ascent on protected SLA shortfall.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, List, Optional, Sequence, Tuple

from r20_6g_tsn.hetero_vq.baselines import _order_slot_pair
from r20_6g_tsn.hetero_vq.config import CellConfig, MS, PERIOD_NS, SeedSplitConfig, make_v4_cell_config
from r20_6g_tsn.hetero_vq.env import EpisodeResult, GrantSpec, run_episode
from r20_6g_tsn.hetero_vq.feasibility_v4 import build_v4_drift_surge_episode
from r20_6g_tsn.hetero_vq.physics import InFCorrelatedChannel, keyed_normal, keyed_u01
from r20_6g_tsn.hetero_vq.vq_ledger import HeteroVQLedger
from r20_6g_tsn.hetero_vq.vq_rl import (
    HIDDEN_DIM,
    INPUT_DIM,
    OUTPUT_DIM,
    VQGuidedNeuralPolicy,
    extract_causal_features,
    num_policy_params,
)


CRITIC_IN_DIM = 8
CRITIC_HID_DIM = 12


def num_critic_params() -> int:
    return CRITIC_HID_DIM * CRITIC_IN_DIM + CRITIC_HID_DIM + CRITIC_HID_DIM + 1


def _softplus(x: float) -> float:
    x_c = max(-15.0, min(15.0, x))
    return math.log1p(math.exp(x_c))


def _sigmoid(x: float) -> float:
    x_c = max(-15.0, min(15.0, x))
    return 1.0 / (1.0 + math.exp(-x_c))


def _softmax(logits: Sequence[float]) -> List[float]:
    m = max(logits)
    exps = [math.exp(max(-40.0, x - m)) for x in logits]
    s = sum(exps)
    return [e / s for e in exps]


def actor_forward_ue(theta: Sequence[float], feat: Sequence[float]) -> Tuple[List[float], List[float]]:
    """Forward pass for 1 UE. Returns (hidden_activations[10], outputs[3]=(u0, u1, skip))."""
    hid = [0.0] * HIDDEN_DIM
    b1_off = HIDDEN_DIM * INPUT_DIM
    for h in range(HIDDEN_DIM):
        row_off = h * INPUT_DIM
        s = theta[b1_off + h]
        for i in range(INPUT_DIM):
            s += theta[row_off + i] * feat[i]
        hid[h] = math.tanh(s)

    w2_off = b1_off + HIDDEN_DIM
    b2_off = w2_off + OUTPUT_DIM * HIDDEN_DIM
    out = [0.0] * OUTPUT_DIM
    for o in range(OUTPUT_DIM):
        row2_off = w2_off + o * HIDDEN_DIM
        s2 = theta[b2_off + o]
        for h in range(HIDDEN_DIM):
            s2 += theta[row2_off + h] * hid[h]
        out[o] = s2
    return hid, out


def critic_forward(phi: Sequence[float], gfeat: Sequence[float]) -> Tuple[List[float], float]:
    """Forward pass for cell-level value baseline V(s_b)."""
    hid = [0.0] * CRITIC_HID_DIM
    b1_off = CRITIC_HID_DIM * CRITIC_IN_DIM
    for h in range(CRITIC_HID_DIM):
        row_off = h * CRITIC_IN_DIM
        s = phi[b1_off + h]
        for i in range(CRITIC_IN_DIM):
            s += phi[row_off + i] * gfeat[i]
        hid[h] = math.tanh(s)
    w2_off = b1_off + CRITIC_HID_DIM
    b2_off = w2_off + CRITIC_HID_DIM
    v = phi[b2_off]
    for h in range(CRITIC_HID_DIM):
        v += phi[w2_off + h] * hid[h]
    return hid, v


def critic_backward_add(
    phi: Sequence[float],
    gfeat: Sequence[float],
    d_loss_dv: float,
    grads: List[float],
) -> None:
    """Accumulate exact analytical gradient d(loss)/d(phi) into `grads`."""
    hid, _ = critic_forward(phi, gfeat)
    b1_off = CRITIC_HID_DIM * CRITIC_IN_DIM
    w2_off = b1_off + CRITIC_HID_DIM
    b2_off = w2_off + CRITIC_HID_DIM

    grads[b2_off] += d_loss_dv
    for h in range(CRITIC_HID_DIM):
        grads[w2_off + h] += d_loss_dv * hid[h]
        dh = d_loss_dv * phi[w2_off + h] * (1.0 - hid[h] * hid[h])
        grads[b1_off + h] += dh
        row_off = h * CRITIC_IN_DIM
        for i in range(CRITIC_IN_DIM):
            grads[row_off + i] += dh * gfeat[i]


@dataclass
class _PickStep:
    """One sequential grant choice inside a batch (valid options + STOP)."""

    # Each option: (ue_idx_in_elig, pos, scale_factor, w_norm)
    options: List[Tuple[int, int, float, float]]
    chosen_idx: int  # 0..len(options)-1 for (ue, pos), or len(options) for STOP
    old_log_prob: float


@dataclass
class _BatchTransition:
    batch: int
    elig_feats: List[List[float]]
    global_feat: List[float]
    picks: List[_PickStep]
    step_reward: float = 0.0
    step_sla_cost: float = 0.0


def evaluate_batch_logprob_and_entropy(
    theta: Sequence[float],
    elig_feats: Sequence[Sequence[float]],
    picks: Sequence[_PickStep],
    temperature: float,
) -> Tuple[float, float]:
    """Compute exact total log pi_theta(a_b | s_b) and entropy for a batch's sequential picks."""
    prb_w = 0.08 * _softplus(theta[-1])
    ue_outs = [actor_forward_ue(theta, f)[1] for f in elig_feats]

    total_lp = 0.0
    total_ent = 0.0
    inv_t = 1.0 / temperature
    for pk in picks:
        logits = []
        for u_idx, pos, scale, w_norm in pk.options:
            l0, l1, lskip = ue_outs[u_idx]
            raw = l0 if pos == 0 else l1
            sc = (raw - lskip) * scale - prb_w * w_norm
            logits.append(sc * inv_t)
        logits.append(0.0)  # STOP option logit = 0
        probs = _softmax(logits)
        p_ch = max(1e-12, probs[pk.chosen_idx])
        total_lp += math.log(p_ch)
        for p in probs:
            if p > 1e-12:
                total_ent -= p * math.log(p)
    return total_lp, total_ent


def actor_batch_backward_add(
    theta: Sequence[float],
    elig_feats: Sequence[Sequence[float]],
    picks: Sequence[_PickStep],
    temperature: float,
    weight_lp: float,
    weight_ent: float,
    grads: List[float],
) -> None:
    """Exact analytical gradient of (weight_lp * log_prob + weight_ent * entropy) wrt theta."""
    prb_raw = theta[-1]
    prb_w = 0.08 * _softplus(prb_raw)
    d_prb_w_d_raw = 0.08 * _sigmoid(prb_raw)

    n_elig = len(elig_feats)
    ue_hids: List[List[float]] = []
    ue_outs: List[List[float]] = []
    for f in elig_feats:
        h, o = actor_forward_ue(theta, f)
        ue_hids.append(h)
        ue_outs.append(o)

    # Accumulate gradient wrt each UE's 3 outputs (l0, l1, lskip) and prb_w
    d_ue_out = [[0.0, 0.0, 0.0] for _ in range(n_elig)]
    d_prb_w = 0.0
    inv_t = 1.0 / temperature

    for pk in picks:
        logits = []
        for u_idx, pos, scale, w_norm in pk.options:
            l0, l1, lskip = ue_outs[u_idx]
            raw = l0 if pos == 0 else l1
            sc = (raw - lskip) * scale - prb_w * w_norm
            logits.append(sc * inv_t)
        logits.append(0.0)  # STOP
        probs = _softmax(logits)
        # Entropy H = -sum p_i log p_i -> dH/dz_j = -p_j * (log p_j + H)
        ent_step = -sum(p * math.log(max(1e-12, p)) for p in probs)

        for j, (u_idx, pos, scale, w_norm) in enumerate(pk.options):
            pj = probs[j]
            dlp_dz = (1.0 if j == pk.chosen_idx else 0.0) - pj
            dent_dz = -pj * (math.log(max(1e-12, pj)) + ent_step)
            d_obj_dsc = (weight_lp * dlp_dz + weight_ent * dent_dz) * inv_t

            d_ue_out[u_idx][pos] += d_obj_dsc * scale
            d_ue_out[u_idx][2] -= d_obj_dsc * scale
            d_prb_w -= d_obj_dsc * w_norm

    grads[-1] += d_prb_w * d_prb_w_d_raw

    b1_off = HIDDEN_DIM * INPUT_DIM
    w2_off = b1_off + HIDDEN_DIM
    b2_off = w2_off + OUTPUT_DIM * HIDDEN_DIM

    for u_idx in range(n_elig):
        do = d_ue_out[u_idx]
        if do[0] == 0.0 and do[1] == 0.0 and do[2] == 0.0:
            continue
        hid = ue_hids[u_idx]
        feat = elig_feats[u_idx]
        d_hid = [0.0] * HIDDEN_DIM
        for o in range(OUTPUT_DIM):
            g_o = do[o]
            if g_o == 0.0:
                continue
            grads[b2_off + o] += g_o
            row2_off = w2_off + o * HIDDEN_DIM
            for h in range(HIDDEN_DIM):
                grads[row2_off + h] += g_o * hid[h]
                d_hid[h] += g_o * theta[row2_off + h]
        for h in range(HIDDEN_DIM):
            dh = d_hid[h] * (1.0 - hid[h] * hid[h])
            grads[b1_off + h] += dh
            row_off = h * INPUT_DIM
            for i in range(INPUT_DIM):
                grads[row_off + i] += dh * feat[i]


class _AdamState:
    def __init__(self, dim: int, lr: float, beta1: float = 0.9, beta2: float = 0.999, eps: float = 1e-8):
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.m = [0.0] * dim
        self.v = [0.0] * dim
        self.t = 0

    def step(self, params: List[float], grads: Sequence[float], ascent: bool = False, clip_norm: float = 2.0) -> None:
        self.t += 1
        gnorm = math.sqrt(sum(g * g for g in grads))
        scale = min(1.0, clip_norm / max(1e-12, gnorm))
        b1t = 1.0 - self.beta1 ** self.t
        b2t = 1.0 - self.beta2 ** self.t
        sign = 1.0 if ascent else -1.0
        for i in range(len(params)):
            g = grads[i] * scale
            self.m[i] = self.beta1 * self.m[i] + (1.0 - self.beta1) * g
            self.v[i] = self.beta2 * self.v[i] + (1.0 - self.beta2) * (g * g)
            m_hat = self.m[i] / b1t
            v_hat = self.v[i] / b2t
            params[i] += sign * self.lr * m_hat / (math.sqrt(v_hat) + self.eps)


class _StochasticRolloutCollector:
    """Strictly causal stochastic policy wrapper that records step-by-step PPO trajectories."""

    name = "ppo_rollout_collector"

    def __init__(
        self,
        theta: Sequence[float],
        use_vq: bool,
        ablation_mode: str,
        temperature: float,
        rng_ns: str,
        rng_ep_tag: int,
        lam_sla: float = 2.5,
    ):
        self.theta = list(theta)
        self.use_vq = use_vq
        self.ablation_mode = ablation_mode
        self.temperature = temperature
        self.rng_ns = rng_ns
        self.rng_ep_tag = rng_ep_tag
        self.lam_sla = lam_sla
        self.prb_w = 0.08 * _softplus(self.theta[-1])
        self.transitions: List[_BatchTransition] = []
        self._prev_settled_misses: int = 0
        self._prev_async_acked_b: int = 0

    def reset(self, cfg: CellConfig) -> None:
        self.transitions = []
        self._prev_settled_misses = 0
        self._prev_async_acked_b = 0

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
        # Credit step-level causal feedback to previous batch transition
        cur_misses = sum(st.public_missed_periods for st in ledger.ues if st.spec.is_protected_sla)
        cur_vq_sum = sum(st.vq_sla_debt for st in ledger.ues if st.spec.is_protected_sla)
        delta_misses = cur_misses - self._prev_settled_misses
        self._prev_settled_misses = cur_misses
        if self.transitions:
            self.transitions[-1].step_sla_cost += float(delta_misses) + 0.04 * cur_vq_sum

        elig = ledger.eligible_ues(batch, set())
        if not elig:
            return []

        next_tscai = self._count_next_tscai(cut_ns, ledger, cfg)
        n_elig = len(elig)
        elig_feats: List[List[float]] = []
        ue_outs: List[List[float]] = []
        ue_meta: List[Tuple[int, int, int]] = []  # (ue_id, est_b, m_now)
        for u in elig:
            f = extract_causal_features(
                u, n_elig, next_tscai, batch, cut_ns, ledger, channel, cfg,
                use_vq=self.use_vq, ablation_mode=self.ablation_mode,
            )
            elig_feats.append(f)
            ue_outs.append(actor_forward_ue(self.theta, f)[1])
            est_b, _ = ledger.ues[u].estimate()
            ue_meta.append((u, est_b, channel.public_mcs(u, batch)))

        # Compact 8-dim causal cell state for Critic V(s_b)
        n_plc_e = sum(1 for u in elig if ledger.ues[u].spec.name == "motion_plc")
        n_vis_e = sum(1 for u in elig if ledger.ues[u].spec.name == "vision_sensor")
        n_asy_e = sum(1 for u in elig if ledger.ues[u].spec.name == "async_event")
        mean_mcs = sum(m for _, _, m in ue_meta) / float(n_elig)
        global_feat = [
            n_elig / 10.0,
            n_plc_e / 4.0,
            n_vis_e / 4.0,
            n_asy_e / 8.0,
            (mean_mcs - 5.0) / 11.0,
            min(3.0, cur_vq_sum) / 3.0 if self.use_vq else 0.0,
            next_tscai / 4.0,
            1.0,
        ]

        chosen: List[GrantSpec] = []
        used_idx: set[int] = set()
        free = [cfg.channel.prbs_per_slot, cfg.channel.prbs_per_slot]
        cnt = [0, 0]
        picks: List[_PickStep] = []
        inv_t = 1.0 / self.temperature
        step_rew = 0.0

        for step_k in range(cfg.channel.max_grants_per_batch):
            opts: List[Tuple[int, int, float, float]] = []
            logits: List[float] = []
            w_list: List[int] = []
            for pos in (0, 1):
                if cnt[pos] >= cfg.channel.max_grants_per_slot or free[pos] <= 0:
                    continue
                for u_idx in range(n_elig):
                    if u_idx in used_idx:
                        continue
                    u, est_b, m_now = ue_meta[u_idx]
                    w = channel.min_width_for_bytes(m_now, est_b, free[pos])
                    cap_b = channel.width_table(m_now)[w]
                    if cap_b <= 0:
                        continue
                    frac = min(1.0, cap_b / float(max(1, est_b)))
                    scale = 0.35 + 0.65 * frac
                    w_norm = w / 51.0
                    l0, l1, lskip = ue_outs[u_idx]
                    raw = l0 if pos == 0 else l1
                    sc = (raw - lskip) * scale - self.prb_w * w_norm
                    opts.append((u_idx, pos, scale, w_norm))
                    logits.append(sc * inv_t)
                    w_list.append(w)
            if not opts:
                break
            logits.append(0.0)  # STOP
            probs = _softmax(logits)
            u_rand = keyed_u01(self.rng_ns, self.rng_ep_tag, batch, step_k)
            cdf = 0.0
            chosen_idx = len(opts)
            for j, pj in enumerate(probs):
                cdf += pj
                if u_rand <= cdf:
                    chosen_idx = j
                    break
            lp = math.log(max(1e-12, probs[chosen_idx]))
            picks.append(_PickStep(options=opts, chosen_idx=chosen_idx, old_log_prob=lp))

            if chosen_idx == len(opts):
                break
            u_idx, pos, scale, w_norm = opts[chosen_idx]
            u, est_b, m_now = ue_meta[u_idx]
            w = w_list[chosen_idx]
            chosen.append((u, pos))
            used_idx.add(u_idx)
            cnt[pos] += 1
            free[pos] -= w

            # Step-level causal Lagrangian credit (identical reward signal for ppo_vq_rl & ppo_no_vq;
            # only the actor observation masks VQ channels in ppo_no_vq!)
            st = ledger.ues[u]
            cap_b = channel.width_table(m_now)[w]
            rem_ms = st.estimated_remaining_ns(cut_ns) / float(MS)
            req_ms = 4.65 if pos == 0 else 9.65
            if st.spec.is_periodic:
                q_boost = 0.70 + 1.50 * min(2.5, st.vq_sla_debt)
                if cap_b >= est_b and rem_ms >= req_ms:
                    # Timely protected completion credit scaled by Lyapunov VQ pressure & dual multiplier
                    step_rew += 0.35 + 0.16 * self.lam_sla * q_boost
                elif cap_b < est_b and rem_ms >= 9.65:
                    # Multi-grant Fragment 1 progress credit (must dominate async when lam_sla rises!)
                    step_rew += (0.28 + 0.14 * self.lam_sla * q_boost) * (0.45 + 0.55 * frac)
                else:
                    # Penalize uncompletable / late periodic grant waste
                    step_rew -= 0.25
            else:
                if cap_b >= est_b and rem_ms + 5.0 >= req_ms:
                    step_rew += 0.45 * (1.0 + 0.25 * min(3.0, st.vq_starvation))
            step_rew -= 0.015 * w_norm

        if picks:
            self.transitions.append(
                _BatchTransition(
                    batch=batch,
                    elig_feats=elig_feats,
                    global_feat=global_feat,
                    picks=picks,
                    step_reward=step_rew,
                    step_sla_cost=0.0,
                )
            )

        u0_l = [u for u, p in chosen if p == 0]
        u1_l = [u for u, p in chosen if p == 1]
        return _order_slot_pair(u0_l, 0, batch, ledger, channel, cfg) + _order_slot_pair(
            u1_l, 1, batch, ledger, channel, cfg
        )


@dataclass(frozen=True)
class PPOLagrangianConfig:
    iterations: int = 30
    episodes_per_iter: int = 3  # 1 nominal, 1 harsh, 1 drift per PPO update
    train_episode_ms: int = 1_500
    gamma: float = 0.96
    gae_lambda: float = 0.92
    clip_eps: float = 0.20
    ppo_epochs: int = 2
    actor_lr: float = 0.016
    critic_lr: float = 0.020
    entropy_coef: float = 0.012
    temperature_init: float = 0.50
    temperature_final: float = 0.18
    # Dual constraint on SLA shortfall
    sla_tol: float = 0.0020
    lambda_init: float = 2.0
    lambda_lr: float = 3.5
    lambda_min: float = 0.5
    lambda_max: float = 18.0
    fair_weight: float = 0.25
    val_feas_s0: float = 0.0050
    val_feas_s1: float = 0.0150


def train_ppo_lagrangian_seed(
    seed: int,
    use_vq: bool,
    pcfg: PPOLagrangianConfig = PPOLagrangianConfig(),
    seed_cfg: SeedSplitConfig = SeedSplitConfig(),
    ablation_mode: str = "full",
) -> Tuple[VQGuidedNeuralPolicy, List[dict], dict]:
    """Train one seed via analytical-gradient Clipped PPO-Lagrangian strictly on TRAIN [0..999]."""
    eff_mode = "no_vq" if (not use_vq and ablation_mode == "full") else ablation_mode
    ns = f"ppo_v4_s{seed}_{eff_mode}"
    train_cfg = make_v4_cell_config(episode_duration_ns=pcfg.train_episode_ms * MS)
    val_cfg = make_v4_cell_config(episode_duration_ns=3_000 * MS)

    dim_a = num_policy_params()
    dim_c = num_critic_params()
    theta = [0.12 * keyed_normal(ns, 0, "a_init", d) for d in range(dim_a)]
    theta[-2] = -0.45  # initial skip bias
    phi = [0.05 * keyed_normal(ns, 0, "c_init", d) for d in range(dim_c)]

    opt_a = _AdamState(dim_a, lr=pcfg.actor_lr)
    opt_c = _AdamState(dim_c, lr=pcfg.critic_lr)
    lam_sla = pcfg.lambda_init

    val_pairs = (
        (900, "nominal_inf"), (901, "nominal_inf"), (902, "nominal_inf"),
        (903, "harsh_clutter_inf"), (904, "harsh_clutter_inf"), (905, "harsh_clutter_inf"),
        (906, "drift_surge_inf"), (907, "drift_surge_inf"), (908, "drift_surge_inf"),
    )
    val_records: List[Tuple[float, float, float, float, int, List[float]]] = []
    history: List[dict] = []
    regimes = ("nominal_inf", "harsh_clutter_inf", "drift_surge_inf")

    for it in range(pcfg.iterations):
        frac_it = it / float(max(1, pcfg.iterations - 1))
        temp = pcfg.temperature_init * (1.0 - frac_it) + pcfg.temperature_final * frac_it

        batch_transitions: List[Tuple[_BatchTransition, float, float]] = []  # (tr, adv, ret)
        ep_sfs, ep_asys = [], []

        for k in range(pcfg.episodes_per_iter):
            ep_id = (it * pcfg.episodes_per_iter + k) % 900
            rg = regimes[k % 3]
            collector = _StochasticRolloutCollector(
                theta=theta,
                use_vq=use_vq,
                ablation_mode=eff_mode,
                temperature=temp,
                rng_ns=ns,
                rng_ep_tag=it * 100 + k + 1,
                lam_sla=lam_sla,
            )
            custom_m = None
            custom_c = None
            sinr_off = -2.0 if rg == "harsh_clutter_inf" else 0.0
            if rg == "drift_surge_inf":
                custom_m, custom_c = build_v4_drift_surge_episode("train", ep_id, train_cfg)
            res = run_episode(
                split="train",
                episode_id=ep_id,
                cfg=train_cfg,
                policy=collector,
                seed_cfg=seed_cfg,
                allow_cert=False,
                sinr_offset_db=sinr_off,
                custom_messages=custom_m,
                custom_channel=custom_c,
            )
            ep_sfs.append(res.sla_shortfall_sum)
            ep_asys.append(res.class_timely_rate["async_event"])

            trs = collector.transitions
            if not trs:
                continue
            # Anchor episode-level true end-to-end delivery & SLA shortfall into terminal reward
            ep_terminal = (
                4.0 * res.class_timely_rate["async_event"]
                + 4.0 * pcfg.fair_weight * res.class_worst_ue_rate["async_event"]
                - 3.0 * lam_sla * res.sla_shortfall_sum
            )
            trs[-1].step_reward += ep_terminal

            # Compute Critic values & GAE(lambda)
            T = len(trs)
            vals = [critic_forward(phi, tr.global_feat)[1] for tr in trs]
            advs = [0.0] * T
            rets = [0.0] * T
            gae = 0.0
            for t in range(T - 1, -1, -1):
                r_t = trs[t].step_reward - 0.55 * lam_sla * trs[t].step_sla_cost
                v_next = 0.0 if t == T - 1 else vals[t + 1]
                delta = r_t + pcfg.gamma * v_next - vals[t]
                gae = delta + pcfg.gamma * pcfg.gae_lambda * gae
                advs[t] = gae
                rets[t] = gae + vals[t]
            for t in range(T):
                batch_transitions.append((trs[t], advs[t], rets[t]))

        if batch_transitions:
            # Normalize advantages across the rollout batch
            all_adv = [a for _, a, _ in batch_transitions]
            m_a = sum(all_adv) / len(all_adv)
            sd_a = math.sqrt(sum((a - m_a) ** 2 for a in all_adv) / len(all_adv) + 1e-8)
            norm_batch = [(tr, (a - m_a) / sd_a, ret) for tr, a, ret in batch_transitions]
            inv_n = 1.0 / float(len(norm_batch))

            # PPO-Clip multi-epoch gradient ascent on Actor & descent on Critic
            for _ in range(pcfg.ppo_epochs):
                g_a = [0.0] * dim_a
                g_c = [0.0] * dim_c
                for tr, adv_n, ret_t in norm_batch:
                    old_lp = sum(pk.old_log_prob for pk in tr.picks)
                    new_lp, _ = evaluate_batch_logprob_and_entropy(theta, tr.elig_feats, tr.picks, temp)
                    ratio = math.exp(max(-10.0, min(10.0, new_lp - old_lp)))
                    # Clipped PPO surrogate gradient wrt log_prob
                    unclipped = ratio * adv_n
                    clipped = max(1.0 - pcfg.clip_eps, min(1.0 + pcfg.clip_eps, ratio)) * adv_n
                    if (adv_n >= 0.0 and ratio <= 1.0 + pcfg.clip_eps) or (
                        adv_n < 0.0 and ratio >= 1.0 - pcfg.clip_eps
                    ):
                        w_lp = ratio * adv_n * inv_n
                    else:
                        w_lp = 0.0
                    w_ent = pcfg.entropy_coef * inv_n
                    if w_lp != 0.0 or w_ent != 0.0:
                        actor_batch_backward_add(theta, tr.elig_feats, tr.picks, temp, w_lp, w_ent, g_a)

                    _, v_pred = critic_forward(phi, tr.global_feat)
                    d_vloss = 2.0 * (v_pred - ret_t) * inv_n
                    critic_backward_add(phi, tr.global_feat, d_vloss, g_c)

                opt_a.step(theta, g_a, ascent=True, clip_norm=1.5)
                opt_c.step(phi, g_c, ascent=False, clip_norm=2.0)

        mean_sf = sum(ep_sfs) / max(1, len(ep_sfs))
        mean_asy = sum(ep_asys) / max(1, len(ep_asys))
        lam_sla = max(
            pcfg.lambda_min,
            min(pcfg.lambda_max, lam_sla + pcfg.lambda_lr * (mean_sf - pcfg.sla_tol)),
        )

        # Deterministic validation strictly on TRAIN val [900..908]
        val_info: dict = {}
        if it in (9, 15, 21, 25, pcfg.iterations - 1):
            det_pol = VQGuidedNeuralPolicy(theta, use_vq=use_vq, ablation_mode=eff_mode)
            v_sfs, v_asys, v_wues = [], [], []
            for v_ep, v_rg in val_pairs:
                cm = None
                cc = None
                so = -2.0 if v_rg == "harsh_clutter_inf" else 0.0
                if v_rg == "drift_surge_inf":
                    cm, cc = build_v4_drift_surge_episode("train", v_ep, val_cfg)
                rv = run_episode(
                    "train", v_ep, val_cfg, det_pol, seed_cfg=seed_cfg, allow_cert=False,
                    sinr_offset_db=so, custom_messages=cm, custom_channel=cc,
                )
                v_sfs.append(rv.sla_shortfall_sum)
                v_asys.append(rv.class_timely_rate["async_event"])
                v_wues.append(rv.class_worst_ue_rate["async_event"])
            m_sf = sum(v_sfs) / len(v_sfs)
            m_asy = sum(v_asys) / len(v_asys)
            m_wue = sum(v_wues) / len(v_wues)
            val_records.append((m_sf, m_asy + pcfg.fair_weight * m_wue, m_asy, m_wue, it, list(theta)))
            val_info = {
                "val_sf_3reg": round(m_sf, 5),
                "val_async_3reg": round(m_asy, 5),
                "val_worst_ue_3reg": round(m_wue, 5),
            }

        history.append(
            {
                "iteration": it,
                "lam_sla": round(lam_sla, 4),
                "train_sf": round(mean_sf, 5),
                "train_async": round(mean_asy, 5),
                "temperature": round(temp, 4),
                **val_info,
            }
        )

    # Exact same lexicographic constrained selection strictly on TRAIN val [900..908]
    s0_feas = [rec for rec in val_records if rec[0] <= pcfg.val_feas_s0]
    s1_feas = [rec for rec in val_records if rec[0] <= pcfg.val_feas_s1]
    if s0_feas:
        chosen = max(s0_feas, key=lambda rec: (rec[1], -rec[0]))
        sel_tier = "S0_train_val_feasible"
    elif s1_feas:
        chosen = max(s1_feas, key=lambda rec: (rec[1], -rec[0]))
        sel_tier = "S1_train_val_feasible"
    else:
        chosen = min(val_records, key=lambda rec: (rec[0], -rec[1]))
        sel_tier = "min_shortfall_fallback"

    pname = f"ppo_{'vq_rl' if eff_mode == 'full' else eff_mode}_s{seed}"
    pol = VQGuidedNeuralPolicy(chosen[5], use_vq=use_vq, name=pname, ablation_mode=eff_mode)
    meta = {
        "seed": seed,
        "algo": "ppo_lagrangian",
        "ablation_mode": eff_mode,
        "selected_iter": chosen[4],
        "selection_tier": sel_tier,
        "train_val_sf_3reg": round(chosen[0], 5),
        "train_val_async_3reg": round(chosen[2], 5),
        "train_val_worst_ue_3reg": round(chosen[3], 5),
        "final_lam_sla": round(lam_sla, 4),
    }
    return pol, history, meta
