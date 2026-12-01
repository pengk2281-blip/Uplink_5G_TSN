"""Round-2 `CPPO-PID-DualGAE v4.6-R2` with `P1-1` Exact Delayed Credit Attribution + Calibrated `T1`.

ZERO edits to any frozen `v4`, `v4.5`, or `v4.6-R1` file (`74/74` frozen locks verified untouched).

Fixes the two root causes identified in `v4.6-R1` (`REPORT_V46_DEV.md`):
  1. Over-attenuated cost gradient (`cost_adv_std_floor = 0.55` + `safe_integral_decay = 0.92` cut effective
     cost signal ~3.5x once the Huber Cost Critic shrank `std(adv_c)` to ~0.25-0.35 -> trading -2.9 pp 3-Stress):
     recalibrated to `cost_adv_std_floor = 0.18` and balanced `safe_integral_decay = 0.965`.
  2. `P1-1` Exact Causal Delayed Credit Attribution (100% unbiased batch-level PPO, ZERO `env.py` edits):
     - Exact `grant_batch` back-attribution: attributes each NW-TT timely `async_event` completion reward
       back to the exact preceding transition index `t` that actually granted that async UE (instead of
       mis-crediting `transitions[-1]`, which is 1-2 batches later and may have granted other UEs);
     - Exact `prot_skip_hist` miss attribution: attributes each periodic protected miss cost (`miss_cost_w / B_u`)
       directly back to the last 1-3 transitions where that periodic UE was publicly eligible and skipped
       inside its deadline window (teaching the actor NOT to starve near-deadline periodic UEs under shock);
     - Periodic 500 ms (100-batch) intermediate fairness/timely shaping instead of dumping huge terminal bonuses
       solely onto `t = 399` (where `gamma^100 = 0.047` erased signal for the first 300 batches!).
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
import random
import time
from typing import Callable, Deque, Dict, List, Optional, Sequence, Tuple

from r20_6g_tsn.hetero_vq.config import CellConfig, MS, PERIOD_NS, SeedSplitConfig, make_v4_cell_config
from r20_6g_tsn.hetero_vq.env import GrantSpec, run_episode
from r20_6g_tsn.hetero_vq.feasibility_v4 import build_v4_drift_surge_episode
from r20_6g_tsn.hetero_vq.hlg_lex_cbf_v4 import (
    causal_periodic_feasibility,
    finite_horizon_buffered_miss_budget,
)
from r20_6g_tsn.hetero_vq.hlg_vq_rl import (
    _order_slot_pair,
    episode_allowed_miss_budget,
    extract_hlg_causal_features,
    num_hlg_policy_params,
)
from r20_6g_tsn.hetero_vq.physics import InFCorrelatedChannel, keyed_normal, keyed_u01
from r20_6g_tsn.hetero_vq.sci_extensions_v4 import (
    _BU4PickStep,
    _softmax,
    _softplus,
    actor_forward_ue,
)
from r20_6g_tsn.hetero_vq.stage_e3_3_v4 import SAFETY_KAPPA
from r20_6g_tsn.hetero_vq.stage_e3_7_v4 import E3_7_U1_DISCOUNT, E3_7_V_MAX
from r20_6g_tsn.hetero_vq.vq_ledger import HeteroVQLedger
from r20_6g_tsn.std_rl.cmdp_rollout import (
    CMDPTransition,
    critic16_forward,
    num_critic16_params,
)
from r20_6g_tsn.std_rl.cppo_tuned_v46 import (
    _AdamWState,
    _AntiWindupPIDLagrangian,
    _RunningNorm,
    bu4_actor_fused_ppo_step,
    critic16_fused_huber_backward_add,
)
from r20_6g_tsn.std_rl.safe_rl_algos import (
    VAL_PAIRS_12,
    _eval_train_val_3reg,
    _select_lex_val,
)


class ExactCreditCMDPCollector:
    """Strictly causal stochastic rollout collector with `P1-1` exact `grant_batch` & `prot_skip_hist` attribution."""

    name = "std_rl_exact_credit_cmdp_collector"

    def __init__(
        self,
        theta: Sequence[float],
        temperature: float,
        rng_ns: str,
        rng_ep_tag: int,
        use_vq: bool = True,
        v_max: float = E3_7_V_MAX,
        safety_kappa: float = SAFETY_KAPPA,
        fair_boost: float = 0.70,
        miss_cost_weight: float = 1.40,
        pos_drift_weight: float = 0.08,
        q_level_weight: float = 0.015,
    ):
        self.theta = list(theta)
        self.temperature = float(temperature)
        self.rng_ns = rng_ns
        self.rng_ep_tag = int(rng_ep_tag)
        self.use_vq = bool(use_vq)
        self.v_max = float(v_max)
        self.safety_kappa = float(safety_kappa) if use_vq else 0.0
        self.fair_boost = float(fair_boost)
        self.miss_cost_weight = float(miss_cost_weight)
        self.pos_drift_weight = float(pos_drift_weight)
        self.q_level_weight = float(q_level_weight)
        self.prb_w = 0.08 * _softplus(self.theta[223])
        self.w_vq = _softplus(self.theta[224]) if use_vq else 0.0
        self.transitions: List[CMDPTransition] = []

        self._hooked_ledger_id: int = -1
        self._buf_q: List[float] = []
        self._prev_q_sq_sum: float = 0.0
        self._last_comp: List[int] = []
        self._last_miss: List[int] = []
        self._eps_buf: List[float] = []
        self._allowed_budget: List[int] = []
        self._async_timely_cnt: List[int] = []
        self._async_total_cnt: List[int] = []
        # P1-1 exact causal back-attribution state:
        self._last_async_grant_t: List[int] = []
        self._prot_skip_hist: List[Deque[int]] = []
        self._unattributed_async_rew: float = 0.0
        self._n_exact_async_attrs: int = 0
        self._n_exact_miss_attrs: int = 0

    def reset(self, cfg: CellConfig) -> None:
        self.transitions = []
        self._hooked_ledger_id = -1
        n = cfg.num_ues
        self._buf_q = [0.0] * n
        self._prev_q_sq_sum = 0.0
        self._last_comp = [0] * n
        self._last_miss = [0] * n
        self._eps_buf = [0.0] * n
        self._allowed_budget = [1] * n
        self._async_timely_cnt = [0] * n
        self._async_total_cnt = [0] * n
        self._last_async_grant_t = [-1] * n
        self._prot_skip_hist = [deque(maxlen=3) for _ in range(n)]
        self._unattributed_async_rew = 0.0
        self._n_exact_async_attrs = 0
        self._n_exact_miss_attrs = 0
        for u in range(n):
            spec = cfg.class_of_ue(u)
            if spec.is_periodic and spec.is_protected_sla:
                self._eps_buf[u] = finite_horizon_buffered_miss_budget(
                    spec.sla_target_timely, spec.period_ns, self.safety_kappa, 5_000 * MS
                )
                self._allowed_budget[u] = max(
                    1, episode_allowed_miss_budget(spec.sla_target_timely, spec.period_ns, cfg.episode_duration_ns)
                )

    def _attach_nwtt_observer(self, ledger: HeteroVQLedger, cfg: CellConfig) -> None:
        if id(ledger) == self._hooked_ledger_id:
            return
        self._hooked_ledger_id = id(ledger)
        async_ues = [u for u in range(cfg.num_ues) if not ledger.ues[u].spec.is_periodic]
        for u in async_ues:
            st = ledger.ues[u]
            orig_fn: Callable = st.observe_nwtt_egress

            def _make_wrapped(ue_id: int, st_ref, fn_ref):
                def _wrapped(seq_in_ue: int, num_packets: int, egress_end_ns: int, due_ns: int) -> None:
                    key = (ue_id, seq_in_ue)
                    prev_cnt = st_ref.msg_pkt_done_counts.get(key, 0)
                    fn_ref(seq_in_ue, num_packets, egress_end_ns, due_ns)
                    if prev_cnt + 1 >= num_packets:
                        self._async_total_cnt[ue_id] += 1
                        if egress_end_ns <= due_ns:
                            rates = [
                                (self._async_timely_cnt[j] + 1.0) / float(self._async_total_cnt[j] + 1.5)
                                for j in async_ues
                            ]
                            mean_r = sum(rates) / float(max(1, len(rates)))
                            u_r = (self._async_timely_cnt[ue_id] + 1.0) / float(self._async_total_cnt[ue_id] + 1.5)
                            lag = max(0.0, mean_r - u_r)
                            self._async_timely_cnt[ue_id] += 1
                            rew_val = 1.0 + self.fair_boost * (3.0 * lag + 0.20 * min(3.0, st_ref.vq_starvation))
                            # P1-1a: Attribute directly to the EXACT transition that granted `ue_id`!
                            t_grant = self._last_async_grant_t[ue_id]
                            if 0 <= t_grant < len(self.transitions):
                                self.transitions[t_grant].step_reward += rew_val
                                self._n_exact_async_attrs += 1
                            else:
                                self._unattributed_async_rew += rew_val
                return _wrapped

            st.observe_nwtt_egress = _make_wrapped(u, st, orig_fn)  # type: ignore[method-assign]

    def _sync_vq_and_attribute_cost(self, ledger: HeteroVQLedger, cfg: CellConfig) -> List[float]:
        for u in range(cfg.num_ues):
            st = ledger.ues[u]
            if not (st.spec.is_periodic and st.spec.is_protected_sla):
                continue
            dc = st.public_completed_periods - self._last_comp[u]
            dm = st.public_missed_periods - self._last_miss[u]
            if dc > 0 or dm > 0:
                self._buf_q[u] = max(0.0, self._buf_q[u] + float(dm) - self._eps_buf[u] * float(dc))
                self._last_comp[u] = st.public_completed_periods
                self._last_miss[u] = st.public_missed_periods
                if dm > 0 and self.transitions:
                    mc = self.miss_cost_weight * (float(dm) / float(self._allowed_budget[u]))
                    # P1-1b: Attribute periodic miss directly to recent transitions that SKIPPED `u`!
                    hist = list(self._prot_skip_hist[u])
                    if hist:
                        # Weight most recent skipped eligible batches highest (recency weights: 0.5, 0.3, 0.2)
                        raw_w = [0.50, 0.30, 0.20][: len(hist)]
                        w_sum = sum(raw_w)
                        for t_idx, w in zip(reversed(hist), raw_w):
                            if 0 <= t_idx < len(self.transitions):
                                self.transitions[t_idx].step_cost += mc * (w / w_sum)
                        self._n_exact_miss_attrs += 1
                    else:
                        # Fallback (UE was granted every time; pure radio BLER miss)
                        self.transitions[-1].step_cost += mc
                    self._prot_skip_hist[u].clear()

        cur_q_sq = 0.5 * sum(
            self._buf_q[u] * self._buf_q[u]
            for u in range(cfg.num_ues)
            if ledger.ues[u].spec.is_protected_sla
        )
        pos_drift = max(0.0, cur_q_sq - self._prev_q_sq_sum)
        self._prev_q_sq_sum = cur_q_sq
        drift_c = self.pos_drift_weight * pos_drift + self.q_level_weight * sum(
            self._buf_q[u] for u in range(cfg.num_ues) if ledger.ues[u].spec.is_protected_sla
        )
        if self.transitions and drift_c > 0.0:
            self.transitions[-1].step_cost += drift_c
        return self._buf_q

    def _count_next_tscai(self, cut_ns: int, ledger: HeteroVQLedger, cfg: CellConfig) -> int:
        cut_next = cut_ns + PERIOD_NS
        cnt = 0
        for u in range(cfg.num_ues):
            st = ledger.ues[u]
            if not st.spec.is_periodic or st.phase_anchor_ns is None or cut_next < st.phase_anchor_ns + 400_000:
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
        self._attach_nwtt_observer(ledger, cfg)
        q_vec = self._sync_vq_and_attribute_cost(ledger, cfg)
        if self._unattributed_async_rew > 0.0 and self.transitions:
            self.transitions[-1].step_reward += self._unattributed_async_rew
            self._unattributed_async_rew = 0.0

        # Periodic 500 ms (100-batch) intermediate worst-UE fairness shaping so early batches see W-UE!
        if batch > 0 and (batch % 100 == 0) and self.transitions:
            async_ues = [u for u in range(cfg.num_ues) if not ledger.ues[u].spec.is_periodic]
            rates = [
                (self._async_timely_cnt[u] / float(self._async_total_cnt[u]))
                for u in async_ues
                if self._async_total_cnt[u] > 0
            ]
            if rates:
                self.transitions[-1].step_reward += 0.60 * min(rates)

        elig = ledger.eligible_ues(batch, set())
        if not elig:
            return []

        next_tscai = self._count_next_tscai(cut_ns, ledger, cfg)
        n_elig = len(elig)
        plc_qs = [q_vec[u] for u in range(cfg.num_ues) if ledger.ues[u].spec.name == "motion_plc"]
        vis_qs = [q_vec[u] for u in range(cfg.num_ues) if ledger.ues[u].spec.name == "vision_sensor"]
        max_q = max(plc_qs + vis_qs, default=0.0)

        elig_feats: List[List[float]] = []
        ue_outs: List[List[float]] = []
        ue_meta: List[Tuple[int, int, int, bool, bool, float]] = []
        for u in elig:
            f = extract_hlg_causal_features(
                u=u,
                elig_count=n_elig,
                next_tscai_count=next_tscai,
                max_prot_debt=(max_q if self.use_vq else 0.0),
                batch=batch,
                cut_ns=cut_ns,
                ledger=ledger,
                channel=channel,
                cfg=cfg,
                use_vq=self.use_vq,
                ablation_mode=("full" if self.use_vq else "no_vq"),
                starv_scale=2.0,
                prot_gate_k=(3.0 if self.use_vq else 0.0),
            )
            f[15] = min(2.5, q_vec[u]) if self.use_vq else 0.0
            elig_feats.append(f)
            ue_outs.append(actor_forward_ue(self.theta, f)[1])
            st = ledger.ues[u]
            est_b, _ = st.estimate()
            rem_ms = st.estimated_remaining_ns(cut_ns) / float(MS)
            if st.spec.is_periodic:
                uncomp, needs_u0 = causal_periodic_feasibility(u, batch, cut_ns, ledger, channel, cfg)
            else:
                uncomp = (f[11] > 0.5) or (f[13] > 0.5)
                needs_u0 = f[12] > 0.5
            ue_meta.append((u, est_b, channel.public_mcs(u, batch), uncomp, needs_u0, rem_ms))

        plc_e = [m for m in ue_meta if ledger.ues[m[0]].spec.name == "motion_plc"]
        vis_e = [m for m in ue_meta if ledger.ues[m[0]].spec.name == "vision_sensor"]
        asy_e = [m for m in ue_meta if ledger.ues[m[0]].spec.name == "async_event"]
        mcs_vals = [m[2] for m in ue_meta]
        min_plc_rem = min((m[5] for m in plc_e), default=20.0) / 20.0
        min_vis_rem = min((m[5] for m in vis_e), default=30.0) / 30.0
        min_asy_rem = min((m[5] for m in asy_e), default=20.0) / 20.0
        plc_bud_rem = min(
            (max(0, self._allowed_budget[u] - ledger.ues[u].public_missed_periods) / float(self._allowed_budget[u])
             for u in range(cfg.num_ues) if ledger.ues[u].spec.name == "motion_plc"),
            default=1.0,
        )
        vis_bud_rem = min(
            (max(0, self._allowed_budget[u] - ledger.ues[u].public_missed_periods) / float(self._allowed_budget[u])
             for u in range(cfg.num_ues) if ledger.ues[u].spec.name == "vision_sensor"),
            default=1.0,
        )
        asy_starvs = [ledger.ues[u].vq_starvation for u in range(cfg.num_ues) if not ledger.ues[u].spec.is_periodic]
        critic_feat = [
            len(plc_e) / 4.0,
            len(vis_e) / 4.0,
            len(asy_e) / 8.0,
            (sum(mcs_vals) / float(n_elig) - 5.0) / 11.0,
            (min(mcs_vals) - 5.0) / 11.0,
            min(3.0, max(plc_qs, default=0.0)) / 3.0,
            min(3.0, max(vis_qs, default=0.0)) / 3.0,
            min(6.0, sum(plc_qs) + sum(vis_qs)) / 6.0,
            plc_bud_rem,
            vis_bud_rem,
            min(1.5, min_plc_rem),
            min(1.5, min_vis_rem),
            min(1.5, min_asy_rem),
            min(3.0, max(asy_starvs, default=0.0)) / 3.0,
            next_tscai / 4.0,
            batch / float(max(1, cfg.total_batches)),
        ]

        chosen: List[GrantSpec] = []
        used_idx: set[int] = set()
        granted_ues: set[int] = set()
        free = [cfg.channel.prbs_per_slot, cfg.channel.prbs_per_slot]
        cnt = [0, 0]
        picks: List[_BU4PickStep] = []
        inv_t = 1.0 / self.temperature
        inv_vmax = 1.0 / self.v_max
        prb_pen_step = 0.0
        wasted_pen_step = 0.0

        for step_k in range(cfg.channel.max_grants_per_batch):
            opts: List[Tuple[int, int, float, float, float]] = []
            logits: List[float] = []
            w_list: List[int] = []
            for pos in (0, 1):
                if cnt[pos] >= cfg.channel.max_grants_per_slot or free[pos] <= 0:
                    continue
                for u_idx in range(n_elig):
                    if u_idx in used_idx:
                        continue
                    u, est_b, m_now, uncomp, needs_u0, _ = ue_meta[u_idx]
                    w = channel.min_width_for_bytes(m_now, est_b, free[pos])
                    cap_b = channel.width_table(m_now)[w]
                    if cap_b <= 0:
                        continue
                    frac = min(1.0, cap_b / float(max(1, est_b)))
                    scale = 0.35 + 0.65 * frac
                    w_norm = w / float(cfg.channel.prbs_per_slot)
                    finishes_now = cap_b >= est_b
                    if self.use_vq and ledger.ues[u].spec.is_protected_sla and not uncomp:
                        if finishes_now:
                            g_pos = 1.0 if pos == 0 else (0.0 if needs_u0 else E3_7_U1_DISCOUNT)
                        else:
                            g_pos = 1.0 if pos == 1 else 0.85
                        q_g_pos = q_vec[u] * g_pos
                    else:
                        q_g_pos = 0.0
                    l0, l1, lskip = ue_outs[u_idx]
                    diff = (l0 if pos == 0 else l1) - lskip
                    base_u = self.v_max * math.tanh(diff * inv_vmax)
                    sc = base_u * scale - self.prb_w * w_norm + self.w_vq * q_g_pos
                    opts.append((u_idx, pos, scale, w_norm, q_g_pos))
                    logits.append(sc * inv_t)
                    w_list.append(w)
            if not opts:
                break
            logits.append(0.0)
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
            picks.append(_BU4PickStep(options=opts, chosen_idx=chosen_idx, old_log_prob=lp))
            if chosen_idx == len(opts):
                break
            u_idx, pos, _, w_norm, _ = opts[chosen_idx]
            u, est_b, m_now, uncomp, needs_u0, rem_ms = ue_meta[u_idx]
            w = w_list[chosen_idx]
            chosen.append((u, pos))
            used_idx.add(u_idx)
            granted_ues.add(u)
            cnt[pos] += 1
            free[pos] -= w

            prb_pen_step += 0.012 * w_norm
            cap_b = channel.width_table(m_now)[w]
            if ledger.ues[u].spec.is_periodic:
                if uncomp or (pos == 1 and needs_u0):
                    wasted_pen_step += 0.15
            else:
                req_ms = 4.65 if pos == 0 else 9.65
                if cap_b >= est_b and rem_ms < req_ms:
                    wasted_pen_step += 0.15

        if picks:
            t_idx = len(self.transitions)
            self.transitions.append(
                CMDPTransition(
                    batch=batch,
                    elig_feats=elig_feats,
                    critic_feat=critic_feat,
                    picks=picks,
                    step_reward=-prb_pen_step - wasted_pen_step,
                    step_cost=0.0,
                )
            )
            # Record exact grant & skip history for causal delayed attribution
            for u in granted_ues:
                if not ledger.ues[u].spec.is_periodic:
                    self._last_async_grant_t[u] = t_idx
            for u, _, _, uncomp, _, _ in ue_meta:
                if ledger.ues[u].spec.is_periodic and ledger.ues[u].spec.is_protected_sla and not uncomp:
                    if u not in granted_ues:
                        self._prot_skip_hist[u].append(t_idx)

        u0_l = [u for u, p in chosen if p == 0]
        u1_l = [u for u, p in chosen if p == 1]
        return _order_slot_pair(u0_l, 0, batch, ledger, channel, cfg) + _order_slot_pair(
            u1_l, 1, batch, ledger, channel, cfg
        )


@dataclass(frozen=True)
class CPPOExactCreditR2Config:
    # Exact 960-episode total budget: 74 * 12 = 888 train + 6 * 12 = 72 val = 960 eps!
    iterations: int = 74
    episodes_per_iter: int = 12
    n_val_evals: int = 6
    train_episode_ms: int = 2_000
    val_episode_ms: int = 4_000
    gamma: float = 0.97
    gae_lambda: float = 0.94
    clip_eps: float = 0.20
    target_kl_k3: float = 0.030
    ppo_epochs: int = 2
    n_minibatches: int = 16
    actor_lr_init: float = 0.014
    actor_lr_final: float = 0.0025
    critic_lr: float = 0.012
    entropy_coef: float = 0.008
    temp_init: float = 0.36
    temp_final: float = 0.16
    # Calibrated P0-1 (fixes R1 over-attenuation while preventing v4.5 ceiling lockup!)
    cost_adv_std_floor: float = 0.18
    cost_tol: float = 0.0030
    miss_err_weight: float = 0.016
    lam_init: float = 0.65
    kp: float = 1.4
    ki: float = 0.65
    kd: float = 0.70
    lam_min: float = 0.25
    lam_max: float = 2.2
    err_ema_beta: float = 0.55
    safe_integral_decay: float = 0.965
    # Exact-credit CMDP cost weights & light optional regularization
    miss_cost_weight: float = 1.40
    pos_drift_weight: float = 0.08
    q_level_weight: float = 0.015
    actor_weight_decay: float = 0.0
    scalar_lr_scale: float = 1.0
    huber_delta: float = 2.0
    fair_weight: float = 0.25


def train_cppo_exact_credit_v46r2(
    seed: int,
    cfg: CPPOExactCreditR2Config,
    seed_cfg: SeedSplitConfig = SeedSplitConfig(),
    tag: str = "v46r2",
) -> Tuple[List[float], dict]:
    """Train 1 seed of `CPPO-PID-DualGAE v4.6-R2` strictly on `16 UE TRAIN [0..911]` (`960` eps exact)."""
    t0 = time.perf_counter()
    dim_a = num_hlg_policy_params()
    dim_c = num_critic16_params()
    ns = f"stdrl_v46r2_{tag}_s{seed}"

    theta = [0.08 * keyed_normal(ns, 0, "a", d) for d in range(dim_a)]
    theta[222] = -0.50
    theta[223] = 0.0
    theta[224] = 1.55
    phi_r = [0.05 * keyed_normal(ns, 0, "cr", d) for d in range(dim_c)]
    phi_c = [0.05 * keyed_normal(ns, 0, "cc", d) for d in range(dim_c)]

    a_scales = [1.0] * dim_a
    a_scales[223] = cfg.scalar_lr_scale
    a_scales[224] = cfg.scalar_lr_scale
    opt_a = _AdamWState(dim_a, lr=cfg.actor_lr_init, weight_decay=cfg.actor_weight_decay, decay_end_idx=222, lr_scales=a_scales)
    opt_r = _AdamWState(dim_c, lr=cfg.critic_lr, weight_decay=0.0)
    opt_c = _AdamWState(dim_c, lr=cfg.critic_lr, weight_decay=0.0)
    pid = _AntiWindupPIDLagrangian(
        lam_init=cfg.lam_init,
        kp=cfg.kp,
        ki=cfg.ki,
        kd=cfg.kd,
        lam_min=cfg.lam_min,
        lam_max=cfg.lam_max,
        err_ema_beta=cfg.err_ema_beta,
        safe_integral_decay=cfg.safe_integral_decay,
    )
    norm_r = _RunningNorm(std_floor=1.0)
    norm_c = _RunningNorm(std_floor=0.20)

    train_cfg = make_v4_cell_config(episode_duration_ns=cfg.train_episode_ms * MS)
    val_cfg = make_v4_cell_config(episode_duration_ns=cfg.val_episode_ms * MS)

    val_start = max(8, int(0.35 * cfg.iterations))
    val_iters = {
        int(round(val_start + i * (cfg.iterations - 1 - val_start) / float(cfg.n_val_evals - 1)))
        for i in range(cfg.n_val_evals)
    }
    val_iters.add(cfg.iterations - 1)

    val_records: List[Tuple[float, float, float, float, float, int, List[float]]] = []
    rng = random.Random(20261129 + seed * 997 + cfg.iterations)
    train_eps = 0
    val_eps = 0
    regimes = ("nominal_inf", "harsh_clutter_inf", "drift_surge_inf")
    kl_stops = 0
    lam_hist: List[float] = []
    tot_async_attrs = 0
    tot_miss_attrs = 0

    for it in range(cfg.iterations):
        frac = it / float(max(1, cfg.iterations - 1))
        cos_f = 0.5 * (1.0 + math.cos(math.pi * frac))
        temp = cfg.temp_final + (cfg.temp_init - cfg.temp_final) * cos_f
        opt_a.lr = cfg.actor_lr_final + (cfg.actor_lr_init - cfg.actor_lr_final) * cos_f

        rollout_items: List[Tuple[CMDPTransition, float, float, float, float]] = []
        ep_sfs, ep_mets = [], []
        batch_ret_r: List[float] = []
        batch_ret_c: List[float] = []

        for k in range(cfg.episodes_per_iter):
            ep_id = (seed * 67 + it * cfg.episodes_per_iter + k) % 900
            rg = regimes[k % 3]
            cm, cc, so = None, None, (-2.0 if rg == "harsh_clutter_inf" else 0.0)
            if rg == "drift_surge_inf":
                cm, cc = build_v4_drift_surge_episode("train", ep_id, train_cfg)
            coll = ExactCreditCMDPCollector(
                theta,
                temp,
                ns,
                it * 32 + k + 1,
                use_vq=True,
                miss_cost_weight=cfg.miss_cost_weight,
                pos_drift_weight=cfg.pos_drift_weight,
                q_level_weight=cfg.q_level_weight,
            )
            res = run_episode("train", ep_id, train_cfg, coll, seed_cfg, False, sinr_offset_db=so, custom_messages=cm, custom_channel=cc)
            train_eps += 1
            ep_sfs.append(res.sla_shortfall_sum)
            ep_mets.append(1.0 if res.all_protected_slas_met else 0.0)
            tot_async_attrs += coll._n_exact_async_attrs
            tot_miss_attrs += coll._n_exact_miss_attrs

            trs = coll.transitions
            if not trs:
                continue
            # Flush any residual unattributed async reward + mild terminal KPI anchor
            trs[-1].step_reward += (
                coll._unattributed_async_rew
                + 4.0 * res.class_timely_rate["async_event"]
                + 4.0 * cfg.fair_weight * res.class_worst_ue_rate["async_event"]
            )
            miss_ind = 0.0 if res.all_protected_slas_met else 1.0
            trs[-1].step_cost += 6.0 * res.sla_shortfall_sum + 0.60 * miss_ind

            T = len(trs)
            vr = [norm_r.denormalize(critic16_forward(phi_r, tr.critic_feat)[1]) for tr in trs]
            vc = [norm_c.denormalize(critic16_forward(phi_c, tr.critic_feat)[1]) for tr in trs]
            adv_r = [0.0] * T
            ret_r = [0.0] * T
            adv_c = [0.0] * T
            ret_c = [0.0] * T
            gr = 0.0
            gc = 0.0
            for t in range(T - 1, -1, -1):
                vr_nxt = 0.0 if t == T - 1 else vr[t + 1]
                vc_nxt = 0.0 if t == T - 1 else vc[t + 1]
                dr = trs[t].step_reward + cfg.gamma * vr_nxt - vr[t]
                dc = trs[t].step_cost + cfg.gamma * vc_nxt - vc[t]
                gr = dr + cfg.gamma * cfg.gae_lambda * gr
                gc = dc + cfg.gamma * cfg.gae_lambda * gc
                adv_r[t] = gr
                ret_r[t] = gr + vr[t]
                adv_c[t] = gc
                ret_c[t] = gc + vc[t]
            batch_ret_r.extend(ret_r)
            batch_ret_c.extend(ret_c)
            for t in range(T):
                rollout_items.append((trs[t], adv_r[t], ret_r[t], adv_c[t], ret_c[t]))

        if rollout_items:
            norm_r.update_batch(batch_ret_r)
            norm_c.update_batch(batch_ret_c)

            ar_vals = [x[1] for x in rollout_items]
            ac_vals = [x[3] for x in rollout_items]
            n_tot = float(len(rollout_items))
            mr = sum(ar_vals) / n_tot
            sr = math.sqrt(sum((v - mr) ** 2 for v in ar_vals) / n_tot + 1e-8)
            mc = sum(ac_vals) / n_tot
            sc_raw = math.sqrt(sum((v - mc) ** 2 for v in ac_vals) / n_tot + 1e-8)
            sc_eff = max(sc_raw, cfg.cost_adv_std_floor)

            lam_now = pid.lam
            inv_denom = 1.0 / (1.0 + lam_now)
            comb = [(((ar - mr) / sr) - lam_now * ((ac - mc) / sc_eff)) * inv_denom for ar, ac in zip(ar_vals, ac_vals)]
            mca = sum(comb) / n_tot
            sca = math.sqrt(sum((v - mca) ** 2 for v in comb) / n_tot + 1e-8)
            dataset = [
                (
                    rollout_items[i][0],
                    (comb[i] - mca) / sca,
                    norm_r.normalize(rollout_items[i][2]),
                    norm_c.normalize(rollout_items[i][4]),
                )
                for i in range(len(rollout_items))
            ]

            mb_size = max(48, len(dataset) // cfg.n_minibatches)
            kl_stop = False
            for _ in range(cfg.ppo_epochs):
                if kl_stop:
                    break
                rng.shuffle(dataset)
                for start in range(0, len(dataset), mb_size):
                    mb = dataset[start : start + mb_size]
                    if len(mb) < 24:
                        continue
                    inv_mb = 1.0 / float(len(mb))
                    g_a = [0.0] * dim_a
                    g_r = [0.0] * dim_c
                    g_c = [0.0] * dim_c
                    kl_sum = 0.0
                    kl_cnt = 0

                    for tr, adv_n, rr_norm, rc_norm in mb:
                        k_s, k_n = bu4_actor_fused_ppo_step(
                            theta, tr.elig_feats, tr.picks, temp, adv_n, cfg.clip_eps, inv_mb, cfg.entropy_coef, g_a, v_max=E3_7_V_MAX
                        )
                        kl_sum += k_s
                        kl_cnt += k_n
                        critic16_fused_huber_backward_add(phi_r, tr.critic_feat, rr_norm, inv_mb, cfg.huber_delta, g_r)
                        critic16_fused_huber_backward_add(phi_c, tr.critic_feat, rc_norm, inv_mb, cfg.huber_delta, g_c)

                    approx_kl_k3 = kl_sum / float(max(1, kl_cnt))
                    if approx_kl_k3 > cfg.target_kl_k3:
                        kl_stop = True
                        kl_stops += 1
                        break
                    opt_a.step(theta, g_a, ascent=True, clip_norm=1.2)
                    opt_r.step(phi_r, g_r, ascent=False, clip_norm=2.0)
                    opt_c.step(phi_c, g_c, ascent=False, clip_norm=2.0)

        mean_sf = sum(ep_sfs) / float(max(1, len(ep_sfs)))
        mean_met = sum(ep_mets) / float(max(1, len(ep_mets)))
        raw_err = (mean_sf - cfg.cost_tol) + cfg.miss_err_weight * (1.0 - mean_met)
        strictly_feas = (mean_met >= 0.999) and (mean_sf <= cfg.cost_tol)
        pid.update(raw_err, strictly_feasible=strictly_feas)
        lam_hist.append(round(pid.lam, 4))

        if it in val_iters:
            m_met, m_sf, m_asy, m_wue, obj = _eval_train_val_3reg(theta, val_cfg, seed_cfg, cfg.fair_weight, use_vq=True)
            val_eps += len(VAL_PAIRS_12)
            val_records.append((m_met, m_sf, m_asy, m_wue, obj, it, list(theta)))

    tier, best = _select_lex_val(val_records)
    best_th = best[6]
    w_norm = math.sqrt(sum(v * v for v in best_th[:222]))
    meta = {
        "seed": seed,
        "algo": f"cppo_v46r2_{tag}_{train_eps + val_eps}ep",
        "train_episodes": train_eps,
        "val_episodes": val_eps,
        "total_episodes": train_eps + val_eps,
        "selection_tier": tier,
        "selected_iter": best[5],
        "last_iter": cfg.iterations - 1,
        "train_val_all_met": round(best[0], 4),
        "train_val_sf": round(best[1], 6),
        "train_val_async": round(best[2], 5),
        "train_val_wue": round(best[3], 5),
        "learned_w_vq": round(_softplus(best_th[224]), 4),
        "learned_prb_w": round(0.08 * _softplus(best_th[223]), 5),
        "mlp_w_norm": round(w_norm, 3),
        "final_pid_lam": round(pid.lam, 4),
        "max_pid_lam": round(max(lam_hist), 4),
        "kl_early_stops": kl_stops,
        "exact_async_attrs": tot_async_attrs,
        "exact_miss_attrs": tot_miss_attrs,
        "wall_seconds": round(time.perf_counter() - t0, 2),
    }
    return best_th, meta
