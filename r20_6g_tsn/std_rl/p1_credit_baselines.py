"""P1-1 Generic Delayed-Credit Safe-RL Baselines (Strictly Equal-Trainer Control Suite).

ZERO edits to any of the `83/83` frozen SHA-256 locked files (`v4`, `v4.5`, `v4.6`).
Holds the EXACT `v4.6` trainer (`V46_EC_CPPO_VQ_CFG`: AdamW, Huber dual critics, RunningNorm,
Schulman `k3` KL, calibrated anti-windup PID, exact same reward/cost formulas including 500 ms
intermediate worst-UE shaping, exact same `960`-episode budget, and IDENTICAL per-seed initial
actor/critic weights and episode schedule) 100% FIXED, varying ONLY the delayed credit assignment
mechanism:
  1. `naive`: Exact-trainer matched naive settlement-time attribution (`transitions[-1]`) —
              used for both `Naive_Matched` (default `gamma=0.97, gae_lambda=0.94`) and
              `Naive_LongGAE` (`TRAIN`-selected high `gamma, gae_lambda`).
  2. `uniform_k`: Protocol-agnostic fixed-window uniform lookback (`K=3`) over `[t-2, t-1, t]`
                  for settled async rewards & periodic miss costs (zero per-UE ID linkage,
                  exact `0.0` undiscounted conservation).
  3. `learned_rd`: Protocol-agnostic RUDDER-style Causal-Window (`W=4`) Learned Return/Cost
                   Decomposition (`12->12->1` softplus MLPs trained online on batch-level action
                   summaries via sliding-window + episode-sum regression; zero per-UE ID linkage,
                   exact `0.0` undiscounted conservation).
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import math
import random
import time
from typing import Callable, Dict, List, Optional, Sequence, Tuple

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
    _sigmoid,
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
from r20_6g_tsn.std_rl.cppo_exact_credit_v46r2 import CPPOExactCreditR2Config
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
from r20_6g_tsn.std_rl.stage_v46_exact_credit_successor import V46_EC_CPPO_VQ_CFG


# ---------------------------------------------------------------------------
# 1. Lightweight RUDDER-Style Positive Contribution Predictor (12 -> 12 -> 1)
# ---------------------------------------------------------------------------

RD_IN = 12
RD_HID = 12
RD_EPS_FLOOR = 1e-3


def num_rd_params() -> int:
    # W1 (12*12) + b1 (12) + W2 (12) + b2 (1) = 169
    return RD_HID * RD_IN + RD_HID + RD_HID + 1


def rd_mlp_forward(psi: Sequence[float], feat: Sequence[float]) -> Tuple[List[float], float, float]:
    """Return `(hid, raw_out, pos_contrib = softplus(raw_out) + eps)`."""
    b1_off = RD_HID * RD_IN
    w2_off = b1_off + RD_HID
    b2_off = w2_off + RD_HID
    hid = [0.0] * RD_HID
    for h in range(RD_HID):
        s = psi[b1_off + h]
        row = h * RD_IN
        for i in range(RD_IN):
            s += psi[row + i] * feat[i]
        hid[h] = math.tanh(s)
    raw = psi[b2_off]
    for h in range(RD_HID):
        raw += psi[w2_off + h] * hid[h]
    raw_c = max(-12.0, min(12.0, raw))
    pos = _softplus(raw_c) + RD_EPS_FLOOR
    return hid, raw_c, pos


def rd_mlp_backward_add(
    psi: Sequence[float],
    feat: Sequence[float],
    hid: Sequence[float],
    raw_c: float,
    d_pos: float,
    grads: List[float],
) -> None:
    """Exact analytical gradient accumulation for `pos = softplus(raw_c) + eps`."""
    if d_pos == 0.0:
        return
    d_raw = d_pos * _sigmoid(raw_c)
    b1_off = RD_HID * RD_IN
    w2_off = b1_off + RD_HID
    b2_off = w2_off + RD_HID
    grads[b2_off] += d_raw
    for h in range(RD_HID):
        grads[w2_off + h] += d_raw * hid[h]
        dh = d_raw * psi[w2_off + h] * (1.0 - hid[h] * hid[h])
        grads[b1_off + h] += dh
        row = h * RD_IN
        for i in range(RD_IN):
            grads[row + i] += dh * feat[i]


def update_rd_predictor_on_episodes(
    psi: List[float],
    opt: _AdamWState,
    ep_z_list: Sequence[Sequence[Sequence[float]]],
    ep_raw_settled_list: Sequence[Sequence[float]],
    chunk_len: int = 8,
    huber_delta: float = 2.0,
    n_epochs: int = 2,
) -> float:
    """Train positive contribution predictor `g_psi(z_t)` on causal chunks + full-episode totals.

    Uses ZERO per-UE protocol linkage: only batch-level action summaries `z_t` and naive
    settled totals over local chunks (length `chunk_len`) and full episodes.
    """
    if not ep_z_list:
        return 0.0
    dim = len(psi)
    last_loss = 0.0
    for _ in range(n_epochs):
        grads = [0.0] * dim
        n_terms = 0
        loss_sum = 0.0
        for z_seq, y_seq in zip(ep_z_list, ep_raw_settled_list):
            T = len(z_seq)
            if T == 0:
                continue
            hids: List[List[float]] = []
            raws: List[float] = []
            poss: List[float] = []
            for t in range(T):
                h, r_c, p = rd_mlp_forward(psi, z_seq[t])
                hids.append(h)
                raws.append(r_c)
                poss.append(p)
            d_pos_t = [0.0] * T
            # 1. Local causal chunks of length `chunk_len`
            for s in range(0, T, chunk_len):
                e = min(T, s + chunk_len)
                w_len = float(e - s)
                pred_c = sum(poss[s:e])
                tgt_c = sum(y_seq[s:e])
                err = (pred_c - tgt_c) / w_len
                if abs(err) <= huber_delta:
                    loss_sum += 0.5 * err * err
                    d_err = err
                else:
                    loss_sum += huber_delta * (abs(err) - 0.5 * huber_delta)
                    d_err = huber_delta if err > 0.0 else -huber_delta
                g_step = d_err / w_len
                for t in range(s, e):
                    d_pos_t[t] += g_step
                n_terms += 1
            # 2. Exact zero-boundary-error full-episode sum term
            pred_ep = sum(poss)
            tgt_ep = sum(y_seq)
            scale_ep = float(T)
            err_ep = (pred_ep - tgt_ep) / scale_ep
            if abs(err_ep) <= huber_delta:
                loss_sum += 0.5 * err_ep * err_ep
                d_ep = err_ep
            else:
                loss_sum += huber_delta * (abs(err_ep) - 0.5 * huber_delta)
                d_ep = huber_delta if err_ep > 0.0 else -huber_delta
            g_ep = 2.0 * d_ep / scale_ep
            for t in range(T):
                d_pos_t[t] += g_ep
            n_terms += 1

            for t in range(T):
                rd_mlp_backward_add(psi, z_seq[t], hids[t], raws[t], d_pos_t[t], grads)

        if n_terms > 0:
            inv_n = 1.0 / float(n_terms)
            grads = [g * inv_n for g in grads]
            opt.step(psi, grads, ascent=False, clip_norm=2.0)
            last_loss = loss_sum * inv_n
    return last_loss


def redistribute_causal_window_rd(
    raw_settled: Sequence[float],
    z_seq: Sequence[Sequence[float]],
    psi: Sequence[float],
    window: int = 4,
) -> List[float]:
    """Redistribute each settled reward/cost at step `t` across `[max(0, t-window+1)..t]` via `g_psi(z)`.

    Strictly causal (never pushes reward forward past settlement) and mathematically conserving
    (`sum(out) == sum(raw_settled)` up to floating-point machine precision).
    """
    T = len(raw_settled)
    if T == 0:
        return []
    weights = [rd_mlp_forward(psi, z_seq[t])[2] for t in range(T)]
    out = [0.0] * T
    w_len = max(1, int(window))
    for t in range(T):
        val = raw_settled[t]
        if val == 0.0:
            continue
        lo = max(0, t - w_len + 1)
        denom = sum(weights[lo : t + 1])
        if denom <= 0.0:
            inv_k = 1.0 / float(t - lo + 1)
            for j in range(lo, t + 1):
                out[j] += val * inv_k
        else:
            inv_d = 1.0 / denom
            for j in range(lo, t + 1):
                out[j] += val * (weights[j] * inv_d)
    return out


# ---------------------------------------------------------------------------
# 2. Equal-Reward-Formula Delayed-Credit CMDP Rollout Collector
# ---------------------------------------------------------------------------

VALID_CREDIT_MODES = ("naive", "uniform_k", "learned_rd")


class DelayedCreditCMDPCollector:
    """Strictly causal CMDP rollout collector matching `ExactCreditCMDPCollector` in every reward/cost
    formula, differing ONLY in how delayed async rewards and periodic miss costs are attributed across
    transitions (`naive`, `uniform_k`, or `learned_rd`)."""

    name = "p1_delayed_credit_cmdp_collector"

    def __init__(
        self,
        theta: Sequence[float],
        temperature: float,
        rng_ns: str,
        rng_ep_tag: int,
        credit_mode: str = "naive",
        lookback_k: int = 3,
        use_vq: bool = True,
        v_max: float = E3_7_V_MAX,
        safety_kappa: float = SAFETY_KAPPA,
        fair_boost: float = 0.70,
        miss_cost_weight: float = 1.40,
        pos_drift_weight: float = 0.08,
        q_level_weight: float = 0.015,
    ):
        if credit_mode not in VALID_CREDIT_MODES:
            raise ValueError(f"unknown credit_mode={credit_mode!r}")
        self.theta = list(theta)
        self.temperature = float(temperature)
        self.rng_ns = rng_ns
        self.rng_ep_tag = int(rng_ep_tag)
        self.credit_mode = credit_mode
        self.lookback_k = max(1, int(lookback_k))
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
        self.rd_feats: List[List[float]] = []
        # Separate raw settled delayed async rewards & periodic miss costs per transition (for learned_rd & audits)
        self.raw_settled_async_r: List[float] = []
        self.raw_settled_miss_c: List[float] = []
        # Diagnostics: number of async grants at each transition
        self.n_async_grants_t: List[int] = []

        self._hooked_ledger_id: int = -1
        self._buf_q: List[float] = []
        self._prev_q_sq_sum: float = 0.0
        self._last_comp: List[int] = []
        self._last_miss: List[int] = []
        self._eps_buf: List[float] = []
        self._allowed_budget: List[int] = []
        self._async_timely_cnt: List[int] = []
        self._async_total_cnt: List[int] = []
        self._pending_async_rew: float = 0.0

    def reset(self, cfg: CellConfig) -> None:
        self.transitions = []
        self.rd_feats = []
        self.raw_settled_async_r = []
        self.raw_settled_miss_c = []
        self.n_async_grants_t = []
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
        self._pending_async_rew = 0.0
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
                            # Identical fairness reward formula to `ExactCreditCMDPCollector`!
                            rates = [
                                (self._async_timely_cnt[j] + 1.0) / float(self._async_total_cnt[j] + 1.5)
                                for j in async_ues
                            ]
                            mean_r = sum(rates) / float(max(1, len(rates)))
                            u_r = (self._async_timely_cnt[ue_id] + 1.0) / float(self._async_total_cnt[ue_id] + 1.5)
                            lag = max(0.0, mean_r - u_r)
                            self._async_timely_cnt[ue_id] += 1
                            rew_val = 1.0 + self.fair_boost * (3.0 * lag + 0.20 * min(3.0, st_ref.vq_starvation))
                            self._pending_async_rew += rew_val
                return _wrapped

            st.observe_nwtt_egress = _make_wrapped(u, st, orig_fn)  # type: ignore[method-assign]

    def _distribute_uniform_k(self, is_reward: bool, val: float) -> None:
        if val == 0.0 or not self.transitions:
            return
        n = len(self.transitions)
        lo = max(0, n - self.lookback_k)
        share = val / float(n - lo)
        if is_reward:
            for j in range(lo, n):
                self.transitions[j].step_reward += share
        else:
            for j in range(lo, n):
                self.transitions[j].step_cost += share

    def _sync_vq_and_attribute_cost(self, ledger: HeteroVQLedger, cfg: CellConfig) -> List[float]:
        miss_c_tot = 0.0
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
                if dm > 0:
                    miss_c_tot += self.miss_cost_weight * (float(dm) / float(self._allowed_budget[u]))

        if self.transitions and miss_c_tot > 0.0:
            self.raw_settled_miss_c[-1] += miss_c_tot
            if self.credit_mode == "naive":
                self.transitions[-1].step_cost += miss_c_tot
            elif self.credit_mode == "uniform_k":
                self._distribute_uniform_k(False, miss_c_tot)
            # For `learned_rd`, miss costs are redistributed post-episode via `g_psi_c`!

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

    def flush_residual_credit(self) -> None:
        """Flush any post-final-batch settled async rewards strictly conserving episode totals."""
        rem = self._pending_async_rew
        self._pending_async_rew = 0.0
        if rem > 0.0 and self.transitions:
            self.raw_settled_async_r[-1] += rem
            if self.credit_mode == "naive":
                self.transitions[-1].step_reward += rem
            elif self.credit_mode == "uniform_k":
                self._distribute_uniform_k(True, rem)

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

        settled_async = self._pending_async_rew
        self._pending_async_rew = 0.0
        if settled_async > 0.0 and self.transitions:
            self.raw_settled_async_r[-1] += settled_async
            if self.credit_mode == "naive":
                self.transitions[-1].step_reward += settled_async
            elif self.credit_mode == "uniform_k":
                self._distribute_uniform_k(True, settled_async)
            # For `learned_rd`, async rewards are redistributed post-episode via `g_psi_r`!

        # Identical 500 ms (100-batch) intermediate worst-UE fairness shaping to `ExactCreditCMDPCollector`!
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

        # Batch-level RD summary accumulators (ZERO per-UE linkage)
        n_asy_u0 = 0
        n_asy_u1 = 0
        n_asy_fin_u0 = 0
        n_asy_fin_u1 = 0
        asy_starv_sum = 0.0
        asy_mcs_sum = 0.0
        n_prot_u0 = 0
        n_prot_u1 = 0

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
            fin = cap_b >= est_b
            if ledger.ues[u].spec.is_periodic:
                if pos == 0:
                    n_prot_u0 += 1
                else:
                    n_prot_u1 += 1
                if uncomp or (pos == 1 and needs_u0):
                    wasted_pen_step += 0.15
            else:
                if pos == 0:
                    n_asy_u0 += 1
                    if fin and rem_ms >= 4.65:
                        n_asy_fin_u0 += 1
                else:
                    n_asy_u1 += 1
                    if fin and rem_ms >= 9.65:
                        n_asy_fin_u1 += 1
                asy_starv_sum += min(3.0, ledger.ues[u].vq_starvation)
                asy_mcs_sum += (m_now - 5.0) / 11.0
                req_ms = 4.65 if pos == 0 else 9.65
                if fin and rem_ms < req_ms:
                    wasted_pen_step += 0.15

        if picks:
            n_prot_skip_elig = 0
            n_prot_skip_urg = 0
            for u, _, _, uncomp, needs_u0, rem_ms in ue_meta:
                if ledger.ues[u].spec.is_periodic and ledger.ues[u].spec.is_protected_sla and not uncomp:
                    if u not in granted_ues:
                        n_prot_skip_elig += 1
                        if needs_u0 or rem_ms <= 10.0:
                            n_prot_skip_urg += 1
            n_asy_g = n_asy_u0 + n_asy_u1
            rd_f = [
                n_asy_u0 / 2.0,
                n_asy_u1 / 2.0,
                n_asy_fin_u0 / 2.0,
                n_asy_fin_u1 / 2.0,
                (asy_starv_sum / float(max(1, n_asy_g))) / 3.0 if n_asy_g > 0 else 0.0,
                (asy_mcs_sum / float(max(1, n_asy_g))) if n_asy_g > 0 else 0.0,
                n_prot_u0 / 2.0,
                n_prot_u1 / 2.0,
                n_prot_skip_elig / 4.0,
                n_prot_skip_urg / 4.0,
                min(3.0, max_q) / 3.0,
                1.0,
            ]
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
            self.rd_feats.append(rd_f)
            self.raw_settled_async_r.append(0.0)
            self.raw_settled_miss_c.append(0.0)
            self.n_async_grants_t.append(n_asy_g)

        u0_l = [u for u, p in chosen if p == 0]
        u1_l = [u for u, p in chosen if p == 1]
        return _order_slot_pair(u0_l, 0, batch, ledger, channel, cfg) + _order_slot_pair(
            u1_l, 1, batch, ledger, channel, cfg
        )


# ---------------------------------------------------------------------------
# 3. Unified Equal-Trainer P1-1 Training Loop (Exact Parity with `v4.6`)
# ---------------------------------------------------------------------------

def train_p1_delayed_credit_cppo(
    seed: int,
    credit_mode: str = "naive",
    cfg: CPPOExactCreditR2Config = V46_EC_CPPO_VQ_CFG,
    lookback_k: int = 3,
    rd_window: int = 4,
    rd_lr: float = 0.012,
    seed_cfg: SeedSplitConfig = SeedSplitConfig(),
    tag: str = "p1",
) -> Tuple[List[float], dict]:
    """Train 1 seed of a P1-1 generic delayed-credit baseline on `16 UE TRAIN [0..911]` (`960` eps exact).

    Uses the EXACT SAME initial `(theta, phi_r, phi_c)` and episode schedule as `v4.6 EC-CPPO`
    so every seed `11..101` is strictly initialization-paired!
    """
    if credit_mode not in VALID_CREDIT_MODES:
        raise ValueError(f"unknown credit_mode={credit_mode!r}")
    t0 = time.perf_counter()
    dim_a = num_hlg_policy_params()
    dim_c = num_critic16_params()
    # Exact same initial-weight & rollout-RNG namespace as frozen `v4.6 EC-CPPO` (`T4_ExactCredit_Calib`)!
    init_ns = f"stdrl_v46r2_T4_ExactCredit_Calib_s{seed}"
    rollout_ns = init_ns
    rd_init_ns = f"stdrl_p1_{credit_mode}_{tag}_s{seed}"

    theta = [0.08 * keyed_normal(init_ns, 0, "a", d) for d in range(dim_a)]
    theta[222] = -0.50
    theta[223] = 0.0
    theta[224] = 1.55
    phi_r = [0.05 * keyed_normal(init_ns, 0, "cr", d) for d in range(dim_c)]
    phi_c = [0.05 * keyed_normal(init_ns, 0, "cc", d) for d in range(dim_c)]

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

    # Optional learned return/cost decomposition predictors (`learned_rd` mode only)
    psi_r: Optional[List[float]] = None
    psi_c: Optional[List[float]] = None
    opt_rd_r: Optional[_AdamWState] = None
    opt_rd_c: Optional[_AdamWState] = None
    rd_losses_r: List[float] = []
    rd_losses_c: List[float] = []
    if credit_mode == "learned_rd":
        dim_rd = num_rd_params()
        psi_r = [0.05 * keyed_normal(rd_init_ns, 0, "rdr", d) for d in range(dim_rd)]
        psi_c = [0.05 * keyed_normal(rd_init_ns, 0, "rdc", d) for d in range(dim_rd)]
        opt_rd_r = _AdamWState(dim_rd, lr=rd_lr, weight_decay=0.0)
        opt_rd_c = _AdamWState(dim_rd, lr=rd_lr, weight_decay=0.0)

    train_cfg = make_v4_cell_config(episode_duration_ns=cfg.train_episode_ms * MS)
    val_cfg = make_v4_cell_config(episode_duration_ns=cfg.val_episode_ms * MS)

    val_start = max(8, int(0.35 * cfg.iterations))
    val_iters = {
        int(round(val_start + i * (cfg.iterations - 1 - val_start) / float(cfg.n_val_evals - 1)))
        for i in range(cfg.n_val_evals)
    }
    val_iters.add(cfg.iterations - 1)

    val_records: List[Tuple[float, float, float, float, float, int, List[float]]] = []
    val_curve: List[dict] = []
    rng = random.Random(20261129 + seed * 997 + cfg.iterations)
    train_eps = 0
    val_eps = 0
    regimes = ("nominal_inf", "harsh_clutter_inf", "drift_surge_inf")
    kl_stops = 0
    lam_hist: List[float] = []

    for it in range(cfg.iterations):
        frac = it / float(max(1, cfg.iterations - 1))
        cos_f = 0.5 * (1.0 + math.cos(math.pi * frac))
        temp = cfg.temp_final + (cfg.temp_init - cfg.temp_final) * cos_f
        opt_a.lr = cfg.actor_lr_final + (cfg.actor_lr_init - cfg.actor_lr_final) * cos_f

        ep_colls: List[Tuple[DelayedCreditCMDPCollector, object]] = []
        ep_sfs, ep_mets = [], []
        for k in range(cfg.episodes_per_iter):
            ep_id = (seed * 67 + it * cfg.episodes_per_iter + k) % 900
            rg = regimes[k % 3]
            cm, cc, so = None, None, (-2.0 if rg == "harsh_clutter_inf" else 0.0)
            if rg == "drift_surge_inf":
                cm, cc = build_v4_drift_surge_episode("train", ep_id, train_cfg)
            coll = DelayedCreditCMDPCollector(
                theta=theta,
                temperature=temp,
                rng_ns=rollout_ns,
                rng_ep_tag=it * 32 + k + 1,
                credit_mode=credit_mode,
                lookback_k=lookback_k,
                use_vq=True,
                miss_cost_weight=cfg.miss_cost_weight,
                pos_drift_weight=cfg.pos_drift_weight,
                q_level_weight=cfg.q_level_weight,
            )
            res = run_episode("train", ep_id, train_cfg, coll, seed_cfg, False, sinr_offset_db=so, custom_messages=cm, custom_channel=cc)
            coll.flush_residual_credit()
            train_eps += 1
            ep_sfs.append(res.sla_shortfall_sum)
            ep_mets.append(1.0 if res.all_protected_slas_met else 0.0)
            ep_colls.append((coll, res))

        # For `learned_rd`: update `psi_r` & `psi_c` online on current batch, then redistribute!
        if credit_mode == "learned_rd" and psi_r is not None and psi_c is not None and opt_rd_r is not None and opt_rd_c is not None:
            z_batch = [c.rd_feats for c, _ in ep_colls if c.transitions]
            yr_batch = [c.raw_settled_async_r for c, _ in ep_colls if c.transitions]
            yc_batch = [c.raw_settled_miss_c for c, _ in ep_colls if c.transitions]
            lr_loss = update_rd_predictor_on_episodes(psi_r, opt_rd_r, z_batch, yr_batch, chunk_len=8, n_epochs=2)
            lc_loss = update_rd_predictor_on_episodes(psi_c, opt_rd_c, z_batch, yc_batch, chunk_len=8, n_epochs=2)
            rd_losses_r.append(round(lr_loss, 5))
            rd_losses_c.append(round(lc_loss, 5))
            for coll, _ in ep_colls:
                if not coll.transitions:
                    continue
                red_r = redistribute_causal_window_rd(coll.raw_settled_async_r, coll.rd_feats, psi_r, window=rd_window)
                red_c = redistribute_causal_window_rd(coll.raw_settled_miss_c, coll.rd_feats, psi_c, window=rd_window)
                for t_i, tr in enumerate(coll.transitions):
                    tr.step_reward += red_r[t_i]
                    tr.step_cost += red_c[t_i]

        rollout_items: List[Tuple[CMDPTransition, float, float, float, float]] = []
        batch_ret_r: List[float] = []
        batch_ret_c: List[float] = []

        for coll, res in ep_colls:
            trs = coll.transitions
            if not trs:
                continue
            trs[-1].step_reward += (
                4.0 * res.class_timely_rate["async_event"]
                + 4.0 * cfg.fair_weight * res.class_worst_ue_rate["async_event"]
            )
            miss_ind = 0.0 if res.all_protected_slas_met else 1.0
            trs[-1].step_cost += 6.0 * res.sla_shortfall_sum + 0.60 * miss_ind

            T = len(trs)
            vr = [norm_r.denormalize(critic16_forward(phi_r, tr.critic_feat)[1]) for tr in trs]
            vc = [norm_c.denormalize(critic16_forward(phi_c, tr.critic_feat)[1]) for tr in trs]
            adv_r, ret_r, adv_c, ret_c = [0.0] * T, [0.0] * T, [0.0] * T, [0.0] * T
            gr = gc = 0.0
            for t in range(T - 1, -1, -1):
                vr_nxt = 0.0 if t == T - 1 else vr[t + 1]
                vc_nxt = 0.0 if t == T - 1 else vc[t + 1]
                dr = trs[t].step_reward + cfg.gamma * vr_nxt - vr[t]
                dc = trs[t].step_cost + cfg.gamma * vc_nxt - vc[t]
                gr = dr + cfg.gamma * cfg.gae_lambda * gr
                gc = dc + cfg.gamma * cfg.gae_lambda * gc
                adv_r[t], ret_r[t] = gr, gr + vr[t]
                adv_c[t], ret_c[t] = gc, gc + vc[t]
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
            sc_eff = max(math.sqrt(sum((v - mc) ** 2 for v in ac_vals) / n_tot + 1e-8), cfg.cost_adv_std_floor)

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
                    g_a, g_r, g_c = [0.0] * dim_a, [0.0] * dim_c, [0.0] * dim_c
                    kl_sum, kl_cnt = 0.0, 0
                    for tr, adv_n, rr_norm, rc_norm in mb:
                        ks, kn = bu4_actor_fused_ppo_step(
                            theta, tr.elig_feats, tr.picks, temp, adv_n, cfg.clip_eps, inv_mb, cfg.entropy_coef, g_a, v_max=E3_7_V_MAX
                        )
                        kl_sum += ks
                        kl_cnt += kn
                        critic16_fused_huber_backward_add(phi_r, tr.critic_feat, rr_norm, inv_mb, cfg.huber_delta, g_r)
                        critic16_fused_huber_backward_add(phi_c, tr.critic_feat, rc_norm, inv_mb, cfg.huber_delta, g_c)
                    if (kl_sum / float(max(1, kl_cnt))) > cfg.target_kl_k3:
                        kl_stop = True
                        kl_stops += 1
                        break
                    opt_a.step(theta, g_a, ascent=True, clip_norm=1.2)
                    opt_r.step(phi_r, g_r, ascent=False, clip_norm=2.0)
                    opt_c.step(phi_c, g_c, ascent=False, clip_norm=2.0)

        mean_sf = sum(ep_sfs) / float(max(1, len(ep_sfs)))
        mean_met = sum(ep_mets) / float(max(1, len(ep_mets)))
        raw_err = (mean_sf - cfg.cost_tol) + cfg.miss_err_weight * (1.0 - mean_met)
        pid.update(raw_err, strictly_feasible=(mean_met >= 0.999 and mean_sf <= cfg.cost_tol))
        lam_hist.append(round(pid.lam, 4))

        if it in val_iters:
            m_met, m_sf, m_asy, m_wue, obj = _eval_train_val_3reg(theta, val_cfg, seed_cfg, cfg.fair_weight, use_vq=True)
            val_eps += len(VAL_PAIRS_12)
            val_records.append((m_met, m_sf, m_asy, m_wue, obj, it, list(theta)))
            val_curve.append({
                "iter": it,
                "train_eps": train_eps,
                "val_met": round(m_met, 4),
                "val_sf": round(m_sf, 6),
                "val_async": round(m_asy, 5),
                "val_wue": round(m_wue, 5),
            })

    tier, best = _select_lex_val(val_records)
    best_th = best[6]
    w_norm = math.sqrt(sum(v * v for v in best_th[:222]))
    meta = {
        "seed": seed,
        "algo": f"p1_{credit_mode}_{tag}_{train_eps + val_eps}ep",
        "credit_mode": credit_mode,
        "gamma": cfg.gamma,
        "gae_lambda": cfg.gae_lambda,
        "lookback_k": lookback_k if credit_mode == "uniform_k" else None,
        "rd_window": rd_window if credit_mode == "learned_rd" else None,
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
        "val_curve": val_curve,
        "rd_final_loss_r": rd_losses_r[-1] if rd_losses_r else None,
        "rd_final_loss_c": rd_losses_c[-1] if rd_losses_c else None,
        "wall_seconds": round(time.perf_counter() - t0, 2),
    }
    if psi_r is not None and psi_c is not None:
        meta["rd_psi_r"] = [round(x, 6) for x in psi_r]
        meta["rd_psi_c"] = [round(x, 6) for x in psi_c]
    return best_th, meta
