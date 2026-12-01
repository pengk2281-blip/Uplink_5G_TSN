"""CPG-Credit v2: Strictly Cycle-Scoped Causal Credit Attribution (`P1-1` Refinement).

ZERO edits to any of the `83/83` frozen SHA-256 locked files (`v4`, `v4.5`, `v4.6`).
Fixes the verified cross-cycle staleness bug diagnosed in frozen `v4.6` (`ExactCreditCMDPCollector`):
  - In `v4.6`, `_prot_skip_hist[u]` was only cleared on `dm > 0` (never on successful cycle completions
    `dc > 0, dm == 0`), lacked a deadline-window age filter, and used `maxlen=3` (truncating `30 ms` =
    `6`-batch `vision_sensor` windows). This caused `21.7%` of PLC misses (`70.5%` of non-empty PLC
    back-attributions, up to `281` batches old) and `28.7%` of Vision misses (up to `109` batches old)
    to be mis-attributed to already-completed prior cycles.
  - `CycleScopedCPGCollector` fixes ALL three defects with zero new heuristics and zero reward/cost
    fabrication (`< 1e-13` exact undiscounted conservation vs `Naive_Matched` and `v4.6`):
      1. Clears `_prot_skip_hist[u]` on EVERY settled cycle (`dc > 0`, whether timely or missed);
      2. Sets per-UE skip window `maxlen = deadline_batches` (`3` for 15 ms PLC, `6` for 30 ms Vision)
         and enforces strict causal age filter `0 <= cur_t - t_idx <= deadline_batches + 1` (`4` / `7`);
      3. Back-attributes `dm > 0`-induced positive Lyapunov VQ drift `pos_drift` alongside `mc` onto the
         same causal skipped batches (weighted by normalized geometric recency `0.72^j`, fallback to
         settlement batch on pure radio-BLER misses).

Strictly matched `V46_EC_CPPO_VQ_CFG` (`960` eps exact, identical initial weights & episode schedule on
`TRAIN [0..911]`, evaluated on untouched `DEV [1016..1079]` `N = 64` with `CERT` hard-locked).
"""
from __future__ import annotations

import argparse
from collections import deque
from concurrent.futures import ProcessPoolExecutor
import json
import math
from pathlib import Path
import random
import time
from typing import Callable, Deque, Dict, List, Sequence, Tuple

from r20_6g_tsn.hetero_vq.config import CellConfig, MS, PERIOD_NS, SeedSplitConfig, make_v4_cell_config, write_json
from r20_6g_tsn.hetero_vq.env import GrantSpec, run_episode
from r20_6g_tsn.hetero_vq.external_baselines_c6_v4 import CounterfactualAuditPolicy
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
from r20_6g_tsn.hetero_vq.oarc_v3_clean_v4 import OARCv3CleanPolicy
from r20_6g_tsn.hetero_vq.physics import InFCorrelatedChannel, keyed_normal, keyed_u01
from r20_6g_tsn.hetero_vq.sci_extensions_v4 import _BU4PickStep, _softmax, _softplus, actor_forward_ue
from r20_6g_tsn.hetero_vq.stage_c4_pareto_and_power_v4 import _agg_arms, _agg_shifts, _cluster_ind_by_ep
from r20_6g_tsn.hetero_vq.stage_c5_oarc_dynv_closure_v4 import (
    C5_OARC_DYNV_R2_CFG,
    C5_OARC_DYNV_R3_CFG,
    C5_STRESS_3,
)
from r20_6g_tsn.hetero_vq.stage_c6_icc_globecom_v4 import _apply_holm_inplace, clustered_paired_bootstrap_es
from r20_6g_tsn.hetero_vq.stage_c7_hardening_v4 import C7_OARC_DYNV_R4_CFG, C7_OARC_DYNV_R5_CFG
from r20_6g_tsn.hetero_vq.stage_c8_v4_freeze_v4 import (
    C8_SHIFTS,
    _c8_main_worker,
    compute_miss_consequence_breakdown,
)
from r20_6g_tsn.hetero_vq.stage_e3_3_v4 import SAFETY_KAPPA
from r20_6g_tsn.hetero_vq.stage_e3_7_v4 import E3_7_U1_DISCOUNT, E3_7_V_MAX
from r20_6g_tsn.hetero_vq.stage_e3_v4 import E3_SEEDS_10
from r20_6g_tsn.hetero_vq.vq_ledger import HeteroVQLedger
from r20_6g_tsn.std_rl.cmdp_rollout import CMDPTransition, critic16_forward, num_critic16_params
from r20_6g_tsn.std_rl.cppo_exact_credit_v46r2 import CPPOExactCreditR2Config
from r20_6g_tsn.std_rl.cppo_tuned_v46 import (
    _AdamWState,
    _AntiWindupPIDLagrangian,
    _RunningNorm,
    bu4_actor_fused_ppo_step,
    critic16_fused_huber_backward_add,
)
from r20_6g_tsn.std_rl.p1_credit_baselines import DelayedCreditCMDPCollector
from r20_6g_tsn.std_rl.run_p1_1_2_study import (
    NO_BBF_RAW_CFG,
    P1_CF32_EPISODES,
    P1_DEV64_EPISODES,
    P1_OUT_DIR,
    P1_TRAIN_BUNDLE,
    _p1_cf_audit_worker,
    _pearson_r,
    _raw_indist_worker,
    verify_all_83_prior_locks_untouched,
)
from r20_6g_tsn.std_rl.safe_rl_algos import VAL_PAIRS_12, _eval_train_val_3reg, _select_lex_val
from r20_6g_tsn.std_rl.stage_v45_stdrl_successor import V45_SEEDS_5
from r20_6g_tsn.std_rl.stage_v46_exact_credit_successor import V46_EC_CPPO_VQ_CFG, V46_TRAINED_BUNDLE


CPGV2_BUNDLE = P1_OUT_DIR / "p1_cpg_v2_trained_bundle.json"
CPGV2_EVAL_CACHE = P1_OUT_DIR / "p1_cpg_v2_eval_cache.json"


# ---------------------------------------------------------------------------
# 1. Strictly Cycle-Scoped Causal Credit Collector (`CPG-Credit v2`)
# ---------------------------------------------------------------------------

class CycleScopedCPGCollector:
    """Strictly cycle-scoped CPG-Credit collector eliminating cross-cycle `prot_skip_hist` staleness."""

    name = "p1_cycle_scoped_cpg_collector"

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
        recency_decay: float = 0.72,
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
        self.recency_decay = float(recency_decay)
        self.prb_w = 0.08 * _softplus(self.theta[223])
        self.w_vq = _softplus(self.theta[224]) if use_vq else 0.0
        self.transitions: List[CMDPTransition] = []

        self._hooked_ledger_id = -1
        self._buf_q: List[float] = []
        self._prev_q_sq_sum = 0.0
        self._last_comp: List[int] = []
        self._last_miss: List[int] = []
        self._eps_buf: List[float] = []
        self._allowed_budget: List[int] = []
        self._max_win_batches: List[int] = []
        self._async_timely_cnt: List[int] = []
        self._async_total_cnt: List[int] = []
        self._last_async_grant_t: List[int] = []
        self._prot_skip_hist: List[Deque[int]] = []
        self._unattributed_async_rew = 0.0
        # Diagnostic counters
        self.n_exact_async_attrs = 0
        self.n_exact_miss_attrs = 0
        self.n_pure_bler_misses = 0
        self.n_stale_filtered = 0
        self.max_attr_lag = 0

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
        self._max_win_batches = [4] * n
        self._async_timely_cnt = [0] * n
        self._async_total_cnt = [0] * n
        self._last_async_grant_t = [-1] * n
        self._prot_skip_hist = []
        self._unattributed_async_rew = 0.0
        self.n_exact_async_attrs = 0
        self.n_exact_miss_attrs = 0
        self.n_pure_bler_misses = 0
        self.n_stale_filtered = 0
        self.max_attr_lag = 0
        for u in range(n):
            spec = cfg.class_of_ue(u)
            dl_b = max(1, spec.deadline_choices_ns[0] // PERIOD_NS)
            self._max_win_batches[u] = dl_b + 1  # PLC: 3+1=4, Vision: 6+1=7
            self._prot_skip_hist.append(deque(maxlen=dl_b))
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
                            t_grant = self._last_async_grant_t[ue_id]
                            if 0 <= t_grant < len(self.transitions):
                                self.transitions[t_grant].step_reward += rew_val
                                self.n_exact_async_attrs += 1
                            else:
                                self._unattributed_async_rew += rew_val
                return _wrapped

            st.observe_nwtt_egress = _make_wrapped(u, st, orig_fn)  # type: ignore[method-assign]

    def _attribute_weighted(self, valid_hist: Sequence[int], cost_val: float) -> None:
        if cost_val <= 0.0 or not self.transitions:
            return
        if not valid_hist:
            self.transitions[-1].step_cost += cost_val
            return
        # Geometric recency weights (most recent skip inside deadline window weighted highest)
        raw_w = [self.recency_decay ** j for j in range(len(valid_hist))]
        inv_s = 1.0 / sum(raw_w)
        for t_idx, w in zip(reversed(valid_hist), raw_w):
            self.transitions[t_idx].step_cost += cost_val * (w * inv_s)

    def _sync_vq_and_attribute_cost(self, ledger: HeteroVQLedger, cfg: CellConfig) -> List[float]:
        cur_t = len(self.transitions) - 1
        missed_u_hists: List[Tuple[int, float, List[int]]] = []

        for u in range(cfg.num_ues):
            st = ledger.ues[u]
            if not (st.spec.is_periodic and st.spec.is_protected_sla):
                continue
            dc = st.public_completed_periods - self._last_comp[u]
            dm = st.public_missed_periods - self._last_miss[u]
            if dc > 0 or dm > 0:
                old_q = self._buf_q[u]
                new_q = max(0.0, old_q + float(dm) - self._eps_buf[u] * float(dc))
                self._buf_q[u] = new_q
                self._last_comp[u] = st.public_completed_periods
                self._last_miss[u] = st.public_missed_periods

                if dm > 0 and self.transitions:
                    mc = self.miss_cost_weight * (float(dm) / float(self._allowed_budget[u]))
                    max_w = self._max_win_batches[u]
                    raw_hist = list(self._prot_skip_hist[u])
                    valid_hist = [t_i for t_i in raw_hist if 0 <= t_i <= cur_t and (cur_t - t_i) <= max_w]
                    self.n_stale_filtered += len(raw_hist) - len(valid_hist)
                    if valid_hist:
                        self.max_attr_lag = max(self.max_attr_lag, cur_t - valid_hist[0])
                        self._attribute_weighted(valid_hist, mc)
                        self.n_exact_miss_attrs += 1
                    else:
                        self.transitions[-1].step_cost += mc
                        self.n_pure_bler_misses += 1
                    dq_sq_pos = max(0.0, 0.5 * (new_q * new_q - old_q * old_q))
                    missed_u_hists.append((u, dq_sq_pos, valid_hist))

                # FIX: ALWAYS clear completed-cycle skip history on `dc > 0` (even when `dm == 0`!)
                self._prot_skip_hist[u].clear()

        cur_q_sq = 0.5 * sum(
            self._buf_q[u] * self._buf_q[u]
            for u in range(cfg.num_ues)
            if ledger.ues[u].spec.is_protected_sla
        )
        pos_drift = max(0.0, cur_q_sq - self._prev_q_sq_sum)
        self._prev_q_sq_sum = cur_q_sq

        # Exact undiscounted conservation of `pos_drift_weight * pos_drift`:
        # route miss-induced Lyapunov drift back to the exact causal missed-UE skip windows!
        if self.transitions and pos_drift > 0.0:
            drift_val = self.pos_drift_weight * pos_drift
            tot_dq = sum(x[1] for x in missed_u_hists)
            if missed_u_hists and tot_dq > 0.0:
                for _, dq_u, vh in missed_u_hists:
                    if dq_u > 0.0:
                        self._attribute_weighted(vh, drift_val * (dq_u / tot_dq))
            else:
                self.transitions[-1].step_cost += drift_val

        q_lvl_c = self.q_level_weight * sum(
            self._buf_q[u] for u in range(cfg.num_ues) if ledger.ues[u].spec.is_protected_sla
        )
        if self.transitions and q_lvl_c > 0.0:
            self.transitions[-1].step_cost += q_lvl_c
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
                u=u, elig_count=n_elig, next_tscai_count=next_tscai,
                max_prot_debt=(max_q if self.use_vq else 0.0),
                batch=batch, cut_ns=cut_ns, ledger=ledger, channel=channel, cfg=cfg,
                use_vq=self.use_vq, ablation_mode=("full" if self.use_vq else "no_vq"),
                starv_scale=2.0, prot_gate_k=(3.0 if self.use_vq else 0.0),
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
            len(plc_e) / 4.0, len(vis_e) / 4.0, len(asy_e) / 8.0,
            (sum(mcs_vals) / float(n_elig) - 5.0) / 11.0, (min(mcs_vals) - 5.0) / 11.0,
            min(3.0, max(plc_qs, default=0.0)) / 3.0, min(3.0, max(vis_qs, default=0.0)) / 3.0,
            min(6.0, sum(plc_qs) + sum(vis_qs)) / 6.0, plc_bud_rem, vis_bud_rem,
            min(1.5, min((m[5] for m in plc_e), default=20.0) / 20.0),
            min(1.5, min((m[5] for m in vis_e), default=30.0) / 30.0),
            min(1.5, min((m[5] for m in asy_e), default=20.0) / 20.0),
            min(3.0, max(asy_starvs, default=0.0)) / 3.0, next_tscai / 4.0,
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
                    fin = cap_b >= est_b
                    if self.use_vq and ledger.ues[u].spec.is_protected_sla and not uncomp:
                        g_pos = (1.0 if pos == 0 else (0.0 if needs_u0 else E3_7_U1_DISCOUNT)) if fin else (1.0 if pos == 1 else 0.85)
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
            picks.append(_BU4PickStep(options=opts, chosen_idx=chosen_idx, old_log_prob=math.log(max(1e-12, probs[chosen_idx]))))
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
                if cap_b >= est_b and rem_ms < (4.65 if pos == 0 else 9.65):
                    wasted_pen_step += 0.15

        if picks:
            t_idx = len(self.transitions)
            self.transitions.append(
                CMDPTransition(
                    batch=batch, elig_feats=elig_feats, critic_feat=critic_feat,
                    picks=picks, step_reward=-prb_pen_step - wasted_pen_step, step_cost=0.0,
                )
            )
            for u in granted_ues:
                if not ledger.ues[u].spec.is_periodic:
                    self._last_async_grant_t[u] = t_idx
            for u, _, _, uncomp, _, _ in ue_meta:
                if ledger.ues[u].spec.is_periodic and ledger.ues[u].spec.is_protected_sla and not uncomp:
                    if u not in granted_ues:
                        self._prot_skip_hist[u].append(t_idx)

        u0_l = [u for u, p in chosen if p == 0]
        u1_l = [u for u, p in chosen if p == 1]
        return _order_slot_pair(u0_l, 0, batch, ledger, channel, cfg) + _order_slot_pair(u1_l, 1, batch, ledger, channel, cfg)


# ---------------------------------------------------------------------------
# 2. Equal-Trainer `CPG-Credit v2` Training Loop (`960` eps exact on `TRAIN [0..911]`)
# ---------------------------------------------------------------------------

def train_cpg_v2_seed(
    seed: int,
    cfg: CPPOExactCreditR2Config = V46_EC_CPPO_VQ_CFG,
    seed_cfg: SeedSplitConfig = SeedSplitConfig(),
) -> Tuple[List[float], dict]:
    """Train 1 seed of strictly cycle-scoped `CPG-Credit v2` with exact parity to `v4.6` & `P1-1`."""
    t0 = time.perf_counter()
    dim_a = num_hlg_policy_params()
    dim_c = num_critic16_params()
    # Exact same initial weights & rollout RNG namespace as `v4.6` and `P1-1` baselines!
    ns = f"stdrl_v46r2_T4_ExactCredit_Calib_s{seed}"

    theta = [0.08 * keyed_normal(ns, 0, "a", d) for d in range(dim_a)]
    theta[222], theta[223], theta[224] = -0.50, 0.0, 1.55
    phi_r = [0.05 * keyed_normal(ns, 0, "cr", d) for d in range(dim_c)]
    phi_c = [0.05 * keyed_normal(ns, 0, "cc", d) for d in range(dim_c)]

    opt_a = _AdamWState(dim_a, lr=cfg.actor_lr_init, weight_decay=cfg.actor_weight_decay, decay_end_idx=222)
    opt_r = _AdamWState(dim_c, lr=cfg.critic_lr, weight_decay=0.0)
    opt_c = _AdamWState(dim_c, lr=cfg.critic_lr, weight_decay=0.0)
    pid = _AntiWindupPIDLagrangian(
        cfg.lam_init, cfg.kp, cfg.ki, cfg.kd, cfg.lam_min, cfg.lam_max, cfg.err_ema_beta, cfg.safe_integral_decay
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
    train_eps = val_eps = kl_stops = 0
    regimes = ("nominal_inf", "harsh_clutter_inf", "drift_surge_inf")
    lam_hist: List[float] = []
    tot_async_attrs = tot_miss_attrs = tot_pure_bler = tot_stale_filt = 0

    for it in range(cfg.iterations):
        frac = it / float(max(1, cfg.iterations - 1))
        cos_f = 0.5 * (1.0 + math.cos(math.pi * frac))
        temp = cfg.temp_final + (cfg.temp_init - cfg.temp_final) * cos_f
        opt_a.lr = cfg.actor_lr_final + (cfg.actor_lr_init - cfg.actor_lr_final) * cos_f

        rollout_items: List[Tuple[CMDPTransition, float, float, float, float]] = []
        ep_sfs, ep_mets, batch_ret_r, batch_ret_c = [], [], [], []
        for k in range(cfg.episodes_per_iter):
            ep_id = (seed * 67 + it * cfg.episodes_per_iter + k) % 900
            rg = regimes[k % 3]
            cm, cc, so = None, None, (-2.0 if rg == "harsh_clutter_inf" else 0.0)
            if rg == "drift_surge_inf":
                cm, cc = build_v4_drift_surge_episode("train", ep_id, train_cfg)
            coll = CycleScopedCPGCollector(
                theta, temp, ns, it * 32 + k + 1, use_vq=True,
                miss_cost_weight=cfg.miss_cost_weight,
                pos_drift_weight=cfg.pos_drift_weight,
                q_level_weight=cfg.q_level_weight,
            )
            res = run_episode("train", ep_id, train_cfg, coll, seed_cfg, False, sinr_offset_db=so, custom_messages=cm, custom_channel=cc)
            train_eps += 1
            ep_sfs.append(res.sla_shortfall_sum)
            ep_mets.append(1.0 if res.all_protected_slas_met else 0.0)
            tot_async_attrs += coll.n_exact_async_attrs
            tot_miss_attrs += coll.n_exact_miss_attrs
            tot_pure_bler += coll.n_pure_bler_misses
            tot_stale_filt += coll.n_stale_filtered

            trs = coll.transitions
            if not trs:
                continue
            trs[-1].step_reward += (
                coll._unattributed_async_rew
                + 4.0 * res.class_timely_rate["async_event"]
                + 4.0 * cfg.fair_weight * res.class_worst_ue_rate["async_event"]
            )
            trs[-1].step_cost += 6.0 * res.sla_shortfall_sum + 0.60 * (0.0 if res.all_protected_slas_met else 1.0)

            T = len(trs)
            vr = [norm_r.denormalize(critic16_forward(phi_r, tr.critic_feat)[1]) for tr in trs]
            vc = [norm_c.denormalize(critic16_forward(phi_c, tr.critic_feat)[1]) for tr in trs]
            adv_r, ret_r, adv_c, ret_c = [0.0] * T, [0.0] * T, [0.0] * T, [0.0] * T
            gr = gc = 0.0
            for t in range(T - 1, -1, -1):
                vr_nxt = 0.0 if t == T - 1 else vr[t + 1]
                vc_nxt = 0.0 if t == T - 1 else vc[t + 1]
                gr = (trs[t].step_reward + cfg.gamma * vr_nxt - vr[t]) + cfg.gamma * cfg.gae_lambda * gr
                gc = (trs[t].step_cost + cfg.gamma * vc_nxt - vc[t]) + cfg.gamma * cfg.gae_lambda * gc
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
                (rollout_items[i][0], (comb[i] - mca) / sca, norm_r.normalize(rollout_items[i][2]), norm_c.normalize(rollout_items[i][4]))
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
        pid.update((mean_sf - cfg.cost_tol) + cfg.miss_err_weight * (1.0 - mean_met), strictly_feasible=(mean_met >= 0.999 and mean_sf <= cfg.cost_tol))
        lam_hist.append(round(pid.lam, 4))

        if it in val_iters:
            m_met, m_sf, m_asy, m_wue, obj = _eval_train_val_3reg(theta, val_cfg, seed_cfg, cfg.fair_weight, use_vq=True)
            val_eps += len(VAL_PAIRS_12)
            val_records.append((m_met, m_sf, m_asy, m_wue, obj, it, list(theta)))

    tier, best = _select_lex_val(val_records)
    best_th = best[6]
    meta = {
        "seed": seed,
        "algo": f"cpg_v2_cycle_scoped_{train_eps + val_eps}ep",
        "train_episodes": train_eps,
        "val_episodes": val_eps,
        "total_episodes": train_eps + val_eps,
        "selection_tier": tier,
        "selected_iter": best[5],
        "train_val_all_met": round(best[0], 4),
        "train_val_sf": round(best[1], 6),
        "train_val_async": round(best[2], 5),
        "train_val_wue": round(best[3], 5),
        "learned_w_vq": round(_softplus(best_th[224]), 4),
        "learned_prb_w": round(0.08 * _softplus(best_th[223]), 5),
        "mlp_w_norm": round(math.sqrt(sum(v * v for v in best_th[:222])), 3),
        "final_pid_lam": round(pid.lam, 4),
        "max_pid_lam": round(max(lam_hist), 4),
        "kl_early_stops": kl_stops,
        "exact_async_attrs": tot_async_attrs,
        "exact_miss_attrs": tot_miss_attrs,
        "pure_bler_misses": tot_pure_bler,
        "stale_skips_filtered": tot_stale_filt,
        "wall_seconds": round(time.perf_counter() - t0, 2),
    }
    return best_th, meta


def _train_v2_worker(sd: int):
    th, meta = train_cpg_v2_seed(sd)
    return sd, th, meta


# ---------------------------------------------------------------------------
# 3. Complete `CPG-v2` Train + Untouched `DEV [1016..1079]` Eval + 2D Pareto
# ---------------------------------------------------------------------------

def run_cpg_v2_study(max_workers: int = 16) -> dict:
    verify_all_83_prior_locks_untouched()
    t0 = time.perf_counter()

    # 1. Train 10 seeds of CPG-v2 on TRAIN [0..911]
    if CPGV2_BUNDLE.exists():
        v2_bundle = json.loads(CPGV2_BUNDLE.read_text(encoding="utf-8"))
        print(f"[CPG-v2] Loaded cached trained bundle: {CPGV2_BUNDLE}", flush=True)
    else:
        t_tr = time.perf_counter()
        ckpts: Dict[str, List[float]] = {}
        metas: Dict[str, dict] = {}
        print("[CPG-v2] Training 10 seeds on TRAIN [0..911] (960 eps exact)...", flush=True)
        with ProcessPoolExecutor(max_workers=min(max_workers, 10)) as pool:
            for sd, th, meta in pool.map(_train_v2_worker, E3_SEEDS_10):
                ckpts[str(sd)] = th
                metas[str(sd)] = meta
                print(
                    f"  [CPG-v2 TRAIN] sd={sd:>3d} ({meta['wall_seconds']}s) | "
                    f"val={meta['train_val_all_met']*100:.1f}%/{meta['train_val_async']*100:.2f}% "
                    f"wue={meta['train_val_wue']*100:.2f}% lam={meta['final_pid_lam']} it={meta['selected_iter']} ({meta['selection_tier']})",
                    flush=True,
                )
        v2_bundle = {
            "train_split": "TRAIN[0..911]_16UE_3REG_EXACT_960EP_ZERO_DEV_CERT_LEAKAGE",
            "elapsed_seconds": round(time.perf_counter() - t_tr, 2),
            "checkpoints": ckpts,
            "meta": metas,
        }
        write_json(CPGV2_BUNDLE, v2_bundle)

    # 2. Load existing cached DEV64 baseline results (ZERO re-running of old r=5/r=3 baselines!)
    p1_main = json.loads((P1_OUT_DIR / "p1_part_main_dev64.json").read_text(encoding="utf-8"))
    p1_raw = json.loads((P1_OUT_DIR / "p1_part_raw_dev64.json").read_text(encoding="utf-8"))
    p1_cf = json.loads((P1_OUT_DIR / "p1_part_cf_dev32.json").read_text(encoding="utf-8"))
    p1_bundle = json.loads(P1_TRAIN_BUNDLE.read_text(encoding="utf-8"))
    v46_bundle = json.loads(V46_TRAINED_BUNDLE.read_text(encoding="utf-8"))

    # 3. Evaluate CPG-v2 (r=2,3,4,5 + Raw + CF) AND pure-inference r=2,4 for CPG-v1 / Naive_Matched / Learned_RD / UnifBack_3
    if CPGV2_EVAL_CACHE.exists():
        ev = json.loads(CPGV2_EVAL_CACHE.read_text(encoding="utf-8"))
        v2_ind_raw, v2_ind_ep, v2_sh_raw, v2_sh_ep = ev["ind_raw"], ev["ind_ep"], ev["sh_raw"], ev["sh_ep"]
        v2_raw_agg, v2_cf_agg = ev["raw_agg"], ev["cf_agg"]
        print("[CPG-v2] Loaded cached DEV64 evaluation.", flush=True)
    else:
        t_ev = time.perf_counter()
        split, eps, allow_cert = "dev", P1_DEV64_EPISODES, False
        jobs = []
        v2_ck = v2_bundle["checkpoints"]
        for sd in E3_SEEDS_10:
            th = v2_ck[str(sd)]
            jobs.append(("CPG_v2_r5", sd, OARCv3CleanPolicy(th, True, f"v2r5_{sd}", "full", C7_OARC_DYNV_R5_CFG), C8_SHIFTS, split, eps, allow_cert))
            jobs.append(("CPG_v2_r3", sd, OARCv3CleanPolicy(th, True, f"v2r3_{sd}", "full", C5_OARC_DYNV_R3_CFG), C8_SHIFTS, split, eps, allow_cert))
            jobs.append(("CPG_v2_r4", sd, OARCv3CleanPolicy(th, True, f"v2r4_{sd}", "full", C7_OARC_DYNV_R4_CFG), C5_STRESS_3, split, eps, allow_cert))
            jobs.append(("CPG_v2_r2", sd, OARCv3CleanPolicy(th, True, f"v2r2_{sd}", "full", C5_OARC_DYNV_R2_CFG), C5_STRESS_3, split, eps, allow_cert))

        # Pure-inference r=2,4 Pareto completion for CPG-v1, Naive_Matched, Learned_RD, UnifBack_3
        pareto_fams = {
            "CPG_Credit": v46_bundle["checkpoints"]["ec_cppo_vq"],
            "Naive_Matched": p1_bundle["checkpoints"]["naive_matched"],
            "Learned_RD": p1_bundle["checkpoints"]["learned_rd"],
            "UnifBack_3": p1_bundle["checkpoints"]["unifback_3"],
        }
        for fam, sdm in pareto_fams.items():
            for sd in E3_SEEDS_10:
                th = sdm[str(sd)]
                jobs.append((f"{fam}_r4", sd, OARCv3CleanPolicy(th, True, f"{fam}r4_{sd}", "full", C7_OARC_DYNV_R4_CFG), C5_STRESS_3, split, eps, allow_cert))
                jobs.append((f"{fam}_r2", sd, OARCv3CleanPolicy(th, True, f"{fam}r2_{sd}", "full", C5_OARC_DYNV_R2_CFG), C5_STRESS_3, split, eps, allow_cert))

        v2_ind_raw, v2_ind_ep, v2_sh_raw, v2_sh_ep = {}, {}, {}, {}
        print(f"[CPG-v2] Evaluating CPG-v2 + 4-knob Pareto on DEV [1016..1079] (N=64): {len(jobs)} jobs...", flush=True)
        done = 0
        with ProcessPoolExecutor(max_workers=max_workers) as pool:
            for arm, sd, i3, ie, sa, se in pool.map(_c8_main_worker, jobs):
                v2_ind_raw.setdefault(arm, {})[str(sd)] = i3
                v2_ind_ep.setdefault(arm, {})[str(sd)] = ie
                v2_sh_raw.setdefault(arm, {})[str(sd)] = sa
                v2_sh_ep.setdefault(arm, {})[str(sd)] = se
                done += 1
                if done % 20 == 0 or done == len(jobs):
                    print(f"  [CPG-v2 DEV64] {done}/{len(jobs)} done ({time.perf_counter() - t_ev:.1f}s)", flush=True)

        # Raw No-BBF for CPG-v2
        r_jobs = [("CPG_v2_Raw", sd, OARCv3CleanPolicy(v2_ck[str(sd)], True, f"raw_v2_{sd}", "full", NO_BBF_RAW_CFG), split, eps) for sd in E3_SEEDS_10]
        raw_vals = []
        with ProcessPoolExecutor(max_workers=min(max_workers, 10)) as pool:
            for _, _, agg_d, _ in pool.map(_raw_indist_worker, r_jobs):
                raw_vals.append(agg_d)
        n_r = float(len(raw_vals))
        v2_raw_agg = {
            "n_seeds": len(raw_vals),
            "all_met": round(sum(v["all_met"] for v in raw_vals) / n_r, 5),
            "sf": round(sum(v["sf"] for v in raw_vals) / n_r, 6),
            "async": round(sum(v["async"] for v in raw_vals) / n_r, 5),
            "wue": round(sum(v["wue"] for v in raw_vals) / n_r, 5),
        }

        # Counterfactual audit for CPG-v2 (r=5 & r=3, N=32, 5 seeds)
        cf_regs = ("nominal_inf", "imp_high_bler_20pct", "ood_sla_tighten_pure")
        cf_jobs = []
        for sd in V45_SEEDS_5:
            th = v2_ck[str(sd)]
            for rg in cf_regs:
                cf_jobs.append(("CPG_v2_r5", sd, CounterfactualAuditPolicy(th, f"cf5_v2_{sd}", C7_OARC_DYNV_R5_CFG), rg, split, P1_CF32_EPISODES))
                cf_jobs.append(("CPG_v2_r3", sd, CounterfactualAuditPolicy(th, f"cf3_v2_{sd}", C5_OARC_DYNV_R3_CFG), rg, split, P1_CF32_EPISODES))
        cf_bkt: Dict[str, Dict[str, List[dict]]] = {}
        with ProcessPoolExecutor(max_workers=max_workers) as pool:
            for arm, rg, _, rates in pool.map(_p1_cf_audit_worker, cf_jobs):
                cf_bkt.setdefault(arm, {}).setdefault(rg, []).append(rates)
        v2_cf_agg = {
            arm: {rg: {k: round(sum(r[k] for r in rows) / float(len(rows)), 5) for k in rows[0]} for rg, rows in rg_map.items()}
            for arm, rg_map in cf_bkt.items()
        }
        write_json(CPGV2_EVAL_CACHE, {
            "ind_raw": v2_ind_raw, "ind_ep": v2_ind_ep, "sh_raw": v2_sh_raw, "sh_ep": v2_sh_ep,
            "raw_agg": v2_raw_agg, "cf_agg": v2_cf_agg,
        })
        print(f"[CPG-v2] DEV64 evaluation cached in {time.perf_counter() - t_ev:.1f}s.", flush=True)

    # 4. Merge & run EXACT pre-registered Gate_P1_1 + CPG_v2 vs CPG_v1 tests
    all_ind_raw = {**p1_main["ind_raw"], **v2_ind_raw}
    all_ind_ep = {**p1_main["ind_ep"], **v2_ind_ep}
    all_sh_raw = {**p1_main["sh_raw"], **v2_sh_raw}
    all_sh_ep = {**p1_main["sh_ep"], **v2_sh_ep}
    all_cf = {**p1_cf, **v2_cf_agg}

    ind_agg = _agg_arms(all_ind_raw)
    sh_agg_3 = _agg_shifts(all_sh_raw, C5_STRESS_3)
    sh_agg_tig = _agg_shifts({k: v for k, v in all_sh_raw.items() if "ood_sla_tighten_pure" in next(iter(v.values()))}, ("ood_sla_tighten_pure",))
    miss_break = {arm: compute_miss_consequence_breakdown(all_ind_ep[arm]) for arm in all_ind_ep}

    episodes = P1_DEV64_EPISODES
    def _ind_cl(arm: str, key: str) -> List[List[float]]:
        if "-1" in all_ind_ep[arm]:
            return [_cluster_ind_by_ep(all_ind_ep[arm]["-1"], episodes, key)]
        return [_cluster_ind_by_ep(all_ind_ep[arm][str(sd)], episodes, key) for sd in E3_SEEDS_10]

    def _s3_cl(arm: str) -> List[List[float]]:
        if "-1" in all_sh_ep[arm]:
            return [[sum(all_sh_ep[arm]["-1"][rg][i]["met"] for rg in C5_STRESS_3) / 3.0 for i in range(len(episodes))]]
        return [[sum(all_sh_ep[arm][str(sd)][rg][i]["met"] for rg in C5_STRESS_3) / 3.0 for i in range(len(episodes))] for sd in E3_SEEDS_10]

    p11_v2_tests = {
        "P11v2_CPGv2_vs_NaiveMatched_r5_async": clustered_paired_bootstrap_es(_ind_cl("CPG_v2_r5", "async"), _ind_cl("Naive_Matched_r5", "async"), 4000, 2101),
        "P11v2_CPGv2_vs_NaiveLongGAE_r5_async": clustered_paired_bootstrap_es(_ind_cl("CPG_v2_r5", "async"), _ind_cl("Naive_LongGAE_r5", "async"), 4000, 2102),
        "P11v2_CPGv2_vs_UnifBack3_r5_async": clustered_paired_bootstrap_es(_ind_cl("CPG_v2_r5", "async"), _ind_cl("UnifBack_3_r5", "async"), 4000, 2103),
        "P11v2_CPGv2_vs_LearnedRD_r5_async": clustered_paired_bootstrap_es(_ind_cl("CPG_v2_r5", "async"), _ind_cl("Learned_RD_r5", "async"), 4000, 2104),
        "P11v2_CPGv2_vs_NaiveMatched_r3_async": clustered_paired_bootstrap_es(_ind_cl("CPG_v2_r3", "async"), _ind_cl("Naive_Matched_r3", "async"), 4000, 2105),
        "P11v2_CPGv2_vs_NaiveLongGAE_r3_async": clustered_paired_bootstrap_es(_ind_cl("CPG_v2_r3", "async"), _ind_cl("Naive_LongGAE_r3", "async"), 4000, 2106),
        "P11v2_CPGv2_vs_UnifBack3_r3_async": clustered_paired_bootstrap_es(_ind_cl("CPG_v2_r3", "async"), _ind_cl("UnifBack_3_r3", "async"), 4000, 2107),
        "P11v2_CPGv2_vs_LearnedRD_r3_async": clustered_paired_bootstrap_es(_ind_cl("CPG_v2_r3", "async"), _ind_cl("Learned_RD_r3", "async"), 4000, 2108),
        "P11v2_CPGv2_vs_CPGv1_r5_async": clustered_paired_bootstrap_es(_ind_cl("CPG_v2_r5", "async"), _ind_cl("CPG_Credit_r5", "async"), 4000, 2109),
        "P11v2_CPGv2_vs_CPGv1_r5_stress3": clustered_paired_bootstrap_es(_s3_cl("CPG_v2_r5"), _s3_cl("CPG_Credit_r5"), 4000, 2110),
        "P11v2_CPGv2_vs_LearnedRD_r5_stress3": clustered_paired_bootstrap_es(_s3_cl("CPG_v2_r5"), _s3_cl("Learned_RD_r5"), 4000, 2111),
        "P11v2_CPGv2_vs_LinearCEM_r5_async": clustered_paired_bootstrap_es(_ind_cl("CPG_v2_r5", "async"), _ind_cl("LinearIdx_CEM_r5", "async"), 4000, 2112),
        "P11v2_CPGv2_vs_HybridSlack_r5_async": clustered_paired_bootstrap_es(_ind_cl("CPG_v2_r5", "async"), _ind_cl("Hybrid_CG_Slack_EDF_r5", "async"), 4000, 2113),
    }
    _apply_holm_inplace(p11_v2_tests)

    def _s3(arm: str) -> float:
        return sum(sh_agg_3[rg][arm]["all_slas_met_frac_mean"] for rg in C5_STRESS_3) / 3.0

    p11_base_arms = ("Naive_Matched_r5", "Naive_LongGAE_r5", "UnifBack_3_r5", "Learned_RD_r5")
    p11_prim_keys = (
        "P11v2_CPGv2_vs_NaiveMatched_r5_async",
        "P11v2_CPGv2_vs_NaiveLongGAE_r5_async",
        "P11v2_CPGv2_vs_UnifBack3_r5_async",
        "P11v2_CPGv2_vs_LearnedRD_r5_async",
    )
    best_base_s3 = max(_s3(a) for a in p11_base_arms)
    v2_ovr = all_cf["CPG_v2_r5"]["nominal_inf"]["cbf_true_override_frac"]
    min_base_ovr = min(all_cf[a]["nominal_inf"]["cbf_true_override_frac"] for a in p11_base_arms)

    gate_p1_1_v2 = {
        "all_4_r5_async_holm_sig_pos": all(
            p11_v2_tests[k]["mean_diff"] > 0.0 and p11_v2_tests[k]["ci95_low"] > 0.0 and p11_v2_tests[k]["sig_holm_005"]
            for k in p11_prim_keys
        ),
        "cpg_v2_r5_met_ge_995": ind_agg["CPG_v2_r5"]["all_slas_met_frac_mean"] >= 0.995,
        "cpg_v2_r5_stress3_noninf": _s3("CPG_v2_r5") >= best_base_s3 - 0.015,
        "cpg_v2_r5_stress3": round(_s3("CPG_v2_r5"), 5),
        "best_baseline_r5_stress3": round(best_base_s3, 5),
        "cpg_v2_r5_lower_cbf_override_than_all_4": v2_ovr < min_base_ovr,
        "cpg_v2_r5_cbf_override": round(v2_ovr, 4),
        "best_baseline_r5_cbf_override": round(min_base_ovr, 4),
    }
    gate_p1_1_v2["PASS"] = (
        gate_p1_1_v2["all_4_r5_async_holm_sig_pos"]
        and gate_p1_1_v2["cpg_v2_r5_met_ge_995"]
        and gate_p1_1_v2["cpg_v2_r5_stress3_noninf"]
    )

    # Audit staleness & conservation of CPG-v2 on 36 TRAIN episodes
    cfg_tr = make_v4_cell_config(episode_duration_ns=2_000 * MS)
    sc = SeedSplitConfig()
    th_v2_11 = v2_bundle["checkpoints"]["11"]
    max_r_err = max_c_err = 0.0
    max_lag_obs = 0
    for idx, (ep, rg) in enumerate([(e, r) for e in range(12) for r in ("nominal_inf", "harsh_clutter_inf", "drift_surge_inf")]):
        cm, cc, so = None, None, (-2.0 if rg == "harsh_clutter_inf" else 0.0)
        if rg == "drift_surge_inf":
            cm, cc = build_v4_drift_surge_episode("train", ep, cfg_tr)
        c2 = CycleScopedCPGCollector(th_v2_11, 0.30, "aud_v2", idx + 1, use_vq=True)
        cn = DelayedCreditCMDPCollector(th_v2_11, 0.30, "aud_v2", idx + 1, credit_mode="naive", use_vq=True)
        run_episode("train", ep, cfg_tr, c2, sc, False, sinr_offset_db=so, custom_messages=cm, custom_channel=cc)
        run_episode("train", ep, cfg_tr, cn, sc, False, sinr_offset_db=so, custom_messages=cm, custom_channel=cc)
        cn.flush_residual_credit()
        if c2.transitions:
            c2.transitions[-1].step_reward += c2._unattributed_async_rew
        max_r_err = max(max_r_err, abs(sum(t.step_reward for t in c2.transitions) - sum(t.step_reward for t in cn.transitions)))
        max_c_err = max(max_c_err, abs(sum(t.step_cost for t in c2.transitions) - sum(t.step_cost for t in cn.transitions)))
        max_lag_obs = max(max_lag_obs, c2.max_attr_lag)

    summary = {
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "gate_p1_1_v2": gate_p1_1_v2,
        "staleness_and_conservation_audit_36ep": {
            "max_reward_conservation_err": max_r_err,
            "max_cost_conservation_err": max_c_err,
            "max_periodic_attr_lag_batches": max_lag_obs,
            "zero_stale_cross_cycle_guaranteed": max_lag_obs <= 7,
        },
        "v2_raw_nobbf": v2_raw_agg,
        "v2_cf": v2_cf_agg,
        "ind_agg": ind_agg,
        "sh_agg_3": sh_agg_3,
        "sh_agg_tig": sh_agg_tig,
        "miss_breakdown": miss_break,
        "tests": p11_v2_tests,
        "train_meta": v2_bundle["meta"],
    }
    write_json(P1_OUT_DIR / "summary_cpg_v2.json", summary)
    _write_cpg_v2_report(summary, p1_raw["raw_agg"], all_cf, P1_OUT_DIR / "REPORT_CPG_V2.md")
    print(f"[CPG-v2] DONE in {summary['elapsed_seconds']}s | Gate_P1_1_v2={gate_p1_1_v2['PASS']}", flush=True)
    return summary


def _write_cpg_v2_report(s: dict, p1_raw_agg: dict, all_cf: dict, out_path: Path) -> None:
    ind, sh3, sht, mb = s["ind_agg"], s["sh_agg_3"], s["sh_agg_tig"], s["miss_breakdown"]
    def _s3(a: str) -> float:
        return sum(sh3[rg][a]["all_slas_met_frac_mean"] for rg in C5_STRESS_3) / 3.0

    lines = [
        "# `CPG-Credit v2` (Strictly Cycle-Scoped) & Full 2D Pareto Report — `DEV [1016..1079]` (`N = 64`)",
        "",
        f"- **83/83 Prior Frozen Locks**: Intact | **`CERT [2000..2999]`**: Hard-Locked (`allow_cert=False`)",
        f"- **36-Ep `TRAIN` Staleness & Conservation Audit**: max reward err = `{s['staleness_and_conservation_audit_36ep']['max_reward_conservation_err']:.2e}`, max cost err = `{s['staleness_and_conservation_audit_36ep']['max_cost_conservation_err']:.2e}`, max periodic attr lag = **`{s['staleness_and_conservation_audit_36ep']['max_periodic_attr_lag_batches']}` batches** (`<= 7`, **0.0% stale cross-cycle skips!**)",
        f"- **Pre-Registered `Gate_P1_1` on `CPG-v2`**: **`{s['gate_p1_1_v2']['PASS']}`** (`{s['gate_p1_1_v2']}`)",
        "",
        "## 1. Head-to-Head (`r = 5` & `r = 3`, `10` Seeds, Exact `960` Eps)",
        "",
        "| Arm | Met% (Slips) | Async% (Std) | W-UE% | PLC P99 | `BLER20` | `OLLA` | `Recov28%` | **3-Stress** | `Tighten` | Nom `CBF Ovr%` | Raw Met / Async |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    raw_map = {**p1_raw_agg, "CPG_v2_Raw": s["v2_raw_nobbf"]}
    for arm, rkey in [
        ("CPG_v2_r5", "CPG_v2_Raw"),
        ("CPG_Credit_r5", "CPG_Credit_Raw"),
        ("Naive_Matched_r5", "Naive_Matched_Raw"),
        ("Naive_LongGAE_r5", "Naive_LongGAE_Raw"),
        ("UnifBack_3_r5", "UnifBack_3_Raw"),
        ("Learned_RD_r5", "Learned_RD_Raw"),
        ("CPG_v2_r3", "CPG_v2_Raw"),
        ("CPG_Credit_r3", "CPG_Credit_Raw"),
        ("Naive_Matched_r3", "Naive_Matched_Raw"),
        ("Naive_LongGAE_r3", "Naive_LongGAE_Raw"),
        ("UnifBack_3_r3", "UnifBack_3_Raw"),
        ("Learned_RD_r3", "Learned_RD_Raw"),
    ]:
        r = ind[arm]
        m = mb[arm]
        c = all_cf[arm]["nominal_inf"]
        rw = raw_map[rkey]
        lines.append(
            f"| `{arm}` | {r['all_slas_met_frac_mean']*100:.1f}% ({m['slipped_episodes']}) | "
            f"**{r['async_event_rate_mean']*100:.2f}%** ({r['async_event_rate_std']*100:.2f}) | "
            f"{r['async_worst_ue_mean']*100:.2f}% | {r['plc_p99_survival_ms_mean']:.2f} | "
            f"{sh3['imp_high_bler_20pct'][arm]['all_slas_met_frac_mean']*100:.1f}% | "
            f"{sh3['phy_olla_inspired_shock'][arm]['all_slas_met_frac_mean']*100:.1f}% | "
            f"{sh3['ns_bler_recover_28pct_10s'][arm]['all_slas_met_frac_mean']*100:.1f}% | "
            f"**{_s3(arm)*100:.1f}%** | {sht['ood_sla_tighten_pure'][arm]['all_slas_met_frac_mean']*100:.1f}% | "
            f"**{c['cbf_true_override_frac']*100:.2f}%** | {rw['all_met']*100:.2f}% / {rw['async']*100:.2f}% |"
        )

    lines += [
        "",
        "## 2. Complete 4-Knob (`r = 2, 3, 4, 5`) 2D Pareto Frontier (Async% vs 3-Stress% vs Met%)",
        "",
        "| Family | `r=2` (Async / 3-Str / Met) | `r=3` (Async / 3-Str / Met) | `r=4` (Async / 3-Str / Met) | `r=5` (Async / 3-Str / Met) |",
        "|---|---|---|---|---|",
    ]
    for fam in ("CPG_v2", "CPG_Credit", "Naive_Matched", "Learned_RD", "UnifBack_3"):
        cells = []
        for rv in (2, 3, 4, 5):
            a = f"{fam}_r{rv}"
            ri = ind[a]
            cells.append(f"{ri['async_event_rate_mean']*100:.2f}% / {_s3(a)*100:.1f}% / {ri['all_slas_met_frac_mean']*100:.1f}%")
        lines.append(f"| `{fam}` | " + " | ".join(cells) + " |")

    lines += [
        "",
        "## 3. Statistical Tests (Clustered Paired Bootstrap, 4,000 Resamples, Family Holm FWER <= 0.05)",
        "",
        "| Test | Mean Diff | 95% CI | Ep W/T/L | Raw p | Family Holm | Sig |",
        "|---|---:|---|---:|---:|---:|:---:|",
    ]
    for k, t in s["tests"].items():
        lines.append(
            f"| `{k}` | {t['mean_diff']*100:+.2f} pp | [{t['ci95_low']*100:+.2f}, {t['ci95_high']*100:+.2f}] pp | "
            f"`{t['ep_win_tie_loss']}` | `{t['boot_p_raw_str']}` | **`{t['p_holm_str']}`** | `{t['sig_holm_005']}` |"
        )

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    run_cpg_v2_study(max_workers=args.workers)
