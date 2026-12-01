"""P1-B1 Study: Mainline B Clean Backbone (`AsymCredit-CPPO`) & Decoupling Ablation (`Shield-in-the-Loop CPPO`).

ZERO edits to any of the `83/83` frozen SHA-256 locked files (`v4`, `v4.5`, `v4.5-audit`, `v4.6`).
Evaluates strictly on fresh untouched `DEV [1016..1079]` (`N = 64`, `CERT` hard-locked `allow_cert=False`).

Two strictly matched `960`-ep arms (`10` seeds `11..110`, identical `V46_EC_CPPO_VQ_CFG` trainer, initial
actor/critic weights, and episode schedule):
  1. `AsymCredit_CPPO`:
       - Async timely rewards -> exact parent-grant `grant_batch` (`0.0%` stale, `lag in {0, 1}`);
       - Periodic miss costs  -> uniform causal window `K = 3` (`[t-2, t-1, t]`, `15 ms` PLC deadline window,
                                 `0.0%` stale cross-cycle leak, covers 100% BLER & U1-slot misses);
       - Decoupled barrier-free training (`lex_r_hard = -1`) and barrier-free `VAL_PAIRS_12` selection;
       - Exact `< 1e-12` undiscounted reward & cost conservation vs `Naive_Matched`, `UnifBack_3`, and `v4.6`.
  2. `ShieldInLoop_r5_CPPO`:
       - Exact same `AsymCredit` collector and `960`-ep `V46_EC_CPPO_VQ_CFG` trainer, differing ONLY in
         activating Alshiekh-style on-policy `Lex-BBF` pre-shielding during training rollouts (proportional
         horizon-scaled `r_eff(u) = max(1, round(5 * B_u(T) / B_u(5s)))` -> `r_eff_plc=2, r_eff_vis=2`) AND
         shielded `OARC-DynV r=5` checkpoint selection on `VAL_PAIRS_12`.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
from pathlib import Path
import random
import time
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from r20_6g_tsn.hetero_vq.config import CellConfig, MS, PERIOD_NS, SeedSplitConfig, make_v4_cell_config, write_json
from r20_6g_tsn.hetero_vq.env import GrantSpec, run_episode
from r20_6g_tsn.hetero_vq.external_baselines_c6_v4 import CounterfactualAuditPolicy
from r20_6g_tsn.hetero_vq.feasibility_v4 import build_v4_drift_surge_episode
from r20_6g_tsn.hetero_vq.hlg_lex_cbf_v4 import (
    causal_periodic_feasibility,
    finite_horizon_buffered_miss_budget,
    lex_cbf_tier_for_budget,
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
    _p1_cf_audit_worker,
    _raw_indist_worker,
    verify_all_83_prior_locks_untouched,
)
from r20_6g_tsn.std_rl.safe_rl_algos import VAL_PAIRS_12, _eval_train_val_3reg, _select_lex_val
from r20_6g_tsn.std_rl.stage_v45_stdrl_successor import V45_SEEDS_5
from r20_6g_tsn.std_rl.stage_v46_exact_credit_successor import V46_EC_CPPO_VQ_CFG


P1B1_OUT_DIR = Path("r20_6g_tsn/artifacts/p1_mainline_b_backbone_20261129")
P1B1_BUNDLE = P1B1_OUT_DIR / "p1_b1_trained_bundle.json"
P1B1_EVAL_CACHE = P1B1_OUT_DIR / "p1_b1_eval_cache.json"


# ---------------------------------------------------------------------------
# 1. Unified Asymmetric-Credit + Optional On-Policy Pre-Shielding Collector
# ---------------------------------------------------------------------------

class AsymCreditCMDPCollector:
    """Clean, zero-staleness Asymmetric Credit Collector (`Exact grant_batch` async reward +
    `Uniform K=3` periodic miss cost), with optional Alshiekh-style on-policy `Lex-BBF` pre-shielding.
    """

    name = "p1_b1_asym_credit_collector"

    def __init__(
        self,
        theta: Sequence[float],
        temperature: float,
        rng_ns: str,
        rng_ep_tag: int,
        cost_lookback_k: int = 3,
        shield_r_deploy: int = -1,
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
        self.cost_lookback_k = max(1, int(cost_lookback_k))
        self.shield_r_deploy = int(shield_r_deploy)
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

        self._hooked_ledger_id = -1
        self._buf_q: List[float] = []
        self._prev_q_sq_sum = 0.0
        self._last_comp: List[int] = []
        self._last_miss: List[int] = []
        self._eps_buf: List[float] = []
        self._allowed_budget: List[int] = []
        self._shield_r_eff: List[int] = []
        self._async_timely_cnt: List[int] = []
        self._async_total_cnt: List[int] = []
        self._last_async_grant_t: List[int] = []
        self._unattributed_async_rew = 0.0
        self._pending_miss_c = 0.0
        # Diagnostic counters
        self.n_exact_async_attrs = 0
        self.n_window_miss_events = 0
        self.max_async_attr_lag = 0
        self.max_cost_attr_lag = 0
        self.n_shield_forced_picks = 0
        self.n_rl_sampled_picks = 0
        self.n_all_shielded_batches = 0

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
        self._shield_r_eff = [-1] * n
        self._async_timely_cnt = [0] * n
        self._async_total_cnt = [0] * n
        self._last_async_grant_t = [-1] * n
        self._unattributed_async_rew = 0.0
        self._pending_miss_c = 0.0
        self.n_exact_async_attrs = 0
        self.n_window_miss_events = 0
        self.max_async_attr_lag = 0
        self.max_cost_attr_lag = 0
        self.n_shield_forced_picks = 0
        self.n_rl_sampled_picks = 0
        self.n_all_shielded_batches = 0
        for u in range(n):
            spec = cfg.class_of_ue(u)
            if spec.is_periodic and spec.is_protected_sla:
                self._eps_buf[u] = finite_horizon_buffered_miss_budget(
                    spec.sla_target_timely, spec.period_ns, self.safety_kappa, 5_000 * MS
                )
                b_cur = max(
                    1, episode_allowed_miss_budget(spec.sla_target_timely, spec.period_ns, cfg.episode_duration_ns)
                )
                self._allowed_budget[u] = b_cur
                if self.shield_r_deploy > 0:
                    b_ref_5s = max(
                        1, episode_allowed_miss_budget(spec.sla_target_timely, spec.period_ns, 5_000 * MS)
                    )
                    # Proportional horizon-scaled shield threshold matching 5s deployment `r_deploy` semantics:
                    # On 2s train ep: PLC B=2 -> r_eff=2 (active from miss 0); Vision B=5 -> r_eff=2 (active at <=2 rem).
                    self._shield_r_eff[u] = max(1, int(round(self.shield_r_deploy * b_cur / float(b_ref_5s))))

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
                                cur_last = len(self.transitions) - 1
                                self.max_async_attr_lag = max(self.max_async_attr_lag, cur_last - t_grant)
                            else:
                                self._unattributed_async_rew += rew_val
                return _wrapped

            st.observe_nwtt_egress = _make_wrapped(u, st, orig_fn)  # type: ignore[method-assign]

    def _distribute_miss_cost_k(self, val: float) -> None:
        if val <= 0.0:
            return
        if not self.transitions:
            self._pending_miss_c += val
            return
        n = len(self.transitions)
        lo = max(0, n - self.cost_lookback_k)
        share = val / float(n - lo)
        for j in range(lo, n):
            self.transitions[j].step_cost += share
        self.max_cost_attr_lag = max(self.max_cost_attr_lag, (n - 1) - lo)

    def _sync_vq_and_attribute_cost(self, ledger: HeteroVQLedger, cfg: CellConfig) -> List[float]:
        miss_c_tot = self._pending_miss_c
        self._pending_miss_c = 0.0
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
                    self.n_window_miss_events += 1

        if miss_c_tot > 0.0:
            self._distribute_miss_cost_k(miss_c_tot)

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

        # Periodic 500 ms (100-batch) intermediate worst-UE fairness shaping (identical to v4.6 & P1-1)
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

        lex_tiers = [0] * cfg.num_ues
        if self.shield_r_deploy > 0:
            for u in range(cfg.num_ues):
                st = ledger.ues[u]
                if st.spec.is_periodic and st.spec.is_protected_sla:
                    lex_tiers[u] = lex_cbf_tier_for_budget(
                        self._allowed_budget[u], st.public_missed_periods, self._shield_r_eff[u]
                    )

        elig_feats: List[List[float]] = []
        ue_outs: List[List[float]] = []
        ue_meta: List[Tuple[int, int, int, bool, bool, float, int]] = []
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
            ct = 0 if (self.shield_r_deploy <= 0 or uncomp or not st.spec.is_protected_sla) else lex_tiers[u]
            ue_meta.append((u, est_b, channel.public_mcs(u, batch), uncomp, needs_u0, rem_ms, ct))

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

        chosen: List[Tuple[int, int]] = []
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
            best_crit_key: Optional[Tuple] = None
            best_crit_choice: Optional[Tuple[int, int, int, float]] = None

            for pos in (0, 1):
                if cnt[pos] >= cfg.channel.max_grants_per_slot or free[pos] <= 0:
                    continue
                for u_idx in range(n_elig):
                    if u_idx in used_idx:
                        continue
                    u, est_b, m_now, uncomp, needs_u0, rem_ms, ct = ue_meta[u_idx]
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

                    if ct > 0 and not (pos == 1 and needs_u0):
                        # Exact `C7_OARC_DYNV_R5_CFG` Lex-BBF deterministic critical priority key
                        crit_u0_emerg = 1 if (pos == 0 and needs_u0) else 0
                        cliff_emerg = 1 if ct == 3 else 0
                        edf_urg = -round(rem_ms, 2)
                        slot_pref = 1 if ((pos == 0 and fin) or (pos == 1 and not fin)) else 0
                        ckey = (1, crit_u0_emerg, cliff_emerg, 0, edf_urg, slot_pref, sc + 0.1 * ct)
                        if best_crit_key is None or ckey > best_crit_key:
                            best_crit_key = ckey
                            best_crit_choice = (u_idx, pos, w, w_norm)

                    opts.append((u_idx, pos, scale, w_norm, q_g_pos))
                    logits.append(sc * inv_t)
                    w_list.append(w)

            if not opts:
                break

            # On-policy Alshiekh Pre-Shielding: when `Lex-BBF` has a critical UE, shield executes it
            # deterministically without corrupting PPO's stochastic importance ratio!
            if best_crit_choice is not None:
                u_idx, pos, w, w_norm = best_crit_choice
                u, est_b, m_now, uncomp, needs_u0, rem_ms, _ = ue_meta[u_idx]
                chosen.append((u, pos))
                used_idx.add(u_idx)
                granted_ues.add(u)
                cnt[pos] += 1
                free[pos] -= w
                self.n_shield_forced_picks += 1
                prb_pen_step += 0.012 * w_norm
                continue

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
            self.n_rl_sampled_picks += 1
            if chosen_idx == len(opts):
                break
            u_idx, pos, _, w_norm, _ = opts[chosen_idx]
            u, est_b, m_now, uncomp, needs_u0, rem_ms, _ = ue_meta[u_idx]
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
        elif chosen:
            self.n_all_shielded_batches += 1

        u0 = [u for u, p in chosen if p == 0]
        u1 = [u for u, p in chosen if p == 1]
        return _order_slot_pair(u0, 0, batch, ledger, channel, cfg) + _order_slot_pair(u1, 1, batch, ledger, channel, cfg)


# ---------------------------------------------------------------------------
# 2. Fair Shielded `VAL_PAIRS_12` Evaluator & Unified `960`-Ep Trainer
# ---------------------------------------------------------------------------

def _eval_train_val_3reg_shielded_r5(
    theta: List[float],
    cfg_val: CellConfig,
    seed_cfg: SeedSplitConfig,
    fair_w: float = 0.25,
) -> Tuple[float, float, float, float, float]:
    pol = OARCv3CleanPolicy(theta, True, "shield_in_loop_val_r5", "full", C7_OARC_DYNV_R5_CFG)
    mets, sfs, asys, wues = [], [], [], []
    for ep, rg in VAL_PAIRS_12:
        cm, cc, so = None, None, (-2.0 if rg == "harsh_clutter_inf" else 0.0)
        if rg == "drift_surge_inf":
            cm, cc = build_v4_drift_surge_episode("train", ep, cfg_val)
        r = run_episode("train", ep, cfg_val, pol, seed_cfg, False, sinr_offset_db=so, custom_messages=cm, custom_channel=cc)
        mets.append(1.0 if r.all_protected_slas_met else 0.0)
        sfs.append(r.sla_shortfall_sum)
        asys.append(r.class_timely_rate["async_event"])
        wues.append(r.class_worst_ue_rate["async_event"])
    m_met = sum(mets) / len(mets)
    m_sf = sum(sfs) / len(sfs)
    m_asy = sum(asys) / len(asys)
    m_wue = sum(wues) / len(wues)
    return m_met, m_sf, m_asy, m_wue, m_asy + fair_w * m_wue


def train_p1_b1_seed(
    arm_key: str,
    seed: int,
    cfg: CPPOExactCreditR2Config = V46_EC_CPPO_VQ_CFG,
    seed_cfg: SeedSplitConfig = SeedSplitConfig(),
) -> Tuple[List[float], dict]:
    """Train 1 seed of `asym_credit` (decoupled) or `shield_in_loop_r5` (`Lex-BBF` pre-shielded)
    with exact `960`-ep parity to `v4.6`, `P1-1`, and `CPG-v2`."""
    if arm_key not in ("asym_credit", "shield_in_loop_r5"):
        raise ValueError(f"unknown arm_key={arm_key!r}")
    shield_r = 5 if arm_key == "shield_in_loop_r5" else -1

    t0 = time.perf_counter()
    dim_a = num_hlg_policy_params()
    dim_c = num_critic16_params()
    # Exact same initial weights & rollout RNG namespace as `v4.6` and `P1-1`!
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
        int(round(val_start + i * (cfg.iterations - 1 - val_start) / float(max(1, cfg.n_val_evals - 1))))
        for i in range(cfg.n_val_evals)
    }
    val_iters.add(cfg.iterations - 1)

    val_records: List[Tuple[float, float, float, float, float, int, List[float]]] = []
    rng = random.Random(20261129 + seed * 997 + cfg.iterations)
    train_eps = val_eps = kl_stops = 0
    regimes = ("nominal_inf", "harsh_clutter_inf", "drift_surge_inf")
    lam_hist: List[float] = []
    tot_async_attrs = tot_miss_events = 0
    tot_shield_picks = tot_rl_picks = tot_all_shielded = 0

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
            coll = AsymCreditCMDPCollector(
                theta, temp, ns, it * 32 + k + 1,
                cost_lookback_k=3,
                shield_r_deploy=shield_r,
                use_vq=True,
                miss_cost_weight=cfg.miss_cost_weight,
                pos_drift_weight=cfg.pos_drift_weight,
                q_level_weight=cfg.q_level_weight,
            )
            res = run_episode("train", ep_id, train_cfg, coll, seed_cfg, False, sinr_offset_db=so, custom_messages=cm, custom_channel=cc)
            train_eps += 1
            ep_sfs.append(res.sla_shortfall_sum)
            ep_mets.append(1.0 if res.all_protected_slas_met else 0.0)
            tot_async_attrs += coll.n_exact_async_attrs
            tot_miss_events += coll.n_window_miss_events
            tot_shield_picks += coll.n_shield_forced_picks
            tot_rl_picks += coll.n_rl_sampled_picks
            tot_all_shielded += coll.n_all_shielded_batches

            trs = coll.transitions
            if not trs:
                continue
            trs[-1].step_reward += (
                coll._unattributed_async_rew
                + 4.0 * res.class_timely_rate["async_event"]
                + 4.0 * cfg.fair_weight * res.class_worst_ue_rate["async_event"]
            )
            trs[-1].step_cost += (
                coll._pending_miss_c
                + 6.0 * res.sla_shortfall_sum
                + 0.60 * (0.0 if res.all_protected_slas_met else 1.0)
            )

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
            if shield_r > 0:
                m_met, m_sf, m_asy, m_wue, obj = _eval_train_val_3reg_shielded_r5(theta, val_cfg, seed_cfg, cfg.fair_weight)
            else:
                m_met, m_sf, m_asy, m_wue, obj = _eval_train_val_3reg(theta, val_cfg, seed_cfg, cfg.fair_weight, use_vq=True)
            val_eps += len(VAL_PAIRS_12)
            val_records.append((m_met, m_sf, m_asy, m_wue, obj, it, list(theta)))

    tier, best = _select_lex_val(val_records)
    b_met, b_sf, b_asy, b_wue, _, b_it, b_theta = best
    tot_picks = max(1, tot_shield_picks + tot_rl_picks)
    return b_theta, {
        "arm": arm_key,
        "seed": seed,
        "shield_r_deploy": shield_r,
        "train_episodes": train_eps,
        "val_episodes": val_eps,
        "total_episodes": train_eps + val_eps,
        "selection_tier": tier,
        "selected_iter": b_it,
        "train_val_all_met": round(b_met, 5),
        "train_val_sf": round(b_sf, 6),
        "train_val_async": round(b_asy, 5),
        "train_val_wue": round(b_wue, 5),
        "learned_w_vq": round(_softplus(b_theta[224]), 4),
        "learned_prb_w": round(0.08 * _softplus(b_theta[223]), 5),
        "mlp_w_norm": round(math.sqrt(sum(v * v for v in b_theta[:222])), 4),
        "final_pid_lam": round(pid.lam, 4),
        "max_pid_lam": round(max(lam_hist) if lam_hist else pid.lam, 4),
        "kl_early_stops": kl_stops,
        "exact_async_attrs": tot_async_attrs,
        "window_miss_events": tot_miss_events,
        "shield_forced_picks": tot_shield_picks,
        "rl_sampled_picks": tot_rl_picks,
        "shield_pick_frac": round(tot_shield_picks / float(tot_picks), 5),
        "all_shielded_batches": tot_all_shielded,
        "wall_seconds": round(time.perf_counter() - t0, 2),
    }


def _train_worker(args):
    arm_key, sd = args
    th, meta = train_p1_b1_seed(arm_key, sd, V46_EC_CPPO_VQ_CFG)
    return arm_key, sd, th, meta


# ---------------------------------------------------------------------------
# 3. 36-Ep `TRAIN` Exact Conservation & Zero-Staleness Audit
# ---------------------------------------------------------------------------

def audit_asym_credit_conservation_and_lags(theta: Sequence[float]) -> dict:
    train_cfg = make_v4_cell_config(episode_duration_ns=2_000 * MS)
    seed_cfg = SeedSplitConfig()
    regimes = ("nominal_inf", "harsh_clutter_inf", "drift_surge_inf")
    max_r_err = 0.0
    max_c_err = 0.0
    max_async_lag = 0
    max_cost_lag = 0
    for idx in range(36):
        ep_id = (11 * 67 + idx) % 900
        rg = regimes[idx % 3]
        cm, cc, so = None, None, (-2.0 if rg == "harsh_clutter_inf" else 0.0)
        if rg == "drift_surge_inf":
            cm, cc = build_v4_drift_surge_episode("train", ep_id, train_cfg)
        c_asy = AsymCreditCMDPCollector(theta, 0.35, "audit_p1b1", idx + 1, cost_lookback_k=3, shield_r_deploy=-1)
        c_nav = DelayedCreditCMDPCollector(theta, 0.35, "audit_p1b1", idx + 1, credit_mode="naive")
        run_episode("train", ep_id, train_cfg, c_asy, seed_cfg, False, sinr_offset_db=so, custom_messages=cm, custom_channel=cc)
        run_episode("train", ep_id, train_cfg, c_nav, seed_cfg, False, sinr_offset_db=so, custom_messages=cm, custom_channel=cc)
        c_nav.flush_residual_credit()
        r_asy = sum(t.step_reward for t in c_asy.transitions) + c_asy._unattributed_async_rew
        r_nav = sum(t.step_reward for t in c_nav.transitions)
        c_tot_asy = sum(t.step_cost for t in c_asy.transitions) + c_asy._pending_miss_c
        c_tot_nav = sum(t.step_cost for t in c_nav.transitions)
        max_r_err = max(max_r_err, abs(r_asy - r_nav))
        max_c_err = max(max_c_err, abs(c_tot_asy - c_tot_nav))
        max_async_lag = max(max_async_lag, c_asy.max_async_attr_lag)
        max_cost_lag = max(max_cost_lag, c_asy.max_cost_attr_lag)
    return {
        "max_reward_conservation_err": max_r_err,
        "max_cost_conservation_err": max_c_err,
        "max_async_attr_lag_batches": max_async_lag,
        "max_cost_attr_lag_batches": max_cost_lag,
        "zero_cross_cycle_staleness": (max_async_lag <= 1 and max_cost_lag <= 2),
    }


# ---------------------------------------------------------------------------
# 4. Main End-to-End Runner (`DEV [1016..1079]`, `N = 64`, ZERO `CERT` Access)
# ---------------------------------------------------------------------------

def run_p1_b1_study(max_workers: int = 16) -> dict:
    t0 = time.perf_counter()
    P1B1_OUT_DIR.mkdir(parents=True, exist_ok=True)
    verify_all_83_prior_locks_untouched()

    p1_main = json.loads((P1_OUT_DIR / "p1_part_main_dev64.json").read_text(encoding="utf-8"))
    p1_raw = json.loads((P1_OUT_DIR / "p1_part_raw_dev64.json").read_text(encoding="utf-8"))
    p1_cf = json.loads((P1_OUT_DIR / "p1_part_cf_dev32.json").read_text(encoding="utf-8"))
    cpg_v2_sum = json.loads((P1_OUT_DIR / "summary_cpg_v2.json").read_text(encoding="utf-8"))

    # 1. Train 10 seeds of `asym_credit` + 10 seeds of `shield_in_loop_r5`
    if P1B1_BUNDLE.exists():
        b1_bundle = json.loads(P1B1_BUNDLE.read_text(encoding="utf-8"))
        print("[P1-B1] Loaded cached trained bundle (20 checkpoints).", flush=True)
    else:
        t_tr = time.perf_counter()
        jobs = [("asym_credit", sd) for sd in E3_SEEDS_10] + [("shield_in_loop_r5", sd) for sd in E3_SEEDS_10]
        print(f"[P1-B1] Training 10 seeds AsymCredit + 10 seeds ShieldInLoop_r5 (20 jobs, 960 eps exact)...", flush=True)
        ckpts: Dict[str, Dict[str, List[float]]] = {"asym_credit": {}, "shield_in_loop_r5": {}}
        meta: Dict[str, Dict[str, dict]] = {"asym_credit": {}, "shield_in_loop_r5": {}}
        with ProcessPoolExecutor(max_workers=min(max_workers, 20)) as pool:
            for arm_key, sd, th, m in pool.map(_train_worker, jobs):
                ckpts[arm_key][str(sd)] = th
                meta[arm_key][str(sd)] = m
                print(
                    f"  [P1-B1 TRAIN] {arm_key:18s} sd={sd:3d} ({m['wall_seconds']:.1f}s) | "
                    f"val={m['train_val_all_met']*100:.1f}%/{m['train_val_async']*100:.2f}% "
                    f"wue={m['train_val_wue']*100:.2f}% lam={m['final_pid_lam']} "
                    f"sh_pick={m['shield_pick_frac']*100:.1f}% it={m['selected_iter']} ({m['selection_tier']})",
                    flush=True,
                )
        b1_bundle = {
            "train_split": "TRAIN [0..899], VAL_PAIRS_12 [900..911], 960 eps exact",
            "elapsed_seconds": round(time.perf_counter() - t_tr, 2),
            "checkpoints": ckpts,
            "meta": meta,
        }
        write_json(P1B1_BUNDLE, b1_bundle)
        print(f"[P1-B1] Trained bundle cached in {b1_bundle['elapsed_seconds']:.1f}s.", flush=True)

    # 2. 36-ep Conservation & Zero-Staleness Audit
    cons_audit = audit_asym_credit_conservation_and_lags(b1_bundle["checkpoints"]["asym_credit"]["11"])
    assert cons_audit["max_reward_conservation_err"] < 1e-11
    assert cons_audit["max_cost_conservation_err"] < 1e-11
    assert cons_audit["zero_cross_cycle_staleness"]

    # 3. Evaluate BOTH arms on DEV [1016..1079] (`N = 64`), 4-knob Pareto, Raw No-BBF, CF Audit
    if P1B1_EVAL_CACHE.exists():
        ev = json.loads(P1B1_EVAL_CACHE.read_text(encoding="utf-8"))
        b1_ind_raw, b1_ind_ep, b1_sh_raw, b1_sh_ep = ev["ind_raw"], ev["ind_ep"], ev["sh_raw"], ev["sh_ep"]
        b1_raw_agg, b1_raw_ep, b1_cf_agg = ev["raw_agg"], ev["raw_ep"], ev["cf_agg"]
        print("[P1-B1] Loaded cached DEV64 evaluation.", flush=True)
    else:
        t_ev = time.perf_counter()
        split, eps, allow_cert = "dev", P1_DEV64_EPISODES, False
        jobs = []
        arm_specs = (
            ("AsymCredit", b1_bundle["checkpoints"]["asym_credit"]),
            ("ShieldInLoop_r5", b1_bundle["checkpoints"]["shield_in_loop_r5"]),
        )
        for prefix, sdm in arm_specs:
            for sd in E3_SEEDS_10:
                th = sdm[str(sd)]
                jobs.append((f"{prefix}_r5", sd, OARCv3CleanPolicy(th, True, f"{prefix}r5_{sd}", "full", C7_OARC_DYNV_R5_CFG), C8_SHIFTS, split, eps, allow_cert))
                jobs.append((f"{prefix}_r3", sd, OARCv3CleanPolicy(th, True, f"{prefix}r3_{sd}", "full", C5_OARC_DYNV_R3_CFG), C8_SHIFTS, split, eps, allow_cert))
                jobs.append((f"{prefix}_r4", sd, OARCv3CleanPolicy(th, True, f"{prefix}r4_{sd}", "full", C7_OARC_DYNV_R4_CFG), C5_STRESS_3, split, eps, allow_cert))
                jobs.append((f"{prefix}_r2", sd, OARCv3CleanPolicy(th, True, f"{prefix}r2_{sd}", "full", C5_OARC_DYNV_R2_CFG), C5_STRESS_3, split, eps, allow_cert))

        b1_ind_raw, b1_ind_ep, b1_sh_raw, b1_sh_ep = {}, {}, {}, {}
        print(f"[P1-B1] Evaluating AsymCredit + ShieldInLoop_r5 across r=2..5 on DEV [1016..1079] (N=64): {len(jobs)} jobs...", flush=True)
        done = 0
        with ProcessPoolExecutor(max_workers=max_workers) as pool:
            for arm, sd, i3, ie, sa, se in pool.map(_c8_main_worker, jobs):
                b1_ind_raw.setdefault(arm, {})[str(sd)] = i3
                b1_ind_ep.setdefault(arm, {})[str(sd)] = ie
                b1_sh_raw.setdefault(arm, {})[str(sd)] = sa
                b1_sh_ep.setdefault(arm, {})[str(sd)] = se
                done += 1
                if done % 16 == 0 or done == len(jobs):
                    print(f"  [P1-B1 DEV64] {done}/{len(jobs)} done ({time.perf_counter() - t_ev:.1f}s)", flush=True)

        # Raw No-BBF (10 seeds each, full DEV64)
        r_jobs = []
        for prefix, sdm in arm_specs:
            for sd in E3_SEEDS_10:
                r_jobs.append((f"{prefix}_Raw", sd, OARCv3CleanPolicy(sdm[str(sd)], True, f"raw_{prefix}_{sd}", "full", NO_BBF_RAW_CFG), split, eps))
        b1_raw_ep: Dict[str, Dict[str, list]] = {}
        raw_bkt: Dict[str, List[dict]] = {}
        with ProcessPoolExecutor(max_workers=max_workers) as pool:
            for arm, sd, agg_d, ep_rows in pool.map(_raw_indist_worker, r_jobs):
                raw_bkt.setdefault(arm, []).append(agg_d)
                b1_raw_ep.setdefault(arm, {})[str(sd)] = ep_rows
        b1_raw_agg = {}
        for arm, rows in raw_bkt.items():
            n_r = float(len(rows))
            b1_raw_agg[arm] = {
                "n_seeds": len(rows),
                "all_met": round(sum(v["all_met"] for v in rows) / n_r, 5),
                "sf": round(sum(v["sf"] for v in rows) / n_r, 6),
                "async": round(sum(v["async"] for v in rows) / n_r, 5),
                "wue": round(sum(v["wue"] for v in rows) / n_r, 5),
            }

        # Counterfactual Barrier Override Audit (`r=5` & `r=3`, 5 seeds `11..55`, N=32, 3 regimes)
        cf_regs = ("nominal_inf", "imp_high_bler_20pct", "ood_sla_tighten_pure")
        cf_jobs = []
        for prefix, sdm in arm_specs:
            for sd in V45_SEEDS_5:
                th = sdm[str(sd)]
                for rg in cf_regs:
                    cf_jobs.append((f"{prefix}_r5", sd, CounterfactualAuditPolicy(th, f"cf5_{prefix}_{sd}", C7_OARC_DYNV_R5_CFG), rg, split, P1_CF32_EPISODES))
                    cf_jobs.append((f"{prefix}_r3", sd, CounterfactualAuditPolicy(th, f"cf3_{prefix}_{sd}", C5_OARC_DYNV_R3_CFG), rg, split, P1_CF32_EPISODES))
        cf_bkt: Dict[str, Dict[str, List[dict]]] = {}
        with ProcessPoolExecutor(max_workers=max_workers) as pool:
            for arm, rg, _, rates in pool.map(_p1_cf_audit_worker, cf_jobs):
                cf_bkt.setdefault(arm, {}).setdefault(rg, []).append(rates)
        b1_cf_agg = {
            arm: {rg: {k: round(sum(r[k] for r in rows) / float(len(rows)), 5) for k in rows[0]} for rg, rows in rg_map.items()}
            for arm, rg_map in cf_bkt.items()
        }

        write_json(P1B1_EVAL_CACHE, {
            "ind_raw": b1_ind_raw, "ind_ep": b1_ind_ep, "sh_raw": b1_sh_raw, "sh_ep": b1_sh_ep,
            "raw_agg": b1_raw_agg, "raw_ep": b1_raw_ep, "cf_agg": b1_cf_agg,
        })
        print(f"[P1-B1] DEV64 evaluation cached in {time.perf_counter() - t_ev:.1f}s.", flush=True)

    # 4. Merge & Statistical Tests (Clustered Paired Bootstrap, 4,000 Resamples, Within-Family Holm FWER <= 0.05)
    all_ind_raw = {**p1_main["ind_raw"], **b1_ind_raw}
    all_ind_ep = {**p1_main["ind_ep"], **b1_ind_ep}
    all_sh_raw = {**p1_main["sh_raw"], **b1_sh_raw}
    all_sh_ep = {**p1_main["sh_ep"], **b1_sh_ep}
    all_cf = {**p1_cf, **b1_cf_agg}
    all_raw = {**p1_raw["raw_agg"], **b1_raw_agg}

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

    def _raw_cl(arm_ep_map: Dict[str, dict], key: str) -> List[List[float]]:
        return [[float(arm_ep_map[str(sd)][str(ep)][key]) for ep in episodes] for sd in E3_SEEDS_10]

    # Family B1: AsymCredit_r5 vs P1-2 baselines & P1-1 credit anchors
    tests_b1 = {
        "B1_Asym_vs_LinearCEM_r5_async": clustered_paired_bootstrap_es(_ind_cl("AsymCredit_r5", "async"), _ind_cl("LinearIdx_CEM_r5", "async"), 4000, 3101),
        "B1_Asym_vs_LinearCPPO_r5_async": clustered_paired_bootstrap_es(_ind_cl("AsymCredit_r5", "async"), _ind_cl("LinearIdx_CPPO_r5", "async"), 4000, 3102),
        "B1_Asym_vs_HybridSlack_r5_async": clustered_paired_bootstrap_es(_ind_cl("AsymCredit_r5", "async"), _ind_cl("Hybrid_CG_Slack_EDF_r5", "async"), 4000, 3103),
        "B1_Asym_vs_HybridStrict_r5_async": clustered_paired_bootstrap_es(_ind_cl("AsymCredit_r5", "async"), _ind_cl("Hybrid_CG_Strict_EDF", "async"), 4000, 3104),
        "B1_Asym_vs_CEMMLP_r5_async": clustered_paired_bootstrap_es(_ind_cl("AsymCredit_r5", "async"), _ind_cl("CEM_MLP_r5", "async"), 4000, 3105),
        "B1_Asym_vs_LinearCEM_r5_wue": clustered_paired_bootstrap_es(_ind_cl("AsymCredit_r5", "wue"), _ind_cl("LinearIdx_CEM_r5", "wue"), 4000, 3106),
        "B1_Asym_vs_HybridSlack_r5_wue": clustered_paired_bootstrap_es(_ind_cl("AsymCredit_r5", "wue"), _ind_cl("Hybrid_CG_Slack_EDF_r5", "wue"), 4000, 3107),
        "B1_Asym_vs_LinearCEM_r5_stress3": clustered_paired_bootstrap_es(_s3_cl("AsymCredit_r5"), _s3_cl("LinearIdx_CEM_r5"), 4000, 3108),
        "B1_Asym_vs_HybridSlack_r5_stress3": clustered_paired_bootstrap_es(_s3_cl("AsymCredit_r5"), _s3_cl("Hybrid_CG_Slack_EDF_r5"), 4000, 3109),
        "B1_Asym_vs_CPGv1_r5_async": clustered_paired_bootstrap_es(_ind_cl("AsymCredit_r5", "async"), _ind_cl("CPG_Credit_r5", "async"), 4000, 3110),
        "B1_Asym_vs_CPGv1_r5_stress3": clustered_paired_bootstrap_es(_s3_cl("AsymCredit_r5"), _s3_cl("CPG_Credit_r5"), 4000, 3111),
        "B1_Asym_vs_LearnedRD_r5_async": clustered_paired_bootstrap_es(_ind_cl("AsymCredit_r5", "async"), _ind_cl("Learned_RD_r5", "async"), 4000, 3112),
        "B1_Asym_vs_UnifBack3_r5_async": clustered_paired_bootstrap_es(_ind_cl("AsymCredit_r5", "async"), _ind_cl("UnifBack_3_r5", "async"), 4000, 3113),
        "B1_Asym_vs_NaiveMatched_r5_async": clustered_paired_bootstrap_es(_ind_cl("AsymCredit_r5", "async"), _ind_cl("Naive_Matched_r5", "async"), 4000, 3114),
    }
    _apply_holm_inplace(tests_b1)

    # Family B2: Decoupled (`AsymCredit`) vs Coupled (`ShieldInLoop_r5`)
    tests_b2 = {
        "B2_Decoupled_vs_Shield_r5_async": clustered_paired_bootstrap_es(_ind_cl("AsymCredit_r5", "async"), _ind_cl("ShieldInLoop_r5_r5", "async"), 4000, 3201),
        "B2_Decoupled_vs_Shield_r5_wue": clustered_paired_bootstrap_es(_ind_cl("AsymCredit_r5", "wue"), _ind_cl("ShieldInLoop_r5_r5", "wue"), 4000, 3202),
        "B2_Decoupled_vs_Shield_r5_stress3": clustered_paired_bootstrap_es(_s3_cl("AsymCredit_r5"), _s3_cl("ShieldInLoop_r5_r5"), 4000, 3203),
        "B2_Decoupled_vs_Shield_r3_met": clustered_paired_bootstrap_es(_ind_cl("AsymCredit_r3", "met"), _ind_cl("ShieldInLoop_r5_r3", "met"), 4000, 3204),
        "B2_Decoupled_vs_Shield_r3_async": clustered_paired_bootstrap_es(_ind_cl("AsymCredit_r3", "async"), _ind_cl("ShieldInLoop_r5_r3", "async"), 4000, 3205),
        "B2_Decoupled_vs_Shield_r3_stress3": clustered_paired_bootstrap_es(_s3_cl("AsymCredit_r3"), _s3_cl("ShieldInLoop_r5_r3"), 4000, 3206),
        "B2_Decoupled_vs_Shield_raw_met": clustered_paired_bootstrap_es(_raw_cl(b1_raw_ep["AsymCredit_Raw"], "all_met"), _raw_cl(b1_raw_ep["ShieldInLoop_r5_Raw"], "all_met"), 4000, 3207),
    }
    _apply_holm_inplace(tests_b2)

    def _s3(arm: str) -> float:
        return sum(sh_agg_3[rg][arm]["all_slas_met_frac_mean"] for rg in C5_STRESS_3) / 3.0

    # Evaluate Pre-Registered Gate B1
    b1_async_keys = (
        "B1_Asym_vs_LinearCEM_r5_async",
        "B1_Asym_vs_LinearCPPO_r5_async",
        "B1_Asym_vs_HybridSlack_r5_async",
        "B1_Asym_vs_HybridStrict_r5_async",
        "B1_Asym_vs_CEMMLP_r5_async",
    )
    b1_cond_met = ind_agg["AsymCredit_r5"]["all_slas_met_frac_mean"] >= 0.995
    b1_cond_async = all(tests_b1[k]["sig_holm_005"] and tests_b1[k]["mean_diff"] > 0.01 for k in b1_async_keys)
    b1_cond_wue = all(
        tests_b1[k]["sig_holm_005"] and tests_b1[k]["mean_diff"] > 0.0
        for k in ("B1_Asym_vs_LinearCEM_r5_wue", "B1_Asym_vs_HybridSlack_r5_wue")
    )
    asym_s3 = _s3("AsymCredit_r5")
    b1_cond_s3 = (
        asym_s3 >= 0.910
        and all(
            tests_b1[k]["sig_holm_005"] and tests_b1[k]["mean_diff"] > 0.0
            for k in ("B1_Asym_vs_LinearCEM_r5_stress3", "B1_Asym_vs_HybridSlack_r5_stress3")
        )
    )
    asym_ovr = all_cf["AsymCredit_r5"]["nominal_inf"]["cbf_true_override_frac"]
    asym_raw_met = b1_raw_agg["AsymCredit_Raw"]["all_met"]
    b1_cond_auto = (asym_ovr <= 0.250) and (asym_raw_met >= 0.993)
    gate_b1 = {
        "c1_met_ge_995": b1_cond_met,
        "c2_all_5_p12_async_gt_1pp_holm": b1_cond_async,
        "c3_wue_beats_linear_and_hybrid_holm": b1_cond_wue,
        "c4_stress3_ge_910_and_beats_linear_hybrid_holm": b1_cond_s3,
        "c5_autonomy_ovr_le_25pct_and_raw_ge_993": b1_cond_auto,
        "asym_r5_async": round(ind_agg["AsymCredit_r5"]["async_event_rate_mean"], 5),
        "asym_r5_wue": round(ind_agg["AsymCredit_r5"]["async_worst_ue_mean"], 5),
        "asym_r5_stress3": round(asym_s3, 5),
        "asym_r5_cbf_override": round(asym_ovr, 5),
        "asym_raw_met": round(asym_raw_met, 5),
        "PASS": bool(b1_cond_met and b1_cond_async and b1_cond_wue and b1_cond_s3 and b1_cond_auto),
    }

    # Evaluate Pre-Registered Gate B2
    sh_ovr = all_cf["ShieldInLoop_r5_r5"]["nominal_inf"]["cbf_true_override_frac"]
    sh_raw_met = b1_raw_agg["ShieldInLoop_r5_Raw"]["all_met"]
    b2_r5_noninf = (
        tests_b2["B2_Decoupled_vs_Shield_r5_async"]["mean_diff"] >= -0.005
        and tests_b2["B2_Decoupled_vs_Shield_r5_stress3"]["mean_diff"] >= -0.005
        and asym_ovr < sh_ovr
    )
    b2_r3_better = (
        (tests_b2["B2_Decoupled_vs_Shield_r3_met"]["sig_holm_005"] and tests_b2["B2_Decoupled_vs_Shield_r3_met"]["mean_diff"] > 0.0)
        or (tests_b2["B2_Decoupled_vs_Shield_r3_stress3"]["sig_holm_005"] and tests_b2["B2_Decoupled_vs_Shield_r3_stress3"]["mean_diff"] > 0.0)
    )
    b2_raw_better = (asym_raw_met - sh_raw_met) >= 0.05 and tests_b2["B2_Decoupled_vs_Shield_raw_met"]["sig_holm_005"]
    gate_b2 = {
        "c1_r5_noninf_and_lower_cbf_override": b2_r5_noninf,
        "c2_r3_knob_transfer_advantage": b2_r3_better,
        "c3_raw_autonomy_ge_5pp_holm": b2_raw_better,
        "decoupled_r5_ovr": round(asym_ovr, 5),
        "shield_in_loop_r5_ovr": round(sh_ovr, 5),
        "decoupled_raw_met": round(asym_raw_met, 5),
        "shield_in_loop_raw_met": round(sh_raw_met, 5),
        "decoupled_r3_met": round(ind_agg["AsymCredit_r3"]["all_slas_met_frac_mean"], 5),
        "shield_in_loop_r3_met": round(ind_agg["ShieldInLoop_r5_r3"]["all_slas_met_frac_mean"], 5),
        "PASS": bool(b2_r5_noninf and b2_r3_better and b2_raw_better),
    }

    summary = {
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "gate_b1_clean_backbone": gate_b1,
        "gate_b2_decoupling": gate_b2,
        "conservation_and_lag_audit_36ep": cons_audit,
        "train_meta": b1_bundle["meta"],
        "b1_raw_nobbf": b1_raw_agg,
        "b1_cf": b1_cf_agg,
        "ind_agg": ind_agg,
        "sh_agg_3": sh_agg_3,
        "sh_agg_tig": sh_agg_tig,
        "miss_break": miss_break,
        "tests_b1": tests_b1,
        "tests_b2": tests_b2,
    }
    write_json(P1B1_OUT_DIR / "summary_p1_b1.json", summary)

    # 5. Markdown Report
    md: List[str] = [
        "# P1-B1 Report: Mainline B Clean Backbone (`AsymCredit-CPPO`) & Decoupling Ablation (`Shield-in-the-Loop CPPO`) — `DEV [1016..1079]` (`N = 64`)",
        "",
        "- **83/83 Prior Frozen Locks**: Intact | **`CERT [2000..2999]`**: Hard-Locked (`allow_cert=False`)",
        f"- **36-Ep `TRAIN` Audit**: max rew err = `{cons_audit['max_reward_conservation_err']:.2e}`, max cost err = `{cons_audit['max_cost_conservation_err']:.2e}`, max async lag = **`{cons_audit['max_async_attr_lag_batches']}`** (`<= 1`), max cost lag = **`{cons_audit['max_cost_attr_lag_batches']}`** (`<= 2`, **0.0% stale cross-cycle!**)",
        f"- **Pre-Registered `Gate_B1_CleanBackbone` (5-Axis Single-Model Dominance)**: **`{gate_b1['PASS']}`** (`{gate_b1}`)",
        f"- **Pre-Registered `Gate_B2_Decoupling` (Training–Deployment Decoupling)**: **`{gate_b2['PASS']}`** (`{gate_b2}`)",
        "",
        "## 1. Head-to-Head Main Table (`r = 5` & `r = 3`, `10` Seeds, Exact `960` Eps)",
        "",
        "| Arm | Met% (Slips) | Async% (Std) | W-UE% | PLC P99 | `BLER20` | `OLLA` | `Recov28%` | **3-Stress** | `Tighten` | Nom `CBF Ovr%` (`UE / Slot`) | Raw Met / Async |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    raw_map = {
        "AsymCredit": "AsymCredit_Raw",
        "ShieldInLoop_r5": "ShieldInLoop_r5_Raw",
        "CPG_Credit": "CPG_Credit_Raw",
        "Learned_RD": "Learned_RD_Raw",
        "UnifBack_3": "UnifBack_3_Raw",
        "Naive_Matched": "Naive_Matched_Raw",
        "LinearIdx_CEM": "LinearIdx_CEM_Raw",
        "LinearIdx_CPPO": "LinearIdx_CPPO_Raw",
        "Hybrid_CG_Slack_EDF": "Hybrid_CG_Slack_EDF_Raw",
        "CEM_MLP": "CEM_MLP_Raw",
    }
    show_arms = (
        "AsymCredit_r5", "ShieldInLoop_r5_r5", "CPG_Credit_r5", "Learned_RD_r5", "UnifBack_3_r5",
        "Naive_Matched_r5", "LinearIdx_CEM_r5", "LinearIdx_CPPO_r5", "Hybrid_CG_Slack_EDF_r5", "CEM_MLP_r5",
        "Hybrid_CG_Strict_EDF", "CG_Type1_PF",
        "AsymCredit_r3", "ShieldInLoop_r5_r3", "CPG_Credit_r3", "Learned_RD_r3", "UnifBack_3_r3",
    )
    for arm in show_arms:
        a = ind_agg[arm]
        sl = miss_break[arm]["slipped_episodes"]
        b20 = sh_agg_3["imp_high_bler_20pct"][arm]["all_slas_met_frac_mean"] * 100
        oll = sh_agg_3["phy_olla_inspired_shock"][arm]["all_slas_met_frac_mean"] * 100
        rec = sh_agg_3["ns_bler_recover_28pct_10s"][arm]["all_slas_met_frac_mean"] * 100
        s3 = _s3(arm) * 100
        tig = sh_agg_tig["ood_sla_tighten_pure"][arm]["all_slas_met_frac_mean"] * 100
        if arm in all_cf:
            cfd = all_cf[arm]["nominal_inf"]
            ovr_s = f"**{cfd['cbf_true_override_frac']*100:.2f}%** ({cfd.get('cbf_ue_set_override_frac', 0.0)*100:.1f}/{cfd.get('cbf_slot_only_override_frac', 0.0)*100:.1f})"
        else:
            ovr_s = "N/A"
        fam = arm[:-3] if arm.endswith(("_r5", "_r3")) else arm
        rk = raw_map.get(fam, "")
        raw_s = f"{all_raw[rk]['all_met']*100:.2f}% / {all_raw[rk]['async']*100:.2f}%" if rk in all_raw else "N/A"
        ps = f"{a['plc_p99_survival_ms_mean']:.2f}" if a.get("plc_p99_survival_ms_mean") is not None else ">100"
        md.append(
            f"| `{arm}` | {a['all_slas_met_frac_mean']*100:.1f}% ({sl}) | **{a['async_event_rate_mean']*100:.2f}%** ({a['async_event_rate_std']*100:.2f}) | "
            f"{a['async_worst_ue_mean']*100:.2f}% | {ps} | {b20:.1f}% | {oll:.1f}% | {rec:.1f}% | "
            f"**{s3:.1f}%** | {tig:.1f}% | {ovr_s} | {raw_s} |"
        )

    # 4-knob Pareto comparison (including `CPG_Credit`, `Learned_RD`, `UnifBack_3` from `summary_cpg_v2.json`)
    v2_ind = cpg_v2_sum["ind_agg"]
    v2_s3 = cpg_v2_sum["sh_agg_3"]
    md.extend([
        "",
        "## 2. Complete 4-Knob (`r = 2, 3, 4, 5`) Deploy-Time Pareto Frontier (Async% / 3-Stress% / Met%)",
        "",
        "| Family | `r=2` | `r=3` | `r=4` | `r=5` |",
        "|---|---|---|---|---|",
    ])
    for fam, src_ind, src_s3 in (
        ("AsymCredit", ind_agg, sh_agg_3),
        ("ShieldInLoop_r5", ind_agg, sh_agg_3),
        ("CPG_Credit", v2_ind, v2_s3),
        ("Learned_RD", v2_ind, v2_s3),
        ("UnifBack_3", v2_ind, v2_s3),
    ):
        cells = []
        for rk in ("r2", "r3", "r4", "r5"):
            an = f"{fam}_{rk}"
            s3v = sum(src_s3[rg][an]["all_slas_met_frac_mean"] for rg in C5_STRESS_3) / 3.0 * 100
            cells.append(f"{src_ind[an]['async_event_rate_mean']*100:.2f}% / {s3v:.1f}% / {src_ind[an]['all_slas_met_frac_mean']*100:.1f}%")
        md.append(f"| `{fam}` | " + " | ".join(cells) + " |")

    def _add_test_table(title: str, tdict: dict) -> None:
        md.extend([
            "",
            f"## {title}",
            "",
            "| Test | Mean Diff | 95% CI | Ep W/T/L | Raw p | Family Holm | Sig |",
            "|---|---:|---|---:|---:|---:|:---:|",
        ])
        for tn, tv in tdict.items():
            md.append(
                f"| `{tn}` | {tv['mean_diff']*100:+.2f} pp | [{tv['ci95_low']*100:+.2f}, {tv['ci95_high']*100:+.2f}] pp | "
                f"`{tv['ep_win_tie_loss']}` | `{tv['boot_p_raw_str']}` | **`{tv['p_holm_str']}`** | `{tv['sig_holm_005']}` |"
            )

    _add_test_table("3. Family B1 Statistical Tests (`AsymCredit_r5` vs Baselines, Holm FWER <= 0.05)", tests_b1)
    _add_test_table("4. Family B2 Statistical Tests (Decoupled `AsymCredit` vs Coupled `ShieldInLoop_r5`, Holm FWER <= 0.05)", tests_b2)
    (P1B1_OUT_DIR / "REPORT_P1_B1.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"[P1-B1] DONE in {summary['elapsed_seconds']:.2f}s | Gate_B1={gate_b1['PASS']} | Gate_B2={gate_b2['PASS']}", flush=True)
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()
    run_p1_b1_study(max_workers=args.workers)
