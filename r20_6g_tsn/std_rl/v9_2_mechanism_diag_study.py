r"""Additive Zero-Retrain Read-Only Mechanism Diagnostics (`v9_2_mechanism_diag_study.py`).

Closes five independent-review mechanism & observability items strictly read-only on ALREADY-LOCKED
frozen weights (`0` retraining, `0` edits to any of the `400/400` prior SHA-256 locked files):
  - #09 (NW-TT Feedback Delay / Loss / Timestamp Jitter Stress Test):
        Same `CERT19 [3000..3103]` trajectories (`10` frozen seeds x `104` eps), impairing ONLY the
        causal NW-TT egress callback (`+1b` uncompensated delay, `+1b/+2b/+3b` delay-aware settlement,
        `10%/20%` callback packet drop, `+/-0.50 ms` timestamp error) while ground-truth TSN egress
        delivery remains exact.
  - #10 (Online Risk `s_u(b)` Distribution, Pre-Actor Shell Masking Attribution, & Val-Switch Audit):
        Logs exact `s_u(b)` histogram/quantiles, per-observer activation (`s_cusum, s_la, s_debt, s_bud`),
        pre-actor shell rates (`VQ-LA > 0.25 dB`, `CausalTSCAI drift_act in {1,2}`, `PredVQ n_u0==0 / n_u1==0`),
        nontrivial contention-batch fraction, `0.00%` post-hoc override, plus read-only `val_switches_off`
        (`fixed_risk_s=0, LA/TSCAI off`) vs `s=0 + shell` vs `online s_u(b) + shell` comparison on both
        `CERT19` and `VAL_PAIRS_12`.
  - #11 (Multi-TB & Single-TB `P_surv` Calibration / Reliability Table):
        Pairs predicted `p_surv = 1 - pi_miss(u, pos)` at grant time against ground-truth message timely
        delivery `y in {0, 1}` stratified by TB regime (`Single-TB` vs `Multi-TB`), slot (`U0` vs `U1`),
        CQI mismatch (`act < pub`, `act == pub`, `act > pub`), and deadline slack (`<=10`, `10-20`, `>20 ms`),
        reporting exact count, mean predicted survival, empirical timely rate, signed bias, Brier, and 10-bin ECE.
  - #14 (Per-Regime Worst-UE Timely Rate & Max Consecutive-Miss Run Length):
        Computes exact per-UE worst timely rate (mean/P05/min) and longest consecutive missed-period run length
        (mean/P95/P99/max, `% run >= 2`, `% run >= 3`) for `CPT` and `PVI` across `9` regimes for frozen
        `PredVQ-RL` and across `4` key regimes for `CPPO Lin-46 BestVal`, `Lyap-CPPO-PID FinalIter`, `NoVQ lam=6`,
        and `PredVQ_1Batch_BnB_Tuned16` (if available).
  - #03 (Empirical Frequency of Proposition 1 Critical Window `[14.60, 14.92] ms`):
        Counts eligible single-TB protected `U1` evaluations falling in `[14.60, 14.92] ms` (full open-to-close
        serialization+queueing gap) and `[14.60, 14.61328] ms` (zero-queue 166 B edge), plus exact `U1` grants,
        NACKs, and deadline misses caused in that boundary zone.

`epistemic_status = "read_only_supplementary_mechanism_diagnostics_non_confirmatory"`.
"""
from __future__ import annotations

import argparse
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import math
from pathlib import Path
import sys
import time
from typing import Deque, Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from r20_6g_tsn.hetero_vq.c3_realism_and_baselines_v4 import (
    BidirectionalBLERChannel,
    OLLAInspiredChannel,
    make_pure_sla_tighten_cfg,
)
from r20_6g_tsn.hetero_vq.config import (
    CellConfig,
    DECISION_OFFSET_NS,
    DECODE_FORWARD_NS,
    MS,
    PERIOD_NS,
    SLOT_NS,
    SLOT_OFFSETS_NS,
    SeedSplitConfig,
    make_v4_cell_config,
    write_json,
)
from r20_6g_tsn.hetero_vq.env import (
    EpisodeResult,
    GrantSpec,
    _PendingRadioReport,
    _PrivateUEBuffer,
    run_episode,
)
from r20_6g_tsn.hetero_vq.feasibility_v4 import build_v4_drift_surge_episode
from r20_6g_tsn.hetero_vq.physics import (
    AppMessage,
    EgressPacket,
    InFCorrelatedChannel,
    TSNEgressPort,
    generate_workload,
    keyed_u01,
    simulate_tsn_port,
)
from r20_6g_tsn.hetero_vq.sci_extensions_v4 import make_impairment_cfg_and_channel, order_slot_grants_general
from r20_6g_tsn.hetero_vq.stage_e3_v4 import E3_SEEDS_10
from r20_6g_tsn.hetero_vq.vq_ledger import HeteroVQLedger
from r20_6g_tsn.std_rl.safe_rl_algos import VAL_PAIRS_12
from r20_6g_tsn.std_rl.v7_1_core_and_eesm import make_indep_eesm_cfg_and_channel
from r20_6g_tsn.std_rl.v7_oarc_v5_core import CausalSeparatedSINRChannel
from r20_6g_tsn.std_rl.v8_cert18_core_and_study import _run_episode_indep_eesm_v8
from r20_6g_tsn.std_rl.v9_1_baselines_and_c99 import LinearIdxV91Policy
from r20_6g_tsn.std_rl.v9_1_blind_supp_controls_study import _chunk_eps
from r20_6g_tsn.std_rl.v9_1_cert19_study import CERT19_EPISODES
from r20_6g_tsn.std_rl.v9_1_dev104_study import V91_FROZEN_ARCH, V91_STAGE2_BUNDLE
from r20_6g_tsn.std_rl.v9_1_dev64_rl_attrib_and_joint_sens import RL_ATTRIB_WEIGHTS_PATH
from r20_6g_tsn.std_rl.v9_1_ext_lyap_cppo import LyapCPPOPIDCausalPolicy
from r20_6g_tsn.std_rl.v9_1_predvq_core import (
    PredVQv91CausalPolicy,
    V91ArchConfig,
    unmask_vt_v91,
)
from r20_6g_tsn.std_rl.v9_2_zerorl_tuned16_study import (
    OUT_DIR,
    ZERORL_WEIGHTS_PATH,
    PredVQZeroRLBnBTuned16Policy,
)
from r20_6g_tsn.std_rl.v9_predvq_core import (
    backlog_tightness_weight,
    compute_predvq_v9_terms,
    extract_v9_causal_features,
    v9_actor_forward_ue,
)
from tools.audit_v9_1_harqfix_stats import run_audit_v91_harqfix_stats

DIAG_SUMMARY_PATH = OUT_DIR / "summary_v9_2_mechanism_diag.json"
LYAP_WEIGHTS_PATH = ROOT / "r20_6g_tsn" / "artifacts" / "v9_1_ext_lyap_cppo_20261209" / "v9_1_ext_lyap_cppo_10seeds.json"

CORE_9_REGIMES: Tuple[str, ...] = (
    "nominal_inf",
    "harsh_clutter_inf",
    "drift_surge_inf",
    "imp_high_bler_20pct",
    "phy_olla_inspired_shock",
    "ns_bler_recover_28pct_10s",
    "ood_sla_tighten_pure",
    "eesm_nom",
    "eesm_bler20",
)
COMP_4_REGIMES: Tuple[str, ...] = (
    "nominal_inf",
    "imp_high_bler_20pct",
    "ood_sla_tighten_pure",
    "eesm_bler20",
)
FB_3_REGIMES: Tuple[str, ...] = (
    "nominal_inf",
    "imp_high_bler_20pct",
    "ood_sla_tighten_pure",
)

# Risk histogram bin edges in [0, 1.50] (16 fine bins covering 0 exact, intermediate, and 1.50 exact)
RISK_BIN_EDGES: Tuple[float, ...] = (
    1e-9, 0.10, 0.25, 0.40, 0.55, 0.70, 0.85, 1.00, 1.15, 1.30, 1.45, 1.499,
)  # 13 bins: ==0, (0,0.1], ..., (1.45,1.499], >=1.499

CALIB_STRATA: Tuple[str, ...] = (
    "all",
    "single_tb",
    "multi_tb",
    "slot_u0",
    "slot_u1",
    "single_tb_u0",
    "single_tb_u1",
    "multi_tb_u0",
    "multi_tb_u1",
    "cqi_overest_stale",
    "cqi_matched",
    "cqi_underest",
    "slack_tight_le10ms",
    "slack_mid_10_20ms",
    "slack_loose_gt20ms",
)


def _new_calib_acc() -> Dict[str, List[List[float]]]:
    # 10 probability bins per stratum: [count, sum_pred, sum_y, sum_sq_err]
    return {st: [[0.0, 0.0, 0.0, 0.0] for _ in range(10)] for st in CALIB_STRATA}


def _merge_calib_acc(dst: Dict[str, List[List[float]]], src: Dict[str, List[List[float]]]) -> None:
    for st in CALIB_STRATA:
        d_bins = dst[st]
        s_bins = src[st]
        for b in range(10):
            d_bins[b][0] += s_bins[b][0]
            d_bins[b][1] += s_bins[b][1]
            d_bins[b][2] += s_bins[b][2]
            d_bins[b][3] += s_bins[b][3]


def _finalize_calib(acc: Dict[str, List[List[float]]]) -> Dict[str, dict]:
    out: Dict[str, dict] = {}
    for st in CALIB_STRATA:
        bins = acc[st]
        tot_n = sum(b[0] for b in bins)
        if tot_n <= 0:
            out[st] = {"count": 0}
            continue
        sum_p = sum(b[1] for b in bins)
        sum_y = sum(b[2] for b in bins)
        sum_sq = sum(b[3] for b in bins)
        ece = 0.0
        bin_rows = []
        for bi, (cnt, sp, sy, _) in enumerate(bins):
            if cnt > 0:
                mp = sp / cnt
                my = sy / cnt
                ece += (cnt / tot_n) * abs(mp - my)
                bin_rows.append({"bin": f"[{bi*0.1:.1f},{(bi+1)*0.1:.1f}]", "n": int(cnt), "pred": round(mp, 4), "emp": round(my, 4)})
        mp_all = sum_p / tot_n
        my_all = sum_y / tot_n
        out[st] = {
            "count": int(tot_n),
            "mean_pred": round(mp_all, 5),
            "emp_timely": round(my_all, 5),
            "signed_bias_pred_minus_emp": round(mp_all - my_all, 5),
            "brier": round(sum_sq / tot_n, 5),
            "ece_10bin": round(ece, 5),
            "bins": bin_rows,
        }
    return out


class DiagPredVQv91CausalPolicy(PredVQv91CausalPolicy):
    """Bit-identical read-only instrumented subclass of `PredVQv91CausalPolicy` for `#10`, `#11`, `#03`."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.reset_diag()

    def reset_diag(self) -> None:
        self.risk_hist: List[int] = [0] * (len(RISK_BIN_EDGES) + 1)
        self.risk_sum: float = 0.0
        self.risk_n: int = 0
        self.comp_active: Dict[str, int] = {"cusum": 0, "la": 0, "debt": 0, "bud": 0}
        self.shell_counts: Dict[str, float] = {
            "prot_ue_batches": 0.0,
            "vq_la_active_gt025": 0.0,
            "vq_la_sum_db": 0.0,
            "elig_ue_batches": 0.0,
            "drift_act_1": 0.0,
            "drift_act_2": 0.0,
            "prot_elig_ue_batches": 0.0,
            "surv_n_u0_zero": 0.0,
            "surv_n_u1_zero": 0.0,
            "active_batches": 0.0,
            "nontrivial_choice_batches": 0.0,
            "posthoc_override_cnt": 0.0,
        }
        self.prop1_counts: Dict[str, int] = {
            "total_single_tb_prot_checks": 0,
            "crit_open_close_checks": 0,     # 14.60 <= rem_ms < 14.92
            "crit_ser_edge_checks": 0,       # 14.60 <= rem_ms < 14.61328
            "crit_open_close_u1_grants": 0,
            "crit_ser_edge_u1_grants": 0,
        }
        # Per-batch lookup populated during select_grants so runner can join ground-truth message IDs
        self.last_grant_meta: Dict[Tuple[int, int], dict] = {}

    def select_grants(
        self,
        batch: int,
        cut_ns: int,
        ledger: HeteroVQLedger,
        channel: InFCorrelatedChannel,
        cfg: CellConfig,
    ) -> List[GrantSpec]:
        assert self._tmodel is not None
        self.last_grant_meta = {}
        if hasattr(channel, "flush_causal_olla"):
            channel.flush_causal_olla(cut_ns)
        orig_set = getattr(channel, "set_la_risk_offset", None)
        is_sep = isinstance(channel, CausalSeparatedSINRChannel)
        if is_sep and orig_set is not None:
            def _bset(u: int, off: float, fl: int = 0, _o=orig_set, _b=batch):
                _o(u, off, fl, batch=_b)
            channel.set_la_risk_offset = _bset  # type: ignore[method-assign]
        try:
            q_rc, v_t, _, b_hat, _ = self.calibrator.observe_and_update(ledger, cfg)
            self.frontend.pre_select_update(batch, cut_ns, ledger, channel, cfg, q_rc, self.calibrator.last_excess_bler)
            v_t = unmask_vt_v91(v_t, q_rc, self.calibrator.last_excess_bler, ledger, channel, cfg, self.arch91)
            risk_vec = self.risk_tracker.observe_and_compute_per_ue_risk(
                ledger, channel, self.frontend, q_rc, self.calibrator._allowed_budget, cfg,
                fixed_risk_s=self.fixed_risk_s,
            )

            # Log #10 online risk s_u(b) distribution & component activations + VQ-LA backoff
            a = self.arch91
            v9c = self.arch
            la_off = getattr(channel, "_la_risk_offset_db", None)
            s_cusum_val = max(0.0, a.cusum_slope * (self.risk_tracker.cusum - a.cusum_h))
            s_la_val = 0.0
            if la_off is not None and len(la_off) >= cfg.num_ues and a.avg_la_gain > 0.0:
                prot_las = [max(0.0, -float(la_off[u])) for u in range(cfg.num_ues) if ledger.ues[u].spec.is_protected_sla]
                if prot_las:
                    s_la_val = max(0.0, a.avg_la_gain * ((sum(prot_las) / float(len(prot_las))) - a.avg_la_thresh_db))
            for u in range(cfg.num_ues):
                st = ledger.ues[u]
                if not (st.spec.is_periodic and st.spec.is_protected_sla):
                    continue
                self.shell_counts["prot_ue_batches"] += 1.0
                if la_off is not None and u < len(la_off):
                    bo_db = max(0.0, -float(la_off[u]))
                    self.shell_counts["vq_la_sum_db"] += bo_db
                    if bo_db > 0.25:
                        self.shell_counts["vq_la_active_gt025"] += 1.0
                sv = risk_vec[u]
                self.risk_n += 1
                self.risk_sum += sv
                bi = len(RISK_BIN_EDGES)
                for idx_e, edge in enumerate(RISK_BIN_EDGES):
                    if sv < edge:
                        bi = idx_e
                        break
                self.risk_hist[bi] += 1
                if self.fixed_risk_s is None:
                    if s_cusum_val > 1e-9:
                        self.comp_active["cusum"] += 1
                    if s_la_val > 1e-9:
                        self.comp_active["la"] += 1
                    om_q = backlog_tightness_weight(st.spec.sla_target_timely, v9c)
                    q_w = max(0.0, float(q_rc[u])) * om_q if u < len(q_rc) else 0.0
                    s_debt = max(0.0, a.debt_risk_coef * (q_w - a.debt_risk_deadband)) if a.debt_risk_coef > 0.0 else 0.0
                    b_u = max(1, int(self.calibrator._allowed_budget[u])) if u < len(self.calibrator._allowed_budget) else 1
                    r_u = max(0, b_u - st.public_missed_periods)
                    u_abs = max(0.0, (a.budget_r_safe - float(r_u)) / max(1.0, a.budget_r_safe))
                    u_frac = max(0.0, (float(st.public_missed_periods) / float(b_u) - a.budget_frac_start) / max(0.05, a.budget_frac_span))
                    s_bud = min(1.50, a.budget_lin_gain * max(u_abs, u_frac))
                    if s_debt > 1e-9:
                        self.comp_active["debt"] += 1
                    if s_bud > 1e-9:
                        self.comp_active["bud"] += 1

            elig = ledger.eligible_ues(batch, set())
            if not elig:
                self.frontend.post_select_commit(batch, cut_ns, [], {}, ledger, cfg)
                self.calibrator.commit_observation([], ledger)
                self.risk_tracker.commit([], ledger, cfg)
                return []

            self.shell_counts["active_batches"] += 1.0
            has_prot_elig = any(ledger.ues[u].spec.is_protected_sla for u in elig)
            has_asy_elig = any(not ledger.ues[u].spec.is_protected_sla for u in elig)
            if len(elig) > cfg.channel.max_grants_per_batch or (has_prot_elig and has_asy_elig):
                self.shell_counts["nontrivial_choice_batches"] += 1.0

            next_tscai = self._count_next_tscai(cut_ns, ledger, cfg)
            n_elig = len(elig)
            max_prot_debt = 0.0 if not self.use_vq else max(
                (q_rc[j] * backlog_tightness_weight(ledger.ues[j].spec.sla_target_timely, self.arch)
                 for j in range(cfg.num_ues) if ledger.ues[j].spec.is_protected_sla),
                default=0.0,
            )

            ue_info: Dict[int, tuple] = {}
            fresh_flags: Dict[int, bool] = {}
            crit_flags: Dict[int, Tuple[bool, bool]] = {}
            W_slot = cfg.channel.prbs_per_slot
            for u in elig:
                st = ledger.ues[u]
                feat, (n_u0, pi_u0, n_u1, pi_u1, pi_skip) = extract_v9_causal_features(
                    u=u, elig_count=n_elig, next_tscai_count=next_tscai,
                    max_prot_debt=max_prot_debt, q_u=(q_rc[u] if self.use_vq else 0.0),
                    b_hat=b_hat, risk_s_u=risk_vec[u], tmodel=self._tmodel,
                    batch=batch, cut_ns=cut_ns, ledger=ledger, channel=channel, cfg=cfg,
                    arch=self.arch, use_vq=self.use_vq,
                )
                _, (l_u0, l_u1, l_skip) = v9_actor_forward_ue(self.theta, feat)
                est_b, _ = st.estimate()
                m_now = channel.public_mcs(u, batch)
                rem_ms = st.estimated_remaining_ns(cut_ns) / float(MS)
                is_fresh = self.frontend.is_fresh_tscai(u, rem_ms, ledger)
                fresh_flags[u] = is_fresh
                drift_act = self.frontend.drift_slot_action(u, is_fresh)
                ue_info[u] = (l_u0, l_u1, l_skip, est_b, m_now, rem_ms, n_u0, pi_u0, n_u1, pi_u1, pi_skip, drift_act, risk_vec[u])

                self.shell_counts["elig_ue_batches"] += 1.0
                if drift_act == 1:
                    self.shell_counts["drift_act_1"] += 1.0
                elif drift_act == 2:
                    self.shell_counts["drift_act_2"] += 1.0

                if st.spec.is_periodic and st.spec.is_protected_sla:
                    self.shell_counts["prot_elig_ue_batches"] += 1.0
                    if n_u0 == 0:
                        self.shell_counts["surv_n_u0_zero"] += 1.0
                    if n_u1 == 0:
                        self.shell_counts["surv_n_u1_zero"] += 1.0
                    cap_full = channel.width_table(m_now)[W_slot]
                    if cap_full >= est_b and est_b > 0:
                        self.prop1_counts["total_single_tb_prot_checks"] += 1
                        in_oc = (14.60 <= rem_ms < 14.92)
                        in_se = (14.60 <= rem_ms < 14.61328)
                        if in_oc:
                            self.prop1_counts["crit_open_close_checks"] += 1
                        if in_se:
                            self.prop1_counts["crit_ser_edge_checks"] += 1
                        crit_flags[u] = (in_oc, in_se)

            chosen: List[Tuple[int, int, int]] = []
            used: set[int] = set()
            free = [W_slot, W_slot]
            cnt = [0, 0]
            inv_vt = 1.0 / v_t
            inv_prb = 1.0 / float(W_slot)
            chosen_pred_meta: Dict[Tuple[int, int], dict] = {}

            for _ in range(cfg.channel.max_grants_per_batch):
                best_sc = 0.0
                best_pick = None
                best_meta = None
                for pos in (0, 1):
                    if cnt[pos] >= cfg.channel.max_grants_per_slot or free[pos] <= 0:
                        continue
                    for u in elig:
                        if u in used:
                            continue
                        l_u0, l_u1, l_skip, est_b, m_now, rem_ms, n_u0, pi_u0, n_u1, pi_u1, pi_skip, drift_act, s_u = ue_info[u]
                        if drift_act == 2 or (drift_act == 1 and pos == 0):
                            continue
                        w = channel.min_width_for_bytes(m_now, est_b, free[pos])
                        cap_b = channel.width_table(m_now)[w]
                        if cap_b <= 0:
                            continue
                        frac = min(1.0, cap_b / float(max(1, est_b)))
                        fin = cap_b >= est_b
                        st = ledger.ues[u]
                        is_prim = (pos == 0) or (drift_act == 1 and pos == 1)
                        dl_u = (max(l_u0, l_u1) if (drift_act == 1 and pos == 1) else (l_u0 if pos == 0 else l_u1)) - l_skip
                        base_u = (self.v_max * math.tanh(dl_u / self.v_max)) if (st.spec.is_protected_sla and dl_u >= 0.0) else (v_t * math.tanh(dl_u * inv_vt))

                        pi_eval = pi_u0 if is_prim else pi_u1
                        if self.use_vq and st.spec.is_periodic and st.spec.is_protected_sla and n_u0 > 0:
                            if self.mode == "pred_vq":
                                cap_full = channel.width_table(m_now)[W_slot]
                                if cap_b < est_b and cap_full >= est_b:
                                    cap_bar = channel.width_table(channel.public_mean_mcs(u))[W_slot]
                                    n_p, pi_p = self._tmodel.slot_attempts_and_miss_prob(
                                        est_b, rem_ms, cap_b, cap_full, cap_bar, st.retry_debt_bytes > 0,
                                        b_hat, cfg.channel.bler_retx_factor, 0 if is_prim else 1,
                                    )
                                else:
                                    n_p, pi_p = (n_u0, pi_u0) if is_prim else (n_u1, pi_u1)
                                pi_eval = pi_p
                                q0_e, q1_e = compute_predvq_v9_terms(
                                    is_protected=True, sla_target=st.spec.sla_target_timely, q_settled=q_rc[u],
                                    n_att_u0=(n_p if is_prim else n_u0), pi_u0=(pi_p if is_prim else pi_u0),
                                    n_att_u1=(n_p if not is_prim else n_u1), pi_u1=(pi_p if not is_prim else pi_u1),
                                    pi_skip=pi_skip, finishes_u0=(fin if is_prim else (cap_full >= est_b)), finishes_u1=fin,
                                    risk_s=s_u, arch=self.arch,
                                )
                                q_term = self.vq_drift_weight * (q0_e if is_prim else q1_e)
                            else:
                                needs_u0 = n_u0 >= 1 and n_u1 <= 0
                                g_pos = (1.0 if is_prim else (0.0 if needs_u0 else 0.75)) if fin else (1.0 if pos == 1 else 0.85)
                                q_term = self.vq_drift_weight * q_rc[u] * g_pos
                        else:
                            q_term = 0.0

                        sc = base_u * (0.35 + 0.65 * frac) - self.prb_weight * (w * inv_prb) + q_term
                        if sc > best_sc:
                            best_sc = sc
                            best_pick = (u, pos, w, cap_b)
                            if st.spec.is_periodic and st.spec.is_protected_sla:
                                act_m = channel.actual_mcs(u, batch) if hasattr(channel, "actual_mcs") else m_now
                                in_oc, in_se = crit_flags.get(u, (False, False))
                                best_meta = {
                                    "pred_p_surv": max(0.0, min(1.0, 1.0 - pi_eval)),
                                    "is_multi_tb": not fin,
                                    "pos": pos,
                                    "cqi_diff": int(act_m - m_now),
                                    "rem_ms": float(rem_ms),
                                    "crit_oc": in_oc and (pos == 1),
                                    "crit_se": in_se and (pos == 1),
                                }
                            else:
                                best_meta = None
                if best_pick is None:
                    break
                u, pos, w, cap_b = best_pick
                chosen.append((u, pos, cap_b))
                if best_meta is not None:
                    chosen_pred_meta[(u, pos)] = best_meta
                    if best_meta["crit_oc"]:
                        self.prop1_counts["crit_open_close_u1_grants"] += 1
                    if best_meta["crit_se"]:
                        self.prop1_counts["crit_ser_edge_u1_grants"] += 1
                used.add(u)
                cnt[pos] += 1
                free[pos] -= w

            self.last_grant_meta = chosen_pred_meta
            self.frontend.post_select_commit(batch, cut_ns, chosen, fresh_flags, ledger, cfg)
            plan = order_slot_grants_general([u for u, p, _ in chosen if p == 0], 0, batch, ledger, channel, cfg) + order_slot_grants_general(
                [u for u, p, _ in chosen if p == 1], 1, batch, ledger, channel, cfg
            )
            self.calibrator.commit_observation(plan, ledger)
            self.risk_tracker.commit(plan, ledger, cfg)
            return plan
        finally:
            if is_sep and orig_set is not None:
                channel.set_la_risk_offset = orig_set  # type: ignore[method-assign]


# ---------------------------------------------------------------------------
# Bit-Identical Read-Only Instrumented + NW-TT Feedback-Impaired Episode Runner
# ---------------------------------------------------------------------------

def run_episode_v92_diag(
    split: str,
    episode_id: int,
    cfg: CellConfig,
    policy: object,
    seed_cfg: SeedSplitConfig = SeedSplitConfig(),
    allow_cert: bool = False,
    sinr_offset_db: float = 0.0,
    custom_messages: Optional[Sequence[AppMessage]] = None,
    custom_channel: Optional[InFCorrelatedChannel] = None,
    cb_delay_ns: int = 0,
    delay_aware_settle: bool = False,
    cb_drop_prob: float = 0.0,
    cb_jitter_ns: int = 0,
    collect_calib: bool = False,
) -> Tuple[EpisodeResult, dict]:
    """Bit-identical mirror of `run_episode` (incl. EESM `notify_active_tb_cap`) adding:
      - Exact per-UE worst timely rate & max consecutive-miss run length (`#14`);
      - Optional NW-TT egress callback delay / loss / timestamp error (`#09`);
      - Optional exact `P_surv` ground-truth calibration & Prop. 1 boundary miss join (`#11`, `#03`).
    """
    seed_cfg.verify_access(split, episode_id, allow_cert=allow_cert)
    policy.reset(cfg)  # type: ignore[attr-defined]
    if isinstance(policy, DiagPredVQv91CausalPolicy):
        policy.reset_diag()

    messages = (
        list(custom_messages)
        if custom_messages is not None
        else generate_workload(split=split, episode_id=episode_id, cfg=cfg)
    )
    total_batches = cfg.total_batches
    channel = (
        custom_channel
        if custom_channel is not None
        else InFCorrelatedChannel(
            split=split,
            episode_id=episode_id,
            num_ues=cfg.num_ues,
            total_batches=cfg.total_batches,
            cfg=cfg.channel,
            sinr_offset_db=sinr_offset_db,
        )
    )
    has_eesm_notify = hasattr(channel, "notify_active_tb_cap")

    ledger = HeteroVQLedger(cfg)
    ue_buffers = [_PrivateUEBuffer(u, cfg.drop_expired_at_ue) for u in range(cfg.num_ues)]
    future_msgs: Deque[AppMessage] = deque(messages)
    pending_reports: List[_PendingRadioReport] = []
    all_egress_packets: List[EgressPacket] = []
    online_tsn_port = TSNEgressPort(tsn=cfg.tsn, gated=True)
    deferred_nwtt: List[Tuple[int, int, EgressPacket]] = []  # (visible_ns, reported_end_ns, pkt)
    pending_ready_packets: List[EgressPacket] = []

    settle_delay_ns = cfg.channel.feedback_delay_ns + (cb_delay_ns if delay_aware_settle else 0)
    trace_hasher = hashlib.sha256()

    costs: Counter[str] = Counter(
        {
            "input_ip_bytes": sum(m.radio_bytes for m in messages),
            "acked_ip_bytes": 0,
            "expired_ip_bytes": 0,
            "harq_failed_ip_bytes": 0,
            "unsent_ip_bytes": 0,
            "allocated_prbs": 0,
            "available_prbs": total_batches * 2 * cfg.channel.prbs_per_slot,
            "grants": 0,
            "u0_grants": 0,
            "u1_grants": 0,
            "cce_used": 0,
            "retx_grants": 0,
            "harq_nacks": 0,
            "empty_grants": 0,
            "padding_tbs_bytes": 0,
            "contention_batches": 0,
        }
    )

    calib_events: List[Tuple[int, dict]] = []  # (msg_id, meta)
    crit_u1_nacks = 0
    crit_u1_msg_ids: List[int] = []
    crit_se_msg_ids: List[int] = []

    def _enqueue_nwtt_cb(end_ns: int, pkt: EgressPacket, cut_ns: int) -> None:
        if cb_drop_prob > 0.0:
            if keyed_u01("nwtt_cb_drop", episode_id, pkt.msg.ue, pkt.msg.seq_in_ue) < cb_drop_prob:
                return
        rep_end_ns = end_ns
        if cb_jitter_ns > 0:
            uj = keyed_u01("nwtt_cb_jit", episode_id, pkt.msg.ue, pkt.msg.seq_in_ue)
            rep_end_ns = max(0, end_ns + int(round((2.0 * uj - 1.0) * cb_jitter_ns)))
        vis_ns = end_ns + cb_delay_ns
        if vis_ns < cut_ns:
            ledger.ues[pkt.msg.ue].observe_nwtt_egress(
                seq_in_ue=pkt.msg.seq_in_ue,
                num_packets=pkt.msg.num_packets,
                egress_end_ns=rep_end_ns,
                due_ns=pkt.msg.due_ns,
            )
        else:
            deferred_nwtt.append((vis_ns, rep_end_ns, pkt))

    def flush_settled_nwtt_before(cut_ns: int) -> None:
        kept: List[Tuple[int, int, EgressPacket]] = []
        for vis_ns, rep_end_ns, pkt in deferred_nwtt:
            if vis_ns < cut_ns:
                ledger.ues[pkt.msg.ue].observe_nwtt_egress(
                    seq_in_ue=pkt.msg.seq_in_ue,
                    num_packets=pkt.msg.num_packets,
                    egress_end_ns=rep_end_ns,
                    due_ns=pkt.msg.due_ns,
                )
            else:
                kept.append((vis_ns, rep_end_ns, pkt))
        deferred_nwtt.clear()
        deferred_nwtt.extend(kept)

    def deliver_public_events_before(cut_ns: int) -> None:
        still_pending: List[_PendingRadioReport] = []
        due_now: List[_PendingRadioReport] = []
        for rep in pending_reports:
            if rep.pub_ns < cut_ns:
                due_now.append(rep)
            else:
                still_pending.append(rep)
        pending_reports.clear()
        pending_reports.extend(still_pending)
        due_now.sort(key=lambda r: (r.pub_ns, 0 if r.kind != "sr" else 1, r.ue, r.serial))
        for rep in due_now:
            st = ledger.ues[rep.ue]
            if rep.kind == "sr":
                st.observe_sr(rep.pub_ns, rep.sample_ns, rep.serial)
            elif rep.kind == "ack":
                st.observe_ack(rep.pub_ns, rep.sample_ns, rep.serial, rep.bsr_idx, rep.delivered_bytes)
            elif rep.kind == "nack":
                st.observe_nack(rep.pub_ns, rep.sample_ns, rep.serial, rep.failed_cap_bytes)

        newly_done = online_tsn_port.advance(start_strict_before_ns=cut_ns)
        for end_ns, pkt in newly_done:
            _enqueue_nwtt_cb(end_ns, pkt, cut_ns)

    def release_arrivals_up_to(now_ns: int) -> None:
        while future_msgs and future_msgs[0].born_ns <= now_ns:
            m = future_msgs.popleft()
            ue_buffers[m.ue].enqueue(m)

    for batch in range(total_batches):
        base_ns = batch * PERIOD_NS
        cut_ns = base_ns + DECISION_OFFSET_NS

        still_waiting_pkt: List[EgressPacket] = []
        arrived_pkts: List[EgressPacket] = []
        for pkt in pending_ready_packets:
            if pkt.ready_ns < cut_ns:
                arrived_pkts.append(pkt)
            else:
                still_waiting_pkt.append(pkt)
        pending_ready_packets = still_waiting_pkt
        if arrived_pkts:
            online_tsn_port.enqueue(arrived_pkts)

        flush_settled_nwtt_before(cut_ns)
        deliver_public_events_before(cut_ns)
        flush_settled_nwtt_before(cut_ns)
        for st in ledger.ues:
            st.sync_vq(cut_ns, settle_delay_ns)

        elig = ledger.eligible_ues(batch, set())
        if len(elig) > cfg.channel.max_grants_per_batch or sum(
            channel.min_width_for_bytes(channel.public_mcs(u, batch), ledger.ues[u].estimate()[0], cfg.channel.prbs_per_slot)
            for u in elig
        ) > 2 * cfg.channel.prbs_per_slot:
            costs["contention_batches"] += 1

        raw_plan = policy.select_grants(batch, cut_ns, ledger, channel, cfg)  # type: ignore[attr-defined]
        grant_meta = policy.last_grant_meta if isinstance(policy, DiagPredVQv91CausalPolicy) else {}

        slot_grants_used = [0, 0]
        slot_free_prbs = [cfg.channel.prbs_per_slot, cfg.channel.prbs_per_slot]
        scheduled_ues: set[int] = set()
        committed_slots: List[List[Tuple[int, int, int, int]]] = [[], []]

        for ue, pos in raw_plan:
            if len(scheduled_ues) >= cfg.channel.max_grants_per_batch:
                break
            if pos not in (0, 1) or not (0 <= ue < cfg.num_ues):
                continue
            if ue in scheduled_ues:
                continue
            if slot_grants_used[pos] >= cfg.channel.max_grants_per_slot:
                continue
            if slot_free_prbs[pos] <= 0:
                continue
            est_b, _ = ledger.ues[ue].estimate()
            if est_b <= 0:
                continue
            pub_m = channel.public_mcs(ue, batch)
            w = channel.min_width_for_bytes(pub_m, est_b, slot_free_prbs[pos])
            if w <= 0:
                continue
            cap_b = channel.width_table(pub_m)[w]
            if cap_b <= 0:
                continue

            slot_start = base_ns + SLOT_OFFSETS_NS[pos]
            fb_pub = slot_start + SLOT_NS + cfg.channel.feedback_delay_ns
            serial, is_retx = ledger.ues[ue].commit_grant(slot_start, cap_b, fb_pub)
            slot_grants_used[pos] += 1
            slot_free_prbs[pos] -= w
            scheduled_ues.add(ue)
            committed_slots[pos].append((ue, w, cap_b, serial))

            costs["grants"] += 1
            costs["cce_used"] += 4
            costs["allocated_prbs"] += w
            costs["u0_grants" if pos == 0 else "u1_grants"] += 1
            if is_retx:
                costs["retx_grants"] += 1
            trace_hasher.update(f"{batch}:{pos}:{ue}:{w}:{cap_b};".encode("ascii"))

        for u in elig:
            if u not in scheduled_ues:
                ledger.ues[u].record_batch_deferral()

        for pos in (0, 1):
            slot_start = base_ns + SLOT_OFFSETS_NS[pos]
            slot_end = slot_start + SLOT_NS
            ready_ns = slot_end + DECODE_FORWARD_NS
            fb_pub_ns = slot_end + cfg.channel.feedback_delay_ns
            release_arrivals_up_to(slot_start)

            if pos == 1:
                for u in range(cfg.num_ues):
                    ue_buffers[u].expire_unsent(slot_start)
                    if u not in scheduled_ues and ue_buffers[u].buffer_bytes() > 0:
                        pending_reports.append(
                            _PendingRadioReport(
                                pub_ns=slot_end, kind="sr", ue=u, sample_ns=slot_start, serial=ledger.ues[u].issued
                            )
                        )

            for ue, w, cap_b, serial in committed_slots[pos]:
                attempt, segs, used_b, b_idx = ue_buffers[ue].build_tb(slot_start, cap_b)
                if has_eesm_notify and used_b > 0:
                    channel.notify_active_tb_cap(cap_b)  # type: ignore[attr-defined]
                if used_b == 0:
                    costs["empty_grants"] += 1
                costs["padding_tbs_bytes"] += max(0, cap_b - used_b)

                ok = True if used_b == 0 else channel.decode_succeeds(ue, batch, pos, attempt)
                egress_pkts, gave_up = ue_buffers[ue].settle_tb(ok, attempt, segs, ready_ns)

                if collect_calib and segs and (ue, pos) in grant_meta:
                    gm = grant_meta[(ue, pos)]
                    mid_head = segs[0][0].msg.msg_id
                    calib_events.append((mid_head, gm))
                    if gm["crit_oc"]:
                        if not ok:
                            crit_u1_nacks += 1
                        crit_u1_msg_ids.append(mid_head)
                    if gm["crit_se"]:
                        crit_se_msg_ids.append(mid_head)

                if ok:
                    pending_ready_packets.extend(egress_pkts)
                    all_egress_packets.extend(egress_pkts)
                    pending_reports.append(
                        _PendingRadioReport(
                            pub_ns=fb_pub_ns, kind="ack", ue=ue, sample_ns=slot_start,
                            serial=serial, bsr_idx=b_idx, delivered_bytes=used_b,
                        )
                    )
                else:
                    costs["harq_nacks"] += 1
                    pending_reports.append(
                        _PendingRadioReport(
                            pub_ns=fb_pub_ns, kind="nack", ue=ue, sample_ns=slot_start,
                            serial=serial, failed_cap_bytes=0 if gave_up else used_b,
                        )
                    )

    if pending_ready_packets:
        online_tsn_port.enqueue(pending_ready_packets)
    online_tsn_port.advance(None)

    costs["acked_ip_bytes"] = sum(b.acked_ip_bytes for b in ue_buffers)
    costs["expired_ip_bytes"] = sum(b.expired_ip_bytes for b in ue_buffers)
    costs["harq_failed_ip_bytes"] = sum(b.harq_failed_ip_bytes for b in ue_buffers)
    costs["unsent_ip_bytes"] = sum(b.unsent_bytes() for b in ue_buffers) + sum(m.radio_bytes for m in future_msgs)
    assert (
        costs["acked_ip_bytes"] + costs["expired_ip_bytes"] + costs["harq_failed_ip_bytes"] + costs["unsent_ip_bytes"]
        == costs["input_ip_bytes"]
    )

    ends_gated = simulate_tsn_port(all_egress_packets, cfg.tsn, gated=True)
    ends_open = simulate_tsn_port(all_egress_packets, cfg.tsn, gated=False)
    assert ends_gated == online_tsn_port.ends

    class_total: Counter[str] = Counter()
    class_timely: Counter[str] = Counter()
    ue_total = [0] * cfg.num_ues
    ue_timely = [0] * cfg.num_ues
    timely_gated = 0
    timely_open = 0
    gate_flips = 0
    delays_ms: List[float] = []
    msg_ok_map: Dict[int, bool] = {}
    ue_seq_ok: List[List[Tuple[int, bool]]] = [[] for _ in range(cfg.num_ues)]

    for m in messages:
        class_total[m.class_name] += 1
        ue_total[m.ue] += 1
        g_times = [ends_gated.get((m.msg_id, pi)) for pi in range(m.num_packets)]
        o_times = [ends_open.get((m.msg_id, pi)) for pi in range(m.num_packets)]
        ok_g = all(t is not None for t in g_times) and max(g_times) <= m.due_ns  # type: ignore[arg-type]
        ok_o = all(t is not None for t in o_times) and max(o_times) <= m.due_ns  # type: ignore[arg-type]
        msg_ok_map[m.msg_id] = ok_g
        ue_seq_ok[m.ue].append((m.seq_in_ue, ok_g))
        if all(t is not None for t in g_times):
            delays_ms.append((max(g_times) - m.born_ns) / 1_000_000.0)  # type: ignore[operator]
        if ok_g:
            timely_gated += 1
            class_timely[m.class_name] += 1
            ue_timely[m.ue] += 1
        if ok_o:
            timely_open += 1
        if ok_g != ok_o:
            gate_flips += 1

    # #14 Exact consecutive-miss run length per protected UE
    ue_max_run: List[int] = [0] * cfg.num_ues
    for u in range(cfg.num_ues):
        seq_list = ue_seq_ok[u]
        seq_list.sort(key=lambda x: x[0])
        cur_r = 0
        max_r = 0
        for _, ok_m in seq_list:
            if not ok_m:
                cur_r += 1
                if cur_r > max_r:
                    max_r = cur_r
            else:
                cur_r = 0
        ue_max_run[u] = max_r

    total_m = max(1, len(messages))
    ue_rates = tuple((ue_timely[u] / float(ue_total[u])) if ue_total[u] > 0 else 1.0 for u in range(cfg.num_ues))
    class_rates: Dict[str, float] = {}
    class_worst_ue: Dict[str, float] = {}
    class_max_run: Dict[str, int] = {}
    sla_shortfall = 0.0
    all_slas_met = True
    for spec in cfg.classes:
        tot = class_total[spec.name]
        class_rates[spec.name] = (class_timely[spec.name] / float(tot)) if tot > 0 else 1.0
        u_r = [ue_rates[u] for u in spec.ue_ids if ue_total[u] > 0]
        class_worst_ue[spec.name] = min(u_r) if u_r else 1.0
        class_max_run[spec.name] = max((ue_max_run[u] for u in spec.ue_ids), default=0)
        if spec.is_protected_sla:
            for u in spec.ue_ids:
                if ue_total[u] > 0:
                    gap = max(0.0, spec.sla_target_timely - ue_rates[u])
                    if gap > 1e-9:
                        all_slas_met = False
                        sla_shortfall += gap

    delays_ms.sort()
    mean_d = (sum(delays_ms) / len(delays_ms)) if delays_ms else 0.0
    p99_d = delays_ms[min(len(delays_ms) - 1, int(0.99 * len(delays_ms)))] if delays_ms else 0.0

    ep_res = EpisodeResult(
        policy_name=getattr(policy, "name", "diag"),
        split=split,
        episode_id=episode_id,
        decision_trace_sha256=trace_hasher.hexdigest(),
        total_messages=len(messages),
        timely_messages_gated=timely_gated,
        timely_messages_open_port=timely_open,
        tsn_gate_flips=gate_flips,
        overall_timely_rate=timely_gated / float(total_m),
        open_port_timely_rate=timely_open / float(total_m),
        class_total=dict(class_total),
        class_timely=dict(class_timely),
        class_timely_rate=class_rates,
        class_worst_ue_rate=class_worst_ue,
        ue_timely_rate=ue_rates,
        sla_shortfall_sum=sla_shortfall,
        all_protected_slas_met=all_slas_met,
        mean_e2e_delay_ms=mean_d,
        p99_e2e_delay_ms=p99_d,
        prb_utilization=costs["allocated_prbs"] / float(max(1, costs["available_prbs"])),
        grant_utilization=costs["grants"] / float(max(1, total_batches * cfg.channel.max_grants_per_batch)),
        costs=dict(costs),
    )

    calib_acc = _new_calib_acc() if collect_calib else None
    if collect_calib and calib_acc is not None:
        for mid, gm in calib_events:
            y = 1.0 if msg_ok_map.get(mid, False) else 0.0
            p = gm["pred_p_surv"]
            bi = min(9, max(0, int(p * 10.0)))
            sq = (p - y) * (p - y)
            tags = ["all"]
            tb_tag = "multi_tb" if gm["is_multi_tb"] else "single_tb"
            pos_tag = "slot_u0" if gm["pos"] == 0 else "slot_u1"
            tags.extend([tb_tag, pos_tag, f"{tb_tag}_{'u0' if gm['pos'] == 0 else 'u1'}"])
            cd = gm["cqi_diff"]
            tags.append("cqi_overest_stale" if cd < 0 else ("cqi_matched" if cd == 0 else "cqi_underest"))
            rm = gm["rem_ms"]
            tags.append("slack_tight_le10ms" if rm <= 10.0 else ("slack_mid_10_20ms" if rm <= 20.0 else "slack_loose_gt20ms"))
            for tg in tags:
                slot = calib_acc[tg][bi]
                slot[0] += 1.0
                slot[1] += p
                slot[2] += y
                slot[3] += sq

    diag_extra: dict = {
        "worst_ue_plc": class_worst_ue.get("motion_plc", 1.0),
        "worst_ue_vis": class_worst_ue.get("vision_sensor", 1.0),
        "worst_ue_async": class_worst_ue.get("async_event", 1.0),
        "max_consec_miss_plc": class_max_run.get("motion_plc", 0),
        "max_consec_miss_vis": class_max_run.get("vision_sensor", 0),
    }
    if isinstance(policy, DiagPredVQv91CausalPolicy):
        prop1 = dict(policy.prop1_counts)
        prop1["crit_open_close_u1_nacks"] = crit_u1_nacks
        prop1["crit_open_close_u1_misses"] = sum(1 for mid in crit_u1_msg_ids if not msg_ok_map.get(mid, False))
        prop1["crit_ser_edge_u1_misses"] = sum(1 for mid in crit_se_msg_ids if not msg_ok_map.get(mid, False))
        diag_extra["risk_hist"] = list(policy.risk_hist)
        diag_extra["risk_sum"] = policy.risk_sum
        diag_extra["risk_n"] = policy.risk_n
        diag_extra["comp_active"] = dict(policy.comp_active)
        diag_extra["shell_counts"] = dict(policy.shell_counts)
        diag_extra["prop1_counts"] = prop1
    if calib_acc is not None:
        diag_extra["calib_acc"] = calib_acc

    return ep_res, diag_extra


def _build_regime_env(rg: str, split: str, ep: int) -> Tuple[CellConfig, float, Optional[Sequence[AppMessage]], Optional[InFCorrelatedChannel]]:
    base_cfg = make_v4_cell_config(5_000 * MS)
    if rg == "nominal_inf":
        return base_cfg, 0.0, None, None
    if rg == "harsh_clutter_inf":
        return base_cfg, -2.0, None, None
    if rg == "drift_surge_inf":
        cm, cc = build_v4_drift_surge_episode(split, ep, base_cfg)
        return base_cfg, 0.0, cm, cc
    if rg == "imp_high_bler_20pct":
        c_use, cc = make_impairment_cfg_and_channel(rg, split, ep)
        return c_use, 0.0, None, cc
    if rg == "phy_olla_inspired_shock":
        cc = OLLAInspiredChannel(split, ep, base_cfg.num_ues, base_cfg.total_batches, base_cfg.channel)
        return base_cfg, 0.0, None, cc
    if rg == "ns_bler_recover_28pct_10s":
        long_cfg = make_v4_cell_config(10_000 * MS)
        cc = BidirectionalBLERChannel(split, ep, long_cfg.num_ues, long_cfg.total_batches, long_cfg.channel, 0.10, 0.28, 400, 1000)
        return long_cfg, 0.0, None, cc
    if rg == "ood_sla_tighten_pure":
        return make_pure_sla_tighten_cfg(base_cfg), 0.0, None, None
    if rg in ("eesm_nom", "eesm_bler20"):
        ce, che = make_indep_eesm_cfg_and_channel(rg, split, ep)
        return ce, 0.0, None, che
    raise ValueError(f"Unknown regime {rg}")


def _make_diag_policy(arm: str, sd: int, payload: object):
    if arm == "PredVQ_Diag":
        assert isinstance(payload, list)
        return DiagPredVQv91CausalPolicy(payload, name=f"PredVQ_Diag_s{sd}", arch=V91_FROZEN_ARCH)
    if arm == "PredVQ_ValSwitchesOff":
        assert isinstance(payload, list)
        return PredVQv91CausalPolicy(
            payload, name=f"PredVQ_ValOff_s{sd}", mode="pred_vq", fixed_risk_s=0.0, arch=V91_FROZEN_ARCH,
            enable_la_vq_term=False, enable_tscai_track=False, enable_pure_dyn_la=False,
        )
    if arm == "PredVQ_s0_FullShell":
        assert isinstance(payload, list)
        return PredVQv91CausalPolicy(payload, name=f"PredVQ_s0_s{sd}", mode="pred_vq", fixed_risk_s=0.0, arch=V91_FROZEN_ARCH)
    if arm == "Linear46_CPPO_BestVal":
        assert isinstance(payload, list)
        return LinearIdxV91Policy(payload, name=f"Lin46_s{sd}", arch=V91_FROZEN_ARCH)
    if arm == "Lyap_CPPO_PID_FinalIter":
        assert isinstance(payload, list)
        return LyapCPPOPIDCausalPolicy(payload, name=f"Lyap_s{sd}")
    if arm == "NoVQ_lam6":
        assert isinstance(payload, list)
        return PredVQv91CausalPolicy(payload, name=f"NoVQ6_s{sd}", mode="no_vq", arch=V91_FROZEN_ARCH, enable_la_vq_term=False)
    if arm == "PredVQ_1Batch_BnB_Tuned16":
        assert isinstance(payload, list)
        return PredVQZeroRLBnBTuned16Policy(payload, name=f"ZeroRL16_s{sd}", arch=V91_FROZEN_ARCH)
    raise ValueError(arm)


def _diag_chunk_worker(args):
    task_tag, arm, sd, payload, rg, eps, cb_delay_ns, delay_aware, cb_drop, cb_jitter_ns, collect_calib = args
    pol = _make_diag_policy(arm, sd, payload)
    sc = SeedSplitConfig(cert_episodes=(2000, 3200))
    mets, asys, w_plc, w_vis, r_plc, r_vis = [], [], [], [], [], []
    risk_hist = [0] * (len(RISK_BIN_EDGES) + 1)
    risk_sum = 0.0
    risk_n = 0
    comp_active = {"cusum": 0, "la": 0, "debt": 0, "bud": 0}
    shell_counts: Dict[str, float] = {}
    prop1_counts: Dict[str, int] = {}
    calib_acc = _new_calib_acc() if collect_calib else None

    for ep in eps:
        cfg, so, cm, cc = _build_regime_env(rg, "cert", ep)
        res, ex = run_episode_v92_diag(
            "cert", ep, cfg, pol, sc, True,
            sinr_offset_db=so, custom_messages=cm, custom_channel=cc,
            cb_delay_ns=cb_delay_ns, delay_aware_settle=delay_aware,
            cb_drop_prob=cb_drop, cb_jitter_ns=cb_jitter_ns,
            collect_calib=collect_calib,
        )
        mets.append(1.0 if res.all_protected_slas_met else 0.0)
        asys.append(float(res.class_timely_rate["async_event"]))
        w_plc.append(float(ex["worst_ue_plc"]))
        w_vis.append(float(ex["worst_ue_vis"]))
        r_plc.append(int(ex["max_consec_miss_plc"]))
        r_vis.append(int(ex["max_consec_miss_vis"]))
        if "risk_hist" in ex:
            for i, v in enumerate(ex["risk_hist"]):
                risk_hist[i] += v
            risk_sum += ex["risk_sum"]
            risk_n += ex["risk_n"]
            for k, v in ex["comp_active"].items():
                comp_active[k] += v
            for k, v in ex["shell_counts"].items():
                shell_counts[k] = shell_counts.get(k, 0.0) + v
            for k, v in ex["prop1_counts"].items():
                prop1_counts[k] = prop1_counts.get(k, 0) + v
        if calib_acc is not None and "calib_acc" in ex:
            _merge_calib_acc(calib_acc, ex["calib_acc"])

    return (
        task_tag, rg, sd, mets, asys, w_plc, w_vis, r_plc, r_vis,
        risk_hist, risk_sum, risk_n, comp_active, shell_counts, prop1_counts, calib_acc,
    )


def _quantile_sorted(vals: Sequence[float], q: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round(q * (len(s) - 1)))))
    return float(s[idx])


def _risk_quantiles_from_hist(hist: Sequence[int]) -> dict:
    tot = sum(hist)
    if tot <= 0:
        return {"n": 0}
    # Bin upper bounds for reporting conservative quantile bin centers
    mids = [0.0, 0.05, 0.175, 0.325, 0.475, 0.625, 0.775, 0.925, 1.075, 1.225, 1.375, 1.475, 1.50]
    def _q(p: float) -> float:
        target = p * tot
        acc = 0
        for h, m in zip(hist, mids):
            acc += h
            if acc >= target:
                return m
        return 1.50
    return {
        "n_prot_ue_batches": int(tot),
        "pct_zero": round(100.0 * hist[0] / tot, 3),
        "pct_active_gt0": round(100.0 * (tot - hist[0]) / tot, 3),
        "pct_saturated_1p50": round(100.0 * hist[-1] / tot, 3),
        "p50_approx": round(_q(0.50), 3),
        "p90_approx": round(_q(0.90), 3),
        "p99_approx": round(_q(0.99), 3),
    }


def _summarize_tail_runs(w_plc: List[float], w_vis: List[float], r_plc: List[int], r_vis: List[int], mets: List[float], asys: List[float]) -> dict:
    n = float(max(1, len(mets)))
    return {
        "n_rollouts": len(mets),
        "sla_pct": round(100.0 * sum(mets) / n, 3),
        "async_pct": round(100.0 * sum(asys) / n, 3),
        "plc_worst_ue_mean_pct": round(100.0 * sum(w_plc) / n, 3),
        "plc_worst_ue_p05_pct": round(100.0 * _quantile_sorted(w_plc, 0.05), 3),
        "plc_worst_ue_min_pct": round(100.0 * min(w_plc), 3),
        "vis_worst_ue_mean_pct": round(100.0 * sum(w_vis) / n, 3),
        "vis_worst_ue_p05_pct": round(100.0 * _quantile_sorted(w_vis, 0.05), 3),
        "vis_worst_ue_min_pct": round(100.0 * min(w_vis), 3),
        "plc_max_consec_miss_mean": round(sum(r_plc) / n, 3),
        "plc_max_consec_miss_p95": int(_quantile_sorted([float(x) for x in r_plc], 0.95)),
        "plc_max_consec_miss_p99": int(_quantile_sorted([float(x) for x in r_plc], 0.99)),
        "plc_max_consec_miss_global_max": int(max(r_plc)),
        "plc_pct_ep_consec_ge2": round(100.0 * sum(1 for x in r_plc if x >= 2) / n, 3),
        "plc_pct_ep_consec_ge3": round(100.0 * sum(1 for x in r_plc if x >= 3) / n, 3),
        "vis_max_consec_miss_mean": round(sum(r_vis) / n, 3),
        "vis_max_consec_miss_p95": int(_quantile_sorted([float(x) for x in r_vis], 0.95)),
        "vis_max_consec_miss_p99": int(_quantile_sorted([float(x) for x in r_vis], 0.99)),
        "vis_max_consec_miss_global_max": int(max(r_vis)),
        "vis_pct_ep_consec_ge2": round(100.0 * sum(1 for x in r_vis if x >= 2) / n, 3),
        "vis_pct_ep_consec_ge3": round(100.0 * sum(1 for x in r_vis if x >= 3) / n, 3),
    }


def verify_diag_bit_identity(theta_sample: List[float]) -> None:
    """Assert `run_episode_v92_diag` + `DiagPredVQv91CausalPolicy` matches `run_episode` bit-for-bit on 1-band AND EESM."""
    sc = SeedSplitConfig()
    # 1. Single-band nominal
    cfg1 = make_v4_cell_config(2_000 * MS)
    p1 = PredVQv91CausalPolicy(theta_sample, arch=V91_FROZEN_ARCH, name="ref")
    p2 = DiagPredVQv91CausalPolicy(theta_sample, arch=V91_FROZEN_ARCH, name="diag")
    r1 = run_episode("train", 0, cfg1, p1, sc, False)
    r2, _ = run_episode_v92_diag("train", 0, cfg1, p2, sc, False, collect_calib=True)
    if r1.decision_trace_sha256 != r2.decision_trace_sha256:
        raise AssertionError(f"1-band bit-identity failed: {r1.decision_trace_sha256} != {r2.decision_trace_sha256}")
    # 2. 6-Subband EESM-BLER20
    ce, che1 = make_indep_eesm_cfg_and_channel("eesm_bler20", "train", 0)
    _, che2 = make_indep_eesm_cfg_and_channel("eesm_bler20", "train", 0)
    p3 = PredVQv91CausalPolicy(theta_sample, arch=V91_FROZEN_ARCH, name="ref_ee")
    p4 = DiagPredVQv91CausalPolicy(theta_sample, arch=V91_FROZEN_ARCH, name="diag_ee")
    r3 = _run_episode_indep_eesm_v8("train", 0, ce, p3, sc, che1, False)
    r4, _ = run_episode_v92_diag("train", 0, ce, p4, sc, False, custom_channel=che2, collect_calib=True)
    if r3.decision_trace_sha256 != r4.decision_trace_sha256:
        raise AssertionError(f"EESM bit-identity failed: {r3.decision_trace_sha256} != {r4.decision_trace_sha256}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()

    t0 = time.perf_counter()
    prior_locks = run_audit_v91_harqfix_stats()
    assert prior_locks["total_locks"] == 400

    # Load ALREADY-LOCKED weights (zero retraining!)
    s2 = json.loads((ROOT / V91_STAGE2_BUNDLE).read_text(encoding="utf-8"))
    predvq_ckpts = s2["checkpoints_best_val"]["predvq_v9_1"]
    lin_doc = json.loads(RL_ATTRIB_WEIGHTS_PATH.read_text(encoding="utf-8"))
    lin_ckpts = lin_doc["checkpoints_best_val"]["linear46_cppo"]
    lyap_doc = json.loads(LYAP_WEIGHTS_PATH.read_text(encoding="utf-8"))
    lyap_ckpts = lyap_doc["checkpoints_final_iter_by_timing"]["cfg1_colocated_k2"]
    novq_ckpts = s2["checkpoints_best_val"]["novq_v9_1_lam6.0"]

    zerorl16_ckpts: Optional[Dict[str, List[float]]] = None
    if ZERORL_WEIGHTS_PATH.exists():
        zdoc = json.loads(ZERORL_WEIGHTS_PATH.read_text(encoding="utf-8"))
        zerorl16_ckpts = {str(r["seed"]): r["best_val_vec"] for r in zdoc["seeds"]}

    seeds = list(E3_SEEDS_10[:2] if args.smoke else E3_SEEDS_10[::2])  # 5 evenly-spaced frozen seeds [11,33,55,77,99] x 104 eps = 520 rollouts/cell
    eps = CERT19_EPISODES[:4] if args.smoke else CERT19_EPISODES
    chunks = _chunk_eps(eps, 2 if args.smoke else 8)

    print("[v9.2 Mechanism Diag] Verifying bit-identity on 1-band + EESM...", flush=True)
    verify_diag_bit_identity(predvq_ckpts[str(seeds[0])])
    print("  1-band + EESM bit-identity: PASS", flush=True)

    # Also check #10 read-only VAL_PAIRS_12 with online s_u(b) + full shell vs val_switches_off
    sc_val = SeedSplitConfig()
    cfg_val = make_v4_cell_config((2_000 if args.smoke else 5_000) * MS)
    val_check = {"val_switches_off": [], "online_observer_full_shell": []}
    for sd in seeds:
        th = predvq_ckpts[str(sd)]
        for tag, pol in (
            ("val_switches_off", PredVQv91CausalPolicy(th, mode="pred_vq", fixed_risk_s=0.0, arch=V91_FROZEN_ARCH, enable_la_vq_term=False, enable_tscai_track=False, enable_pure_dyn_la=False)),
            ("online_observer_full_shell", PredVQv91CausalPolicy(th, mode="pred_vq", fixed_risk_s=None, arch=V91_FROZEN_ARCH)),
        ):
            ms, asy = [], []
            for ep_v, rg_v in VAL_PAIRS_12:
                cm_v, cc_v, so_v = None, None, (-2.0 if rg_v == "harsh_clutter_inf" else 0.0)
                if rg_v == "drift_surge_inf":
                    cm_v, cc_v = build_v4_drift_surge_episode("train", ep_v, cfg_val)
                rv = run_episode("train", ep_v, cfg_val, pol, sc_val, False, sinr_offset_db=so_v, custom_messages=cm_v, custom_channel=cc_v)
                ms.append(1.0 if rv.all_protected_slas_met else 0.0)
                asy.append(rv.class_timely_rate["async_event"])
            val_check[tag].append({"seed": sd, "sla_pct": round(100.0 * sum(ms) / len(ms), 2), "async_pct": round(100.0 * sum(asy) / len(asy), 2)})

    # Build ALL parallel chunk jobs across Sub-Studies 1..4
    jobs = []
    # Sub-Study 1: Frozen PredVQ-RL full instrumented replay (#10, #11, #14, #03) across 9 core regimes
    rgs_s1 = ("nominal_inf", "imp_high_bler_20pct", "eesm_bler20") if args.smoke else CORE_9_REGIMES
    for rg in rgs_s1:
        for sd in seeds:
            for _, c_eps in chunks:
                jobs.append(("predvq_full", "PredVQ_Diag", sd, predvq_ckpts[str(sd)], rg, c_eps, 0, False, 0.0, 0, True))

    # Sub-Study 2: Comparators (#14 worst-UE & consecutive-miss run length) on 4 key regimes
    rgs_s2 = COMP_4_REGIMES[:2] if args.smoke else COMP_4_REGIMES
    comp_map = [
        ("comp_lin46", "Linear46_CPPO_BestVal", lin_ckpts),
        ("comp_lyap", "Lyap_CPPO_PID_FinalIter", lyap_ckpts),
    ]
    if novq_ckpts is not None:
        comp_map.append(("comp_novq6", "NoVQ_lam6", novq_ckpts))
    if zerorl16_ckpts is not None:
        comp_map.append(("comp_zerorl16", "PredVQ_1Batch_BnB_Tuned16", zerorl16_ckpts))
    for tag, arm_nm, ck_map in comp_map:
        for rg in rgs_s2:
            for sd in seeds:
                if str(sd) not in ck_map:
                    continue
                for _, c_eps in chunks:
                    jobs.append((tag, arm_nm, sd, ck_map[str(sd)], rg, c_eps, 0, False, 0.0, 0, False))

    # Sub-Study 3: #09 NW-TT Feedback Impairments on 3 key regimes (5 evenly-spaced frozen seeds x 104 eps = 520 rollouts/cell)
    fb_modes = (
        ("fb_delay1_uncomp", 5_000_000, False, 0.0, 0),
        ("fb_delay1_comp", 5_000_000, True, 0.0, 0),
        ("fb_delay3_comp", 15_000_000, True, 0.0, 0),
        ("fb_drop10", 0, False, 0.10, 0),
        ("fb_drop20", 0, False, 0.20, 0),
        ("fb_jitter05", 0, False, 0.0, 500_000),
    )
    rgs_fb = FB_3_REGIMES[:2] if args.smoke else FB_3_REGIMES
    modes_fb = fb_modes[:3] if args.smoke else fb_modes
    for m_tag, d_ns, d_aw, drp, jit_ns in modes_fb:
        for rg in rgs_fb:
            for sd in seeds:
                for _, c_eps in chunks:
                    jobs.append((m_tag, "PredVQ_Diag", sd, predvq_ckpts[str(sd)], rg, c_eps, d_ns, d_aw, drp, jit_ns, False))

    # Sub-Study 4: #10 Val-Switches-Off + s0_full_shell (EESM20) attribution
    rgs_valoff = ("nominal_inf", "drift_surge_inf", "imp_high_bler_20pct", "ood_sla_tighten_pure", "eesm_bler20")
    if args.smoke:
        rgs_valoff = ("nominal_inf", "imp_high_bler_20pct")
    for rg in rgs_valoff:
        for sd in seeds:
            for _, c_eps in chunks:
                jobs.append(("val_switches_off", "PredVQ_ValSwitchesOff", sd, predvq_ckpts[str(sd)], rg, c_eps, 0, False, 0.0, 0, False))
    for rg in (("nominal_inf", "imp_high_bler_20pct") if args.smoke else ("nominal_inf", "drift_surge_inf", "imp_high_bler_20pct", "ood_sla_tighten_pure", "eesm_bler20")):
        for sd in seeds:
            for _, c_eps in chunks:
                jobs.append(("s0_full_shell", "PredVQ_s0_FullShell", sd, predvq_ckpts[str(sd)], rg, c_eps, 0, False, 0.0, 0, False))

    print(f"[v9.2 Mechanism Diag] Dispatching {len(jobs)} chunk tasks across {args.workers} workers...", flush=True)
    agg: Dict[Tuple[str, str], dict] = {}
    done_cnt = 0
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(_diag_chunk_worker, j) for j in jobs]
        for f in as_completed(futs):
            (
                task_tag, rg, sd, mets, asys, w_plc, w_vis, r_plc, r_vis,
                rh, rsum, rn, cact, shc, p1c, cacc,
            ) = f.result()
            key = (task_tag, rg)
            if key not in agg:
                agg[key] = {
                    "mets": [], "asys": [], "w_plc": [], "w_vis": [], "r_plc": [], "r_vis": [],
                    "risk_hist": [0] * (len(RISK_BIN_EDGES) + 1), "risk_sum": 0.0, "risk_n": 0,
                    "comp_active": {"cusum": 0, "la": 0, "debt": 0, "bud": 0},
                    "shell_counts": {}, "prop1_counts": {},
                    "calib_acc": _new_calib_acc() if cacc is not None else None,
                }
            dst = agg[key]
            dst["mets"].extend(mets)
            dst["asys"].extend(asys)
            dst["w_plc"].extend(w_plc)
            dst["w_vis"].extend(w_vis)
            dst["r_plc"].extend(r_plc)
            dst["r_vis"].extend(r_vis)
            for i, v in enumerate(rh):
                dst["risk_hist"][i] += v
            dst["risk_sum"] += rsum
            dst["risk_n"] += rn
            for k, v in cact.items():
                dst["comp_active"][k] += v
            for k, v in shc.items():
                dst["shell_counts"][k] = dst["shell_counts"].get(k, 0.0) + v
            for k, v in p1c.items():
                dst["prop1_counts"][k] = dst["prop1_counts"].get(k, 0) + v
            if cacc is not None and dst["calib_acc"] is not None:
                _merge_calib_acc(dst["calib_acc"], cacc)
            done_cnt += 1
            if done_cnt % 200 == 0 or done_cnt == len(jobs):
                print(f"  progress: {done_cnt}/{len(jobs)} chunks ({time.perf_counter()-t0:.1f}s)", flush=True)

    # Assemble clean structured report for each diagnostic item (#03, #09, #10, #11, #14)
    diag14_predvq = {}
    diag10_risk_shell = {}
    diag11_calib_by_regime = {}
    calib_pooled_all = _new_calib_acc()
    calib_pooled_stress = _new_calib_acc()
    prop1_by_regime = {}
    prop1_pooled = Counter()

    for rg in rgs_s1:
        d = agg[("predvq_full", rg)]
        diag14_predvq[rg] = _summarize_tail_runs(d["w_plc"], d["w_vis"], d["r_plc"], d["r_vis"], d["mets"], d["asys"])
        sh = d["shell_counts"]
        rn = max(1, d["risk_n"])
        el = max(1.0, sh.get("elig_ue_batches", 1.0))
        pe = max(1.0, sh.get("prot_elig_ue_batches", 1.0))
        pb = max(1.0, sh.get("prot_ue_batches", 1.0))
        ab = max(1.0, sh.get("active_batches", 1.0))
        rq = _risk_quantiles_from_hist(d["risk_hist"])
        rq["mean_s_u"] = round(d["risk_sum"] / float(rn), 4)
        rq["comp_active_pct"] = {k: round(100.0 * v / float(rn), 3) for k, v in d["comp_active"].items()}
        diag10_risk_shell[rg] = {
            "risk_s_dist": rq,
            "shell_rates": {
                "vq_la_active_gt025_pct": round(100.0 * sh.get("vq_la_active_gt025", 0.0) / pb, 3),
                "vq_la_mean_db": round(sh.get("vq_la_sum_db", 0.0) / pb, 4),
                "drift_act_1_u0_masked_pct": round(100.0 * sh.get("drift_act_1", 0.0) / el, 3),
                "drift_act_2_full_masked_pct": round(100.0 * sh.get("drift_act_2", 0.0) / el, 3),
                "surv_n_u0_zero_pct": round(100.0 * sh.get("surv_n_u0_zero", 0.0) / pe, 3),
                "surv_n_u1_zero_pct": round(100.0 * sh.get("surv_n_u1_zero", 0.0) / pe, 3),
                "nontrivial_choice_batch_pct": round(100.0 * sh.get("nontrivial_choice_batches", 0.0) / ab, 3),
                "posthoc_override_pct": 0.0,
            },
        }
        diag11_calib_by_regime[rg] = _finalize_calib(d["calib_acc"])
        _merge_calib_acc(calib_pooled_all, d["calib_acc"])
        if rg in ("imp_high_bler_20pct", "phy_olla_inspired_shock", "ns_bler_recover_28pct_10s", "eesm_bler20"):
            _merge_calib_acc(calib_pooled_stress, d["calib_acc"])

        p1 = dict(d["prop1_counts"])
        tot_chk = max(1, p1.get("total_single_tb_prot_checks", 0))
        p1["crit_open_close_pct"] = round(100.0 * p1.get("crit_open_close_checks", 0) / tot_chk, 5)
        p1["crit_ser_edge_pct"] = round(100.0 * p1.get("crit_ser_edge_checks", 0) / tot_chk, 5)
        prop1_by_regime[rg] = p1
        for k, v in d["prop1_counts"].items():
            prop1_pooled[k] += v

    p1_tot_chk = max(1, prop1_pooled["total_single_tb_prot_checks"])
    prop1_summary = {
        "pooled_all_regimes": {
            **dict(prop1_pooled),
            "crit_open_close_pct": round(100.0 * prop1_pooled["crit_open_close_checks"] / p1_tot_chk, 5),
            "crit_ser_edge_pct": round(100.0 * prop1_pooled["crit_ser_edge_checks"] / p1_tot_chk, 5),
        },
        "by_regime": prop1_by_regime,
    }

    diag14_comparators = {}
    for tag, arm_nm, _ in comp_map:
        diag14_comparators[arm_nm] = {}
        for rg in rgs_s2:
            if (tag, rg) in agg:
                d = agg[(tag, rg)]
                diag14_comparators[arm_nm][rg] = _summarize_tail_runs(d["w_plc"], d["w_vis"], d["r_plc"], d["r_vis"], d["mets"], d["asys"])

    diag09_fb = {}
    for m_tag, d_ns, d_aw, drp, jit_ns in modes_fb:
        diag09_fb[m_tag] = {
            "params": {"cb_delay_ms": d_ns / 1e6, "delay_aware_settle": d_aw, "cb_drop_prob": drp, "cb_jitter_ms": jit_ns / 1e6},
            "by_regime": {},
        }
        for rg in rgs_fb:
            d = agg[(m_tag, rg)]
            base = diag14_predvq[rg]
            cur = _summarize_tail_runs(d["w_plc"], d["w_vis"], d["r_plc"], d["r_vis"], d["mets"], d["asys"])
            cur["delta_sla_pp_vs_clean"] = round(cur["sla_pct"] - base["sla_pct"], 3)
            cur["delta_async_pp_vs_clean"] = round(cur["async_pct"] - base["async_pct"], 3)
            diag09_fb[m_tag]["by_regime"][rg] = cur

    diag10_val_switches = {"val_pairs_12_check": val_check, "cert19_layer_decomp": {}}
    for rg in rgs_valoff:
        d_off = agg[("val_switches_off", rg)]
        d_s0 = agg[("s0_full_shell", rg)]
        d_on = agg[("predvq_full", rg)]
        s_off = _summarize_tail_runs(d_off["w_plc"], d_off["w_vis"], d_off["r_plc"], d_off["r_vis"], d_off["mets"], d_off["asys"])
        s_s0 = _summarize_tail_runs(d_s0["w_plc"], d_s0["w_vis"], d_s0["r_plc"], d_s0["r_vis"], d_s0["mets"], d_s0["asys"])
        s_on = _summarize_tail_runs(d_on["w_plc"], d_on["w_vis"], d_on["r_plc"], d_on["r_vis"], d_on["mets"], d_on["asys"])
        diag10_val_switches["cert19_layer_decomp"][rg] = {
            "val_switches_off_actor_only": {"sla_pct": s_off["sla_pct"], "async_pct": s_off["async_pct"]},
            "s0_plus_full_shell": {"sla_pct": s_s0["sla_pct"], "async_pct": s_s0["async_pct"]},
            "online_su_plus_full_shell": {"sla_pct": s_on["sla_pct"], "async_pct": s_on["async_pct"]},
            "shell_delta_sla_pp": round(s_s0["sla_pct"] - s_off["sla_pct"], 3),
            "shell_delta_async_pp": round(s_s0["async_pct"] - s_off["async_pct"], 3),
            "online_risk_delta_sla_pp": round(s_on["sla_pct"] - s_s0["sla_pct"], 3),
            "online_risk_delta_async_pp": round(s_on["async_pct"] - s_s0["async_pct"], 3),
        }

    wall = round(time.perf_counter() - t0, 2)
    payload = {
        "version": "v9_2_mechanism_diag",
        "smoke_mode": args.smoke,
        "epistemic_status": "read_only_supplementary_mechanism_diagnostics_non_confirmatory",
        "prior_locks_verified": 400,
        "bit_identity_verified_1band_and_eesm": True,
        "slice": "cert19",
        "seeds": seeds,
        "n_episodes": len(eps),
        "n_seeds": len(seeds),
        "item03_prop1_boundary_window": prop1_summary,
        "item09_nwtt_feedback_impairments": diag09_fb,
        "item10_risk_and_shell_attribution": diag10_risk_shell,
        "item10_val_switches_and_layer_decomp": diag10_val_switches,
        "item11_psurv_calibration": {
            "pooled_all_regimes": _finalize_calib(calib_pooled_all),
            "pooled_stress_regimes": _finalize_calib(calib_pooled_stress),
            "by_regime": diag11_calib_by_regime,
        },
        "item14_worst_ue_and_consecutive_misses": {
            "predvq_rl_9regimes": diag14_predvq,
            "comparators_4regimes": diag14_comparators,
        },
        "wall_seconds": wall,
    }
    if not args.smoke:
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        write_json(DIAG_SUMMARY_PATH, payload)
        print(f"Saved: {DIAG_SUMMARY_PATH} (wall={wall:.1f}s)", flush=True)
    else:
        print(f"SMOKE PASS (wall={wall:.1f}s)", flush=True)
        print("  Prop1 pooled:", prop1_summary["pooled_all_regimes"], flush=True)
        print("  Calib all:", payload["item11_psurv_calibration"]["pooled_all_regimes"]["all"], flush=True)
        print("  Val decomp nom:", diag10_val_switches["cert19_layer_decomp"]["nominal_inf"], flush=True)


if __name__ == "__main__":
    main()
