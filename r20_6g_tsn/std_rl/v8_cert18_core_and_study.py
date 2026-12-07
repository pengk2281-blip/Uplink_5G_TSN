r"""v8 HARQ-Survival Predictive Virtual Queue (`PredVQ-RL`) Unified 10-Seed Study & Virgin Blind Confirmation `CERT18 [2896..2999]`.

Preserves 100% of all `313/313` historical SHA-256 locks (`v4..v7.6`) untouched and enforces a strict
4-step pre-registered protocol before touching the final virgin confirmation slice `cert[2896..2999]` (`N = 104`):

  1. `--train-and-dev64 --workers N`:
     - Strictly on `TRAIN [0..911]` -> `DEV64 [1016..1079]` (`allow_cert=False`, zero `CERT` access):
       * Stage 1 (`10` seeds x `4` timing/arrival configs `cfg1..cfg4` x `5` arms): tests contract-driven
         multi-attempt HARQ survival (`PredVQ_RL` & class-masked `PredVQ_PureContract`) against
         `StaticClass_CPT_Only`, `HARQSlack_AnalyticTau`, and `Unconditional_U1` across ALL 4 metrics
         (`Nominal SLA`, `Nominal Async`, `Worst-UE Async`, `InF-BLER20 SLA`).
       * Stage 2 (`TRAIN [0..911]` multi-scale training + `DEV64` evaluation): trains `10` seeds of
         Multi-Scale `PredVQ_RL` (`246p`, `0.00%` override, recording 7-point `5s` validation curves +
         both `BestVal` and literal `FinalIter` weights), `40` seeds (`lam_max in {2.2, 4.0, 6.0, 8.0}` x `10`)
         of matched Multi-Scale `NoVQ_v8`, and `10` seeds of budget-matched Multi-Scale `LinearIdxV8_44p` (`44p`),
         plus `12,240`-batch warmup-stabilized ISO C99 kernel latency (`P50 / P99 / P99.9 / Max`).
  2. `--dry-run-smoke --workers N`:
     - Executes the entire `CERT18` + C++17 `v8` + synchronized-realization variance decomposition +
       summary + report pipeline inside an isolated temporary directory on `TRAIN [0..3]` (`allow_cert=False`),
       guaranteeing **zero post-lock code edits**.
  3. `--freeze-protocol`:
     - Verifies `313/313` prior locks, verifies Stage 1 & Stage 2 bundles exist, verifies ZERO `CERT18`
       outputs exist yet, and writes + SHA-256 locks `PROTOCOL_V8_CERT18_LOCKED.md`.
  4. `--execute-cert18-once --workers N`:
     - Verifies zero post-lock edits against `PROTOCOL_V8_CERT18_LOCKED.md`, enforces a one-shot empty-receipt
       guard, executes `cert[2896..2999]` (`N = 104`) **exactly once**, runs standalone C++17 `v8` across all
       7 matched regimes + synchronized-realization variance decomposition, evaluates the pre-registered
       `Global Holm-Bonferroni (m = 6, FWER <= 0.05)` confirmatory family, and writes `V8_CERT18_SHA256_LOCK.json`.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import random
import tempfile
import time
from typing import Dict, List, Optional, Sequence, Tuple

from r20_6g_tsn.hetero_vq import env as env_mod
from r20_6g_tsn.hetero_vq.config import (
    CellConfig,
    MS,
    PERIOD_NS,
    SeedSplitConfig,
    make_v4_cell_config,
    sha256_file,
    write_json,
)
from r20_6g_tsn.hetero_vq.env import GrantSpec, run_episode
from r20_6g_tsn.hetero_vq.external_baselines_c6_v4 import CGType1PFBaseline
from r20_6g_tsn.hetero_vq.external_validity_c6_v4 import (
    MultiCellICIChannel,
    make_shifted_mix_cfg,
    run_episode_c6_custom_tsn,
)
from r20_6g_tsn.hetero_vq.fair_baselines_and_offpol_c7_v4 import UnalignedTwoHopTandemTSNPort
from r20_6g_tsn.hetero_vq.feasibility_v4 import build_v4_drift_surge_episode
from r20_6g_tsn.hetero_vq.hlg_lex_cbf_v4 import lex_cbf_tier_for_budget
from r20_6g_tsn.hetero_vq.physics import InFCorrelatedChannel, keyed_normal
from r20_6g_tsn.hetero_vq.sci_extensions_v4 import make_scaled_cell_config, order_slot_grants_general
from r20_6g_tsn.hetero_vq.stage_c5_oarc_dynv_closure_v4 import C5_STRESS_3
from r20_6g_tsn.hetero_vq.stage_c6_icc_globecom_v4 import _apply_holm_inplace
from r20_6g_tsn.hetero_vq.stage_c8_v4_freeze_v4 import C8_SHIFTS, _c8_main_worker
from r20_6g_tsn.hetero_vq.stage_e3_7_v4 import E3_7_V_MAX
from r20_6g_tsn.hetero_vq.stage_e3_v4 import E3_SEEDS_10, IN_DIST_REGIMES as TRAIN_REGIMES_3
from r20_6g_tsn.hetero_vq.vq_ledger import HeteroVQLedger
from r20_6g_tsn.std_rl.cmdp_rollout import critic16_forward, num_critic16_params
from r20_6g_tsn.std_rl.cppo_exact_credit_v46r2 import CPPOExactCreditR2Config
from r20_6g_tsn.std_rl.cppo_tuned_v46 import (
    _AdamWState,
    _AntiWindupPIDLagrangian,
    _RunningNorm,
    critic16_fused_huber_backward_add,
)
from r20_6g_tsn.std_rl.oarc_v45_crosslayer import make_congested_scaled_cell_config
from r20_6g_tsn.std_rl.run_p1_1_2_study import P1_DEV64_EPISODES
from r20_6g_tsn.std_rl.safe_rl_algos import _select_lex_val
from r20_6g_tsn.std_rl.stage_v46_exact_credit_successor import V46_EC_CPPO_VQ_CFG
from r20_6g_tsn.std_rl.v5_1_unified_dev64_study import (
    _mat_ind,
    _mat_shift,
    _mat_stress3,
    _rollout_slip_counts_ind,
    clustered_mean_ci95,
)
from r20_6g_tsn.std_rl.v6_1_core_refinement import OARC_V61_ADAPT_BASE_CFG
from r20_6g_tsn.std_rl.v6_slot_aligned_and_novq_trainers import make_novq_pid_cfg
from r20_6g_tsn.std_rl.v7_1_core_and_eesm import make_indep_eesm_cfg_and_channel
from r20_6g_tsn.std_rl.v7_3_1_patch_core import LGQPQMix2TierFullOARCShellPolicy
from r20_6g_tsn.std_rl.v7_3_surgical_core import Becker2025HybridCGDynPolicy, LGQPQMix2TierPolicy
from r20_6g_tsn.std_rl.v7_3_trainers import V73_BECKER_10SEED_BUNDLE
from r20_6g_tsn.std_rl.v7_4_core_and_baselines import FixedPLCPriorityPureVQDPPPolicy
from r20_6g_tsn.std_rl.v7_4_trainers_and_study import NOVQ_LAM_SWEEP_4, V74_QMIX_5S_BUNDLE
from r20_6g_tsn.std_rl.v7_5_cert17_core_and_study import paired_dual_stats_v75
from r20_6g_tsn.std_rl.v7_6_reviewer_fortification import (
    V76_LOCK_PATH,
    clopper_pearson_zero_failure_lb,
    verify_all_310_prior_locks_untouched,
)
from r20_6g_tsn.std_rl.v7_oarc_v5_core import (
    CausalExact1BatchBnBv2Policy,
    CausalSeparatedSINRChannel,
    OARCv5DualAdaptiveCalibrator,
    make_v7_phy_channel,
)
from r20_6g_tsn.std_rl.v7_trainers import V7_OARCV5_RULES
from r20_6g_tsn.std_rl.v8_baselines_and_c99 import (
    C99_V8_SRC,
    CPP_V8_SRC,
    HardPLCPredVQHybridPolicy,
    LinearIdxV8Policy,
    PredVQv8NativeC99Policy,
    compile_v8_c99_kernel,
    compile_v8_cpp_stack,
    export_python_sync_episodes_for_cpp_v8,
    load_v8_c99_lib,
    run_standalone_cpp17_stack_v8,
    train_linear_v8_cem_seed,
    verify_cross_language_grant_parity_v8,
)
from r20_6g_tsn.std_rl.v8_predvq_core import (
    ParametricTimingModel,
    PredVQCausalPolicy,
    UnifiedV8Collector,
    V8_CPPO_PID_CFG,
    V8_IDX_PRB,
    V8_IDX_V0,
    V8_IDX_VQ,
    V8_MLP_WEIGHTS,
    V8_NUM_PARAMS,
    build_nonaligned_phase_messages,
    compute_predvq_terms,
    eval_v8_val_3reg,
    extract_v8_causal_features,
    make_timing_regime_cell_config,
    run_episode_with_tscai_bats,
    train_v8_policy_seed,
    v8_actor_forward_ue,
    v8_actor_fused_ppo_step,
)


V8_OUT_DIR = Path("r20_6g_tsn/artifacts/v8_predvq_cert18_final_20261206")
V8_STAGE1_BUNDLE = V8_OUT_DIR / "v8_stage1_4timing_10seeds_dev64.json"
V8_STAGE2_BUNDLE = V8_OUT_DIR / "v8_stage2_multiscale_pareto_10seeds.json"
V8_DEV64_SUMMARY = V8_OUT_DIR / "v8_dev64_gate_and_latency_summary.json"
V8_PROTOCOL_PATH = V8_OUT_DIR / "PROTOCOL_V8_CERT18_LOCKED.md"
V8_DETAILS_PATH = V8_OUT_DIR / "v8_cert18_full_details.json"
V8_SUMMARY_PATH = V8_OUT_DIR / "summary_v8_cert18.json"
V8_REPORT_PATH = V8_OUT_DIR / "REPORT_V8_PREDVQ_CERT18_FINAL.md"
V8_RECEIPT_PATH = V8_OUT_DIR / "EXECUTION_RECEIPT_CERT18.json"
V8_CLEANROOM_PATH = V8_OUT_DIR / "CLEANROOM_V8_CERT18_REPRO_RECEIPT.json"
V8_LOCK_PATH = V8_OUT_DIR / "V8_CERT18_SHA256_LOCK.json"

# Final untouched virgin confirmation slice `cert[2896..2999]` (`N = 104`), explicitly authorized by user (`Route A`)
V8_CERT18_EPISODES: Tuple[int, ...] = tuple(range(2896, 3000))
PARETO_RISK_S_5: Tuple[float, ...] = (0.00, 0.30, 0.65, 1.00, 1.50)
TIMING_CFGS_4: Tuple[str, ...] = (
    "cfg1_colocated_k2",
    "cfg2_splitmac_k3",
    "cfg3_mixed_intraclass",
    "cfg4_continuous_nonaligned",
)
STAGE1_ARMS_5: Tuple[Tuple[str, str, bool], ...] = (
    ("PredVQ_RL", "pred_vq", True),
    ("PredVQ_WithClassID", "pred_vq", False),
    ("StaticClass_CPT_Only", "static_class_plc", False),
    ("HARQSlack_AnalyticTau", "harq_slack", False),
    ("Unconditional_U1", "uncond_u1", False),
)
CPP_V8_REGIMES_7: Tuple[str, ...] = (
    "cpp_16ue_nom",
    "cpp_16ue_olla_shk",
    "cpp_16ue_bler20_imp",
    "cpp_16ue_eesm_bler20",
    "cpp_16ue_plc_heavy",
    "cpp_32ue_tight6",
    "cpp_32ue_abundant8",
)


# ---------------------------------------------------------------------------
# 1. Cryptographic Lock Verifier (`313/313` Prior Locks) & Optional Shielded Counterpart
# ---------------------------------------------------------------------------

def verify_all_313_prior_locks_untouched() -> Dict[str, int]:
    """Verify all `310` `v4..v7.5` locks PLUS all `3` `v7.6` locks (`313/313` total)."""
    prior = verify_all_310_prior_locks_untouched()
    v76_doc = json.loads(V76_LOCK_PATH.read_text(encoding="utf-8"))
    v76_files = v76_doc["files"]
    for rel_p, exp_h in v76_files.items():
        cur_h = sha256_file(Path(rel_p))
        if cur_h != exp_h:
            raise RuntimeError(f"v7.6 SHA-256 lock mismatch on {rel_p}: expected {exp_h}, got {cur_h}")
    out = dict(prior)
    out["v7_6"] = len(v76_files)
    out["total"] = prior["total"] + len(v76_files)
    if out["total"] != 313:
        raise RuntimeError(f"Expected 313 prior SHA-256 locks, got {out['total']}: {out}")
    return out


class ShieldedPredVQPolicy(PredVQCausalPolicy):
    """Optional `Lex-BBF` backstop wrapper around `PredVQ` (`r_min=3, r_stress=5`) to quantify exact override rate
    and trade-off vs. shield-free `PredVQ_RL_Adapt` (`0.00%` override)."""

    def __init__(
        self,
        theta: Sequence[float],
        name: str = "shielded_predvq_v8",
        r_min: int = 3,
        r_stress: int = 5,
        mask_class_identity: bool = True,
    ):
        oc = replace(OARC_V61_ADAPT_BASE_CFG, r_min=int(r_min), enable_pred_cbf=True)
        super().__init__(
            theta=theta, name=name, mode="pred_vq", fixed_risk_s=None,
            mask_class_identity=mask_class_identity, oarc_cfg=oc,
        )
        self.r_min = int(r_min)
        self.r_stress = int(r_stress)
        self.n_batches_total = 0
        self.n_batches_overridden = 0

    def reset(self, cfg: CellConfig) -> None:
        self._tmodel = ParametricTimingModel.from_cell_config(cfg)
        param_oc = replace(self.base_oarc_cfg, fb_rtt_thresh_ms=self._tmodel.fb_rtt_anom_ms, r_min=self.r_min, enable_pred_cbf=True)
        self.calibrator = OARCv5DualAdaptiveCalibrator(param_oc, r_stress=self.r_stress, release_frac=0.25)
        self.calibrator.reset(cfg)
        self.cusum_tracker.reset(cfg)
        self.frontend.reset(cfg)

    def select_grants(self, batch: int, cut_ns: int, ledger: HeteroVQLedger, channel: InFCorrelatedChannel, cfg: CellConfig) -> List[GrantSpec]:
        assert self._tmodel is not None
        if hasattr(channel, "flush_causal_olla"):
            channel.flush_causal_olla(cut_ns)
        orig_set = getattr(channel, "set_la_risk_offset", None)
        is_sep = isinstance(channel, CausalSeparatedSINRChannel)
        if is_sep and orig_set is not None:
            def _bset(u: int, off: float, fl: int = 0, _o=orig_set, _b=batch):
                _o(u, off, fl, batch=_b)
            channel.set_la_risk_offset = _bset  # type: ignore[method-assign]
        try:
            q_rc, v_t, r_hard_vec, b_hat, _ = self.calibrator.observe_and_update(ledger, cfg)
            self.frontend.pre_select_update(batch, cut_ns, ledger, channel, cfg, q_rc, self.calibrator.last_excess_bler)
            dyn_s = self.cusum_tracker.observe_and_compute_risk_s(ledger, channel, self.frontend, cfg)
            elig = ledger.eligible_ues(batch, set())
            if not elig:
                self.frontend.post_select_commit(batch, cut_ns, [], {}, ledger, cfg)
                self.calibrator.commit_observation([], ledger)
                self.cusum_tracker.commit([], ledger, cfg)
                return []

            self.n_batches_total += 1
            risk_s = dyn_s
            next_tscai = self._count_next_tscai(cut_ns, ledger, cfg)
            n_elig = len(elig)
            max_prot_debt = max((q_rc[j] for j in range(cfg.num_ues) if ledger.ues[j].spec.is_protected_sla), default=0.0)

            ue_info: Dict[int, tuple] = {}
            fresh_flags: Dict[int, bool] = {}
            for u in elig:
                st = ledger.ues[u]
                feat, (n_u0, pi_u0, n_u1, pi_u1, pi_skip) = extract_v8_causal_features(
                    u=u, elig_count=n_elig, next_tscai_count=next_tscai,
                    max_prot_debt=max_prot_debt, q_u=q_rc[u], b_hat=b_hat, risk_s=risk_s,
                    tmodel=self._tmodel, batch=batch, cut_ns=cut_ns, ledger=ledger, channel=channel, cfg=cfg,
                    mask_class_identity=self.mask_class_identity,
                )
                _, (l_u0, l_u1, l_skip) = v8_actor_forward_ue(self.theta, feat)
                est_b, _ = st.estimate()
                m_now = channel.public_mcs(u, batch)
                rem_ms = st.estimated_remaining_ns(cut_ns) / float(MS)
                is_fresh = self.frontend.is_fresh_tscai(u, rem_ms, ledger)
                fresh_flags[u] = is_fresh
                drift_act = self.frontend.drift_slot_action(u, is_fresh)
                b_u = max(1, self.calibrator._allowed_budget[u])
                rem_bud_r = max(0.0, (b_u - st.public_missed_periods) / float(b_u))
                ct = (
                    lex_cbf_tier_for_budget(b_u, st.public_missed_periods, r_hard_vec[u])
                    if (st.spec.is_periodic and st.spec.is_protected_sla and n_u0 > 0 and r_hard_vec[u] >= 0)
                    else 0
                )
                ue_info[u] = (l_u0, l_u1, l_skip, est_b, m_now, rem_ms, n_u0, pi_u0, n_u1, pi_u1, pi_skip, rem_bud_r, drift_act, ct)

            def _pick(use_barrier: bool) -> List[Tuple[int, int, int]]:
                ch_l: List[Tuple[int, int, int]] = []
                used_s: set[int] = set()
                fr = [cfg.channel.prbs_per_slot, cfg.channel.prbs_per_slot]
                cn = [0, 0]
                inv_vt = 1.0 / v_t
                inv_prb = 1.0 / float(cfg.channel.prbs_per_slot)
                for _ in range(cfg.channel.max_grants_per_batch):
                    best_k = (0, 0, 0, 0.0, 0.0)
                    best_p = None
                    for pos in (0, 1):
                        if cn[pos] >= cfg.channel.max_grants_per_slot or fr[pos] <= 0:
                            continue
                        for u in elig:
                            if u in used_s:
                                continue
                            l_u0, l_u1, l_skip, est_b, m_now, rem_ms, n_u0, pi_u0, n_u1, pi_u1, pi_skip, rem_bud_r, drift_act, ct = ue_info[u]
                            if drift_act == 2 or (drift_act == 1 and pos == 0):
                                continue
                            w = channel.min_width_for_bytes(m_now, est_b, fr[pos])
                            cap_b = channel.width_table(m_now)[w]
                            if cap_b <= 0:
                                continue
                            frac = min(1.0, cap_b / float(max(1, est_b)))
                            fin = cap_b >= est_b
                            st = ledger.ues[u]
                            is_prim = (pos == 0) or (drift_act == 1 and pos == 1)
                            dl_u = (max(l_u0, l_u1) if (drift_act == 1 and pos == 1) else (l_u0 if pos == 0 else l_u1)) - l_skip
                            base_u = (self.v_max * math.tanh(dl_u / self.v_max)) if (st.spec.is_protected_sla and dl_u >= 0.0) else (v_t * math.tanh(dl_u * inv_vt))
                            q_term = 0.0
                            if st.spec.is_periodic and st.spec.is_protected_sla and n_u0 > 0:
                                cap_full = channel.width_table(m_now)[cfg.channel.prbs_per_slot]
                                n_p, pi_p = (n_u0, pi_u0) if is_prim else (n_u1, pi_u1)
                                if cap_b < est_b and cap_full >= est_b:
                                    cap_bar = channel.width_table(channel.public_mean_mcs(u))[cfg.channel.prbs_per_slot]
                                    n_p, pi_p = self._tmodel.slot_attempts_and_miss_prob(
                                        est_b, rem_ms, cap_b, cap_full, cap_bar, st.retry_debt_bytes > 0,
                                        b_hat, cfg.channel.bler_retx_factor, 0 if is_prim else 1,
                                    )
                                q_u0_eff, q_u1_eff, _, _ = compute_predvq_terms(
                                    is_protected=True, sla_target=st.spec.sla_target_timely, q_settled=q_rc[u],
                                    rem_budget_ratio=rem_bud_r,
                                    n_att_u0=(n_p if is_prim else n_u0), pi_u0=(pi_p if is_prim else pi_u0),
                                    n_att_u1=(n_p if not is_prim else n_u1), pi_u1=(pi_p if not is_prim else pi_u1),
                                    pi_skip=pi_skip, finishes_u0=(fin if is_prim else (cap_full >= est_b)), finishes_u1=fin,
                                    risk_s=risk_s, eta_pred=self.eta_pred,
                                )
                                q_term = self.vq_drift_weight * (q_u0_eff if is_prim else q_u1_eff)
                            sc = base_u * (0.35 + 0.65 * frac) - self.prb_weight * (w * inv_prb) + q_term
                            needs_u0 = (n_u0 >= 1 and n_u1 <= 0)
                            if use_barrier and ct > 0 and not (pos == 1 and needs_u0):
                                key = (1, 1 if (pos == 0 and needs_u0) else 0, 1 if ct == 3 else 0, -round(rem_ms, 2), sc + 0.1 * ct)
                            else:
                                if sc <= 0.0:
                                    continue
                                key = (0, 0, 0, 0.0, sc)
                            if key > best_k:
                                best_k = key
                                best_p = (u, pos, w, cap_b)
                    if best_p is None:
                        break
                    u_b, p_b, w_b, c_b = best_p
                    ch_l.append((u_b, p_b, c_b))
                    used_s.add(u_b)
                    cn[p_b] += 1
                    fr[p_b] -= w_b
                return ch_l

            chosen_raw = _pick(False)
            chosen = _pick(True)
            if [(u, p) for u, p, _ in chosen] != [(u, p) for u, p, _ in chosen_raw]:
                self.n_batches_overridden += 1

            self.frontend.post_select_commit(batch, cut_ns, chosen, fresh_flags, ledger, cfg)
            plan = order_slot_grants_general([u for u, p, _ in chosen if p == 0], 0, batch, ledger, channel, cfg) + order_slot_grants_general(
                [u for u, p, _ in chosen if p == 1], 1, batch, ledger, channel, cfg
            )
            self.calibrator.commit_observation(plan, ledger)
            self.cusum_tracker.commit(plan, ledger, cfg)
            return plan
        finally:
            if is_sep and orig_set is not None:
                channel.set_la_risk_offset = orig_set  # type: ignore[method-assign]


# ---------------------------------------------------------------------------
# 2. Stage 1 & Stage 2 Parallel Workers (`TRAIN [0..911] -> DEV64 [1016..1079]`)
# ---------------------------------------------------------------------------

def _stage1_worker(args: Tuple[str, str, str, bool, int, bool]) -> Tuple[str, str, int, dict]:
    rg_tag, arm_nm, coll_mode, mask_cls, seed, smoke = args
    th_best, th_final, meta = train_v8_policy_seed(
        seed=seed,
        collector_mode=coll_mode,
        timing_regime=rg_tag,
        enable_risk_conditioning=(coll_mode == "pred_vq"),
        enable_multiscale_dr=False,
        mask_class_identity=mask_cls,
        smoke=smoke,
    )
    pol_mode = "pred_vq" if coll_mode == "pred_vq" else "settled_vq"
    pol = PredVQv8NativeC99Policy(
        th_best, name=f"{arm_nm}_s{seed}", mode=pol_mode, fixed_risk_s=None,
        mask_class_identity=mask_cls, enable_la_vq_term=True,
    )
    sc = SeedSplitConfig()
    eval_cfg = make_timing_regime_cell_config(rg_tag, 5_000 * MS)
    bler_cfg = replace(eval_cfg, channel=replace(eval_cfg.channel, bler_init=0.20, min_mcs=5))
    nonaligned = rg_tag == "cfg4_continuous_nonaligned"
    eps = P1_DEV64_EPISODES[:4] if smoke else P1_DEV64_EPISODES

    nom_sla, nom_asy, nom_wue, bler_sla, bler_asy = [], [], [], [], []
    for ep in eps:
        cm, bats = (build_nonaligned_phase_messages("dev", ep, eval_cfg) if nonaligned else (None, None))
        rn = run_episode_with_tscai_bats("dev", ep, eval_cfg, pol, sc, False, bats_ns=bats, custom_messages=cm)
        nom_sla.append(1.0 if rn.all_protected_slas_met else 0.0)
        nom_asy.append(float(rn.class_timely_rate["async_event"]))
        nom_wue.append(float(rn.class_worst_ue_rate["async_event"]))

        rb = run_episode_with_tscai_bats("dev", ep, bler_cfg, pol, sc, False, bats_ns=bats, custom_messages=cm)
        bler_sla.append(1.0 if rb.all_protected_slas_met else 0.0)
        bler_asy.append(float(rb.class_timely_rate["async_event"]))

    return rg_tag, arm_nm, seed, {
        "meta": meta,
        "theta_best": th_best,
        "theta_final": th_final,
        "ep_nom_sla": nom_sla,
        "ep_nom_asy": nom_asy,
        "ep_nom_wue": nom_wue,
        "ep_bler20_sla": bler_sla,
        "ep_bler20_asy": bler_asy,
    }


def _train_v8_multiscale_with_curves_worker(args: Tuple[str, int, str, Optional[float], bool]) -> Tuple[str, int, dict]:
    """Train 1 seed of Multi-Scale `PredVQ_RL` or Multi-Scale `NoVQ_v8` (`lam_max in {2.2, 4, 6, 8}`)
    recording 7-point `5s` validation curves + both `BestVal` and literal `FinalIter` weights."""
    arm_key, seed, coll_mode, lam_override, smoke = args
    use_vq = coll_mode != "no_vq"
    cfg: CPPOExactCreditR2Config = V8_CPPO_PID_CFG if use_vq else make_novq_pid_cfg(float(lam_override or 6.0))
    pol_mode = "pred_vq" if coll_mode == "pred_vq" else "no_vq"
    sc = SeedSplitConfig()
    dim_a = V8_NUM_PARAMS
    dim_c = num_critic16_params()
    ns = f"v8_ms_{arm_key}_s{seed}"

    theta = [0.08 * keyed_normal(ns, 0, "a", d) for d in range(dim_a)]
    theta[V8_MLP_WEIGHTS - 1] = -0.50
    theta[V8_IDX_V0] = 0.0
    theta[V8_IDX_PRB] = 0.0
    theta[V8_IDX_VQ] = 1.55 if use_vq else -8.0
    phi_r = [0.05 * keyed_normal(ns, 0, "cr", d) for d in range(dim_c)]
    phi_c = [0.05 * keyed_normal(ns, 0, "cc", d) for d in range(dim_c)]

    opt_a = _AdamWState(dim_a, lr=cfg.actor_lr_init, weight_decay=cfg.actor_weight_decay, decay_end_idx=V8_MLP_WEIGHTS)
    opt_r = _AdamWState(dim_c, lr=cfg.critic_lr, weight_decay=0.0)
    opt_c = _AdamWState(dim_c, lr=cfg.critic_lr, weight_decay=0.0)
    pid = _AntiWindupPIDLagrangian(cfg.lam_init, cfg.kp, cfg.ki, cfg.kd, cfg.lam_min, cfg.lam_max, cfg.err_ema_beta, cfg.safe_integral_decay)
    norm_r = _RunningNorm(std_floor=1.0)
    norm_c = _RunningNorm(std_floor=0.20)

    t_base = make_v4_cell_config(cfg.train_episode_ms * MS)
    tmodel = ParametricTimingModel.from_cell_config(t_base)
    val_cfg = make_v4_cell_config((2_000 if smoke else 5_000) * MS)
    bw40_2s = None
    scale_pool = [t_base]
    risk_grid = (1.00,)

    n_iters = 2 if smoke else cfg.iterations
    eps_per_it = 3 if smoke else cfg.episodes_per_iter
    val_iters = {0, 1} if smoke else {10, 21, 32, 42, 53, 63, 73}
    rng = random.Random(20261206 + 7919 * seed + (0 if use_vq else int(round(cfg.lam_max * 10))))
    val_records: List[Tuple[float, float, float, float, float, int, List[float]]] = []
    curve_pts: List[dict] = []
    tot_fb, tot_miss = 0, 0

    for it in range(n_iters):
        frac = it / float(max(1, n_iters - 1))
        opt_a.lr = cfg.actor_lr_final + 0.5 * (cfg.actor_lr_init - cfg.actor_lr_final) * (1.0 + math.cos(math.pi * frac))
        temp = cfg.temp_init * ((cfg.temp_final / cfg.temp_init) ** frac)
        rollout_items, batch_ret_r, batch_ret_c, ep_sfs, ep_mets = [], [], [], [], []

        for k in range(eps_per_it):
            ep_id = (it * eps_per_it + k) % 912
            rg = TRAIN_REGIMES_3[(it * eps_per_it + k) % 3]
            ep_cell = scale_pool[(it * eps_per_it + k) % len(scale_pool)]
            risk_s = risk_grid[(it * eps_per_it + k) % len(risk_grid)]
            cm, cc, so = None, None, (-2.0 if rg == "harsh_clutter_inf" else 0.0)
            if rg == "drift_surge_inf" and ep_cell is t_base:
                cm, cc = build_v4_drift_surge_episode("train", ep_id, ep_cell)
            elif rg == "drift_surge_inf":
                so = -1.0

            coll = UnifiedV8Collector(
                theta=theta, temperature=temp, rng_ns=ns, rng_ep_tag=it * 32 + k + 1,
                mode=coll_mode, risk_s=risk_s, tau_u0_ms=tmodel.tau_u0_1retx_ms,
                mask_class_identity=True,
                cost_lookback_k=3, miss_cost_weight=cfg.miss_cost_weight,
                pos_drift_weight=(cfg.pos_drift_weight if use_vq else 0.0),
                q_level_weight=(cfg.q_level_weight if use_vq else 0.0),
            )
            res = run_episode_with_tscai_bats(
                "train", ep_id, ep_cell, None, sc, False,
                sinr_offset_db=so, custom_messages=cm, custom_channel=cc, exact_credit_collector=coll,
            )
            if ep_cell is not bw40_2s:
                ep_sfs.append(res.sla_shortfall_sum)
                ep_mets.append(1.0 if res.all_protected_slas_met else 0.0)
            tot_fb += coll.n_fallback_ptr_used
            tot_miss += coll.n_missing_map_error

            trs = coll.transitions
            if not trs:
                continue
            trs[-1].step_reward += coll._unattributed_async_rew + 4.0 * res.class_timely_rate["async_event"] + 4.0 * cfg.fair_weight * res.class_worst_ue_rate["async_event"]
            trs[-1].step_cost += coll._pending_miss_c + 6.0 * res.sla_shortfall_sum + 0.60 * (0.0 if res.all_protected_slas_met else 1.0)
            T = len(trs)
            vr = [norm_r.denormalize(critic16_forward(phi_r, tr.critic_feat)[1]) for tr in trs]
            vc = [norm_c.denormalize(critic16_forward(phi_c, tr.critic_feat)[1]) for tr in trs]
            adv_r, ret_r, adv_c, ret_c = [0.0] * T, [0.0] * T, [0.0] * T, [0.0] * T
            gr = gc = 0.0
            for t in range(T - 1, -1, -1):
                vr_n = 0.0 if t == T - 1 else vr[t + 1]
                vc_n = 0.0 if t == T - 1 else vc[t + 1]
                gr = (trs[t].step_reward + cfg.gamma * vr_n - vr[t]) + cfg.gamma * cfg.gae_lambda * gr
                gc = (trs[t].step_cost + cfg.gamma * vc_n - vc[t]) + cfg.gamma * cfg.gae_lambda * gc
                adv_r[t], ret_r[t] = gr, gr + vr[t]
                adv_c[t], ret_c[t] = gc, gc + vc[t]
            batch_ret_r.extend(ret_r)
            batch_ret_c.extend(ret_c)
            for t in range(T):
                rollout_items.append((trs[t], adv_r[t], ret_r[t], adv_c[t], ret_c[t]))

        if rollout_items:
            norm_r.update_batch(batch_ret_r)
            norm_c.update_batch(batch_ret_c)
            ar_v = [x[1] for x in rollout_items]
            ac_v = [x[3] for x in rollout_items]
            nt = float(len(rollout_items))
            mr = sum(ar_v) / nt
            sr = math.sqrt(sum((v - mr) ** 2 for v in ar_v) / nt + 1e-8)
            mc = sum(ac_v) / nt
            sc_e = max(math.sqrt(sum((v - mc) ** 2 for v in ac_v) / nt + 1e-8), cfg.cost_adv_std_floor)
            lam_now = pid.lam
            inv_d = 1.0 / (1.0 + lam_now)
            comb = [(((ar - mr) / sr) - lam_now * ((ac - mc) / sc_e)) * inv_d for ar, ac in zip(ar_v, ac_v)]
            mca = sum(comb) / nt
            sca = math.sqrt(sum((v - mca) ** 2 for v in comb) / nt + 1e-8)
            dataset = [(rollout_items[i][0], (comb[i] - mca) / sca, norm_r.normalize(rollout_items[i][2]), norm_c.normalize(rollout_items[i][4])) for i in range(len(rollout_items))]
            mb_sz = max(48, len(dataset) // cfg.n_minibatches)
            kl_stop = False
            for _ in range(cfg.ppo_epochs):
                if kl_stop:
                    break
                rng.shuffle(dataset)
                for start in range(0, len(dataset), mb_sz):
                    mb = dataset[start : start + mb_sz]
                    if len(mb) < 24:
                        continue
                    inv_mb = 1.0 / float(len(mb))
                    g_a, g_r, g_c = [0.0] * dim_a, [0.0] * dim_c, [0.0] * dim_c
                    kl_s, kl_c = 0.0, 0
                    for tr, adv_n, rrn, rcn in mb:
                        ks, kn = v8_actor_fused_ppo_step(theta, tr.elig_feats, tr.picks, temp, adv_n, cfg.clip_eps, inv_mb, cfg.entropy_coef, g_a, v_max=E3_7_V_MAX, use_vq=use_vq)
                        kl_s += ks
                        kl_c += kn
                        critic16_fused_huber_backward_add(phi_r, tr.critic_feat, rrn, inv_mb, cfg.huber_delta, g_r)
                        critic16_fused_huber_backward_add(phi_c, tr.critic_feat, rcn, inv_mb, cfg.huber_delta, g_c)
                    if (kl_s / float(max(1, kl_c))) > cfg.target_kl_k3:
                        kl_stop = True
                        break
                    opt_a.step(theta, g_a, ascent=True, clip_norm=1.2)
                    opt_r.step(phi_r, g_r, ascent=False, clip_norm=2.0)
                    opt_c.step(phi_c, g_c, ascent=False, clip_norm=2.0)

        mean_sf = sum(ep_sfs) / float(max(1, len(ep_sfs)))
        mean_met = sum(ep_mets) / float(max(1, len(ep_mets)))
        pid.update((mean_sf - cfg.cost_tol) + cfg.miss_err_weight * (1.0 - mean_met), strictly_feasible=(mean_met >= 0.999 and mean_sf <= cfg.cost_tol))

        if it in val_iters:
            r_met, r_sf, r_asy, r_wue, r_obj = eval_v8_val_3reg(theta, val_cfg, sc, cfg.fair_weight, pol_mode, mask_class_identity=True)
            val_records.append((r_met, r_sf, r_asy, r_wue, r_obj, it, list(theta)))
            curve_pts.append({
                "iter": int(it),
                "train_batches": int((it + 1) * eps_per_it * (cfg.train_episode_ms // 5)),
                "train_ep_met": round(mean_met, 6),
                "val5s_met": round(r_met, 6),
                "val5s_async_timely": round(r_asy, 6),
                "pid_lam": round(pid.lam, 4),
            })

    if tot_fb != 0 or tot_miss != 0:
        raise AssertionError(f"Non-zero fallback/missing map in {arm_key} seed={seed}: {tot_fb}, {tot_miss}")
    tier, best = _select_lex_val(val_records)
    return arm_key, seed, {
        "theta_best": list(best[6]),
        "theta_final": list(theta),
        "meta": {
            "seed": seed,
            "selected_tier": tier,
            "selected_iter": int(best[5]),
            "val5s_met": round(best[0], 6),
            "val5s_async_timely": round(best[2], 6),
            "final_iter_val5s_met": curve_pts[-1]["val5s_met"] if curve_pts else 0.0,
            "final_iter_val5s_async_timely": curve_pts[-1]["val5s_async_timely"] if curve_pts else 0.0,
            "curve": curve_pts,
        },
    }


def _train_lin44_worker(args: Tuple[int, bool]) -> Tuple[int, List[float], dict]:
    seed, smoke = args
    w, meta = train_linear_v8_cem_seed(seed=seed, enable_multiscale_dr=True, smoke=smoke)
    return seed, w, meta


def measure_c99_latency_v8(theta: Sequence[float], smoke: bool = False) -> dict:
    """Measure warmup-stabilized ISO C99 `PredVqV8Ctx` kernel latency (`12,240` batches = `12` eps x `1,020` batches)."""
    compile_v8_c99_kernel()
    lib = load_v8_c99_lib()
    sc = SeedSplitConfig()
    n_eps = 2 if smoke else 12
    out: Dict[str, dict] = {}
    for tag, cfg in [("16ue_nominal", make_v4_cell_config()), ("32ue_congested", make_congested_scaled_cell_config("congested_32ue"))]:
        pol_c = PredVQv8NativeC99Policy(theta, name=f"lat_{tag}")
        pol_py = PredVQCausalPolicy(theta, name=f"py_{tag}")
        # Warmup episode (excluded from steady-state cache/branch-predictor distribution)
        r_wc = run_episode("train", 0, cfg, pol_c, sc, False)
        r_wp = run_episode("train", 0, cfg, pol_py, sc, False)
        if r_wc.decision_trace_sha256 != r_wp.decision_trace_sha256:
            raise AssertionError(f"C99 vs Python SHA-256 mismatch on {tag}!")
        samples_ns: List[int] = []
        for ep in range(1, 1 + n_eps):
            run_episode("train", ep, cfg, pol_c, sc, False)
            samples_ns.extend(pol_c.kernel_latencies_ns)
        samples_ns.sort()
        m = len(samples_ns)

        # Paired Python eager decision latency over the same episodes
        py_ns: List[int] = []
        orig_sel = pol_py.select_grants

        def _timed_py_sel(b, cut_ns, ledger, channel, cfg_in, _fn=orig_sel, _lst=py_ns):
            t_s = time.perf_counter_ns()
            ans = _fn(b, cut_ns, ledger, channel, cfg_in)
            _lst.append(time.perf_counter_ns() - t_s)
            return ans

        pol_py.select_grants = _timed_py_sel  # type: ignore[method-assign]
        for ep in range(1, 1 + n_eps):
            run_episode("train", ep, cfg, pol_py, sc, False)
        py_ns.sort()
        mp = len(py_ns)

        out[tag] = {
            "ctx_bytes": int(lib.predvq_v8_sizeof_ctx()),
            "analytical_wcop": int(lib.predvq_v8_analytical_wcop(cfg.num_ues, cfg.channel.max_grants_per_batch)),
            "n_batches": m,
            "bit_exact_sha256": r_wc.decision_trace_sha256,
            "p50_us": round(samples_ns[int(0.50 * (m - 1))] / 1000.0, 3),
            "p99_us": round(samples_ns[int(0.99 * (m - 1))] / 1000.0, 3),
            "p999_us": round(samples_ns[int(0.999 * (m - 1))] / 1000.0, 3),
            "max_us": round(samples_ns[-1] / 1000.0, 3),
            "exceed_500us_count": sum(1 for x in samples_ns if x > 500_000),
            "python_eager_p50_us": round(py_ns[int(0.50 * (mp - 1))] / 1000.0, 3),
            "python_eager_p99_us": round(py_ns[int(0.99 * (mp - 1))] / 1000.0, 3),
            "python_eager_max_us": round(py_ns[-1] / 1000.0, 3),
            "python_exceed_500us_count": sum(1 for x in py_ns if x > 500_000),
        }
    return out


def run_stage1_and_stage2_train_dev64(workers: int = 48, smoke: bool = False) -> dict:
    """Execute full 10-seed Stage 1 + Stage 2 strictly on `TRAIN [0..911] -> DEV64 [1016..1079]` (`allow_cert=False`)."""
    t0 = time.perf_counter()
    locks = verify_all_313_prior_locks_untouched()
    compile_v8_c99_kernel()
    compile_v8_cpp_stack()

    seeds = list(E3_SEEDS_10[:2] if smoke else E3_SEEDS_10)
    s1_jobs = [(rg, arm_nm, cm, mc, sd, smoke) for rg in TIMING_CFGS_4 for (arm_nm, cm, mc) in STAGE1_ARMS_5 for sd in seeds]
    s2_rl_jobs = [("predvq_ms", sd, "pred_vq", None, smoke) for sd in seeds] + [
        (f"novq_ms_lam{lam:.1f}", sd, "no_vq", lam, smoke) for lam in NOVQ_LAM_SWEEP_4 for sd in seeds
    ]
    s2_lin_jobs = [(sd, smoke) for sd in seeds]

    s1_raw: Dict[str, Dict[str, Dict[str, dict]]] = {rg: {a[0]: {} for a in STAGE1_ARMS_5} for rg in TIMING_CFGS_4}
    s2_ckpt_best: Dict[str, Dict[str, List[float]]] = {}
    s2_ckpt_final: Dict[str, Dict[str, List[float]]] = {}
    s2_meta: Dict[str, Dict[str, dict]] = {}
    lin_ckpt: Dict[str, List[float]] = {}
    lin_meta: Dict[str, dict] = {}

    with ProcessPoolExecutor(max_workers=max(1, workers)) as pool:
        f_s1 = [pool.submit(_stage1_worker, j) for j in s1_jobs]
        f_rl = [pool.submit(_train_v8_multiscale_with_curves_worker, j) for j in s2_rl_jobs]
        f_ln = [pool.submit(_train_lin44_worker, j) for j in s2_lin_jobs]

        for f in as_completed(f_s1):
            rg, arm_nm, sd, d = f.result()
            s1_raw[rg][arm_nm][str(sd)] = d
        for f in as_completed(f_rl):
            ak, sd, d = f.result()
            s2_ckpt_best.setdefault(ak, {})[str(sd)] = d["theta_best"]
            s2_ckpt_final.setdefault(ak, {})[str(sd)] = d["theta_final"]
            s2_meta.setdefault(ak, {})[str(sd)] = d["meta"]
        for f in as_completed(f_ln):
            sd, w, m = f.result()
            lin_ckpt[str(sd)] = w
            lin_meta[str(sd)] = m

    s1_summary: Dict[str, dict] = {}
    for rg in TIMING_CFGS_4:
        rd: Dict[str, dict] = {}
        for arm_nm, _, _ in STAGE1_ARMS_5:
            m_sla = [s1_raw[rg][arm_nm][str(sd)]["ep_nom_sla"] for sd in seeds]
            m_asy = [s1_raw[rg][arm_nm][str(sd)]["ep_nom_asy"] for sd in seeds]
            m_wue = [s1_raw[rg][arm_nm][str(sd)]["ep_nom_wue"] for sd in seeds]
            m_b20 = [s1_raw[rg][arm_nm][str(sd)]["ep_bler20_sla"] for sd in seeds]
            m_ba = [s1_raw[rg][arm_nm][str(sd)]["ep_bler20_asy"] for sd in seeds]
            rd[arm_nm] = {
                "nom_sla": clustered_mean_ci95(m_sla, seed=101),
                "nom_async": clustered_mean_ci95(m_asy, seed=102),
                "nom_wue": clustered_mean_ci95(m_wue, seed=103),
                "bler20_sla": clustered_mean_ci95(m_b20, seed=104),
                "bler20_async": clustered_mean_ci95(m_ba, seed=105),
            }
        for ref_nm in ("PredVQ_RL", "PredVQ_WithClassID"):
            for b_nm in ("StaticClass_CPT_Only", "HARQSlack_AnalyticTau", "Unconditional_U1"):
                rd[f"h2h_{ref_nm}_vs_{b_nm}_nom_sla"] = paired_dual_stats_v75(
                    [s1_raw[rg][ref_nm][str(sd)]["ep_nom_sla"] for sd in seeds],
                    [s1_raw[rg][b_nm][str(sd)]["ep_nom_sla"] for sd in seeds],
                    n_boot=4000, seed=111,
                )
                rd[f"h2h_{ref_nm}_vs_{b_nm}_nom_async"] = paired_dual_stats_v75(
                    [s1_raw[rg][ref_nm][str(sd)]["ep_nom_asy"] for sd in seeds],
                    [s1_raw[rg][b_nm][str(sd)]["ep_nom_asy"] for sd in seeds],
                    n_boot=4000, seed=112,
                )
                rd[f"h2h_{ref_nm}_vs_{b_nm}_bler20_sla"] = paired_dual_stats_v75(
                    [s1_raw[rg][ref_nm][str(sd)]["ep_bler20_sla"] for sd in seeds],
                    [s1_raw[rg][b_nm][str(sd)]["ep_bler20_sla"] for sd in seeds],
                    n_boot=4000, seed=113,
                )
        s1_summary[rg] = rd

    V8_OUT_DIR.mkdir(parents=True, exist_ok=True)
    write_json(V8_STAGE1_BUNDLE, {
        "seeds": seeds,
        "smoke": smoke,
        "summary_dev64": s1_summary,
        "checkpoints_best": {
            rg: {arm_nm: {str(sd): s1_raw[rg][arm_nm][str(sd)]["theta_best"] for sd in seeds} for arm_nm, _, _ in STAGE1_ARMS_5}
            for rg in TIMING_CFGS_4
        },
    })
    write_json(V8_STAGE2_BUNDLE, {
        "seeds": seeds,
        "smoke": smoke,
        "checkpoints_best_val": s2_ckpt_best,
        "checkpoints_final_iter": s2_ckpt_final,
        "training_meta_and_curves": s2_meta,
        "linear_v8_44p_checkpoints": lin_ckpt,
        "linear_v8_44p_meta": lin_meta,
    })

    c99_lat = measure_c99_latency_v8(s2_ckpt_best["predvq_ms"][str(seeds[0])], smoke=smoke)
    pvq_curves = [s2_meta["predvq_ms"][str(sd)]["curve"] for sd in seeds if s2_meta["predvq_ms"][str(sd)].get("curve")]
    mean_pvq_curve: List[dict] = []
    if pvq_curves:
        n_pts = len(pvq_curves[0])
        for idx_c in range(n_pts):
            mean_pvq_curve.append({
                "iter": int(pvq_curves[0][idx_c]["iter"]),
                "train_batches": int(pvq_curves[0][idx_c]["train_batches"]),
                "train_ep_met_mean": round(sum(c[idx_c]["train_ep_met"] for c in pvq_curves) / len(pvq_curves), 6),
                "val5s_met_mean": round(sum(c[idx_c]["val5s_met"] for c in pvq_curves) / len(pvq_curves), 6),
                "val5s_async_timely_mean": round(sum(c[idx_c]["val5s_async_timely"] for c in pvq_curves) / len(pvq_curves), 6),
                "pid_lam_mean": round(sum(c[idx_c]["pid_lam"] for c in pvq_curves) / len(pvq_curves), 4),
            })
    dev_doc = {
        "prior_locks": locks,
        "wall_seconds": round(time.perf_counter() - t0, 2),
        "stage1_4timing_dev64": s1_summary,
        "mean_predvq_learning_curve": mean_pvq_curve,
        "c99_kernel_latency": c99_lat,
    }
    write_json(V8_DEV64_SUMMARY, dev_doc)
    return dev_doc


# ---------------------------------------------------------------------------
# 3. Policy Factory, Pre-Registration Protocol Lock, & Blind `CERT18` (`N = 104`)
# ---------------------------------------------------------------------------

def _load_v8_bundles(s1_path: Path = V8_STAGE1_BUNDLE, s2_path: Path = V8_STAGE2_BUNDLE, qmix_path: Path = V74_QMIX_5S_BUNDLE) -> dict:
    return {
        "s1": json.loads(s1_path.read_text(encoding="utf-8")),
        "s2": json.loads(s2_path.read_text(encoding="utf-8")),
        "qmix": json.loads(qmix_path.read_text(encoding="utf-8")),
        "v7_rules": json.loads(V7_OARCV5_RULES.read_text(encoding="utf-8")),
        "becker10": json.loads(V73_BECKER_10SEED_BUNDLE.read_text(encoding="utf-8")),
    }


def _make_v8_policy(arm: str, seed: int, bundles: dict):
    ss = str(seed)
    s2b = bundles["s2"]["checkpoints_best_val"]
    s2f = bundles["s2"]["checkpoints_final_iter"]
    if arm == "PredVQ_RL_Adapt":
        return PredVQv8NativeC99Policy(s2b["predvq_ms"][ss], name=f"{arm}_s{seed}", mode="pred_vq", fixed_risk_s=None)
    if arm == "PredVQ_RL_FinalIter":
        return PredVQv8NativeC99Policy(s2f["predvq_ms"][ss], name=f"{arm}_s{seed}", mode="pred_vq", fixed_risk_s=None)
    if arm.startswith("PredVQ_RL_s"):
        sv = float(arm.split("PredVQ_RL_s")[1])
        return PredVQv8NativeC99Policy(s2b["predvq_ms"][ss], name=f"{arm}_s{seed}", mode="pred_vq", fixed_risk_s=sv)
    if arm == "Shielded_PredVQ_Backstop":
        return ShieldedPredVQPolicy(s2b["predvq_ms"][ss], name=f"{arm}_s{seed}", r_min=3, r_stress=5)
    if arm.startswith("NoVQ_v8_lam"):
        lam_s = arm.split("NoVQ_v8_lam")[1]
        return PredVQv8NativeC99Policy(s2b[f"novq_ms_lam{lam_s}"][ss], name=f"{arm}_s{seed}", mode="no_vq", fixed_risk_s=1.0, enable_la_vq_term=False)
    if arm == "HARQSlack_AnalyticTau_Cfg1":
        return PredVQv8NativeC99Policy(bundles["s1"]["checkpoints_best"]["cfg1_colocated_k2"]["HARQSlack_AnalyticTau"][ss], name=f"{arm}_s{seed}", mode="settled_vq", fixed_risk_s=None, mask_class_identity=False)
    if arm == "Unconditional_U1_Cfg1":
        return PredVQv8NativeC99Policy(bundles["s1"]["checkpoints_best"]["cfg1_colocated_k2"]["Unconditional_U1"][ss], name=f"{arm}_s{seed}", mode="settled_vq", fixed_risk_s=None, mask_class_identity=False)
    if arm == "LinearIdxV8_44p":
        return LinearIdxV8Policy(bundles["s2"]["linear_v8_44p_checkpoints"][ss], name=f"{arm}_s{seed}")
    if arm == "HardPLC_PredVQ_Hybrid":
        return HardPLCPredVQHybridPolicy(s2b["predvq_ms"][ss], name=f"{arm}_s{seed}", mode="pred_vq", fixed_risk_s=None)
    if arm == "FixedPLCPrio_PureVQDPP":
        vp = bundles["v7_rules"]["best_vqdpp"]["params"]
        return FixedPLCPriorityPureVQDPPPolicy(vp, name=arm, r_stress=5)
    if arm == "CausalExact1Batch_BnB_v2":
        return CausalExact1BatchBnBv2Policy(name=arm, r_stress=5)
    if arm == "QMIX_2Tier_5s_FullShell":
        return LGQPQMix2TierFullOARCShellPolicy(bundles["qmix"]["agent_checkpoints_best_val"][ss], name=f"{arm}_s{seed}", r_stress=5)
    if arm == "QMIX_2Tier_5s_Unshielded":
        return LGQPQMix2TierPolicy(bundles["qmix"]["agent_checkpoints_best_val"][ss], name=f"{arm}_s{seed}")
    if arm == "Becker2025_HybridCG_10s":
        return Becker2025HybridCGDynPolicy(bundles["becker10"]["params_by_seed"][ss], name=f"{arm}_s{seed}")
    if arm == "CG_Type1_PF":
        return CGType1PFBaseline()
    raise ValueError(f"Unknown v8 arm={arm!r}")


def _required_v8_pre_lock_inputs(s1_path: Path = V8_STAGE1_BUNDLE, s2_path: Path = V8_STAGE2_BUNDLE, qmix_path: Path = V74_QMIX_5S_BUNDLE) -> Tuple[Path, ...]:
    return (
        Path("r20_6g_tsn/std_rl/v8_predvq_core.py"),
        Path("r20_6g_tsn/std_rl/v8_baselines_and_c99.py"),
        Path("r20_6g_tsn/std_rl/v8_cert18_core_and_study.py"),
        C99_V8_SRC,
        CPP_V8_SRC,
        s1_path,
        s2_path,
        qmix_path,
    )


def freeze_v8_cert18_protocol(
    protocol_path: Path = V8_PROTOCOL_PATH,
    s1_path: Path = V8_STAGE1_BUNDLE,
    s2_path: Path = V8_STAGE2_BUNDLE,
    qmix_path: Path = V74_QMIX_5S_BUNDLE,
    smoke_mode: bool = False,
) -> dict:
    if not smoke_mode:
        verify_all_313_prior_locks_untouched()
        for out_p in (V8_DETAILS_PATH, V8_SUMMARY_PATH, V8_REPORT_PATH, V8_RECEIPT_PATH, V8_LOCK_PATH):
            if out_p.exists():
                raise RuntimeError(f"Pre-registration violated: {out_p} already exists before protocol freeze!")
    hashes = {p.as_posix(): sha256_file(p) for p in _required_v8_pre_lock_inputs(s1_path, s2_path, qmix_path)}
    lines = [
        "# Pre-Registered Virgin Blind Confirmation Protocol (`v8` — `CERT18 = cert[2896..2999]`, `N = 104`)",
        "",
        f"- **UTC Timestamp Locked**: `{datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')}`",
        "- **Target Blind Slice**: `cert[2896..2999]` (`split='cert'`, `N = 104` untouched episodes; final virgin slice in `cert[2000..2999]`).",
        "- **Zero Retraining**: All neural & linear weights (`v8_stage1_4timing_10seeds_dev64.json`, `v8_stage2_multiscale_pareto_10seeds.json`, `v74_qmix_5s_stabilized_10seeds_curves.json`) were trained strictly on `TRAIN [0..911]` and validated on `DEV64 [1016..1079]` (`allow_cert=False`) BEFORE locking this file.",
        "- **Primary Autonomous Deployment Operating Point**: `PredVQ_RL_Adapt` (`246` params, `0.00%` rule override, HARQ-Survival Predictive VQ + causal risk-conditioned `s(b)`).",
        "- **Single Pre-Registered Primary Confirmatory Family (`Global Holm-Bonferroni m = 6, FWER <= 0.05`)**:",
        "  1. `H1_VQ_Stress_Gain`: `PredVQ_RL_Adapt` vs. `NoVQ_v8_lam6.0` on `3-Stress` All-Met SLA (`0.00%` override);",
        "  2. `H2_Contract_vs_StaticClass`: `PredVQ_RL` vs. `StaticClass_CPT_Only` on `cfg4_continuous_nonaligned` (`Nominal Async Timely Rate`, fixed pre-registered endpoint);",
        "  3. `H3_PureRule_Gain`: `PredVQ_RL_Adapt` vs. `FixedPLCPrio_PureVQDPP` (`Nominal Async Timely Rate`);",
        "  4. `H4_MARL_QMIX_Gain`: `PredVQ_RL_Adapt` vs. `QMIX_2Tier_5s_FullShell` (`Nominal Async Timely Rate`);",
        "  5. `H5_ExactBnB_Gain`: `PredVQ_RL_Adapt` vs. `CausalExact1Batch_BnB_v2` (`Nominal Async Timely Rate`);",
        "  6. `H6_Autonomous_vs_HardPLCHybrid_PLCHeavy`: `PredVQ_RL_Adapt` vs. `HardPLC_PredVQ_Hybrid` on `mix_plc_heavy` (`Async Timely Rate`).",
        "- **Mandatory Complete-Metric Reporting Rule**: Every table and experiment MUST co-report ALL primary metrics (`SLA`, `Async Timely`, and `Stress / BLER20`); selective omission of unfavorable metrics is strictly prohibited.",
        "",
        "## Pre-Execution Input SHA-256 Hashes (`0` Post-Lock Edits Enforced)",
        "",
    ]
    for k, v in hashes.items():
        lines.append(f"- `{k}`: `{v}`")
    protocol_path.parent.mkdir(parents=True, exist_ok=True)
    protocol_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"protocol_path": protocol_path.as_posix(), "protocol_sha256": sha256_file(protocol_path), "hashes": hashes}


def verify_v8_pre_exec_hashes(
    protocol_path: Path = V8_PROTOCOL_PATH,
    s1_path: Path = V8_STAGE1_BUNDLE,
    s2_path: Path = V8_STAGE2_BUNDLE,
    qmix_path: Path = V74_QMIX_5S_BUNDLE,
) -> str:
    txt = protocol_path.read_text(encoding="utf-8")
    for p in _required_v8_pre_lock_inputs(s1_path, s2_path, qmix_path):
        cur = sha256_file(p)
        if f"- `{p.as_posix()}`: `{cur}`" not in txt:
            raise RuntimeError(f"Post-lock modification detected for {p.as_posix()} against {protocol_path}!")
    return sha256_file(protocol_path)


def _run_episode_indep_eesm_v8(split: str, ep_id: int, cfg: CellConfig, policy, seed_cfg: SeedSplitConfig, channel, allow_cert: bool):
    buf_cls = env_mod._PrivateUEBuffer
    orig_build = buf_cls.build_tb

    def _wrapped_build(self_b, slot_start_ns: int, capacity_bytes: int):
        attempt, segs, used_b, b_idx = orig_build(self_b, slot_start_ns, capacity_bytes)
        if used_b > 0:
            channel.notify_active_tb_cap(capacity_bytes)
        return attempt, segs, used_b, b_idx

    buf_cls.build_tb = _wrapped_build  # type: ignore[method-assign]
    try:
        return run_episode(split, ep_id, cfg, policy, seed_cfg, allow_cert, custom_channel=channel)
    finally:
        buf_cls.build_tb = orig_build  # type: ignore[method-assign]


def _v8_gen_worker(args) -> Tuple[str, str, int, List[float], List[float], List[float]]:
    scen, arm, sd, pol, split_nm, eps, allow_cert = args
    sc = SeedSplitConfig()
    if scen in ("eesm_nom", "eesm_olla", "eesm_bler20"):
        mm = {"eesm_nom": "eesm_nom", "eesm_olla": "eesm_olla_shock", "eesm_bler20": "eesm_bler20"}
        mets, asys, prbs = [], [], []
        for ep in eps:
            ce, che = make_indep_eesm_cfg_and_channel(mm[scen], split_nm, ep)
            r = _run_episode_indep_eesm_v8(split_nm, ep, ce, pol, sc, che, allow_cert)
            mets.append(1.0 if r.all_protected_slas_met else 0.0)
            asys.append(float(r.class_timely_rate["async_event"]))
            prbs.append(float(r.prb_utilization))
        return scen, arm, sd, mets, asys, prbs

    if scen == "fixed_res_20ue":
        cfg = make_scaled_cell_config("load_20ue")
    elif scen in ("congested_24ue", "congested_32ue"):
        cfg = make_congested_scaled_cell_config(scen)
    elif scen == "scale_24ue":
        cfg = make_scaled_cell_config("bw30_24ue")
    elif scen == "scale_32ue":
        cfg = make_scaled_cell_config("bw40_32ue")
    elif scen == "mix_plc_heavy":
        cfg = make_shifted_mix_cfg("mix_plc_heavy")
    elif scen in ("multicell_ici_surge", "unaligned_2hop_tsn"):
        cfg = make_v4_cell_config(5_000 * MS)
    else:
        raise ValueError(f"Unknown scenario={scen!r}")

    mets, asys, prbs = [], [], []
    for ep in eps:
        if scen == "multicell_ici_surge":
            ch_i = MultiCellICIChannel(split_nm, ep, cfg.num_ues, cfg.total_batches, cfg.channel)
            r = run_episode(split_nm, ep, cfg, pol, sc, allow_cert, custom_channel=ch_i)
        elif scen == "unaligned_2hop_tsn":
            port = UnalignedTwoHopTandemTSNPort(cfg.tsn, split_nm, ep, cfg)
            r = run_episode_c6_custom_tsn(split_nm, ep, cfg, pol, port, sc, allow_cert, wired_xt_frames_per_cycle=3, wired_xt_wire_bytes=400).base
        else:
            r = run_episode(split_nm, ep, cfg, pol, sc, allow_cert)
        mets.append(1.0 if r.all_protected_slas_met else 0.0)
        asys.append(float(r.class_timely_rate["async_event"]))
        prbs.append(float(r.prb_utilization))
    return scen, arm, sd, mets, asys, prbs


def _v8_timing_blind_worker(args: Tuple[str, str, str, bool, int, List[float], str, Sequence[int], bool]) -> Tuple[str, str, int, dict]:
    rg_tag, arm_nm, pol_mode, mask_cls, sd, th, split_nm, eps, allow_cert = args
    pol = PredVQv8NativeC99Policy(th, name=f"blind_{arm_nm}_{sd}", mode=pol_mode, fixed_risk_s=None, mask_class_identity=mask_cls)
    sc = SeedSplitConfig()
    eval_cfg = make_timing_regime_cell_config(rg_tag, 5_000 * MS)
    bler_cfg = replace(eval_cfg, channel=replace(eval_cfg.channel, bler_init=0.20, min_mcs=5))
    nonaligned = rg_tag == "cfg4_continuous_nonaligned"
    ns_l, na_l, nw_l, bs_l, ba_l = [], [], [], [], []
    for ep in eps:
        cm, bats = (build_nonaligned_phase_messages(split_nm, ep, eval_cfg) if nonaligned else (None, None))
        rn = run_episode_with_tscai_bats(split_nm, ep, eval_cfg, pol, sc, allow_cert, bats_ns=bats, custom_messages=cm)
        ns_l.append(1.0 if rn.all_protected_slas_met else 0.0)
        na_l.append(float(rn.class_timely_rate["async_event"]))
        nw_l.append(float(rn.class_worst_ue_rate["async_event"]))
        rb = run_episode_with_tscai_bats(split_nm, ep, bler_cfg, pol, sc, allow_cert, bats_ns=bats, custom_messages=cm)
        bs_l.append(1.0 if rb.all_protected_slas_met else 0.0)
        ba_l.append(float(rb.class_timely_rate["async_event"]))
    return rg_tag, arm_nm, sd, {"nom_sla": ns_l, "nom_asy": na_l, "nom_wue": nw_l, "bler20_sla": bs_l, "bler20_asy": ba_l}


def _cpp_v8_worker(args):
    rg_nm, pol_specs, out_str, ep_s, ep_c, sync_str = args
    doc = run_standalone_cpp17_stack_v8(
        pol_specs, Path(out_str), ep_start=ep_s, ep_count=ep_c, regime=rg_nm,
        sync_episodes_path=(Path(sync_str) if sync_str else None),
    )
    return rg_nm, doc["results"]


def detect_v8_boundaries(gen_summary: Dict[str, dict], ref_arm: str = "PredVQ_RL_Adapt") -> dict:
    sla_higher: List[dict] = []
    asy_higher: List[dict] = []
    comp_arms = ("LinearIdxV8_44p", "FixedPLCPrio_PureVQDPP", "NoVQ_v8_lam6.0", "QMIX_2Tier_5s_Unshielded", "HardPLC_PredVQ_Hybrid")
    for sc_n, g in gen_summary.items():
        r_sla = g[ref_arm]["sla"]["mean"]
        r_asy = g[ref_arm]["async_timely"]["mean"]
        for ba in comp_arms:
            if ba not in g:
                continue
            b_sla = g[ba]["sla"]["mean"]
            b_asy = g[ba]["async_timely"]["mean"]
            if b_sla - r_sla >= 0.01:
                sla_higher.append({"scenario": sc_n, "baseline_arm": ba, "ref_minus_base_sla_pp": round((r_sla - b_sla) * 100.0, 2)})
            if b_asy - r_asy >= 0.0025 and b_sla >= 0.95:
                asy_higher.append({
                    "scenario": sc_n,
                    "baseline_arm": ba,
                    "ref_minus_base_async_pp": round((r_asy - b_asy) * 100.0, 2),
                    "baseline_sla_pct": round(b_sla * 100.0, 2),
                })
    return {
        "universal_dominance_across_all_regimes": (len(sla_higher) == 0 and len(asy_higher) == 0),
        "scenarios_where_baseline_sla_exceeds_proposed": sla_higher,
        "scenarios_where_feasible_baseline_async_exceeds_proposed": asy_higher,
    }


def execute_v8_cert18_blind(
    out_dir: Path = V8_OUT_DIR,
    s1_path: Path = V8_STAGE1_BUNDLE,
    s2_path: Path = V8_STAGE2_BUNDLE,
    qmix_path: Path = V74_QMIX_5S_BUNDLE,
    protocol_path: Path = V8_PROTOCOL_PATH,
    workers: int = 48,
    smoke_mode: bool = False,
) -> dict:
    t0 = time.perf_counter()
    locks = verify_all_313_prior_locks_untouched() if not smoke_mode else {"total": 313}
    prot_sha = verify_v8_pre_exec_hashes(protocol_path, s1_path, s2_path, qmix_path)

    details_path = out_dir / V8_DETAILS_PATH.name
    summary_path = out_dir / V8_SUMMARY_PATH.name
    report_path = out_dir / V8_REPORT_PATH.name
    receipt_path = out_dir / V8_RECEIPT_PATH.name
    lock_path = out_dir / V8_LOCK_PATH.name

    if not smoke_mode:
        for p_chk in (details_path, summary_path, report_path, receipt_path, lock_path):
            if p_chk.exists():
                raise RuntimeError(f"One-shot CERT18 guard: refusing overwrite of existing {p_chk}!")

    compile_v8_c99_kernel()
    compile_v8_cpp_stack()
    bundles = _load_v8_bundles(s1_path, s2_path, qmix_path)
    split_nm = "train" if smoke_mode else "cert"
    eps = (0, 1, 2, 3) if smoke_mode else V8_CERT18_EPISODES
    allow_cert = not smoke_mode
    seeds = tuple(int(s) for s in (bundles["s2"]["seeds"][:2] if smoke_mode else bundles["s2"]["seeds"]))

    det_arms = {"FixedPLCPrio_PureVQDPP", "CausalExact1Batch_BnB_v2", "CG_Type1_PF"}
    main_arms = [
        "CausalExact1Batch_BnB_v2",
        "FixedPLCPrio_PureVQDPP",
        "CG_Type1_PF",
        "PredVQ_RL_Adapt",
        "PredVQ_RL_FinalIter",
        *(f"PredVQ_RL_s{sv:.2f}" for sv in PARETO_RISK_S_5),
        "Shielded_PredVQ_Backstop",
        "HARQSlack_AnalyticTau_Cfg1",
        "Unconditional_U1_Cfg1",
        *(f"NoVQ_v8_lam{lam:.1f}" for lam in NOVQ_LAM_SWEEP_4),
        "LinearIdxV8_44p",
        "HardPLC_PredVQ_Hybrid",
        "QMIX_2Tier_5s_FullShell",
        "QMIX_2Tier_5s_Unshielded",
        "Becker2025_HybridCG_10s",
    ]
    gen_scenarios = [
        "mix_plc_heavy",
        "fixed_res_20ue",
        "congested_24ue",
        "congested_32ue",
        "scale_24ue",
        "scale_32ue",
        "multicell_ici_surge",
        "unaligned_2hop_tsn",
        "eesm_nom",
        "eesm_olla",
        "eesm_bler20",
    ]
    gen_arms = [
        "FixedPLCPrio_PureVQDPP",
        "PredVQ_RL_Adapt",
        "Shielded_PredVQ_Backstop",
        "NoVQ_v8_lam6.0",
        "LinearIdxV8_44p",
        "HardPLC_PredVQ_Hybrid",
        "QMIX_2Tier_5s_Unshielded",
    ]

    ind_r_by: Dict[str, Dict[str, list]] = {}
    sh_r_by: Dict[str, Dict[str, dict]] = {}
    gen_ep_by: Dict[str, Dict[str, Dict[str, dict]]] = {sc_n: {} for sc_n in gen_scenarios}
    blind_t_raw: Dict[str, Dict[str, Dict[str, dict]]] = {rg: {a[0]: {} for a in STAGE1_ARMS_5} for rg in ("cfg2_splitmac_k3", "cfg3_mixed_intraclass", "cfg4_continuous_nonaligned")}

    with ProcessPoolExecutor(max_workers=max(1, workers)) as pool:
        f_main = []
        for arm in main_arms:
            s_list = (seeds[0],) if arm in det_arms else seeds
            for sd in s_list:
                f_main.append(pool.submit(_c8_main_worker, (arm, sd, _make_v8_policy(arm, sd, bundles), C8_SHIFTS, split_nm, eps, allow_cert)))
        f_gen = []
        for sc_n in gen_scenarios:
            for arm in gen_arms:
                s_list = (seeds[0],) if arm in det_arms else seeds
                for sd in s_list:
                    f_gen.append(pool.submit(_v8_gen_worker, (sc_n, arm, sd, _make_v8_policy(arm, sd, bundles), split_nm, eps, allow_cert)))
        f_tim = []
        for rg in ("cfg2_splitmac_k3", "cfg3_mixed_intraclass", "cfg4_continuous_nonaligned"):
            for arm_nm, cm, mc in STAGE1_ARMS_5:
                pm = "pred_vq" if cm == "pred_vq" else "settled_vq"
                for sd in seeds:
                    th_rg = bundles["s1"]["checkpoints_best"][rg][arm_nm][str(sd)]
                    f_tim.append(pool.submit(_v8_timing_blind_worker, (rg, arm_nm, pm, mc, sd, th_rg, split_nm, eps, allow_cert)))

        for f in as_completed(f_main):
            arm, sd, _ia, ir, _sa, sr = f.result()
            ind_r_by.setdefault(arm, {})[str(sd)] = ir
            sh_r_by.setdefault(arm, {})[str(sd)] = sr
        for f in as_completed(f_gen):
            sc_n, arm, sd, ms_l, as_l, pr_l = f.result()
            gen_ep_by[sc_n].setdefault(arm, {})[str(sd)] = {"met": ms_l, "asy": as_l, "prb": pr_l}
        for f in as_completed(f_tim):
            rg, arm_nm, sd, d = f.result()
            blind_t_raw[rg][arm_nm][str(sd)] = d

    # Measure exact override rate of `Shielded_PredVQ_Backstop` on `nom_16ue` (`PredVQ_RL_Adapt` is identically `0.0`)
    sc_ovr = SeedSplitConfig()
    cfg_ovr = make_v4_cell_config()
    sh_ovr_Pol = ShieldedPredVQPolicy(bundles["s2"]["checkpoints_best_val"]["predvq_ms"][str(seeds[0])])
    for ep in eps[: min(16, len(eps))]:
        run_episode(split_nm, ep, cfg_ovr, sh_ovr_Pol, sc_ovr, allow_cert)
    shield_ovr_frac = sh_ovr_Pol.n_batches_overridden / float(max(1, sh_ovr_Pol.n_batches_total))

    panel_a: Dict[str, dict] = {}
    for arm in main_arms:
        s_list = (seeds[0],) if arm in det_arms else seeds
        m_met = _mat_ind(ind_r_by[arm], eps, "met")
        m_plc = _mat_ind(ind_r_by[arm], eps, "plc")
        m_vis = _mat_ind(ind_r_by[arm], eps, "vis")
        m_asy = _mat_ind(ind_r_by[arm], eps, "async")
        m_wue = _mat_ind(ind_r_by[arm], eps, "wue")
        m_str = _mat_stress3(sh_r_by[arm])
        m_b20 = _mat_shift(sh_r_by[arm], C5_STRESS_3[0], "met")
        m_b20_plc = _mat_shift(sh_r_by[arm], C5_STRESS_3[0], "plc")
        m_b20_vis = _mat_shift(sh_r_by[arm], C5_STRESS_3[0], "vis")
        m_osh = _mat_shift(sh_r_by[arm], C5_STRESS_3[1], "met")
        m_rec = _mat_shift(sh_r_by[arm], C5_STRESS_3[2], "met")
        slips, tot_r = _rollout_slip_counts_ind(ind_r_by[arm])
        ovr = shield_ovr_frac if arm == "Shielded_PredVQ_Backstop" else 0.0
        panel_a[arm] = {
            "n_seeds": len(s_list),
            "nom_met": clustered_mean_ci95(m_met, seed=201),
            "nom_cpt_pkt_timely": clustered_mean_ci95(m_plc, seed=210),
            "nom_pvi_pkt_timely": clustered_mean_ci95(m_vis, seed=211),
            "async_timely": clustered_mean_ci95(m_asy, seed=202),
            "async_wue": clustered_mean_ci95(m_wue, seed=203),
            "stress3_met": clustered_mean_ci95(m_str, seed=204),
            "bler20_met": clustered_mean_ci95(m_b20, seed=205),
            "bler20_cpt_pkt_timely": clustered_mean_ci95(m_b20_plc, seed=206),
            "bler20_pvi_pkt_timely": clustered_mean_ci95(m_b20_vis, seed=207),
            "olla_shock_met": clustered_mean_ci95(m_osh, seed=208),
            "recov10s_met": clustered_mean_ci95(m_rec, seed=209),
            "batch_override_frac": round(ovr, 6),
            "indist_slips": int(slips),
            "indist_total_rollouts": int(tot_r),
        }

    # Panel B: Blind Multi-Timing & Continuous Contract Attribution (`CERT18`)
    panel_b_timing: Dict[str, dict] = {}
    for rg, rd_raw in blind_t_raw.items():
        rd_out: Dict[str, dict] = {}
        for arm_nm, _, _ in STAGE1_ARMS_5:
            rd_out[arm_nm] = {
                "nom_sla": clustered_mean_ci95([rd_raw[arm_nm][str(sd)]["nom_sla"] for sd in seeds], seed=301),
                "nom_async": clustered_mean_ci95([rd_raw[arm_nm][str(sd)]["nom_asy"] for sd in seeds], seed=302),
                "nom_wue": clustered_mean_ci95([rd_raw[arm_nm][str(sd)]["nom_wue"] for sd in seeds], seed=303),
                "bler20_sla": clustered_mean_ci95([rd_raw[arm_nm][str(sd)]["bler20_sla"] for sd in seeds], seed=304),
                "bler20_async": clustered_mean_ci95([rd_raw[arm_nm][str(sd)]["bler20_asy"] for sd in seeds], seed=305),
            }
        for b_nm in ("StaticClass_CPT_Only", "HARQSlack_AnalyticTau", "Unconditional_U1"):
            rd_out[f"h2h_PredVQ_vs_{b_nm}_nom_sla"] = paired_dual_stats_v75(
                [rd_raw["PredVQ_RL"][str(sd)]["nom_sla"] for sd in seeds],
                [rd_raw[b_nm][str(sd)]["nom_sla"] for sd in seeds], n_boot=10000, seed=311,
            )
            rd_out[f"h2h_PredVQ_vs_{b_nm}_nom_async"] = paired_dual_stats_v75(
                [rd_raw["PredVQ_RL"][str(sd)]["nom_asy"] for sd in seeds],
                [rd_raw[b_nm][str(sd)]["nom_asy"] for sd in seeds], n_boot=10000, seed=312,
            )
            rd_out[f"h2h_PredVQ_vs_{b_nm}_bler20_sla"] = paired_dual_stats_v75(
                [rd_raw["PredVQ_RL"][str(sd)]["bler20_sla"] for sd in seeds],
                [rd_raw[b_nm][str(sd)]["bler20_sla"] for sd in seeds], n_boot=10000, seed=313,
            )
        panel_b_timing[rg] = rd_out

    # Panel C: 11-Scenario Generalization Matrix (`CERT18`)
    gen_summary: Dict[str, dict] = {}
    gen_paired: Dict[str, dict] = {}
    for sc_n in gen_scenarios:
        gen_summary[sc_n] = {}
        for arm in gen_arms:
            s_list = (seeds[0],) if arm in det_arms else seeds
            gen_summary[sc_n][arm] = {
                "n_seeds": len(s_list),
                "sla": clustered_mean_ci95([gen_ep_by[sc_n][arm][str(sd)]["met"] for sd in s_list], seed=401),
                "async_timely": clustered_mean_ci95([gen_ep_by[sc_n][arm][str(sd)]["asy"] for sd in s_list], seed=402),
            }
        mp_sla = [gen_ep_by[sc_n]["PredVQ_RL_Adapt"][str(sd)]["met"] for sd in seeds]
        mp_asy = [gen_ep_by[sc_n]["PredVQ_RL_Adapt"][str(sd)]["asy"] for sd in seeds]
        ml_asy = [gen_ep_by[sc_n]["LinearIdxV8_44p"][str(sd)]["asy"] for sd in seeds]
        mh_asy = [gen_ep_by[sc_n]["HardPLC_PredVQ_Hybrid"][str(sd)]["asy"] for sd in seeds]
        ms_sla = [gen_ep_by[sc_n]["Shielded_PredVQ_Backstop"][str(sd)]["met"] for sd in seeds]
        gen_paired[sc_n] = {
            "PredVQ_minus_LinearIdx44_Async": paired_dual_stats_v75(mp_asy, ml_asy, n_boot=10000, seed=411),
            "PredVQ_minus_HardPLCHybrid_Async": paired_dual_stats_v75(mp_asy, mh_asy, n_boot=10000, seed=412),
            "PredVQ_minus_Shielded_SLA": paired_dual_stats_v75(mp_sla, ms_sla, n_boot=10000, seed=413),
        }
    boundary_ledger = detect_v8_boundaries(gen_summary, ref_arm="PredVQ_RL_Adapt")

    # Pre-Registered Single Primary Confirmatory Family (`Global Holm-Bonferroni m = 6, FWER <= 0.05`)
    # Single fixed non-adaptive pre-registered endpoint for H2: `Nominal Async Timely Rate` on `cfg4_continuous_nonaligned`
    h2_stat = panel_b_timing["cfg4_continuous_nonaligned"]["h2h_PredVQ_vs_StaticClass_CPT_Only_nom_async"]

    conf_m6 = {
        "H1_VQ_Stress_Gain_vs_NoVQ6": paired_dual_stats_v75(
            _mat_stress3(sh_r_by["PredVQ_RL_Adapt"]), _mat_stress3(sh_r_by["NoVQ_v8_lam6.0"]), n_boot=10000, seed=501
        ),
        "H2_Contract_vs_StaticClass_Cfg4": dict(h2_stat),
        "H3_PureRule_Gain_vs_FixedPLCPure": paired_dual_stats_v75(
            _mat_ind(ind_r_by["PredVQ_RL_Adapt"], eps, "async"), _mat_ind(ind_r_by["FixedPLCPrio_PureVQDPP"], eps, "async"), n_boot=10000, seed=503
        ),
        "H4_MARL_Gain_vs_QMIX5s": paired_dual_stats_v75(
            _mat_ind(ind_r_by["PredVQ_RL_Adapt"], eps, "async"), _mat_ind(ind_r_by["QMIX_2Tier_5s_FullShell"], eps, "async"), n_boot=10000, seed=504
        ),
        "H5_ExactBnB_Gain": paired_dual_stats_v75(
            _mat_ind(ind_r_by["PredVQ_RL_Adapt"], eps, "async"), _mat_ind(ind_r_by["CausalExact1Batch_BnB_v2"], eps, "async"), n_boot=10000, seed=505
        ),
        "H6_Autonomous_vs_HardPLCHybrid_PLCHeavy": paired_dual_stats_v75(
            [gen_ep_by["mix_plc_heavy"]["PredVQ_RL_Adapt"][str(sd)]["asy"] for sd in seeds],
            [gen_ep_by["mix_plc_heavy"]["HardPLC_PredVQ_Hybrid"][str(sd)]["asy"] for sd in seeds],
            n_boot=10000, seed=506,
        ),
    }
    _apply_holm_inplace(conf_m6, n_boot=10000)
    n_conf_pass = sum(1 for v in conf_m6.values() if v["sig_holm_005"] and v["mean_diff"] > 0.0)

    # Panel D: Standalone C++17 `v8` across 7 Exact Regimes + Synchronized-Realization Variance Decomposition
    s0 = str(seeds[0])
    vp = bundles["v7_rules"]["best_vqdpp"]["params"]
    vr_hy = [vp["v_async"], vp["base_plc"], vp["base_vis"], vp["w_plc"], vp["w_vis"], vp["w_fair"], vp["prb_pen"]]
    parity_pairs = [
        ({"arm": "PredVQ_RL_Adapt", "seed": seeds[0], "kind": "predvq_v8_mlp", "use_vq": True, "mode_code": 0, "mask_class_id": 1, "fixed_risk_s": -1.0, "eta_pred": 0.15, "theta": bundles["s2"]["checkpoints_best_val"]["predvq_ms"][s0]}, PredVQCausalPolicy(bundles["s2"]["checkpoints_best_val"]["predvq_ms"][s0], "p_pvq")),
        ({"arm": "NoVQ_v8_lam6.0", "seed": seeds[0], "kind": "predvq_v8_mlp", "use_vq": False, "mode_code": 2, "mask_class_id": 1, "fixed_risk_s": 1.0, "eta_pred": 0.15, "theta": bundles["s2"]["checkpoints_best_val"]["novq_ms_lam6.0"][s0]}, PredVQCausalPolicy(bundles["s2"]["checkpoints_best_val"]["novq_ms_lam6.0"][s0], "p_nvq", mode="no_vq")),
        ({"arm": "LinearIdxV8_44p", "seed": seeds[0], "kind": "linear_idx_v8", "use_vq": True, "mode_code": 0, "mask_class_id": 1, "fixed_risk_s": -1.0, "eta_pred": 0.15, "theta": bundles["s2"]["linear_v8_44p_checkpoints"][s0]}, LinearIdxV8Policy(bundles["s2"]["linear_v8_44p_checkpoints"][s0], "p_lin")),
        ({"arm": "HardPLC_PredVQ_Hybrid", "seed": seeds[0], "kind": "hard_plc_predvq_v8", "use_vq": True, "mode_code": 0, "mask_class_id": 1, "fixed_risk_s": -1.0, "eta_pred": 0.15, "theta": bundles["s2"]["checkpoints_best_val"]["predvq_ms"][s0]}, HardPLCPredVQHybridPolicy(bundles["s2"]["checkpoints_best_val"]["predvq_ms"][s0], "p_hp")),
        ({"arm": "CausalExact1Batch_BnB_v2", "seed": 1, "kind": "causal_exact_1batch_bnb", "use_vq": True, "r_min": 3, "r_stress": 5, "hyper": [24.0, 4.5, 1.10, 0.16, 0.28, 0.25, 6.5, 3.0, 2.5]}, CausalExact1BatchBnBv2Policy(r_stress=5)),
        ({"arm": "FixedPLCPrio_PureVQDPP", "seed": 1, "kind": "fixed_plc_pure_vqdpp", "use_vq": True, "r_min": 3, "r_stress": 5, "hyper": vr_hy}, FixedPLCPriorityPureVQDPPPolicy(vp, r_stress=5)),
        ({"arm": "QMIX_2Tier_5s_Unshielded", "seed": seeds[0], "kind": "lgqp_qmix_2tier", "use_vq": True, "r_min": -1, "r_stress": -1, "theta": bundles["qmix"]["agent_checkpoints_best_val"][s0]}, LGQPQMix2TierPolicy(bundles["qmix"]["agent_checkpoints_best_val"][s0], "p_qm")),
        ({"arm": "CG_Type1_PF", "seed": 1, "kind": "cg_type1_pf", "use_vq": False, "r_min": -1, "r_stress": -1}, CGType1PFBaseline()),
    ]

    with tempfile.TemporaryDirectory() as td_par:
        td_p = Path(td_par)
        parity_res = verify_cross_language_grant_parity_v8(parity_pairs, td_p, split_nm="train", ep_id=0, n_snapshots=16 if smoke_mode else 48)
        cpp_specs: List[dict] = []
        for sd in seeds:
            ss = str(sd)
            cpp_specs.extend([
                {"arm": "PredVQ_RL_Adapt", "seed": sd, "kind": "predvq_v8_mlp", "use_vq": True, "mode_code": 0, "mask_class_id": 1, "fixed_risk_s": -1.0, "eta_pred": 0.15, "theta": bundles["s2"]["checkpoints_best_val"]["predvq_ms"][ss]},
                {"arm": "NoVQ_v8_lam6.0", "seed": sd, "kind": "predvq_v8_mlp", "use_vq": False, "mode_code": 2, "mask_class_id": 1, "fixed_risk_s": 1.0, "eta_pred": 0.15, "theta": bundles["s2"]["checkpoints_best_val"]["novq_ms_lam6.0"][ss]},
                {"arm": "LinearIdxV8_44p", "seed": sd, "kind": "linear_idx_v8", "use_vq": True, "mode_code": 0, "mask_class_id": 1, "fixed_risk_s": -1.0, "eta_pred": 0.15, "theta": bundles["s2"]["linear_v8_44p_checkpoints"][ss]},
                {"arm": "HardPLC_PredVQ_Hybrid", "seed": sd, "kind": "hard_plc_predvq_v8", "use_vq": True, "mode_code": 0, "mask_class_id": 1, "fixed_risk_s": -1.0, "eta_pred": 0.15, "theta": bundles["s2"]["checkpoints_best_val"]["predvq_ms"][ss]},
                {"arm": "QMIX_2Tier_5s_Unshielded", "seed": sd, "kind": "lgqp_qmix_2tier", "use_vq": True, "r_min": -1, "r_stress": -1, "theta": bundles["qmix"]["agent_checkpoints_best_val"][ss]},
                {"arm": "QMIX_2Tier_5s_FullShell", "seed": sd, "kind": "lgqp_qmix_2tier", "use_vq": True, "use_oarc_la": True, "r_min": 3, "r_stress": 5, "theta": bundles["qmix"]["agent_checkpoints_best_val"][ss]},
            ])
        cpp_specs.extend([
            {"arm": "CausalExact1Batch_BnB_v2", "seed": 1, "kind": "causal_exact_1batch_bnb", "use_vq": True, "r_min": 3, "r_stress": 5, "hyper": [24.0, 4.5, 1.10, 0.16, 0.28, 0.25, 6.5, 3.0, 2.5]},
            {"arm": "FixedPLCPrio_PureVQDPP", "seed": 1, "kind": "fixed_plc_pure_vqdpp", "use_vq": True, "r_min": 3, "r_stress": 5, "hyper": vr_hy},
            {"arm": "CG_Type1_PF", "seed": 1, "kind": "cg_type1_pf", "use_vq": False, "r_min": -1, "r_stress": -1},
        ])

        cpp_by_reg: Dict[str, dict] = {}
        with ProcessPoolExecutor(max_workers=min(workers, len(CPP_V8_REGIMES_7) + 2)) as pool_c:
            f_cpp = [pool_c.submit(_cpp_v8_worker, (rg, cpp_specs, str(td_p / f"cpp_{rg}.json"), eps[0], len(eps), "")) for rg in CPP_V8_REGIMES_7]
            sync_b20 = export_python_sync_episodes_for_cpp_v8(split_nm, eps, "eesm_bler20", td_p / "sync_eesm_bler20.json", allow_cert=allow_cert)
            f_sync = pool_c.submit(_cpp_v8_worker, ("cpp_16ue_eesm_bler20", [c for c in cpp_specs if c["arm"] in ("PredVQ_RL_Adapt", "NoVQ_v8_lam6.0", "LinearIdxV8_44p")], str(td_p / "cpp_sync_b20.json"), eps[0], len(eps), str(sync_b20)))

            for f in as_completed(f_cpp):
                rg_nm, rows = f.result()
                by_a: Dict[str, List[dict]] = {}
                for r in rows:
                    by_a.setdefault(r["arm"], []).append(r["agg"])
                cpp_by_reg[rg_nm] = {
                    anm: {
                        "n_seeds": len(al),
                        "met": round(sum(x["met"] for x in al) / len(al), 6),
                        "async_timely": round(sum(x["async"] for x in al) / len(al), 6),
                        "wue": round(sum(x["wue"] for x in al) / len(al), 6),
                        "prb": round(sum(x["prb"] for x in al) / len(al), 6),
                        "emp_init_bler": round(sum(x["emp_init_bler"] for x in al) / len(al), 6),
                        "pre_la_init_bler": round(sum(x.get("pre_la_init_bler", x["emp_init_bler"]) for x in al) / len(al), 6),
                    }
                    for anm, al in by_a.items()
                }
            _, sync_rows = f_sync.result()
            by_s: Dict[str, List[dict]] = {}
            for r in sync_rows:
                by_s.setdefault(r["arm"], []).append(r["agg"])
            variance_decomp_eesm_bler20 = {}
            for anm, al in by_s.items():
                py_sla = gen_summary["eesm_bler20"][anm]["sla"]["mean"]
                sync_sla = sum(x["met"] for x in al) / len(al)
                ind_sla = cpp_by_reg["cpp_16ue_eesm_bler20"][anm]["met"]
                variance_decomp_eesm_bler20[anm] = {
                    "python_eesm_sla": round(py_sla, 6),
                    "cpp17_sync_realization_sla": round(sync_sla, 6),
                    "cpp17_indep_splitmix64_sla": round(ind_sla, 6),
                    "stack_mechanics_delta_pp": round((sync_sla - py_sla) * 100.0, 2),
                    "prng_realization_delta_pp": round((ind_sla - sync_sla) * 100.0, 2),
                }

    n_ep = len(eps)
    cp_bounds = {
        "n_independent_episodes": n_ep,
        "two_sided_95_lb_ep_pct": round(clopper_pearson_zero_failure_lb(n_ep, 0.05, True) * 100.0, 2),
        "one_sided_95_lb_ep_pct": round(clopper_pearson_zero_failure_lb(n_ep, 0.05, False) * 100.0, 2),
        "n_episode_subregimes_3x": 3 * n_ep,
        "two_sided_95_lb_subregime_pct": round(clopper_pearson_zero_failure_lb(3 * n_ep, 0.05, True) * 100.0, 2),
    }

    pareto_predvq_curve = [
        {
            "point": lbl,
            "nom_met": panel_a[anm]["nom_met"]["mean"],
            "async_timely": panel_a[anm]["async_timely"]["mean"],
            "bler20_met": panel_a[anm]["bler20_met"]["mean"],
            "stress3_met": panel_a[anm]["stress3_met"]["mean"],
            "batch_override_frac": panel_a[anm]["batch_override_frac"],
        }
        for lbl, anm in (
            [("Adapt_s(b)", "PredVQ_RL_Adapt")]
            + [(f"Fixed_s{sv:.2f}", f"PredVQ_RL_s{sv:.2f}") for sv in PARETO_RISK_S_5]
            + [("Shielded_LexBBF", "Shielded_PredVQ_Backstop")]
        )
    ]
    pareto_novq_curve = [
        {
            "point": f"NoVQ_lam{lam:.1f}",
            "nom_met": panel_a[f"NoVQ_v8_lam{lam:.1f}"]["nom_met"]["mean"],
            "async_timely": panel_a[f"NoVQ_v8_lam{lam:.1f}"]["async_timely"]["mean"],
            "bler20_met": panel_a[f"NoVQ_v8_lam{lam:.1f}"]["bler20_met"]["mean"],
            "stress3_met": panel_a[f"NoVQ_v8_lam{lam:.1f}"]["stress3_met"]["mean"],
            "batch_override_frac": 0.0,
        }
        for lam in NOVQ_LAM_SWEEP_4
    ]

    summary_doc = {
        "study": "v8_predvq_cert18_final_20261206",
        "smoke_mode": smoke_mode,
        "utc_completed": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "wall_seconds": round(time.perf_counter() - t0, 2),
        "prior_locks_verified": locks,
        "protocol_sha256": prot_sha,
        "zero_post_lock_edits": True,
        "evaluation_slice": "train[0..3]" if smoke_mode else "cert[2896..2999]",
        "n_episodes": n_ep,
        "is_untouched_virgin_blind_cert": not smoke_mode,
        "cluster_valid_clopper_pearson_bounds": cp_bounds,
        "primary_confirmatory_family_holm_m6": {
            "family_size_m": len(conf_m6),
            "n_passed": n_conf_pass,
            "ALL_V8_CERT18_CONFIRMATORY_PASS": (n_conf_pass == len(conf_m6)),
            "hypotheses": conf_m6,
        },
        "panel_a_cert18_16ue": panel_a,
        "panel_b_cert18_multi_timing_and_contract": panel_b_timing,
        "panel_c_cert18_generalization_11regimes": gen_summary,
        "panel_c_paired_tests": gen_paired,
        "panel_c_programmatic_boundary_ledger": boundary_ledger,
        "panel_d_cpp17_7regimes": cpp_by_reg,
        "panel_d_eesm_bler20_variance_decomposition": variance_decomp_eesm_bler20,
        "cross_language_parity_8arms": parity_res,
        "pareto_frontier_0override_vs_novq": {
            "PredVQ_SingleModel_RiskConditioned": pareto_predvq_curve,
            "NoVQ_4Model_Retrained_LambdaSweep": pareto_novq_curve,
        },
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    write_json(details_path, {"ind_r_by": ind_r_by, "sh_r_by": sh_r_by, "gen_ep_by": gen_ep_by})
    write_json(summary_path, summary_doc)
    write_json(receipt_path, {
        "executed_once": True,
        "evaluation_slice": summary_doc["evaluation_slice"],
        "n_episodes": n_ep,
        "protocol_sha256": prot_sha,
        "summary_sha256": sha256_file(summary_path),
    })

    rep_lines = [
        "# Final Pre-Registered Virgin Blind Confirmation Report (`v8` — `PredVQ-RL` on `CERT18 = cert[2896..2999]`, `N = 104`)",
        "",
        f"- **Blind Slice**: `{summary_doc['evaluation_slice']}` (`N = {n_ep}` episodes, zero post-lock edits, `313/313` prior locks preserved).",
        f"- **Primary Confirmatory Family (`Global Holm m = 6`)**: **`{n_conf_pass}/{len(conf_m6)}` passed**.",
        f"- **`PredVQ_RL_Adapt` (`0.00%` Override)**: Nominal SLA `{panel_a['PredVQ_RL_Adapt']['nom_met']['mean']*100:.2f}%`, "
        f"Async `{panel_a['PredVQ_RL_Adapt']['async_timely']['mean']*100:.2f}%`, W-UE `{panel_a['PredVQ_RL_Adapt']['async_wue']['mean']*100:.2f}%`, "
        f"`3-Stress` `{panel_a['PredVQ_RL_Adapt']['stress3_met']['mean']*100:.2f}%`, `InF-BLER20` `{panel_a['PredVQ_RL_Adapt']['bler20_met']['mean']*100:.2f}%`, "
        f"`OLLA-Shock` `{panel_a['PredVQ_RL_Adapt']['olla_shock_met']['mean']*100:.2f}%`.",
        f"- **Programmatic Boundary Ledger (`detect_v8_boundaries`)**: `universal_dominance={boundary_ledger['universal_dominance_across_all_regimes']}`, "
        f"`sla_higher_elsewhere={len(boundary_ledger['scenarios_where_baseline_sla_exceeds_proposed'])}`, "
        f"`async_higher_elsewhere={len(boundary_ledger['scenarios_where_feasible_baseline_async_exceeds_proposed'])}`.",
    ]
    report_path.write_text("\n".join(rep_lines) + "\n", encoding="utf-8")

    if not smoke_mode:
        lock_files = [
            Path("r20_6g_tsn/std_rl/v8_predvq_core.py"),
            Path("r20_6g_tsn/std_rl/v8_baselines_and_c99.py"),
            Path("r20_6g_tsn/std_rl/v8_cert18_core_and_study.py"),
            C99_V8_SRC,
            CPP_V8_SRC,
            s1_path,
            s2_path,
            V8_DEV64_SUMMARY,
            protocol_path,
            details_path,
            summary_path,
            report_path,
            receipt_path,
        ]
        write_json(lock_path, {
            "version": "v8_predvq_cert18_final_20261206",
            "prior_locks_verified": 313,
            "files": {p.as_posix(): sha256_file(p) for p in lock_files},
        })
    return summary_doc


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-and-dev64", action="store_true")
    ap.add_argument("--dry-run-smoke", action="store_true")
    ap.add_argument("--freeze-protocol", action="store_true")
    ap.add_argument("--execute-cert18-once", action="store_true")
    ap.add_argument("--workers", type=int, default=48)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    if args.train_and_dev64:
        res = run_stage1_and_stage2_train_dev64(workers=args.workers, smoke=args.smoke)
        print(f"[v8] Stage 1+2 TRAIN->DEV64 complete in {res['wall_seconds']:.1f}s")
    if args.dry_run_smoke:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            prot_tmp = td_p / "PROTOCOL_SMOKE.md"
            freeze_v8_cert18_protocol(protocol_path=prot_tmp, smoke_mode=True)
            s_doc = execute_v8_cert18_blind(out_dir=td_p, protocol_path=prot_tmp, workers=args.workers, smoke_mode=True)
            print(f"[v8] Dry-run smoke PASS in {s_doc['wall_seconds']:.1f}s | parity_mismatches={s_doc['cross_language_parity_8arms']['total_mismatches']}")
    if args.freeze_protocol:
        f_doc = freeze_v8_cert18_protocol()
        print(f"[v8] Protocol FROZEN: {f_doc['protocol_path']} sha256={f_doc['protocol_sha256']}")
    if args.execute_cert18_once:
        s_doc = execute_v8_cert18_blind(workers=args.workers, smoke_mode=False)
        cm6 = s_doc["primary_confirmatory_family_holm_m6"]
        print(f"[v8] CERT18 BLIND CONFIRMATION COMPLETE: Holm={cm6['n_passed']}/{cm6['family_size_m']}")


if __name__ == "__main__":
    main()
