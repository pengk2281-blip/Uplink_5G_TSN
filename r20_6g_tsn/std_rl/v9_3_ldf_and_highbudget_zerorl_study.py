r"""Additive Hou-Borkar-Kumar LDF / HARQ-Aware LDF & 10x-Budget Feasibility-First Zero-RL Study (`v9_3`).

Addresses two independent red-team critiques without touching any of the `405/405` prior SHA-256 locks:
  1. **Theoretical Lineage & Baseline Closure (Item 2 — Hou-Borkar-Kumar / Hou-Kumar LDF)**:
     - `Standard_LDF` (0 tuned params, 0 RL weights, 0.00% override, contract-only, O(G_b K_ue) greedy):
       Canonical adaptation of Hou-Borkar-Kumar (INFOCOM 2009) & Hou-Kumar fading-channel Largest-Debt-First
       (INFOCOM 2010) into our shared pre-actor shell (`CausalTSCAI v2` + `VQ-LA`, buffered delivery debt Q_u),
       ranking protected flows by fading-weighted debt `hat{Q}_u * p_succ` (EDF tie-break) without multi-TB
       HARQ-TAS `(U0, U1)` survival lookahead or risk perturbation `s_u(b)`.
     - `HARQ_LDF_Strict` (0 tuned params, 0 RL weights, 0.00% override, contract-only, O(G_b K_ue) greedy):
       Upgrades LDF with exact multi-TB HARQ-TAS survival gating (`ParametricTimingModel` + `PredVQ` debt +
       marginal skip-avoidance gain `[pi_skip - pi_p]_+` + causal `s_u(b)`), strictly prioritizing eligible
       feasible protected flows into their survival-optimal `(U0, U1)` slot before filling leftovers with AET.
     - `HARQ_LDF_Tuned` (6 analytical scalars, 0 RL weights, 0.00% override, contract-only, O(G_b K_ue) greedy):
       Joint protected+AET greedy HARQ-aware LDF allowing urgent AET to share `U0` when protected flows hold
       comfortable slack; 6 scalars tuned via high-budget feasibility-first CEM (`2,160` candidates x 6 CRN eps
       strictly on `TRAIN[0..887]`, `Best-of-3-Restarts` on `VAL_PAIRS_12[900..911]`, zero blind peeking).
  2. **Steel-Manned High-Budget Feasibility-First Zero-RL 16-Param B&B (Item 3 — `PredVQ_1Batch_BnB_FF16`)**:
     - Fixes all three weaknesses of the equal-budget `v9.2` CEM run (`216` candidates, 4 noisy eps, weak penalty):
       uses the exact same `PredVQZeroRLBnBTuned16Policy` (`0` RL weights, `0.00%` override, identical `PredVQ`,
       `s_u(b)`, `ParametricTimingModel`, shared shell, exact 1-batch combinatorial B&B), now optimized across
       `10` independent seeds (`E3_SEEDS_10`) with **`2,160` candidate evaluations/seed (`10.0x` candidates)**
       and **`5,184,000` batches/seed (`14.6x` `PredVQ-RL`'s `355.2k` budget; `51.84M` batches across 10 seeds)**
       on `TRAIN[0..887]` (zero `VAL_PAIRS_12[900..911]` overlap, zero OOD leakage, zero blind peeking), using
       **strict feasibility-first lexicographic CEM ranking** `(n_met_of_6, -shortfall, async_obj - risk_margin)`
       on `PredVQ-RL`'s exact 6-cycle regime-risk schedule and `25` 5.0 s validation checks per seed.

All evaluations are strictly read-only on frozen `CERT19 [3000..3103]` and `REP20 [4000..4103]` (`N = 104` each).
`epistemic_status = "read_only_supplementary_ldf_and_highbudget_zerorl_non_confirmatory"`.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, replace
import json
import math
from pathlib import Path
import random
import sys
import time
from typing import Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from r20_6g_tsn.hetero_vq.config import (
    CellConfig,
    MS,
    SeedSplitConfig,
    make_v4_cell_config,
    write_json,
)
from r20_6g_tsn.hetero_vq.env import GrantSpec, run_episode
from r20_6g_tsn.hetero_vq.external_validity_c6_v4 import make_shifted_mix_cfg, run_episode_c6_custom_tsn
from r20_6g_tsn.hetero_vq.fair_baselines_and_offpol_c7_v4 import UnalignedTwoHopTandemTSNPort
from r20_6g_tsn.hetero_vq.feasibility_v4 import build_v4_drift_surge_episode
from r20_6g_tsn.hetero_vq.oarc_v3_clean_v4 import ExactFreedmanCausalCalibrator
from r20_6g_tsn.hetero_vq.physics import InFCorrelatedChannel
from r20_6g_tsn.hetero_vq.sci_extensions_v4 import order_slot_grants_general
from r20_6g_tsn.hetero_vq.stage_c8_v4_freeze_v4 import C8_SHIFTS, _run_c8_regime_eps
from r20_6g_tsn.hetero_vq.stage_e3_v4 import E3_SEEDS_10, IN_DIST_REGIMES
from r20_6g_tsn.hetero_vq.vq_ledger import HeteroVQLedger
from r20_6g_tsn.std_rl.oarc_v45_crosslayer import (
    CrossLayerCausalFrontendV45,
    make_congested_scaled_cell_config,
)
from r20_6g_tsn.std_rl.safe_rl_algos import VAL_PAIRS_12, _select_lex_val
from r20_6g_tsn.std_rl.v5_1_unified_dev64_study import _mat_ind, _mat_shift, _mat_stress3
from r20_6g_tsn.std_rl.v6_1_core_refinement import OARC_V61_ADAPT_BASE_CFG
from r20_6g_tsn.std_rl.v7_1_core_and_eesm import make_indep_eesm_cfg_and_channel
from r20_6g_tsn.std_rl.v7_5_cert17_core_and_study import paired_dual_stats_v75
from r20_6g_tsn.std_rl.v7_oarc_v5_core import CausalSeparatedSINRChannel
from r20_6g_tsn.std_rl.v8_cert18_core_and_study import _run_episode_indep_eesm_v8
from r20_6g_tsn.std_rl.v8_predvq_core import ParametricTimingModel
from r20_6g_tsn.std_rl.v9_1_blind_indep_retrain_study import (
    BLIND_INDEP_DETAILS_PATH,
    _episode_cluster_clean_stats,
)
from r20_6g_tsn.std_rl.v9_1_blind_supp_controls_study import CERT19_EXTRA_GEN_SCENARIOS, _chunk_eps
from r20_6g_tsn.std_rl.v9_1_cert19_study import CERT19_DETAILS_PATH, CERT19_EPISODES
from r20_6g_tsn.std_rl.v9_1_dev104_study import V91_FROZEN_ARCH
from r20_6g_tsn.std_rl.v9_1_ext_lyap_cppo_study import _aggregate_panel_a_arm, _load_json_or_gz
from r20_6g_tsn.std_rl.v9_1_harqfix_and_stats_audit import two_pool_independent_bootstrap
from r20_6g_tsn.std_rl.v9_1_predvq_core import (
    CausalPerUeRiskTrackerV91,
    V91ArchConfig,
    unmask_vt_v91,
)
from r20_6g_tsn.std_rl.v9_1_rep20_replication_study import REP20_DETAILS_PATH, REP20_EPISODES, _seed_dispersion_stats
from r20_6g_tsn.std_rl.v9_2_zerorl_tuned16_study import (
    DEFAULT_VEC_16,
    PARAM_SPECS,
    PredVQZeroRLBnBTuned16Policy,
    ZeroRLTuned16Params,
    verify_default_bit_identity,
)
from r20_6g_tsn.std_rl.v9_predvq_core import (
    backlog_tightness_weight,
    compute_predvq_v9_terms,
    contract_tightness_weight,
)
from tools.audit_v9_2_mechanism_zerorl import run_audit_v92_mechanism_zerorl

OUT_DIR = ROOT / "r20_6g_tsn" / "artifacts" / "v9_3_ldf_and_highbudget_zerorl_20261212"
WEIGHTS_PATH = OUT_DIR / "v9_3_ldf_and_ff16_params.json"
SUMMARY_PATH = OUT_DIR / "summary_v9_3_ldf_and_highbudget_zerorl.json"
DETAILS_PATH = OUT_DIR / "v9_3_ldf_and_highbudget_zerorl_details.json"

# Exact 6-cycle regime-risk schedule matching PredVQ-RL training (NO OOD leakage!)
TRAIN_6CYCLE_TEMPLATE: Tuple[Tuple[str, float], ...] = (
    ("nominal_inf", 0.0),
    ("harsh_clutter_inf", 0.0),
    ("drift_surge_inf", 0.0),
    ("nominal_inf", 0.0),
    ("harsh_clutter_inf", 0.75),
    ("drift_surge_inf", 1.50),
)

# 6 analytical scalars for HARQ_LDF_Tuned (O(G_b K_ue) greedy, zero RL, zero B&B)
LDF6_SPECS: Tuple[Tuple[str, float, float, float, float], ...] = (
    ("w_vq", 24.0, 2.0, 80.0, 10.0),
    ("base_prot", 4.5, 0.5, 25.0, 2.5),
    ("prot_risk_gain", 1.0, 0.0, 5.0, 0.90),
    ("prot_skip_gain", 3.0, 0.0, 15.0, 1.80),
    ("async_base", 4.5, 0.5, 16.0, 1.80),
    ("async_risk_throttle", 1.0, 0.0, 4.0, 0.75),
)
DEFAULT_LDF6: Tuple[float, ...] = tuple(sp[1] for sp in LDF6_SPECS)

# Protected UE contracts on the 16-UE training cell (UEs 0..3: eps=0.02, UEs 4..7: eps=0.10)
TRAIN_16UE_PROT_EPS: Tuple[Tuple[int, float], ...] = (
    (0, 0.02),
    (1, 0.02),
    (2, 0.02),
    (3, 0.02),
    (4, 0.10),
    (5, 0.10),
    (6, 0.10),
    (7, 0.10),
)
RISK_MARGIN_WEIGHT: float = 0.12


# ---------------------------------------------------------------------------
# Item 2: Hou-Borkar-Kumar Standard LDF & HARQ-Aware LDF Policies
# ---------------------------------------------------------------------------

class StandardLDFPolicy:
    """Canonical Hou-Borkar-Kumar (2009) & Hou-Kumar Fading-Channel (2010) Largest-Debt-First (LDF).

    Contract-only (zero class IDs), zero RL, zero tuned scalars, 0.00% post-hoc override, O(G_b K_ue) greedy,
    sharing the exact `CrossLayerCausalFrontendV45` (`CausalTSCAI v2` + `VQ-LA`) and buffered delivery debt
    `Q_u(b)` (`ExactFreedmanCausalCalibrator`). Ranks eligible protected UEs by fading-weighted delivery debt
    `hat{Q}_u * p_succ_init` (ties broken by contract tightness and EDF) into the earliest feasible UL slot
    (`U0` then `U1`), without multi-TB HARQ-TAS `(U0, U1)` survival lookahead or causal risk `s_u(b)`.
    Remaining grants and PRBs serve asynchronous AET flows by fairness- and channel-weighted urgency.
    """

    def __init__(self, arch: V91ArchConfig = V91_FROZEN_ARCH, name: str = "Standard_LDF"):
        self.arch91 = arch
        self.arch = arch.to_v9_compat()
        self.base_oarc_cfg = OARC_V61_ADAPT_BASE_CFG
        self.calibrator = ExactFreedmanCausalCalibrator(self.base_oarc_cfg)
        self.frontend = CrossLayerCausalFrontendV45(
            enable_tscai_track=True, enable_pure_dyn_la=True, enable_la_vq_term=True
        )
        self._tmodel: Optional[ParametricTimingModel] = None
        self.name = name

    def reset(self, cfg: CellConfig) -> None:
        self._tmodel = ParametricTimingModel.from_cell_config(cfg)
        ocfg = replace(self.base_oarc_cfg, fb_rtt_thresh_ms=self._tmodel.fb_rtt_anom_ms, enable_pred_cbf=False, r_min=-1)
        self.calibrator = ExactFreedmanCausalCalibrator(ocfg)
        self.calibrator.reset(cfg)
        self.frontend.reset(cfg)

    def select_grants(
        self,
        batch: int,
        cut_ns: int,
        ledger: HeteroVQLedger,
        channel: InFCorrelatedChannel,
        cfg: CellConfig,
    ) -> List[GrantSpec]:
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
            q_rc, _, _, b_hat, _ = self.calibrator.observe_and_update(ledger, cfg)
            self.frontend.pre_select_update(batch, cut_ns, ledger, channel, cfg, q_rc, self.calibrator.last_excess_bler)
            elig = ledger.eligible_ues(batch, set())
            if not elig:
                self.frontend.post_select_commit(batch, cut_ns, [], {}, ledger, cfg)
                self.calibrator.commit_observation([], ledger)
                return []

            W_slot = cfg.channel.prbs_per_slot
            G_slot = cfg.channel.max_grants_per_slot
            G_max = cfg.channel.max_grants_per_batch
            b_cl = max(0.02, min(0.48, float(b_hat)))
            fresh_flags: Dict[int, bool] = {}

            prot_cands: List[Tuple[Tuple[float, float, float], int, int, int, int]] = []
            async_cands: List[Tuple[float, int, int, int, float, bool]] = []
            for u in elig:
                st = ledger.ues[u]
                est_b, _ = st.estimate()
                if est_b <= 0:
                    continue
                m_now = channel.public_mcs(u, batch)
                m_bar = channel.public_mean_mcs(u)
                w_full = channel.min_width_for_bytes(m_now, est_b, W_slot)
                cap_full = channel.width_table(m_now)[w_full]
                if w_full <= 0 or cap_full <= 0:
                    continue
                rem_ms = st.estimated_remaining_ns(cut_ns) / float(MS)
                is_fresh = self.frontend.is_fresh_tscai(u, rem_ms, ledger)
                fresh_flags[u] = is_fresh
                drift_act = self.frontend.drift_slot_action(u, is_fresh)
                if drift_act == 2:
                    continue
                # 1-step CB success probability (no multi-TB HARQ-TAS lookahead)
                n_cb = max(1, (max(64, 8 * min(est_b, cap_full) + 24) + 3839) // 3840)
                p_succ_1 = (1.0 - b_cl) ** n_cb
                if st.spec.is_periodic and st.spec.is_protected_sla:
                    if rem_ms < 4.30:
                        continue
                    om_p = contract_tightness_weight(st.spec.sla_target_timely, True, self.arch91.contract_weight_exp)
                    om_q = backlog_tightness_weight(st.spec.sla_target_timely, self.arch)
                    q_hat = om_q * float(q_rc[u])
                    # Classic Hou-Kumar fading-channel LDF priority: (debt * p_succ, tightness * p_succ, EDF)
                    key = (q_hat * p_succ_1, om_p * p_succ_1, -rem_ms)
                    prot_cands.append((key, u, m_now, est_b, drift_act))
                else:
                    fin = cap_full >= est_b
                    frac = min(1.0, cap_full / float(max(1, est_b)))
                    fair = 1.0 + 1.10 * min(3.0, float(st.vq_starvation))
                    rel_ch = max(0.55, 1.0 + 0.08 * (m_now - m_bar))
                    urg = 1.0 + 0.16 * (15.0 / max(4.5, rem_ms))
                    sp0 = 0.35 if (fin and rem_ms < 4.65) else 1.0
                    sc = p_succ_1 * fair * rel_ch * urg * sp0 * (1.0 if fin else 0.28 * frac)
                    async_cands.append((sc, u, m_now, est_b, rem_ms, fin))

            prot_cands.sort(key=lambda x: x[0], reverse=True)
            async_cands.sort(key=lambda x: x[0], reverse=True)

            free = [W_slot, W_slot]
            cnt = [0, 0]
            chosen_full: List[Tuple[int, int, int]] = []
            used: set[int] = set()

            # Phase 1: Protected LDF into earliest feasible slot (U0 then U1)
            for _, u, m_now, est_b, drift_act in prot_cands:
                if len(chosen_full) >= G_max:
                    break
                slot_order = (1,) if drift_act == 1 else (0, 1)
                for p in slot_order:
                    if cnt[p] >= G_slot or free[p] <= 0:
                        continue
                    w = channel.min_width_for_bytes(m_now, est_b, free[p])
                    cap = channel.width_table(m_now)[w]
                    if w > 0 and cap > 0:
                        chosen_full.append((u, p, cap))
                        used.add(u)
                        cnt[p] += 1
                        free[p] -= w
                        break

            # Phase 2: Leftover grants/PRBs to asynchronous AET
            for _, u, m_now, est_b, rem_ms, fin in async_cands:
                if len(chosen_full) >= G_max:
                    break
                if u in used:
                    continue
                slot_order = (0, 1) if (fin and rem_ms < 9.65) else (1, 0)
                for p in slot_order:
                    if cnt[p] >= G_slot or free[p] <= 0:
                        continue
                    w = channel.min_width_for_bytes(m_now, est_b, free[p])
                    cap = channel.width_table(m_now)[w]
                    if w > 0 and cap > 0:
                        chosen_full.append((u, p, cap))
                        used.add(u)
                        cnt[p] += 1
                        free[p] -= w
                        break

            self.frontend.post_select_commit(batch, cut_ns, chosen_full, fresh_flags, ledger, cfg)
            plan = order_slot_grants_general([u for u, p, _ in chosen_full if p == 0], 0, batch, ledger, channel, cfg) + order_slot_grants_general(
                [u for u, p, _ in chosen_full if p == 1], 1, batch, ledger, channel, cfg
            )
            self.calibrator.commit_observation(plan, ledger)
            return plan
        finally:
            if is_sep and orig_set is not None:
                channel.set_la_risk_offset = orig_set


@dataclass(frozen=True)
class HARQLDF6Params:
    w_vq: float = 24.0
    base_prot: float = 4.5
    prot_risk_gain: float = 1.0
    prot_skip_gain: float = 3.0
    async_base: float = 4.5
    async_risk_throttle: float = 1.0

    @staticmethod
    def from_vec(vec: Sequence[float]) -> "HARQLDF6Params":
        assert len(vec) == len(LDF6_SPECS)
        cl = [max(lo, min(hi, float(v))) for v, (_, _, lo, hi, _) in zip(vec, LDF6_SPECS)]
        return HARQLDF6Params(*cl)

    def to_dict(self) -> Dict[str, float]:
        return {nm: round(float(getattr(self, nm)), 6) for nm, *_ in LDF6_SPECS}


class HARQAwareLDFPolicy:
    """Contract-Only HARQ-TAS Survival-Gated Largest-Debt-First (HARQ-LDF, O(G_b K_ue) greedy, 0 RL, 0.00% ovr).

    Directly extends Hou-Borkar-Kumar (2009) & Hou-Kumar (2010) fading-channel LDF to asymmetric 5G TDD
    HARQ-TAS by replacing 1-step channel success with our multi-TB HARQ-TAS survival model (`ParametricTimingModel`,
    `compute_predvq_v9_terms`, marginal skip-avoidance `[pi_skip - pi_p]_+`, and causal `s_u(b)`), sharing the
    exact same pre-actor shell (`CausalTSCAI v2` + `VQ-LA`).
    - `strict_protected_first=True` (`HARQ_LDF_Strict`): 0 tuned scalars; greedily serves feasible protected UEs
      in descending HARQ-survival debt index into their survival-optimal `(U0, U1)` slot, then fills leftovers with AET.
    - `strict_protected_first=False` (`HARQ_LDF_Tuned`): 6 analytical scalars allow urgent AET to compete with
      zero-debt, high-slack protected UEs in a single O(G_b K_ue) greedy loop (no combinatorial B&B, no RL).
    """

    def __init__(
        self,
        strict_protected_first: bool = True,
        params: Sequence[float] | HARQLDF6Params = DEFAULT_LDF6,
        fixed_risk_s: Optional[float] = None,
        arch: V91ArchConfig = V91_FROZEN_ARCH,
        name: str = "HARQ_LDF_Strict",
    ):
        self.strict_protected_first = bool(strict_protected_first)
        self.p = params if isinstance(params, HARQLDF6Params) else HARQLDF6Params.from_vec(params)
        self.fixed_risk_s = float(fixed_risk_s) if fixed_risk_s is not None else None
        self.arch91 = arch
        self.arch = arch.to_v9_compat()
        self.base_oarc_cfg = OARC_V61_ADAPT_BASE_CFG
        self.v_max = float(self.base_oarc_cfg.v_max)
        self.calibrator = ExactFreedmanCausalCalibrator(self.base_oarc_cfg)
        self.risk_tracker = CausalPerUeRiskTrackerV91(arch)
        self.frontend = CrossLayerCausalFrontendV45(
            enable_tscai_track=True, enable_pure_dyn_la=True, enable_la_vq_term=True
        )
        self._tmodel: Optional[ParametricTimingModel] = None
        self.name = name

    def reset(self, cfg: CellConfig) -> None:
        self._tmodel = ParametricTimingModel.from_cell_config(cfg)
        ocfg = replace(self.base_oarc_cfg, fb_rtt_thresh_ms=self._tmodel.fb_rtt_anom_ms, enable_pred_cbf=False, r_min=-1)
        self.calibrator = ExactFreedmanCausalCalibrator(ocfg)
        self.calibrator.reset(cfg)
        self.risk_tracker.reset(cfg)
        self.frontend.reset(cfg)

    def select_grants(
        self,
        batch: int,
        cut_ns: int,
        ledger: HeteroVQLedger,
        channel: InFCorrelatedChannel,
        cfg: CellConfig,
    ) -> List[GrantSpec]:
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
            q_rc, v_t, _, b_hat, _ = self.calibrator.observe_and_update(ledger, cfg)
            self.frontend.pre_select_update(batch, cut_ns, ledger, channel, cfg, q_rc, self.calibrator.last_excess_bler)
            v_t = unmask_vt_v91(v_t, q_rc, self.calibrator.last_excess_bler, ledger, channel, cfg, self.arch91)
            risk_vec = self.risk_tracker.observe_and_compute_per_ue_risk(
                ledger, channel, self.frontend, q_rc, self.calibrator._allowed_budget, cfg,
                fixed_risk_s=self.fixed_risk_s,
            )
            elig = ledger.eligible_ues(batch, set())
            if not elig:
                self.frontend.post_select_commit(batch, cut_ns, [], {}, ledger, cfg)
                self.calibrator.commit_observation([], ledger)
                self.risk_tracker.commit([], ledger, cfg)
                return []

            W_slot = cfg.channel.prbs_per_slot
            inv_prb = 1.0 / float(W_slot)
            G_slot = cfg.channel.max_grants_per_slot
            G_max = cfg.channel.max_grants_per_batch
            v_scale = v_t / float(max(1e-6, self.v_max))
            p_succ = max(0.35, 1.0 - min(0.60, float(b_hat)))
            retx_fac = cfg.channel.bler_retx_factor
            fresh_flags: Dict[int, bool] = {}

            # Precompute UE state once: O(K_ue)
            ue_meta = []
            for u in elig:
                st = ledger.ues[u]
                est_b, _ = st.estimate()
                if est_b <= 0:
                    continue
                m_now = channel.public_mcs(u, batch)
                m_bar = channel.public_mean_mcs(u)
                w_full = channel.min_width_for_bytes(m_now, est_b, W_slot)
                cap_full = channel.width_table(m_now)[w_full]
                if w_full <= 0 or cap_full <= 0:
                    continue
                rem_ms = st.estimated_remaining_ns(cut_ns) / float(MS)
                is_fresh = self.frontend.is_fresh_tscai(u, rem_ms, ledger)
                fresh_flags[u] = is_fresh
                drift_act = self.frontend.drift_slot_action(u, is_fresh)
                if drift_act == 2:
                    continue
                ue_meta.append((
                    u,
                    bool(st.spec.is_periodic and st.spec.is_protected_sla),
                    st.spec.sla_target_timely,
                    float(q_rc[u]),
                    float(risk_vec[u]),
                    est_b,
                    rem_ms,
                    m_now,
                    m_bar,
                    channel.width_table(m_now)[W_slot],
                    channel.width_table(m_bar)[W_slot],
                    st.retry_debt_bytes > 0,
                    float(st.vq_starvation),
                    drift_act,
                ))

            # O(G_b * K_ue) greedy largest-index-first loop (re-evaluating width against remaining PRBs)
            free = [W_slot, W_slot]
            cnt = [0, 0]
            chosen_full: List[Tuple[int, int, int]] = []
            used: set[int] = set()
            par = self.p

            for _ in range(G_max):
                best_key: Optional[Tuple[int, float]] = None
                best_pick: Optional[Tuple[int, int, int, int]] = None
                for (
                    u, is_prot, sla_t, q_u, risk_u, est_b, rem_ms,
                    m_now, m_bar, cap_smax, cap_bar, is_retx, starv, drift_act
                ) in ue_meta:
                    if u in used:
                        continue
                    for slot in (0, 1):
                        if cnt[slot] >= G_slot or free[slot] <= 0:
                            continue
                        if drift_act == 1 and slot == 0:
                            continue
                        w = channel.min_width_for_bytes(m_now, est_b, free[slot])
                        cap = channel.width_table(m_now)[w]
                        if w <= 0 or cap <= 0:
                            continue
                        fin = cap >= est_b
                        frac = min(1.0, cap / float(max(1, est_b)))
                        if is_prot:
                            n_u0, pi_u0 = self._tmodel.slot_attempts_and_miss_prob(
                                est_b, rem_ms, cap, cap_smax, cap_bar, is_retx, b_hat, retx_fac, 0
                            )
                            if n_u0 <= 0:
                                continue
                            n_u1, pi_u1 = self._tmodel.slot_attempts_and_miss_prob(
                                est_b, rem_ms, cap, cap_smax, cap_bar, is_retx, b_hat, retx_fac, 1
                            )
                            if slot == 1 and drift_act != 1 and fin and n_u1 <= 0:
                                continue
                            pi_skip = self._tmodel.skip_miss_prob(
                                est_b, rem_ms, cap_smax, cap_bar, is_retx, b_hat, retx_fac
                            )
                            q0_e, q1_e = compute_predvq_v9_terms(
                                True, sla_t, q_u, n_u0, pi_u0, n_u1, pi_u1, pi_skip, fin, fin, risk_u, self.arch
                            )
                            om_p = contract_tightness_weight(sla_t, True, self.arch91.contract_weight_exp)
                            pi_p = pi_u0 if (slot == 0 or drift_act == 1) else pi_u1
                            q_eff = q0_e if (slot == 0 or drift_act == 1) else q1_e
                            skip_gain = max(0.0, pi_skip - pi_p)
                            u1_drop = max(0.0, pi_u1 - pi_u0)
                            urg_p = 1.0 + 0.25 * (15.0 / max(4.5, rem_ms))
                            retx_m = 1.45 if is_retx else 1.0
                            frac_eff = 0.35 + 0.65 * frac
                            slot_mult = 1.0 if (slot == 0 or drift_act == 1 or not fin) else max(0.25, 0.85 - 2.50 * u1_drop)
                            surv_prob = max(0.05, 1.0 - pi_p)
                            if self.strict_protected_first:
                                # Zero-tuned survival-gated LDF index: debt + marginal skip-avoidance + survival
                                sc = (
                                    24.0 * q_eff
                                    + 4.0 * om_p * retx_m * urg_p * surv_prob * (1.0 + 2.50 * skip_gain) * slot_mult * frac_eff
                                    - 0.15 * (w * inv_prb)
                                )
                                tier = 1
                            else:
                                risk_m = 1.0 + par.prot_risk_gain * risk_u
                                base_p = par.base_prot * risk_m * om_p * retx_m * urg_p
                                sc = (
                                    par.w_vq * q_eff
                                    + p_succ * base_p * (1.0 + par.prot_skip_gain * skip_gain) * slot_mult * frac_eff
                                    - 0.15 * (w * inv_prb)
                                )
                                tier = 0
                            key = (tier, sc)
                        else:
                            fair_m = 1.0 + 1.10 * min(3.0, starv)
                            rel_ch = max(0.55, 1.0 + 0.08 * (m_now - m_bar))
                            needs_u0_a = fin and (4.65 <= rem_ms < 9.65)
                            sp_a = 0.35 if (fin and rem_ms < (4.65 if slot == 0 else 9.65)) else 1.0
                            urg_a = 1.0 + 0.16 * (15.0 / max(4.5, rem_ms)) + (
                                0.75 if (slot == 0 and needs_u0_a) else (0.35 if (slot == 1 and fin and rem_ms >= 9.65) else 0.0)
                            )
                            slot_a = 1.0 if slot == 0 else 0.96
                            if self.strict_protected_first:
                                risk_thr = 1.0
                                a_base = 4.50
                                tier = 0
                            else:
                                risk_thr = math.exp(-par.async_risk_throttle * risk_u) if par.async_risk_throttle > 0.0 else 1.0
                                a_base = par.async_base
                                tier = 0
                            sc = a_base * risk_thr * v_scale * p_succ * fair_m * rel_ch * sp_a * (1.0 if fin else 0.28 * frac) * urg_a * slot_a - 0.15 * (w * inv_prb)
                            if sc <= 0.0:
                                continue
                            key = (tier, sc)
                        if best_key is None or key > best_key:
                            best_key = key
                            best_pick = (u, slot, w, cap)
                if best_pick is None:
                    break
                u, slot, w, cap = best_pick
                chosen_full.append((u, slot, cap))
                used.add(u)
                cnt[slot] += 1
                free[slot] -= w

            self.frontend.post_select_commit(batch, cut_ns, chosen_full, fresh_flags, ledger, cfg)
            plan = order_slot_grants_general([u for u, p, _ in chosen_full if p == 0], 0, batch, ledger, channel, cfg) + order_slot_grants_general(
                [u for u, p, _ in chosen_full if p == 1], 1, batch, ledger, channel, cfg
            )
            self.calibrator.commit_observation(plan, ledger)
            self.risk_tracker.commit(plan, ledger, cfg)
            return plan
        finally:
            if is_sep and orig_set is not None:
                channel.set_la_risk_offset = orig_set


# ---------------------------------------------------------------------------
# Strict Feasibility-First Lexicographic CEM Candidate & Validation Workers
# ---------------------------------------------------------------------------

def _eval_ff_candidate_worker(args: Tuple[str, int, int, List[float], List[Tuple[int, str, float]]]) -> Tuple[int, int, Tuple[int, float, float], List[float]]:
    """Evaluate 1 candidate across its CRN 2.0 s episodes with strict feasibility-first lexicographic key."""
    policy_kind, seed_idx, cand_idx, vec, ep_specs = args
    cfg2 = make_v4_cell_config(2_000 * MS)
    sc = SeedSplitConfig()
    n_met = 0
    tot_sf = 0.0
    tot_obj = 0.0
    for ep_id, rg, risk_s in ep_specs:
        if policy_kind == "ff16":
            pol = PredVQZeroRLBnBTuned16Policy(vec, fixed_risk_s=risk_s, arch=V91_FROZEN_ARCH, name="ff16_cand")
        elif policy_kind == "ldf6":
            pol = HARQAwareLDFPolicy(strict_protected_first=False, params=vec, fixed_risk_s=risk_s, arch=V91_FROZEN_ARCH, name="ldf6_cand")
        else:
            raise ValueError(policy_kind)
        cm, cc, so = None, None, (-2.0 if rg == "harsh_clutter_inf" else 0.0)
        if rg == "drift_surge_inf":
            cm, cc = build_v4_drift_surge_episode("train", ep_id, cfg2)
        res = run_episode("train", ep_id, cfg2, pol, sc, False, sinr_offset_db=so, custom_messages=cm, custom_channel=cc)
        if res.all_protected_slas_met:
            n_met += 1
        tot_sf += float(res.sla_shortfall_sum)
        c_scale = 1.0 + 1.15 * float(risk_s)
        prot_budget_used = sum((1.0 - float(res.ue_timely_rate[u])) / eps_u for u, eps_u in TRAIN_16UE_PROT_EPS) / float(len(TRAIN_16UE_PROT_EPS))
        async_obj = float(res.class_timely_rate["async_event"]) + 0.35 * float(res.class_worst_ue_rate["async_event"])
        tot_obj += async_obj - RISK_MARGIN_WEIGHT * c_scale * prot_budget_used
    mean_obj = tot_obj / float(max(1, len(ep_specs)))
    # Strict feasibility-first lexicographic tuple: (n_met_all, -total_shortfall, mean_risk_conditioned_obj)
    return seed_idx, cand_idx, (n_met, -tot_sf, mean_obj), vec


def _eval_val12_worker(args: Tuple[str, int, int, str, List[float], bool]) -> Tuple[int, int, str, float, float, float, float, float, List[float]]:
    """Validate 1 candidate on `VAL_PAIRS_12 [900..911]` (5.0 s, online causal `s_u(b)` — ZERO train overlap)."""
    policy_kind, seed_idx, gen, tag, vec, smoke = args
    cfg5 = make_v4_cell_config((2_000 if smoke else 5_000) * MS)
    sc = SeedSplitConfig()
    if policy_kind == "ff16":
        pol = PredVQZeroRLBnBTuned16Policy(vec, fixed_risk_s=None, arch=V91_FROZEN_ARCH, name="val_ff16")
    elif policy_kind == "ldf6":
        pol = HARQAwareLDFPolicy(strict_protected_first=False, params=vec, fixed_risk_s=None, arch=V91_FROZEN_ARCH, name="val_ldf6")
    else:
        raise ValueError(policy_kind)
    mets, sfs, asys, wues = [], [], [], []
    pairs = VAL_PAIRS_12[:4] if smoke else VAL_PAIRS_12
    for ep_v, rg_v in pairs:
        cm, cc, so = None, None, (-2.0 if rg_v == "harsh_clutter_inf" else 0.0)
        if rg_v == "drift_surge_inf":
            cm, cc = build_v4_drift_surge_episode("train", ep_v, cfg5)
        r = run_episode("train", ep_v, cfg5, pol, sc, False, sinr_offset_db=so, custom_messages=cm, custom_channel=cc)
        mets.append(1.0 if r.all_protected_slas_met else 0.0)
        sfs.append(float(r.sla_shortfall_sum))
        asys.append(float(r.class_timely_rate["async_event"]))
        wues.append(float(r.class_worst_ue_rate["async_event"]))
    n = float(len(mets))
    vm, vsf, va, vw = sum(mets) / n, sum(sfs) / n, sum(asys) / n, sum(wues) / n
    return seed_idx, gen, tag, vm, vsf, va, vw, va + 0.35 * vw, vec


def _run_lockstep_ff_cem(
    policy_kind: str,
    specs: Tuple[Tuple[str, float, float, float, float], ...],
    default_vec: Tuple[float, ...],
    seeds: Sequence[int],
    n_gens: int,
    pop_size: int,
    n_elites: int,
    eps_per_cand: int,
    val_every: int,
    max_workers: int,
    smoke: bool,
) -> List[dict]:
    """Run lockstep multi-seed feasibility-first CEM on `TRAIN[0..887]` utilizing all CPU workers."""
    los = [sp[2] for sp in specs]
    his = [sp[3] for sp in specs]
    init_stds = [sp[4] for sp in specs]
    dim = len(specs)
    n_seeds = len(seeds)

    # Per-seed optimizer state (strictly isolated PRNG & train episode permutation on [0..887])
    rngs = [random.Random((20261212 if policy_kind == "ff16" else 20261219) + 104729 * sd) for sd in seeds]
    pools = []
    for rng in rngs:
        pl = list(range(888))
        rng.shuffle(pl)
        pools.append(pl)
    cursors = [0] * n_seeds
    means = [list(default_vec) for _ in range(n_seeds)]
    stds = [list(init_stds) for _ in range(n_seeds)]
    best_elites = [list(default_vec) for _ in range(n_seeds)]
    val_records: List[List[Tuple[float, float, float, float, float, int, List[float]]]] = [[] for _ in range(n_seeds)]
    curves: List[List[dict]] = [[] for _ in range(n_seeds)]
    batches_used = [0] * n_seeds
    cands_used = [0] * n_seeds

    def _next_specs(si: int) -> List[Tuple[int, str, float]]:
        out = []
        for i in range(eps_per_cand):
            ep_id = pools[si][cursors[si] % 888]
            cursors[si] += 1
            rg, rs = TRAIN_6CYCLE_TEMPLATE[i % len(TRAIN_6CYCLE_TEMPLATE)]
            out.append((ep_id, rg, rs))
        return out

    with ProcessPoolExecutor(max_workers=max_workers) as ex:
        # Anchor generation -1: evaluate DEFAULT vector on VAL_PAIRS_12 once and seed all val_records
        f_def = ex.submit(_eval_val12_worker, (policy_kind, 0, -1, "default", list(default_vec), smoke))
        _, _, _, d_vm, d_vsf, d_va, d_vw, d_vobj, d_vec = f_def.result()
        for si in range(n_seeds):
            val_records[si].append((d_vm, d_vsf, d_va, d_vw, d_vobj, -1, list(d_vec)))

        for g in range(n_gens):
            futs = []
            for si in range(n_seeds):
                crn_specs = _next_specs(si)
                rng = rngs[si]
                mu = means[si]
                sdv = stds[si]
                cands: List[List[float]] = [list(mu)]
                if g == 0:
                    cands.append([max(los[d], min(his[d], mu[d] + rng.gauss(0.0, 0.5 * sdv[d]))) for d in range(dim)])
                else:
                    cands.append(list(best_elites[si]))
                for _ in range(pop_size - 2):
                    cands.append([max(los[d], min(his[d], mu[d] + rng.gauss(0.0, sdv[d]))) for d in range(dim)])
                for ci, vec in enumerate(cands):
                    futs.append(ex.submit(_eval_ff_candidate_worker, (policy_kind, si, ci, vec, crn_specs)))
                batches_used[si] += pop_size * eps_per_cand * 400
                cands_used[si] += pop_size

            per_seed_scored: List[List[Tuple[Tuple[int, float, float], List[float]]]] = [[] for _ in range(n_seeds)]
            for f in as_completed(futs):
                si, _, key, vec = f.result()
                per_seed_scored[si].append((key, vec))

            val_futs = []
            do_val = ((g + 1) % val_every == 0) or (g == n_gens - 1)
            for si in range(n_seeds):
                scored = per_seed_scored[si]
                scored.sort(key=lambda x: x[0], reverse=True)
                best_elites[si] = list(scored[0][1])
                elites = [v for _, v in scored[:n_elites]]
                new_mu = [sum(e[d] for e in elites) / float(n_elites) for d in range(dim)]
                new_sd = []
                for d in range(dim):
                    var = sum((e[d] - new_mu[d]) ** 2 for e in elites) / float(max(1, n_elites))
                    s_floor = 0.06 * init_stds[d]
                    new_sd.append(max(s_floor, 0.65 * math.sqrt(var) + 0.35 * 0.94 * stds[si][d]))
                means[si] = [max(los[d], min(his[d], 0.70 * new_mu[d] + 0.30 * means[si][d])) for d in range(dim)]
                stds[si] = new_sd
                if do_val:
                    val_futs.append(ex.submit(_eval_val12_worker, (policy_kind, si, g, "mean", list(means[si]), smoke)))
                    val_futs.append(ex.submit(_eval_val12_worker, (policy_kind, si, g, "elite", list(best_elites[si]), smoke)))

            if val_futs:
                for vf in as_completed(val_futs):
                    si, gv, tag, vm, vsf, va, vw, vobj, vec = vf.result()
                    val_records[si].append((vm, vsf, va, vw, vobj, gv, list(vec)))
                    if tag == "mean":
                        curves[si].append({
                            "gen": gv,
                            "train_batches": batches_used[si],
                            "candidates_eval": cands_used[si],
                            "val5s_met": round(vm, 5),
                            "val5s_async": round(va, 5),
                            "val5s_obj": round(vobj, 5),
                        })
                if not smoke and ((g + 1) % max(val_every, 10) == 0 or g == n_gens - 1):
                    feas_cnt = sum(1 for si in range(n_seeds) if any(r[0] >= 1.0 - 1e-9 for r in val_records[si]))
                    print(
                        f"  [{policy_kind}] gen {g + 1:2d}/{n_gens} | cands/seed={cands_used[0]} | "
                        f"batches/seed={batches_used[0]:,} | seeds_with_100pct_val={feas_cnt}/{n_seeds}",
                        flush=True,
                    )

    results = []
    for si, sd in enumerate(seeds):
        tier, best = _select_lex_val(val_records[si])
        curves[si].sort(key=lambda x: x["gen"])
        results.append({
            "seed": int(sd),
            "candidates_eval": int(cands_used[si]),
            "train_batches": int(batches_used[si]),
            "selected_tier": tier,
            "selected_gen": int(best[5]),
            "val5s_met": round(float(best[0]), 6),
            "val5s_sf": round(float(best[1]), 6),
            "val5s_async": round(float(best[2]), 6),
            "val5s_wue": round(float(best[3]), 6),
            "val5s_obj": round(float(best[4]), 6),
            "best_val_vec": [round(float(x), 6) for x in best[6]],
            "final_iter_vec": [round(float(x), 6) for x in means[si]],
            "curve": curves[si],
        })
    return results


# ---------------------------------------------------------------------------
# Generic Blind Evaluation Workers (LDF & FF16)
# ---------------------------------------------------------------------------

def _make_policy(kind: str, vec: Optional[Sequence[float]], name: str):
    if kind == "standard_ldf":
        return StandardLDFPolicy(arch=V91_FROZEN_ARCH, name=name)
    if kind == "harq_ldf_strict":
        return HARQAwareLDFPolicy(strict_protected_first=True, arch=V91_FROZEN_ARCH, name=name)
    if kind == "harq_ldf_tuned":
        assert vec is not None
        return HARQAwareLDFPolicy(strict_protected_first=False, params=vec, arch=V91_FROZEN_ARCH, name=name)
    if kind == "ff16":
        assert vec is not None
        return PredVQZeroRLBnBTuned16Policy(vec, fixed_risk_s=None, arch=V91_FROZEN_ARCH, name=name)
    raise ValueError(kind)


def _panel_a_worker(args):
    arm_key, kind, sd_key, vec, rg_kind, rg, split_nm, eps, allow_cert, cert_hi, ci = args
    pol = _make_policy(kind, vec, f"{arm_key}_{sd_key}")
    base_cfg = make_v4_cell_config()
    seed_cfg = SeedSplitConfig(cert_episodes=(2000, cert_hi)) if allow_cert else SeedSplitConfig()
    _, rows = _run_c8_regime_eps(rg, pol, split_nm, eps, allow_cert, base_cfg, seed_cfg)
    return arm_key, sd_key, rg_kind, rg, ci, rows


def _eesm_worker(args):
    arm_key, kind, sd_key, vec, scen, split_nm, eps, allow_cert, cert_hi, ci = args
    pol = _make_policy(kind, vec, f"{arm_key}_{sd_key}")
    sc = SeedSplitConfig(cert_episodes=(2000, cert_hi)) if allow_cert else SeedSplitConfig()
    mets, asys, prbs = [], [], []
    for ep in eps:
        ce, che = make_indep_eesm_cfg_and_channel(scen, split_nm, ep)
        r = _run_episode_indep_eesm_v8(split_nm, ep, ce, pol, sc, che, allow_cert)
        mets.append(1.0 if r.all_protected_slas_met else 0.0)
        asys.append(float(r.class_timely_rate["async_event"]))
        prbs.append(float(r.prb_utilization))
    return arm_key, sd_key, scen, ci, mets, asys, prbs


def _extra_gen_worker(args):
    arm_key, kind, sd_key, vec, scen, split_nm, eps, allow_cert, cert_hi, ci = args
    pol = _make_policy(kind, vec, f"{arm_key}_{sd_key}")
    sc = SeedSplitConfig(cert_episodes=(2000, cert_hi)) if allow_cert else SeedSplitConfig()
    if scen == "mix_plc_heavy":
        cfg = make_shifted_mix_cfg("mix_plc_heavy")
    elif scen == "congested_32ue":
        cfg = make_congested_scaled_cell_config("congested_32ue")
    elif scen == "unaligned_2hop_tsn":
        cfg = make_v4_cell_config(5_000 * MS)
    else:
        raise ValueError(scen)
    mets, asys, prbs = [], [], []
    for ep in eps:
        if scen == "unaligned_2hop_tsn":
            port = UnalignedTwoHopTandemTSNPort(cfg.tsn, split_nm, ep, cfg)
            r = run_episode_c6_custom_tsn(
                split_nm, ep, cfg, pol, port, sc, allow_cert, wired_xt_frames_per_cycle=3, wired_xt_wire_bytes=400
            ).base
        else:
            r = run_episode(split_nm, ep, cfg, pol, sc, allow_cert)
        mets.append(1.0 if r.all_protected_slas_met else 0.0)
        asys.append(float(r.class_timely_rate["async_event"]))
        prbs.append(float(r.prb_utilization))
    return arm_key, sd_key, scen, ci, mets, asys, prbs


def _eval_arms_on_slice(
    slice_name: str,
    split_nm: str,
    eps: Tuple[int, ...],
    allow_cert: bool,
    cert_hi: int,
    arms_spec: Dict[str, Tuple[str, Dict[str, Optional[List[float]]]]],
    best_ff16_seed_key: str,
    run_extra_gen: bool,
    max_workers: int,
    frozen_details: dict,
    retrain_details: dict,
    smoke: bool,
) -> Tuple[dict, dict]:
    n_chunks = 2 if smoke else 8
    chunks = _chunk_eps(eps, n_chunks)

    ind_by: Dict[str, Dict[str, List[dict]]] = {ak: {sk: [] for sk in smap} for ak, (_, smap) in arms_spec.items()}
    sh_by: Dict[str, Dict[str, Dict[str, List[dict]]]] = {
        ak: {sk: {rg: [] for rg in C8_SHIFTS} for sk in smap} for ak, (_, smap) in arms_spec.items()
    }
    eesm_by: Dict[str, Dict[str, Dict[str, Dict[str, List[float]]]]] = {
        ak: {sc_nm: {sk: {"met": [], "async": [], "prb": []} for sk in smap} for sc_nm in ("eesm_nom", "eesm_bler20")}
        for ak, (_, smap) in arms_spec.items()
    }
    extra_by: Dict[str, Dict[str, Dict[str, Dict[str, List[float]]]]] = {
        ak: {sc_nm: {sk: {"met": [], "async": [], "prb": []} for sk in smap} for sc_nm in CERT19_EXTRA_GEN_SCENARIOS}
        for ak, (_, smap) in arms_spec.items()
    }

    with ProcessPoolExecutor(max_workers=max_workers) as ex:
        futs_pa = []
        for ak, (kind, smap) in arms_spec.items():
            for sk, vec in smap.items():
                for rg in IN_DIST_REGIMES:
                    for ci, c_eps in chunks:
                        futs_pa.append(ex.submit(_panel_a_worker, (ak, kind, sk, vec, "ind", rg, split_nm, c_eps, allow_cert, cert_hi, ci)))
                for rg in C8_SHIFTS:
                    for ci, c_eps in chunks:
                        futs_pa.append(ex.submit(_panel_a_worker, (ak, kind, sk, vec, "sh", rg, split_nm, c_eps, allow_cert, cert_hi, ci)))
        tmp_ind: Dict[Tuple[str, str, str, int], List[dict]] = {}
        tmp_sh: Dict[Tuple[str, str, str, int], List[dict]] = {}
        for f in as_completed(futs_pa):
            ak, sk, rg_kind, rg, ci, rows = f.result()
            if rg_kind == "ind":
                tmp_ind[(ak, sk, rg, ci)] = rows
            else:
                tmp_sh[(ak, sk, rg, ci)] = rows
        for ak, (_, smap) in arms_spec.items():
            for sk in smap:
                for rg in IN_DIST_REGIMES:
                    for ci, _ in chunks:
                        ind_by[ak][sk].extend(tmp_ind[(ak, sk, rg, ci)])
                for rg in C8_SHIFTS:
                    for ci, _ in chunks:
                        sh_by[ak][sk][rg].extend(tmp_sh[(ak, sk, rg, ci)])

        futs_ee = []
        for ak, (kind, smap) in arms_spec.items():
            for sc_nm in ("eesm_nom", "eesm_bler20"):
                for sk, vec in smap.items():
                    for ci, c_eps in chunks:
                        futs_ee.append(ex.submit(_eesm_worker, (ak, kind, sk, vec, sc_nm, split_nm, c_eps, allow_cert, cert_hi, ci)))
        tmp_ee: Dict[Tuple[str, str, str, int], Tuple[List[float], List[float], List[float]]] = {}
        for f in as_completed(futs_ee):
            ak, sk, sc_nm, ci, mets, asys, prbs = f.result()
            tmp_ee[(ak, sk, sc_nm, ci)] = (mets, asys, prbs)
        for ak, (_, smap) in arms_spec.items():
            for sc_nm in ("eesm_nom", "eesm_bler20"):
                for sk in smap:
                    for ci, _ in chunks:
                        mets, asys, prbs = tmp_ee[(ak, sk, sc_nm, ci)]
                        eesm_by[ak][sc_nm][sk]["met"].extend(mets)
                        eesm_by[ak][sc_nm][sk]["async"].extend(asys)
                        eesm_by[ak][sc_nm][sk]["prb"].extend(prbs)

        if run_extra_gen:
            futs_ex = []
            for ak, (kind, smap) in arms_spec.items():
                for sc_nm in CERT19_EXTRA_GEN_SCENARIOS:
                    for sk, vec in smap.items():
                        for ci, c_eps in chunks:
                            futs_ex.append(ex.submit(_extra_gen_worker, (ak, kind, sk, vec, sc_nm, split_nm, c_eps, allow_cert, cert_hi, ci)))
            tmp_ex: Dict[Tuple[str, str, str, int], Tuple[List[float], List[float], List[float]]] = {}
            for f in as_completed(futs_ex):
                ak, sk, sc_nm, ci, mets, asys, prbs = f.result()
                tmp_ex[(ak, sk, sc_nm, ci)] = (mets, asys, prbs)
            for ak, (_, smap) in arms_spec.items():
                for sc_nm in CERT19_EXTRA_GEN_SCENARIOS:
                    for sk in smap:
                        for ci, _ in chunks:
                            mets, asys, prbs = tmp_ex[(ak, sk, sc_nm, ci)]
                            extra_by[ak][sc_nm][sk]["met"].extend(mets)
                            extra_by[ak][sc_nm][sk]["async"].extend(asys)
                            extra_by[ak][sc_nm][sk]["prb"].extend(prbs)

    sbase = 202612120 if slice_name == "cert19" else 202612130
    panel_a_summary: Dict[str, dict] = {}
    disp_summary: Dict[str, dict] = {}
    clean_summary: Dict[str, dict] = {}
    eesm_summary: Dict[str, dict] = {}
    extra_summary: Dict[str, dict] = {}

    for idx_a, (ak, (_, smap)) in enumerate(arms_spec.items()):
        s_keys = list(smap.keys())
        panel_a_summary[ak] = _aggregate_panel_a_arm(ind_by[ak], sh_by[ak], eps, len(s_keys), sbase + idx_a * 17)
        clean_summary[ak] = _episode_cluster_clean_stats(ind_by[ak], eps)
        if len(s_keys) > 1:
            asy_sp = [100.0 * sum(r) / len(r) for r in _mat_ind(ind_by[ak], eps, "async")]
            str_sp = [100.0 * sum(r) / len(r) for r in _mat_stress3(sh_by[ak])]
            tig_sp = [100.0 * sum(r) / len(r) for r in _mat_shift(sh_by[ak], "ood_sla_tighten_pure", "met")]
            disp_summary[ak] = {
                "nom_async_pct": _seed_dispersion_stats(asy_sp),
                "stress3_sla_pct": _seed_dispersion_stats(str_sp),
                "tighten_sla_pct": _seed_dispersion_stats(tig_sp),
            }
        eesm_summary[ak] = {}
        for sc_nm in ("eesm_nom", "eesm_bler20"):
            m_all = [x for sk in s_keys for x in eesm_by[ak][sc_nm][sk]["met"]]
            a_all = [x for sk in s_keys for x in eesm_by[ak][sc_nm][sk]["async"]]
            eesm_summary[ak][sc_nm] = {
                "sla_pct": round(100.0 * sum(m_all) / len(m_all), 4),
                "async_pct": round(100.0 * sum(a_all) / len(a_all), 4),
            }
        if run_extra_gen:
            extra_summary[ak] = {}
            for sc_nm in CERT19_EXTRA_GEN_SCENARIOS:
                m_all = [x for sk in s_keys for x in extra_by[ak][sc_nm][sk]["met"]]
                a_all = [x for sk in s_keys for x in extra_by[ak][sc_nm][sk]["async"]]
                extra_summary[ak][sc_nm] = {
                    "sla_pct": round(100.0 * sum(m_all) / len(m_all), 4),
                    "async_pct": round(100.0 * sum(a_all) / len(a_all), 4),
                }

    # Best-of-10-Val single deterministic solver from FF16_BestVal
    if "PredVQ_1Batch_BnB_FF16_BestVal" in ind_by and best_ff16_seed_key in ind_by["PredVQ_1Batch_BnB_FF16_BestVal"]:
        bsk = best_ff16_seed_key
        panel_a_summary["PredVQ_1Batch_BnB_FF16_Best1"] = _aggregate_panel_a_arm(
            {bsk: ind_by["PredVQ_1Batch_BnB_FF16_BestVal"][bsk]},
            {bsk: sh_by["PredVQ_1Batch_BnB_FF16_BestVal"][bsk]},
            eps, 1, sbase + 211,
        )
        eesm_summary["PredVQ_1Batch_BnB_FF16_Best1"] = {}
        for sc_nm in ("eesm_nom", "eesm_bler20"):
            m_b1 = eesm_by["PredVQ_1Batch_BnB_FF16_BestVal"][sc_nm][bsk]["met"]
            a_b1 = eesm_by["PredVQ_1Batch_BnB_FF16_BestVal"][sc_nm][bsk]["async"]
            eesm_summary["PredVQ_1Batch_BnB_FF16_Best1"][sc_nm] = {
                "sla_pct": round(100.0 * sum(m_b1) / len(m_b1), 4),
                "async_pct": round(100.0 * sum(a_b1) / len(a_b1), 4),
            }
        if run_extra_gen:
            extra_summary["PredVQ_1Batch_BnB_FF16_Best1"] = {}
            for sc_nm in CERT19_EXTRA_GEN_SCENARIOS:
                m_b1 = extra_by["PredVQ_1Batch_BnB_FF16_BestVal"][sc_nm][bsk]["met"]
                a_b1 = extra_by["PredVQ_1Batch_BnB_FF16_BestVal"][sc_nm][bsk]["async"]
                extra_summary["PredVQ_1Batch_BnB_FF16_Best1"][sc_nm] = {
                    "sla_pct": round(100.0 * sum(m_b1) / len(m_b1), 4),
                    "async_pct": round(100.0 * sum(a_b1) / len(a_b1), 4),
                }

    h2h: Dict[str, dict] = {}
    if not smoke:
        f_ind = frozen_details["ind_r_by"]["PredVQ_v9_1_Adapt"]
        f_sh = frozen_details["sh_r_by"]["PredVQ_v9_1_Adapt"]
        r_slice = retrain_details[slice_name]
        r_ind = r_slice["ind_r_by"]["IndepRetrain_FinalIter"]
        r_sh = r_slice["sh_r_by"]["IndepRetrain_FinalIter"]

        def _ee_mat(det_dict, arm_key, sc_nm):
            root_ee = det_dict["eesm_raw"] if "eesm_raw" in det_dict else det_dict["gen_raw"]
            g = root_ee[sc_nm][arm_key]
            s_keys = sorted(g.keys(), key=lambda x: int(x))
            sla_key = "sla" if "sla" in g[s_keys[0]] else "met"
            return [list(g[sk][sla_key]) for sk in s_keys], [list(g[sk]["async"]) for sk in s_keys]

        f_asy, f_str, f_tig = _mat_ind(f_ind, eps, "async"), _mat_stress3(f_sh), _mat_shift(f_sh, "ood_sla_tighten_pure", "met")
        r_asy, r_str, r_tig = _mat_ind(r_ind, eps, "async"), _mat_stress3(r_sh), _mat_shift(r_sh, "ood_sla_tighten_pure", "met")
        _, f_ee_nom_a = _ee_mat(frozen_details, "PredVQ_v9_1_Adapt", "eesm_nom")
        f_ee_b20_m, _ = _ee_mat(frozen_details, "PredVQ_v9_1_Adapt", "eesm_bler20")
        _, r_ee_nom_a = _ee_mat(r_slice, "IndepRetrain_FinalIter", "eesm_nom")
        r_ee_b20_m, _ = _ee_mat(r_slice, "IndepRetrain_FinalIter", "eesm_bler20")

        off = 1000 if slice_name == "rep20" else 0
        # 20k two-pool independent-seed bootstrap for multi-seed FF16 arms
        for idx_ff, ak in enumerate(("PredVQ_1Batch_BnB_FF16_BestVal", "PredVQ_1Batch_BnB_FF16_FinalIter")):
            s_keys = list(arms_spec[ak][1].keys())
            z_asy, z_str, z_tig = _mat_ind(ind_by[ak], eps, "async"), _mat_stress3(sh_by[ak]), _mat_shift(sh_by[ak], "ood_sla_tighten_pure", "met")
            z_ee_nom_a = [eesm_by[ak]["eesm_nom"][sk]["async"] for sk in s_keys]
            z_ee_b20_m = [eesm_by[ak]["eesm_bler20"][sk]["met"] for sk in s_keys]
            base_sd = 2026121200 + off + idx_ff * 50
            h2h[f"frozen_vs_{ak}_2p"] = {
                "async_pp": two_pool_independent_bootstrap(f_asy, z_asy, n_boot=20000, seed=base_sd + 1),
                "stress3_pp": two_pool_independent_bootstrap(f_str, z_str, n_boot=20000, seed=base_sd + 2),
                "tight_pp": two_pool_independent_bootstrap(f_tig, z_tig, n_boot=20000, seed=base_sd + 3),
                "eesm_nom_async_pp": two_pool_independent_bootstrap(f_ee_nom_a, z_ee_nom_a, n_boot=20000, seed=base_sd + 4),
                "eesm_bler20_sla_pp": two_pool_independent_bootstrap(f_ee_b20_m, z_ee_b20_m, n_boot=20000, seed=base_sd + 5),
            }
            h2h[f"retrain_final_vs_{ak}_2p"] = {
                "async_pp": two_pool_independent_bootstrap(r_asy, z_asy, n_boot=20000, seed=base_sd + 11),
                "stress3_pp": two_pool_independent_bootstrap(r_str, z_str, n_boot=20000, seed=base_sd + 12),
                "tight_pp": two_pool_independent_bootstrap(r_tig, z_tig, n_boot=20000, seed=base_sd + 13),
                "eesm_nom_async_pp": two_pool_independent_bootstrap(r_ee_nom_a, z_ee_nom_a, n_boot=20000, seed=base_sd + 14),
                "eesm_bler20_sla_pp": two_pool_independent_bootstrap(r_ee_b20_m, z_ee_b20_m, n_boot=20000, seed=base_sd + 15),
            }

        # Paired 10k bootstrap for deterministic arms (Standard_LDF, HARQ_LDF_Strict, HARQ_LDF_Tuned, FF16_Best1)
        det_arms = [
            ("Standard_LDF", ind_by["Standard_LDF"], sh_by["Standard_LDF"], [eesm_by["Standard_LDF"]["eesm_nom"]["0"]["async"]], [eesm_by["Standard_LDF"]["eesm_bler20"]["0"]["met"]]),
            ("HARQ_LDF_Strict", ind_by["HARQ_LDF_Strict"], sh_by["HARQ_LDF_Strict"], [eesm_by["HARQ_LDF_Strict"]["eesm_nom"]["0"]["async"]], [eesm_by["HARQ_LDF_Strict"]["eesm_bler20"]["0"]["met"]]),
            ("HARQ_LDF_Tuned", ind_by["HARQ_LDF_Tuned"], sh_by["HARQ_LDF_Tuned"], [eesm_by["HARQ_LDF_Tuned"]["eesm_nom"]["0"]["async"]], [eesm_by["HARQ_LDF_Tuned"]["eesm_bler20"]["0"]["met"]]),
            (
                "PredVQ_1Batch_BnB_FF16_Best1",
                {best_ff16_seed_key: ind_by["PredVQ_1Batch_BnB_FF16_BestVal"][best_ff16_seed_key]},
                {best_ff16_seed_key: sh_by["PredVQ_1Batch_BnB_FF16_BestVal"][best_ff16_seed_key]},
                [eesm_by["PredVQ_1Batch_BnB_FF16_BestVal"]["eesm_nom"][best_ff16_seed_key]["async"]],
                [eesm_by["PredVQ_1Batch_BnB_FF16_BestVal"]["eesm_bler20"][best_ff16_seed_key]["met"]],
            ),
        ]
        for idx_d, (ak, d_ind, d_sh, d_ee_nom_a, d_ee_b20_m) in enumerate(det_arms):
            d_asy, d_str, d_tig = _mat_ind(d_ind, eps, "async"), _mat_stress3(d_sh), _mat_shift(d_sh, "ood_sla_tighten_pure", "met")
            base_sd = 2026121500 + off + idx_d * 30
            h2h[f"frozen_vs_{ak}_paired"] = {
                "async_pp": paired_dual_stats_v75(f_asy, d_asy, seed=base_sd + 1, n_boot=10000),
                "stress3_pp": paired_dual_stats_v75(f_str, d_str, seed=base_sd + 2, n_boot=10000),
                "tight_pp": paired_dual_stats_v75(f_tig, d_tig, seed=base_sd + 3, n_boot=10000),
                "eesm_nom_async_pp": paired_dual_stats_v75(f_ee_nom_a, d_ee_nom_a, seed=base_sd + 4, n_boot=10000),
                "eesm_bler20_sla_pp": paired_dual_stats_v75(f_ee_b20_m, d_ee_b20_m, seed=base_sd + 5, n_boot=10000),
            }
            h2h[f"retrain_final_vs_{ak}_paired"] = {
                "async_pp": paired_dual_stats_v75(r_asy, d_asy, seed=base_sd + 11, n_boot=10000),
                "stress3_pp": paired_dual_stats_v75(r_str, d_str, seed=base_sd + 12, n_boot=10000),
                "tight_pp": paired_dual_stats_v75(r_tig, d_tig, seed=base_sd + 13, n_boot=10000),
                "eesm_nom_async_pp": paired_dual_stats_v75(r_ee_nom_a, d_ee_nom_a, seed=base_sd + 14, n_boot=10000),
                "eesm_bler20_sla_pp": paired_dual_stats_v75(r_ee_b20_m, d_ee_b20_m, seed=base_sd + 15, n_boot=10000),
            }

    summary = {
        "slice": slice_name,
        "n_episodes": len(eps),
        "best_ff16_val_seed": int(best_ff16_seed_key),
        "panel_a": panel_a_summary,
        "seed_dispersion": disp_summary,
        "cluster_clean": clean_summary,
        "panel_eesm": eesm_summary,
        "extra_gen": extra_summary,
        "h2h": h2h,
    }
    details = {
        "ind_by": ind_by,
        "sh_by": sh_by,
        "eesm_by": eesm_by,
        "extra_by": extra_by,
    }
    return summary, details


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()

    t0 = time.perf_counter()
    print("[v9.3 LDF + 10x Feasibility-First Zero-RL] Verifying bit-identity & prior 405/405 locks...", flush=True)
    verify_default_bit_identity()
    prior_res = run_audit_v92_mechanism_zerorl()
    print(f"  Prior locks verified: {prior_res['total_locks']}", flush=True)

    # 1. Tune HARQ_LDF_Tuned (6 analytical scalars, 3 independent restarts x 720 cands = 2,160 cands on TRAIN[0..887])
    ldf_seeds = [101] if args.smoke else [101, 202, 303]
    ldf_gens = 2 if args.smoke else 30
    ldf_pop = 4 if args.smoke else 24
    ldf_elites = 2 if args.smoke else 6
    ldf_eps = 2 if args.smoke else 6
    print(f"[Step 1] Tuning 6-param HARQ_LDF_Tuned ({len(ldf_seeds)} restarts x {ldf_gens * ldf_pop} cands x {ldf_eps} eps on TRAIN[0..887])...", flush=True)
    t1 = time.perf_counter()
    ldf_res = _run_lockstep_ff_cem(
        "ldf6", LDF6_SPECS, DEFAULT_LDF6, ldf_seeds, ldf_gens, ldf_pop, ldf_elites, ldf_eps,
        val_every=(1 if args.smoke else 5), max_workers=args.workers, smoke=args.smoke,
    )
    ldf_val_recs = [
        (r["val5s_met"], r["val5s_sf"], r["val5s_async"], r["val5s_wue"], r["val5s_obj"], r["seed"], r["best_val_vec"])
        for r in ldf_res
    ]
    ldf_tier, ldf_best = _select_lex_val(ldf_val_recs)
    ldf_best_vec = list(ldf_best[6])
    print(
        f"  HARQ_LDF_Tuned done in {time.perf_counter() - t1:.1f}s | tier={ldf_tier} | "
        f"val5s_met={ldf_best[0]*100:.2f}% | val5s_async={ldf_best[2]*100:.2f}% | params={HARQLDF6Params.from_vec(ldf_best_vec).to_dict()}",
        flush=True,
    )

    # 2. Optimize 10x-budget feasibility-first 16-param Zero-RL B&B (`2,160` cands/seed x 6 eps = `5,184,000` batches/seed)
    ff_seeds = list(E3_SEEDS_10[:2] if args.smoke else E3_SEEDS_10)
    ff_gens = 2 if args.smoke else 60
    ff_pop = 4 if args.smoke else 36
    ff_elites = 2 if args.smoke else 8
    ff_eps = 2 if args.smoke else 6
    print(
        f"[Step 2] Optimizing 10x-budget Feasibility-First 16-param Zero-RL B&B "
        f"({len(ff_seeds)} seeds x {ff_gens * ff_pop} cands x {ff_eps} eps = {ff_gens * ff_pop * ff_eps * 400:,} batches/seed on TRAIN[0..887])...",
        flush=True,
    )
    t2 = time.perf_counter()
    ff_res = _run_lockstep_ff_cem(
        "ff16", PARAM_SPECS, DEFAULT_VEC_16, ff_seeds, ff_gens, ff_pop, ff_elites, ff_eps,
        val_every=(1 if args.smoke else 5), max_workers=args.workers, smoke=args.smoke,
    )
    print(f"  FF16 optimization done in {time.perf_counter() - t2:.1f}s", flush=True)
    for r in ff_res:
        print(
            f"    seed={r['seed']:3d} | tier={r['selected_tier']} | val5s_met={r['val5s_met']*100:6.2f}% | "
            f"val5s_async={r['val5s_async']*100:6.2f}% | gen={r['selected_gen']:2d}",
            flush=True,
        )
    ff_val_recs = [
        (r["val5s_met"], r["val5s_sf"], r["val5s_async"], r["val5s_wue"], r["val5s_obj"], r["seed"], r["best_val_vec"])
        for r in ff_res
    ]
    ff_best_tier, ff_best_rec = _select_lex_val(ff_val_recs)
    best_ff16_seed = int(ff_best_rec[5])
    print(
        f"  FF16 Best-of-{len(ff_seeds)}-Val: seed={best_ff16_seed} (tier={ff_best_tier}, "
        f"val_met={ff_best_rec[0]*100:.2f}%, val_async={ff_best_rec[2]*100:.2f}%)",
        flush=True,
    )

    arms_spec: Dict[str, Tuple[str, Dict[str, Optional[List[float]]]]] = {
        "Standard_LDF": ("standard_ldf", {"0": None}),
        "HARQ_LDF_Strict": ("harq_ldf_strict", {"0": None}),
        "HARQ_LDF_Tuned": ("harq_ldf_tuned", {"0": ldf_best_vec}),
        "PredVQ_1Batch_BnB_FF16_BestVal": ("ff16", {str(r["seed"]): r["best_val_vec"] for r in ff_res}),
        "PredVQ_1Batch_BnB_FF16_FinalIter": ("ff16", {str(r["seed"]): r["final_iter_vec"] for r in ff_res}),
    }

    frozen_c19 = _load_json_or_gz(ROOT / CERT19_DETAILS_PATH) if not args.smoke else {}
    frozen_r20 = _load_json_or_gz(ROOT / REP20_DETAILS_PATH) if not args.smoke else {}
    retrain_det = _load_json_or_gz(ROOT / BLIND_INDEP_DETAILS_PATH) if not args.smoke else {}

    eps_c19 = CERT19_EPISODES[:4] if args.smoke else CERT19_EPISODES
    eps_r20 = REP20_EPISODES[:4] if args.smoke else REP20_EPISODES

    print(f"[Step 3] Read-only evaluation on CERT19 ({len(eps_c19)} eps)...", flush=True)
    s_c19, d_c19 = _eval_arms_on_slice(
        "cert19", "cert", eps_c19, True, 3200, arms_spec, str(best_ff16_seed),
        True, args.workers, frozen_c19, retrain_det, args.smoke,
    )
    for ak, pv in s_c19["panel_a"].items():
        ee = s_c19["panel_eesm"][ak]
        print(
            f"  CERT19 {ak:34s}: SLA={pv['nom_sla']['mean']*100:6.2f}% ({pv['nom_violations']:2d}) | "
            f"Async={pv['nom_async']['mean']*100:5.2f}% | WUE={pv['nom_wue']['mean']*100:5.2f}% | "
            f"3-Stress={pv['stress3_sla']['mean']*100:5.2f}% | Tight={pv['tighten_sla']['mean']*100:5.2f}% | "
            f"EESM20={ee['eesm_bler20']['sla_pct']:5.2f}%",
            flush=True,
        )

    print(f"[Step 4] Read-only evaluation on REP20 ({len(eps_r20)} eps)...", flush=True)
    s_r20, d_r20 = _eval_arms_on_slice(
        "rep20", "cert", eps_r20, True, 4200, arms_spec, str(best_ff16_seed),
        False, args.workers, frozen_r20, retrain_det, args.smoke,
    )
    for ak, pv in s_r20["panel_a"].items():
        ee = s_r20["panel_eesm"][ak]
        print(
            f"  REP20  {ak:34s}: SLA={pv['nom_sla']['mean']*100:6.2f}% ({pv['nom_violations']:2d}) | "
            f"Async={pv['nom_async']['mean']*100:5.2f}% | WUE={pv['nom_wue']['mean']*100:5.2f}% | "
            f"3-Stress={pv['stress3_sla']['mean']*100:5.2f}% | Tight={pv['tighten_sla']['mean']*100:5.2f}% | "
            f"EESM20={ee['eesm_bler20']['sla_pct']:5.2f}%",
            flush=True,
        )

    wall = round(time.perf_counter() - t0, 2)
    weights_payload = {
        "version": "v9_3_ldf_and_ff16_params",
        "smoke_mode": args.smoke,
        "allow_cert": False,
        "train_split": "train[0..887] (zero overlap with VAL_PAIRS_12[900..911])",
        "risk_margin_weight": RISK_MARGIN_WEIGHT,
        "ldf6": {
            "param_names": [sp[0] for sp in LDF6_SPECS],
            "default_vec": list(DEFAULT_LDF6),
            "best_restart_seed": int(ldf_best[5]),
            "best_val_tier": ldf_tier,
            "best_vec": ldf_best_vec,
            "best_params": HARQLDF6Params.from_vec(ldf_best_vec).to_dict(),
            "restarts": ldf_res,
        },
        "ff16": {
            "param_names": [sp[0] for sp in PARAM_SPECS],
            "default_vec_16": list(DEFAULT_VEC_16),
            "candidates_per_seed": ff_gens * ff_pop,
            "batches_per_seed": ff_gens * ff_pop * ff_eps * 400,
            "total_batches_10seeds": len(ff_seeds) * ff_gens * ff_pop * ff_eps * 400,
            "best_of_10_val_seed": best_ff16_seed,
            "best_of_10_val_tier": ff_best_tier,
            "best_of_10_val_params": ZeroRLTuned16Params.from_vec(ff_best_rec[6]).to_dict(),
            "seeds": ff_res,
        },
    }
    summary_payload = {
        "version": "v9_3_ldf_and_highbudget_zerorl",
        "smoke_mode": args.smoke,
        "epistemic_status": "read_only_supplementary_ldf_and_highbudget_zerorl_non_confirmatory",
        "prior_locks_verified": int(prior_res["total_locks"]),
        "train_split": "train[0..887] (zero val overlap)",
        "ff16_candidates_per_seed": ff_gens * ff_pop,
        "ff16_batches_per_seed": ff_gens * ff_pop * ff_eps * 400,
        "ff16_total_batches_10seeds": len(ff_seeds) * ff_gens * ff_pop * ff_eps * 400,
        "ldf6_total_candidates": len(ldf_seeds) * ldf_gens * ldf_pop,
        "best_ff16_val_seed": best_ff16_seed,
        "cert19": s_c19,
        "rep20": s_r20,
        "wall_seconds": wall,
    }

    if not args.smoke:
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        write_json(WEIGHTS_PATH, weights_payload)
        write_json(SUMMARY_PATH, summary_payload)
        write_json(DETAILS_PATH, {"cert19": d_c19, "rep20": d_r20})
        print(f"Saved: {SUMMARY_PATH} (wall={wall:.1f}s)", flush=True)
    else:
        print(f"SMOKE PASS (wall={wall:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
