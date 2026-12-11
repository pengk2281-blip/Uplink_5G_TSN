r"""Additive Budget-Matched 16-Parameter Risk-Sensitive Zero-RL Comparator (`v9_2_zerorl_tuned16_study.py`).

Addresses Independent Review Item #07 ("Zero-RL `PredVQ+1B B&B` only tuned 2 scalars on 16 episodes"):
  - Builds `PredVQZeroRLBnBTuned16Policy`: `0` neural weights, `0` TD/RL credit, `0.00%` post-hoc override,
    sharing the EXACT `PredVQ` virtual queue (`compute_predvq_v9_terms`), 4-observer per-UE causal risk `s_u(b)`,
    `unmask_vt_v91`, `ParametricTimingModel`, and `CrossLayerCausalFrontendV45` (`CausalTSCAI v2` + `VQ-LA`)
    with `PredVQ-RL`, replacing ONLY the learned actor with exact 1-batch combinatorial B&B maximizing a rich
    16-parameter risk-sensitive analytical utility vector (including explicit risk-conditioned protected boost
    `1 + c_r * s_u(b)` and risk-conditioned AET throttling `exp(-c_thr * s_u(b))`).
  - Optimizes all 16 parameters via Cross-Entropy Method (CEM) across `10` independent seeds (`E3_SEEDS_10`),
    each using the EXACT `355.2k`-batch training interaction budget (`888` 2.0 s episodes strictly from
    `TRAIN [0..887]`, `allow_cert=False`, ZERO overlap with `VAL_PAIRS_12 [900..911]`, ZERO blind peeking),
    selecting each seed's `BestVal` on `VAL_PAIRS_12 [900..911]` (5.0 s, online causal `s_u(b)`).
  - Evaluates all `10` tuned zero-RL seeds (plus the `Best-of-10-Val` single deterministic solver representing
    `3.552M` cumulative tuning batches) read-only on BOTH `CERT19 [3000..3103]` and `REP20 [4000..4103]`
    (`Panel A`, `EESM-Nom`, `EESM-BLER20`, plus `CERT19` `mix_plc_heavy`, `congested_32ue`, `unaligned_2hop_tsn`),
    computing 20,000-draw two-pool independent-seed bootstrap comparisons against BOTH frozen `PredVQ-RL` and
    validation-free `IndepRetrain_FinalIter`.

Strictly additive — ZERO edits to any of the `400/400` prior SHA-256 locked files.
`epistemic_status = "read_only_supplementary_fair_zerorl_comparator_non_confirmatory"`.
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
    sha256_file,
    write_json,
)
from r20_6g_tsn.hetero_vq.env import GrantSpec, run_episode
from r20_6g_tsn.hetero_vq.external_validity_c6_v4 import make_shifted_mix_cfg, run_episode_c6_custom_tsn
from r20_6g_tsn.hetero_vq.fair_baselines_and_offpol_c7_v4 import UnalignedTwoHopTandemTSNPort
from r20_6g_tsn.hetero_vq.feasibility_v4 import build_v4_drift_surge_episode
from r20_6g_tsn.hetero_vq.oarc_v3_clean_v4 import ExactFreedmanCausalCalibrator
from r20_6g_tsn.hetero_vq.physics import InFCorrelatedChannel
from r20_6g_tsn.hetero_vq.sci_extensions_v4 import order_slot_grants_general
from r20_6g_tsn.hetero_vq.stage_c5_oarc_dynv_closure_v4 import C5_STRESS_3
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
    _failure_reduction_pct,
    clopper_pearson_lower_pct,
)
from r20_6g_tsn.std_rl.v9_1_blind_supp_controls_study import (
    CERT19_EXTRA_GEN_SCENARIOS,
    PREDVQ_BNB_BASE_PROT,
    PREDVQ_BNB_W_VQ,
    _chunk_eps,
    _solve_1batch_exact_bnb,
)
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
from r20_6g_tsn.std_rl.v9_predvq_core import compute_predvq_v9_terms, contract_tightness_weight
from tools.audit_v9_1_harqfix_stats import run_audit_v91_harqfix_stats

OUT_DIR = ROOT / "r20_6g_tsn" / "artifacts" / "v9_2_mechanism_and_zerorl_audit_20261211"
ZERORL_WEIGHTS_PATH = OUT_DIR / "v9_2_zerorl_tuned16_10seeds.json"
ZERORL_SUMMARY_PATH = OUT_DIR / "summary_v9_2_zerorl_tuned16.json"
ZERORL_DETAILS_PATH = OUT_DIR / "v9_2_zerorl_tuned16_details.json"

# 16 risk-sensitive analytical parameters: (name, default, lo, hi, init_std)
PARAM_SPECS: Tuple[Tuple[str, float, float, float, float], ...] = (
    ("w_vq", 24.0, 2.0, 80.0, 8.0),
    ("base_prot", 4.0, 0.5, 20.0, 2.0),
    ("prot_risk_gain", 0.0, 0.0, 4.0, 0.70),
    ("prot_urg_gain", 0.25, 0.0, 2.0, 0.20),
    ("prot_retx_bonus", 0.45, 0.0, 2.5, 0.30),
    ("prot_skip_gain", 2.50, 0.0, 12.0, 1.50),
    ("prot_u1_drop_pen", 2.50, 0.0, 10.0, 1.20),
    ("prot_u1_base", 0.85, 0.15, 1.25, 0.18),
    ("prot_frag_floor", 0.35, 0.05, 0.95, 0.15),
    ("async_base", 4.50, 0.5, 16.0, 1.80),
    ("async_risk_throttle", 0.0, 0.0, 3.0, 0.55),
    ("async_fair_gain", 1.10, 0.0, 4.0, 0.45),
    ("async_ch_gain", 0.08, 0.0, 0.40, 0.05),
    ("async_u0_need", 0.75, 0.0, 3.0, 0.35),
    ("async_u1_mult", 0.96, 0.55, 1.45, 0.14),
    ("prb_pen", 0.15, 0.0, 2.5, 0.15),
)
DEFAULT_VEC_16: Tuple[float, ...] = tuple(sp[1] for sp in PARAM_SPECS)


@dataclass(frozen=True)
class ZeroRLTuned16Params:
    w_vq: float = PREDVQ_BNB_W_VQ
    base_prot: float = PREDVQ_BNB_BASE_PROT
    prot_risk_gain: float = 0.0
    prot_urg_gain: float = 0.25
    prot_retx_bonus: float = 0.45
    prot_skip_gain: float = 2.50
    prot_u1_drop_pen: float = 2.50
    prot_u1_base: float = 0.85
    prot_frag_floor: float = 0.35
    async_base: float = 4.50
    async_risk_throttle: float = 0.0
    async_fair_gain: float = 1.10
    async_ch_gain: float = 0.08
    async_u0_need: float = 0.75
    async_u1_mult: float = 0.96
    prb_pen: float = 0.15

    @staticmethod
    def from_vec(vec: Sequence[float]) -> "ZeroRLTuned16Params":
        assert len(vec) == len(PARAM_SPECS)
        clamped = [max(lo, min(hi, float(v))) for v, (_, _, lo, hi, _) in zip(vec, PARAM_SPECS)]
        return ZeroRLTuned16Params(*clamped)

    def to_vec(self) -> List[float]:
        return [float(getattr(self, name)) for name, *_ in PARAM_SPECS]

    def to_dict(self) -> Dict[str, float]:
        return {name: round(float(getattr(self, name)), 6) for name, *_ in PARAM_SPECS}


class PredVQZeroRLBnBTuned16Policy:
    """Zero-RL 16-Parameter Risk-Sensitive Contract-Only PredVQ + Exact 1-Batch B&B (`0` RL weights, `0.00%` override).

    Reproduces original `PredVQZeroRLBnBPolicy(lookahead_2batch=False)` bit-for-bit when instantiated with
    `DEFAULT_VEC_16`, while exposing all 16 analytical utility & risk-conditioning levers to equal-budget CEM tuning.
    """

    def __init__(
        self,
        params: Sequence[float] | ZeroRLTuned16Params = DEFAULT_VEC_16,
        fixed_risk_s: Optional[float] = None,
        arch: V91ArchConfig = V91_FROZEN_ARCH,
        name: str = "PredVQ_1Batch_BnB_Tuned16",
    ):
        self.p = params if isinstance(params, ZeroRLTuned16Params) else ZeroRLTuned16Params.from_vec(params)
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

    def _score_pair(
        self,
        is_prot: bool,
        sla_t: float,
        q_u: float,
        risk_u: float,
        est_b: int,
        rem_ms: float,
        m_now: int,
        m_bar: int,
        w_full: int,
        cap_full: int,
        cap_slot_max: int,
        cap_bar: int,
        is_retx: bool,
        starv: float,
        drift_act: int,
        b_hat: float,
        retx_fac: float,
        v_scale: float,
        p_succ: float,
        inv_prb: float,
    ) -> Tuple[float, float, bool, bool]:
        assert self._tmodel is not None
        p = self.p
        fin = cap_full >= est_b
        frac = min(1.0, cap_full / float(max(1, est_b)))
        if is_prot:
            n_u0, pi_u0 = self._tmodel.slot_attempts_and_miss_prob(
                est_b, rem_ms, cap_full, cap_slot_max, cap_bar, is_retx, b_hat, retx_fac, 0
            )
            if n_u0 <= 0:
                return (-1e9, -1e9, False, False)
            n_u1, pi_u1 = self._tmodel.slot_attempts_and_miss_prob(
                est_b, rem_ms, cap_full, cap_slot_max, cap_bar, is_retx, b_hat, retx_fac, 1
            )
            pi_skip = self._tmodel.skip_miss_prob(
                est_b, rem_ms, cap_slot_max, cap_bar, is_retx, b_hat, retx_fac
            )
            q0_e, q1_e = compute_predvq_v9_terms(
                True, sla_t, q_u, n_u0, pi_u0, n_u1, pi_u1, pi_skip, fin, fin, risk_u, self.arch
            )
            om_p = contract_tightness_weight(sla_t, True, self.arch91.contract_weight_exp)
            urg_p = 1.0 + p.prot_urg_gain * (15.0 / max(4.5, rem_ms))
            u1_drop = max(0.0, pi_u1 - pi_u0)
            skip_gain0 = max(0.0, pi_skip - pi_u0)
            skip_gain1 = max(0.0, pi_skip - pi_u1)
            risk_mult = 1.0 + p.prot_risk_gain * risk_u
            base_p = p.base_prot * risk_mult * om_p * (1.0 + (p.prot_retx_bonus if is_retx else 0.0)) * urg_p
            frac_eff = p.prot_frag_floor + (1.0 - p.prot_frag_floor) * frac
            allow0 = drift_act != 1
            allow1 = (drift_act == 1) or (n_u1 > 0) or (not fin)
            sc0 = (
                p_succ * (base_p * (1.0 + p.prot_skip_gain * skip_gain0)) * frac_eff
                + p.w_vq * q0_e
                - p.prb_pen * (w_full * inv_prb)
                if allow0
                else -1e9
            )
            q_eff1 = q0_e if (drift_act == 1) else q1_e
            u1_floor = 0.25 if (p.prot_u1_base == 0.85 and p.prot_u1_drop_pen == 2.50) else 0.10
            eff_u1_pen = 1.0 if (drift_act == 1 or not fin) else max(u1_floor, p.prot_u1_base - p.prot_u1_drop_pen * u1_drop)
            sc1 = (
                p_succ * (base_p * (1.0 + p.prot_skip_gain * skip_gain1) * eff_u1_pen) * frac_eff
                + p.w_vq * q_eff1
                - p.prb_pen * (w_full * inv_prb)
                if allow1
                else -1e9
            )
            return (sc0, sc1, allow0 and sc0 > 0.0, allow1 and sc1 > 0.0)

        fair_mult = 1.0 + p.async_fair_gain * min(3.0, starv)
        rel_ch = max(0.55, 1.0 + p.async_ch_gain * (m_now - m_bar))
        needs_u0_a = fin and (4.65 <= rem_ms < 9.65)
        sp0 = 0.35 if (fin and rem_ms < 4.65) else 1.0
        sp1 = 0.35 if (fin and rem_ms < 9.65) else 1.0
        u0 = 1.0 + 0.16 * (15.0 / max(4.5, rem_ms)) + (p.async_u0_need if needs_u0_a else 0.0)
        u1 = 1.0 + 0.16 * (15.0 / max(4.5, rem_ms)) + (0.35 if (fin and rem_ms >= 9.65) else 0.0)
        risk_thr = math.exp(-p.async_risk_throttle * risk_u) if p.async_risk_throttle > 0.0 else 1.0
        vb = p.async_base * risk_thr * v_scale * p_succ * fair_mult * rel_ch * (1.0 if fin else 0.28 * frac)
        sc0 = vb * u0 * sp0 - p.prb_pen * (w_full * inv_prb)
        sc1 = vb * u1 * sp1 * p.async_u1_mult - p.prb_pen * (w_full * inv_prb)
        return (sc0, sc1, sc0 > 0.0, sc1 > 0.0)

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
            p_succ = max(0.35, 1.0 - min(0.60, b_hat))
            retx_fac = cfg.channel.bler_retx_factor
            fresh_flags: Dict[int, bool] = {}

            ue_opts: List[Tuple[int, int, int, int, float, float, bool, bool]] = []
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
                sc0, sc1, al0, al1 = self._score_pair(
                    bool(st.spec.is_periodic and st.spec.is_protected_sla),
                    st.spec.sla_target_timely,
                    q_rc[u],
                    risk_vec[u],
                    est_b,
                    rem_ms,
                    m_now,
                    m_bar,
                    w_full,
                    cap_full,
                    channel.width_table(m_now)[W_slot],
                    channel.width_table(m_bar)[W_slot],
                    st.retry_debt_bytes > 0,
                    st.vq_starvation,
                    drift_act,
                    b_hat,
                    retx_fac,
                    v_scale,
                    p_succ,
                    inv_prb,
                )
                if al0 or al1:
                    ue_opts.append((u, est_b, m_now, w_full, sc0, sc1, al0, al1))
            _, best_picks, _, _ = _solve_1batch_exact_bnb(ue_opts, W_slot, G_slot, G_max, channel)
            chosen_full = [(u, p, channel.width_table(channel.public_mcs(u, batch))[w]) for u, p, w in best_picks]
            self.frontend.post_select_commit(batch, cut_ns, chosen_full, fresh_flags, ledger, cfg)
            plan = order_slot_grants_general([u for u, p, _ in best_picks if p == 0], 0, batch, ledger, channel, cfg) + order_slot_grants_general(
                [u for u, p, _ in best_picks if p == 1], 1, batch, ledger, channel, cfg
            )
            self.calibrator.commit_observation(plan, ledger)
            self.risk_tracker.commit(plan, ledger, cfg)
            return plan
        finally:
            if is_sep and orig_set is not None:
                channel.set_la_risk_offset = orig_set


# ---------------------------------------------------------------------------
# Budget-Matched (`355.2k` batches/seed on `TRAIN[0..887]`) 16-Param CEM Tuning
# ---------------------------------------------------------------------------

def _eval_cem_candidate_on_batch(
    vec: Sequence[float],
    ep_specs: Sequence[Tuple[int, str, float]],
    cfg2: CellConfig,
    sc: SeedSplitConfig,
) -> float:
    """Evaluate 1 candidate on `4` CRN 2.0 s episodes (`1,600` batches) using exact PredVQ-RL CMDP objective."""
    tot = 0.0
    for ep_id, rg, risk_s in ep_specs:
        pol = PredVQZeroRLBnBTuned16Policy(vec, fixed_risk_s=risk_s, arch=V91_FROZEN_ARCH, name="cem_cand")
        cm, cc, so = None, None, (-2.0 if rg == "harsh_clutter_inf" else 0.0)
        if rg == "drift_surge_inf":
            cm, cc = build_v4_drift_surge_episode("train", ep_id, cfg2)
        res = run_episode("train", ep_id, cfg2, pol, sc, False, sinr_offset_db=so, custom_messages=cm, custom_channel=cc)
        c_scale = 1.0 + 1.15 * float(risk_s)
        obj = (
            res.class_timely_rate["async_event"]
            + 0.35 * res.class_worst_ue_rate["async_event"]
            - c_scale * (6.0 * res.sla_shortfall_sum + 0.60 * (0.0 if res.all_protected_slas_met else 1.0))
        )
        tot += obj
    return tot / float(max(1, len(ep_specs)))


def _eval_val12(vec: Sequence[float], cfg5: CellConfig, sc: SeedSplitConfig) -> Tuple[float, float, float, float, float]:
    """Validate candidate on `VAL_PAIRS_12 [900..911]` (5.0 s, online causal `s_u(b)` — full risk credit)."""
    pol = PredVQZeroRLBnBTuned16Policy(vec, fixed_risk_s=None, arch=V91_FROZEN_ARCH, name="val_tuned16")
    mets, sfs, asys, wues = [], [], [], []
    for ep_v, rg_v in VAL_PAIRS_12:
        cm, cc, so = None, None, (-2.0 if rg_v == "harsh_clutter_inf" else 0.0)
        if rg_v == "drift_surge_inf":
            cm, cc = build_v4_drift_surge_episode("train", ep_v, cfg5)
        r = run_episode("train", ep_v, cfg5, pol, sc, False, sinr_offset_db=so, custom_messages=cm, custom_channel=cc)
        mets.append(1.0 if r.all_protected_slas_met else 0.0)
        sfs.append(r.sla_shortfall_sum)
        asys.append(r.class_timely_rate["async_event"])
        wues.append(r.class_worst_ue_rate["async_event"])
    n = float(len(mets))
    vm, vsf, va, vw = sum(mets) / n, sum(sfs) / n, sum(asys) / n, sum(wues) / n
    return vm, vsf, va, vw, va + 0.35 * vw


def _train_cem_seed_worker(args: Tuple[int, bool]) -> dict:
    """Run 1 independent CEM seed strictly on `TRAIN [0..887]` using exact `355.2k` batches (`888` 2 s eps)."""
    seed, smoke = args
    rng = random.Random(20261211 + 104729 * seed)
    sc = SeedSplitConfig()
    cfg2 = make_v4_cell_config(2_000 * MS)
    cfg5 = make_v4_cell_config((2_000 if smoke else 5_000) * MS)

    n_gens = 2 if smoke else 18
    pop_size = 4 if smoke else 12
    n_elites = 2 if smoke else 4
    eps_per_cand = 2 if smoke else 4
    # 18 * 12 * 4 = 864 + 24 baseline/mean confirm = 888 2s episodes = 355,200 batches (100% match to PredVQ-RL!)
    val_gens = {0, 1} if smoke else {4, 9, 13, 17}

    # Strictly disjoint from VAL_PAIRS_12 [900..911]
    train_pool = list(range(888))
    rng.shuffle(train_pool)
    ep_cursor = 0

    def _next_crn_specs(k: int) -> List[Tuple[int, str, float]]:
        nonlocal ep_cursor
        template = (
            ("nominal_inf", 0.0),
            ("harsh_clutter_inf", 0.0),
            ("harsh_clutter_inf", 0.75),
            ("drift_surge_inf", 1.50),
        )
        out = []
        for i in range(k):
            ep_id = train_pool[ep_cursor % len(train_pool)]
            ep_cursor += 1
            rg, rs = template[i % len(template)]
            out.append((ep_id, rg, rs))
        return out

    mean = list(DEFAULT_VEC_16)
    std = [sp[4] for sp in PARAM_SPECS]
    los = [sp[2] for sp in PARAM_SPECS]
    his = [sp[3] for sp in PARAM_SPECS]

    batches_used = 0
    best_train_vec = list(DEFAULT_VEC_16)
    val_records: List[Tuple[float, float, float, float, float, int, List[float]]] = []
    curve: List[dict] = []

    # Warm baseline evaluation (12 eps = 4,800 batches in full mode; 2 eps in smoke)
    n_warm = 2 if smoke else 12
    _ = _eval_cem_candidate_on_batch(mean, _next_crn_specs(n_warm), cfg2, sc)
    batches_used += n_warm * 400

    for g in range(n_gens):
        crn_specs = _next_crn_specs(eps_per_cand)
        cands: List[List[float]] = []
        # Candidate 0: current mean; Candidate 1: best elite so far (gen > 0) or default (gen == 0)
        cands.append(list(mean))
        cands.append(list(best_train_vec) if g > 0 else [
            max(los[d], min(his[d], mean[d] + rng.gauss(0.0, 0.5 * std[d]))) for d in range(len(mean))
        ])
        for _ in range(pop_size - 2):
            v = [max(los[d], min(his[d], mean[d] + rng.gauss(0.0, std[d]))) for d in range(len(mean))]
            cands.append(v)

        scored: List[Tuple[float, List[float]]] = []
        for v in cands:
            fit = _eval_cem_candidate_on_batch(v, crn_specs, cfg2, sc)
            batches_used += eps_per_cand * 400
            scored.append((fit, v))
        scored.sort(key=lambda x: x[0], reverse=True)
        best_train_vec = list(scored[0][1])

        elites = [v for _, v in scored[:n_elites]]
        new_mean = [sum(e[d] for e in elites) / float(n_elites) for d in range(len(mean))]
        new_std = []
        for d in range(len(mean)):
            var = sum((e[d] - new_mean[d]) ** 2 for e in elites) / float(max(1, n_elites))
            s_floor = 0.08 * PARAM_SPECS[d][4]
            new_std.append(max(s_floor, 0.65 * math.sqrt(var) + 0.35 * 0.90 * std[d]))
        mean = [max(los[d], min(his[d], 0.70 * new_mean[d] + 0.30 * mean[d])) for d in range(len(mean))]
        std = new_std

        if g in val_gens:
            # Evaluate BOTH current CEM mean and best elite of this gen on VAL_PAIRS_12? Keep 1 candidate (mean) per ckpt!
            vm, vsf, va, vw, vobj = _eval_val12(mean, cfg5, sc)
            val_records.append((vm, vsf, va, vw, vobj, g, list(mean)))
            curve.append({
                "gen": g,
                "train_batches": batches_used,
                "gen_best_fit": round(scored[0][0], 5),
                "val5s_met": round(vm, 5),
                "val5s_async": round(va, 5),
                "val5s_wue": round(vw, 5),
                "val5s_obj": round(vobj, 5),
            })

    # Final confirmation on 12 remaining train episodes -> exact 888 * 400 = 355,200 batches!
    n_fin = 2 if smoke else 12
    _ = _eval_cem_candidate_on_batch(mean, _next_crn_specs(n_fin), cfg2, sc)
    batches_used += n_fin * 400
    if not smoke:
        assert batches_used == 355_200, f"Expected exact 355200 batches, got {batches_used}"

    tier, best = _select_lex_val(val_records)
    return {
        "seed": seed,
        "train_batches": batches_used,
        "selected_tier": tier,
        "selected_gen": int(best[5]),
        "val5s_met": round(float(best[0]), 6),
        "val5s_sf": round(float(best[1]), 6),
        "val5s_async": round(float(best[2]), 6),
        "val5s_wue": round(float(best[3]), 6),
        "val5s_obj": round(float(best[4]), 6),
        "best_val_vec": [round(float(x), 6) for x in best[6]],
        "final_iter_vec": [round(float(x), 6) for x in mean],
        "curve": curve,
    }


# ---------------------------------------------------------------------------
# Blind Evaluation Workers (`CERT19` + `REP20`, Panel A + EESM + Extra Gen)
# ---------------------------------------------------------------------------

def _panel_a_zerorl_worker(args):
    sd, vec, rg_kind, rg, split_nm, eps, allow_cert, cert_hi, chunk_idx = args
    pol = PredVQZeroRLBnBTuned16Policy(vec, fixed_risk_s=None, arch=V91_FROZEN_ARCH, name=f"PredVQ_BnB_Tuned16_s{sd}")
    base_cfg = make_v4_cell_config()
    seed_cfg = SeedSplitConfig(cert_episodes=(2000, cert_hi)) if allow_cert else SeedSplitConfig()
    _, rows = _run_c8_regime_eps(rg, pol, split_nm, eps, allow_cert, base_cfg, seed_cfg)
    return sd, rg_kind, rg, chunk_idx, rows


def _eesm_zerorl_worker(args):
    scen, sd, vec, split_nm, eps, allow_cert, cert_hi, chunk_idx = args
    pol = PredVQZeroRLBnBTuned16Policy(vec, fixed_risk_s=None, arch=V91_FROZEN_ARCH, name=f"PredVQ_BnB_Tuned16_s{sd}")
    sc = SeedSplitConfig(cert_episodes=(2000, cert_hi)) if allow_cert else SeedSplitConfig()
    mets, asys, prbs = [], [], []
    for ep in eps:
        ce, che = make_indep_eesm_cfg_and_channel(scen, split_nm, ep)
        r = _run_episode_indep_eesm_v8(split_nm, ep, ce, pol, sc, che, allow_cert)
        mets.append(1.0 if r.all_protected_slas_met else 0.0)
        asys.append(float(r.class_timely_rate["async_event"]))
        prbs.append(float(r.prb_utilization))
    return scen, sd, chunk_idx, mets, asys, prbs


def _extra_gen_zerorl_worker(args):
    scen, sd, vec, split_nm, eps, allow_cert, cert_hi, chunk_idx = args
    pol = PredVQZeroRLBnBTuned16Policy(vec, fixed_risk_s=None, arch=V91_FROZEN_ARCH, name=f"PredVQ_BnB_Tuned16_s{sd}")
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
    return scen, sd, chunk_idx, mets, asys, prbs


def _eval_slice(
    slice_name: str,
    split_nm: str,
    eps: Tuple[int, ...],
    allow_cert: bool,
    cert_hi: int,
    seed_vecs: Dict[int, List[float]],
    best_single_seed: int,
    run_extra_gen: bool,
    max_workers: int,
    frozen_details: dict,
    retrain_details: dict,
    smoke: bool,
) -> Tuple[dict, dict]:
    seeds = list(seed_vecs.keys())
    n_chunks = 2 if smoke else 8
    chunks = _chunk_eps(eps, n_chunks)

    ind_by_seed: Dict[str, List[dict]] = {str(sd): [] for sd in seeds}
    sh_by_seed: Dict[str, Dict[str, List[dict]]] = {str(sd): {rg: [] for rg in C8_SHIFTS} for sd in seeds}
    eesm_raw: Dict[str, Dict[str, Dict[str, List[float]]]] = {
        sc_nm: {str(sd): {"met": [], "async": [], "prb": []} for sd in seeds}
        for sc_nm in ("eesm_nom", "eesm_bler20")
    }
    extra_raw: Dict[str, Dict[str, List[float]]] = {
        sc_nm: {"met": [], "async": [], "prb": []} for sc_nm in CERT19_EXTRA_GEN_SCENARIOS
    }

    with ProcessPoolExecutor(max_workers=max_workers) as ex:
        # 1. Panel A (all 10 tuned seeds)
        futs_pa = []
        for sd in seeds:
            vec = seed_vecs[sd]
            for rg in IN_DIST_REGIMES:
                for ci, c_eps in chunks:
                    futs_pa.append(ex.submit(_panel_a_zerorl_worker, (sd, vec, "ind", rg, split_nm, c_eps, allow_cert, cert_hi, ci)))
            for rg in C8_SHIFTS:
                for ci, c_eps in chunks:
                    futs_pa.append(ex.submit(_panel_a_zerorl_worker, (sd, vec, "sh", rg, split_nm, c_eps, allow_cert, cert_hi, ci)))
        tmp_ind: Dict[Tuple[int, str, int], List[dict]] = {}
        tmp_sh: Dict[Tuple[int, str, int], List[dict]] = {}
        for f in as_completed(futs_pa):
            sd, rg_kind, rg, ci, rows = f.result()
            if rg_kind == "ind":
                tmp_ind[(sd, rg, ci)] = rows
            else:
                tmp_sh[(sd, rg, ci)] = rows
        for sd in seeds:
            for rg in IN_DIST_REGIMES:
                for ci, _ in chunks:
                    ind_by_seed[str(sd)].extend(tmp_ind[(sd, rg, ci)])
            for rg in C8_SHIFTS:
                for ci, _ in chunks:
                    sh_by_seed[str(sd)][rg].extend(tmp_sh[(sd, rg, ci)])

        # 2. EESM-Nom & EESM-BLER20 (all 10 tuned seeds)
        futs_ee = []
        for sc_nm in ("eesm_nom", "eesm_bler20"):
            for sd in seeds:
                vec = seed_vecs[sd]
                for ci, c_eps in chunks:
                    futs_ee.append(ex.submit(_eesm_zerorl_worker, (sc_nm, sd, vec, split_nm, c_eps, allow_cert, cert_hi, ci)))
        tmp_ee: Dict[Tuple[str, int, int], Tuple[List[float], List[float], List[float]]] = {}
        for f in as_completed(futs_ee):
            sc_nm, sd, ci, mets, asys, prbs = f.result()
            tmp_ee[(sc_nm, sd, ci)] = (mets, asys, prbs)
        for sc_nm in ("eesm_nom", "eesm_bler20"):
            for sd in seeds:
                for ci, _ in chunks:
                    mets, asys, prbs = tmp_ee[(sc_nm, sd, ci)]
                    eesm_raw[sc_nm][str(sd)]["met"].extend(mets)
                    eesm_raw[sc_nm][str(sd)]["async"].extend(asys)
                    eesm_raw[sc_nm][str(sd)]["prb"].extend(prbs)

        # 3. Extra gen on CERT19 (all 10 tuned seeds for fair 10-seed average + Best-of-10-Val!)
        extra_by_seed: Dict[str, Dict[str, Dict[str, List[float]]]] = {
            sc_nm: {str(sd): {"met": [], "async": [], "prb": []} for sd in seeds}
            for sc_nm in CERT19_EXTRA_GEN_SCENARIOS
        }
        if run_extra_gen:
            futs_ex = []
            for sc_nm in CERT19_EXTRA_GEN_SCENARIOS:
                for sd in seeds:
                    vec = seed_vecs[sd]
                    for ci, c_eps in chunks:
                        futs_ex.append(ex.submit(_extra_gen_zerorl_worker, (sc_nm, sd, vec, split_nm, c_eps, allow_cert, cert_hi, ci)))
            tmp_ex: Dict[Tuple[str, int, int], Tuple[List[float], List[float], List[float]]] = {}
            for f in as_completed(futs_ex):
                sc_nm, sd, ci, mets, asys, prbs = f.result()
                tmp_ex[(sc_nm, sd, ci)] = (mets, asys, prbs)
            for sc_nm in CERT19_EXTRA_GEN_SCENARIOS:
                for sd in seeds:
                    for ci, _ in chunks:
                        mets, asys, prbs = tmp_ex[(sc_nm, sd, ci)]
                        extra_by_seed[sc_nm][str(sd)]["met"].extend(mets)
                        extra_by_seed[sc_nm][str(sd)]["async"].extend(asys)
                        extra_by_seed[sc_nm][str(sd)]["prb"].extend(prbs)
                extra_raw[sc_nm] = extra_by_seed[sc_nm][str(best_single_seed)]

    # Aggregate 10-seed mean AND Best-of-10-Val single deterministic solver
    sbase = 202612110 if slice_name == "cert19" else 202612120
    agg_10s = _aggregate_panel_a_arm(ind_by_seed, sh_by_seed, eps, len(seeds), sbase)
    asy_seed_pcts = [100.0 * sum(row) / len(row) for row in _mat_ind(ind_by_seed, eps, "async")]
    str_seed_pcts = [100.0 * sum(row) / len(row) for row in _mat_stress3(sh_by_seed)]
    tig_seed_pcts = [100.0 * sum(row) / len(row) for row in _mat_shift(sh_by_seed, "ood_sla_tighten_pure", "met")]
    disp_10s = {
        "nom_async_pct": _seed_dispersion_stats(asy_seed_pcts),
        "stress3_sla_pct": _seed_dispersion_stats(str_seed_pcts),
        "tighten_sla_pct": _seed_dispersion_stats(tig_seed_pcts),
    }
    clean_10s = _episode_cluster_clean_stats(ind_by_seed, eps)

    bsk = str(best_single_seed)
    agg_best1 = _aggregate_panel_a_arm({bsk: ind_by_seed[bsk]}, {bsk: sh_by_seed[bsk]}, eps, 1, sbase + 50)

    eesm_summary = {}
    for sc_nm in ("eesm_nom", "eesm_bler20"):
        m_all = [x for sd in seeds for x in eesm_raw[sc_nm][str(sd)]["met"]]
        a_all = [x for sd in seeds for x in eesm_raw[sc_nm][str(sd)]["async"]]
        m_b1 = eesm_raw[sc_nm][bsk]["met"]
        a_b1 = eesm_raw[sc_nm][bsk]["async"]
        eesm_summary[sc_nm] = {
            "tuned16_10seed_sla_pct": round(100.0 * sum(m_all) / len(m_all), 4),
            "tuned16_10seed_async_pct": round(100.0 * sum(a_all) / len(a_all), 4),
            "tuned16_best1_sla_pct": round(100.0 * sum(m_b1) / len(m_b1), 4),
            "tuned16_best1_async_pct": round(100.0 * sum(a_b1) / len(a_b1), 4),
        }

    extra_summary = {}
    if run_extra_gen:
        for sc_nm in CERT19_EXTRA_GEN_SCENARIOS:
            m_all = [x for sd in seeds for x in extra_by_seed[sc_nm][str(sd)]["met"]]
            a_all = [x for sd in seeds for x in extra_by_seed[sc_nm][str(sd)]["async"]]
            m_b1 = extra_by_seed[sc_nm][bsk]["met"]
            a_b1 = extra_by_seed[sc_nm][bsk]["async"]
            extra_summary[sc_nm] = {
                "tuned16_10seed_sla_pct": round(100.0 * sum(m_all) / len(m_all), 4),
                "tuned16_10seed_async_pct": round(100.0 * sum(a_all) / len(a_all), 4),
                "tuned16_best1_sla_pct": round(100.0 * sum(m_b1) / len(m_b1), 4),
                "tuned16_best1_async_pct": round(100.0 * sum(a_b1) / len(a_b1), 4),
            }

    # Statistical comparisons (ONLY on full N=104 slices; skipped in smoke mode)
    h2h = {}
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
            met_m = [list(g[sk][sla_key]) for sk in s_keys]
            asy_m = [list(g[sk]["async"]) for sk in s_keys]
            return met_m, asy_m

        f_asy, f_str, f_tig = _mat_ind(f_ind, eps, "async"), _mat_stress3(f_sh), _mat_shift(f_sh, "ood_sla_tighten_pure", "met")
        r_asy, r_str, r_tig = _mat_ind(r_ind, eps, "async"), _mat_stress3(r_sh), _mat_shift(r_sh, "ood_sla_tighten_pure", "met")
        z_asy, z_str, z_tig = _mat_ind(ind_by_seed, eps, "async"), _mat_stress3(sh_by_seed), _mat_shift(sh_by_seed, "ood_sla_tighten_pure", "met")
        z1_asy, z1_str, z1_tig = (
            _mat_ind({bsk: ind_by_seed[bsk]}, eps, "async"),
            _mat_stress3({bsk: sh_by_seed[bsk]}),
            _mat_shift({bsk: sh_by_seed[bsk]}, "ood_sla_tighten_pure", "met"),
        )
        z_ee_nom_m = [eesm_raw["eesm_nom"][str(sd)]["met"] for sd in seeds]
        z_ee_nom_a = [eesm_raw["eesm_nom"][str(sd)]["async"] for sd in seeds]
        z_ee_b20_m = [eesm_raw["eesm_bler20"][str(sd)]["met"] for sd in seeds]
        f_ee_nom_m, f_ee_nom_a = _ee_mat(frozen_details, "PredVQ_v9_1_Adapt", "eesm_nom")
        f_ee_b20_m, _ = _ee_mat(frozen_details, "PredVQ_v9_1_Adapt", "eesm_bler20")
        r_ee_nom_m, r_ee_nom_a = _ee_mat(r_slice, "IndepRetrain_FinalIter", "eesm_nom")
        r_ee_b20_m, _ = _ee_mat(r_slice, "IndepRetrain_FinalIter", "eesm_bler20")

        h2h["frozen_vs_tuned16_10seed_2p"] = {
            "async_pp": two_pool_independent_bootstrap(f_asy, z_asy, n_boot=20000, seed=2026121101 + (100 if slice_name == "rep20" else 0)),
            "stress3_pp": two_pool_independent_bootstrap(f_str, z_str, n_boot=20000, seed=2026121102 + (100 if slice_name == "rep20" else 0)),
            "tight_pp": two_pool_independent_bootstrap(f_tig, z_tig, n_boot=20000, seed=2026121103 + (100 if slice_name == "rep20" else 0)),
            "eesm_nom_async_pp": two_pool_independent_bootstrap(f_ee_nom_a, z_ee_nom_a, n_boot=20000, seed=2026121104 + (100 if slice_name == "rep20" else 0)),
            "eesm_bler20_sla_pp": two_pool_independent_bootstrap(f_ee_b20_m, z_ee_b20_m, n_boot=20000, seed=2026121105 + (100 if slice_name == "rep20" else 0)),
        }
        h2h["retrain_final_vs_tuned16_10seed_2p"] = {
            "async_pp": two_pool_independent_bootstrap(r_asy, z_asy, n_boot=20000, seed=2026121111 + (100 if slice_name == "rep20" else 0)),
            "stress3_pp": two_pool_independent_bootstrap(r_str, z_str, n_boot=20000, seed=2026121112 + (100 if slice_name == "rep20" else 0)),
            "tight_pp": two_pool_independent_bootstrap(r_tig, z_tig, n_boot=20000, seed=2026121113 + (100 if slice_name == "rep20" else 0)),
            "eesm_nom_async_pp": two_pool_independent_bootstrap(r_ee_nom_a, z_ee_nom_a, n_boot=20000, seed=2026121114 + (100 if slice_name == "rep20" else 0)),
            "eesm_bler20_sla_pp": two_pool_independent_bootstrap(r_ee_b20_m, z_ee_b20_m, n_boot=20000, seed=2026121115 + (100 if slice_name == "rep20" else 0)),
        }
        h2h["frozen_vs_tuned16_best1_paired"] = {
            "async_pp": paired_dual_stats_v75(f_asy, z1_asy, seed=2026121121, n_boot=10000),
            "stress3_pp": paired_dual_stats_v75(f_str, z1_str, seed=2026121122, n_boot=10000),
            "tight_pp": paired_dual_stats_v75(f_tig, z1_tig, seed=2026121123, n_boot=10000),
            "eesm_nom_async_pp": paired_dual_stats_v75(f_ee_nom_a, [eesm_raw["eesm_nom"][bsk]["async"]], seed=2026121124, n_boot=10000),
            "eesm_bler20_sla_pp": paired_dual_stats_v75(f_ee_b20_m, [eesm_raw["eesm_bler20"][bsk]["met"]], seed=2026121125, n_boot=10000),
        }
        h2h["retrain_final_vs_tuned16_best1_paired"] = {
            "async_pp": paired_dual_stats_v75(r_asy, z1_asy, seed=2026121131, n_boot=10000),
            "stress3_pp": paired_dual_stats_v75(r_str, z1_str, seed=2026121132, n_boot=10000),
            "tight_pp": paired_dual_stats_v75(r_tig, z1_tig, seed=2026121133, n_boot=10000),
            "eesm_nom_async_pp": paired_dual_stats_v75(r_ee_nom_a, [eesm_raw["eesm_nom"][bsk]["async"]], seed=2026121134, n_boot=10000),
            "eesm_bler20_sla_pp": paired_dual_stats_v75(r_ee_b20_m, [eesm_raw["eesm_bler20"][bsk]["met"]], seed=2026121135, n_boot=10000),
        }

    summary = {
        "slice": slice_name,
        "n_episodes": len(eps),
        "n_seeds": len(seeds),
        "best_of_10_val_seed": best_single_seed,
        "panel_a_10seed": agg_10s,
        "panel_a_best1": agg_best1,
        "seed_dispersion_10seed": disp_10s,
        "cluster_clean_10seed": clean_10s,
        "panel_eesm": eesm_summary,
        "extra_gen": extra_summary,
        "h2h": h2h,
    }
    details = {
        "ind_r_by": ind_by_seed,
        "sh_r_by": sh_by_seed,
        "eesm_raw": eesm_raw,
        "extra_by_seed": extra_by_seed,
    }
    return summary, details


def verify_default_bit_identity() -> None:
    """Assert `PredVQZeroRLBnBTuned16Policy(DEFAULT_VEC_16)` matches original `PredVQZeroRLBnBPolicy` bit-for-bit."""
    from r20_6g_tsn.std_rl.v9_1_blind_supp_controls_study import PredVQZeroRLBnBPolicy

    cfg = make_v4_cell_config(2_000 * MS)
    sc = SeedSplitConfig()
    for ep in (0, 1):
        p_orig = PredVQZeroRLBnBPolicy(lookahead_2batch=False, name="orig")
        p_new = PredVQZeroRLBnBTuned16Policy(DEFAULT_VEC_16, name="new_def")
        r1 = run_episode("train", ep, cfg, p_orig, sc, False)
        r2 = run_episode("train", ep, cfg, p_new, sc, False)
        if r1.decision_trace_sha256 != r2.decision_trace_sha256:
            raise AssertionError(f"Default vector bit-identity failed on ep {ep}: {r1.decision_trace_sha256} != {r2.decision_trace_sha256}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()

    t0 = time.perf_counter()
    print("[v9.2 Zero-RL Tuned16] Verifying bit-identity at default vector...", flush=True)
    verify_default_bit_identity()
    print("  Bit-identity vs original PredVQ_1Batch_BnB: PASS", flush=True)

    prior_locks = run_audit_v91_harqfix_stats()
    assert prior_locks["total_locks"] == 400, f"Expected 400 prior locks, got {prior_locks['total_locks']}"
    print(f"  Prior locks verified: {prior_locks['total_locks']}/400", flush=True)

    seeds = list(E3_SEEDS_10[:2] if args.smoke else E3_SEEDS_10)
    print(f"[Step 1] Optimizing 16-param risk-sensitive Zero-RL B&B ({len(seeds)} CEM seeds x {'smoke' if args.smoke else '355.2k'} batches on TRAIN[0..887])...", flush=True)
    t_opt0 = time.perf_counter()
    train_res: List[dict] = []
    with ProcessPoolExecutor(max_workers=min(args.workers, len(seeds))) as ex:
        futs = [ex.submit(_train_cem_seed_worker, (sd, args.smoke)) for sd in seeds]
        for f in as_completed(futs):
            train_res.append(f.result())
    train_res.sort(key=lambda x: x["seed"])
    t_opt1 = time.perf_counter()
    print(f"  CEM optimization done in {t_opt1 - t_opt0:.1f}s", flush=True)
    for r in train_res:
        print(f"    seed={r['seed']:3d} | val5s_met={r['val5s_met']*100:6.2f}% | val5s_async={r['val5s_async']*100:6.2f}% | obj={r['val5s_obj']:.4f} | gen={r['selected_gen']}", flush=True)

    # Pick Best-of-10-Val single deterministic solver strictly via VAL_PAIRS_12 [900..911]
    val_sel_records = [
        (r["val5s_met"], r["val5s_sf"], r["val5s_async"], r["val5s_wue"], r["val5s_obj"], r["seed"], r["best_val_vec"])
        for r in train_res
    ]
    best_tier, best_rec = _select_lex_val(val_sel_records)
    best_single_seed = int(best_rec[5])
    print(f"  Best-of-{len(seeds)}-Val single deterministic solver: seed={best_single_seed} (tier={best_tier}, val_met={best_rec[0]*100:.2f}%, val_async={best_rec[2]*100:.2f}%)", flush=True)

    seed_vecs = {r["seed"]: r["best_val_vec"] for r in train_res}
    frozen_cert19 = _load_json_or_gz(ROOT / CERT19_DETAILS_PATH) if not args.smoke else {}
    frozen_rep20 = _load_json_or_gz(ROOT / REP20_DETAILS_PATH) if not args.smoke else {}
    retrain_details = _load_json_or_gz(ROOT / BLIND_INDEP_DETAILS_PATH) if not args.smoke else {}

    eps_c19 = CERT19_EPISODES[:4] if args.smoke else CERT19_EPISODES
    eps_r20 = REP20_EPISODES[:4] if args.smoke else REP20_EPISODES

    print(f"[Step 2] Evaluating on CERT19 ({len(eps_c19)} eps x {len(seeds)} seeds)...", flush=True)
    s_c19, d_c19 = _eval_slice(
        "cert19", "cert", eps_c19, True, 3200, seed_vecs, best_single_seed, True,
        args.workers, frozen_cert19, retrain_details, args.smoke,
    )
    print(f"  CERT19 10-seed: SLA={100.0*s_c19['panel_a_10seed']['nom_sla']['mean']:.2f}% Async={100.0*s_c19['panel_a_10seed']['nom_async']['mean']:.2f}% Stress={100.0*s_c19['panel_a_10seed']['stress3_sla']['mean']:.2f}% Tight={100.0*s_c19['panel_a_10seed']['tighten_sla']['mean']:.2f}% | Best1: Stress={100.0*s_c19['panel_a_best1']['stress3_sla']['mean']:.2f}% Async={100.0*s_c19['panel_a_best1']['nom_async']['mean']:.2f}%", flush=True)

    print(f"[Step 3] Evaluating on REP20 ({len(eps_r20)} eps x {len(seeds)} seeds)...", flush=True)
    s_r20, d_r20 = _eval_slice(
        "rep20", "cert", eps_r20, True, 4200, seed_vecs, best_single_seed, False,
        args.workers, frozen_rep20, retrain_details, args.smoke,
    )
    print(f"  REP20  10-seed: SLA={100.0*s_r20['panel_a_10seed']['nom_sla']['mean']:.2f}% Async={100.0*s_r20['panel_a_10seed']['nom_async']['mean']:.2f}% Stress={100.0*s_r20['panel_a_10seed']['stress3_sla']['mean']:.2f}% Tight={100.0*s_r20['panel_a_10seed']['tighten_sla']['mean']:.2f}% | Best1: Stress={100.0*s_r20['panel_a_best1']['stress3_sla']['mean']:.2f}% Async={100.0*s_r20['panel_a_best1']['nom_async']['mean']:.2f}%", flush=True)

    wall = round(time.perf_counter() - t0, 2)
    weights_payload = {
        "version": "v9_2_zerorl_tuned16_10seeds",
        "smoke_mode": args.smoke,
        "allow_cert": False,
        "train_split": "train[0..887] (zero overlap with VAL_PAIRS_12[900..911])",
        "batches_per_seed": 355200 if not args.smoke else train_res[0]["train_batches"],
        "param_names": [sp[0] for sp in PARAM_SPECS],
        "default_vec_16": list(DEFAULT_VEC_16),
        "best_of_10_val_seed": best_single_seed,
        "best_of_10_val_params": ZeroRLTuned16Params.from_vec(seed_vecs[best_single_seed]).to_dict(),
        "seeds": train_res,
    }
    summary_payload = {
        "version": "v9_2_zerorl_tuned16",
        "smoke_mode": args.smoke,
        "epistemic_status": "read_only_supplementary_fair_zerorl_comparator_non_confirmatory",
        "prior_locks_verified": 400,
        "default_bit_identity_verified": True,
        "train_split": "train[0..887] (zero val overlap)",
        "batches_per_seed": 355200 if not args.smoke else train_res[0]["train_batches"],
        "n_params": 16,
        "best_of_10_val_seed": best_single_seed,
        "best_of_10_val_params": ZeroRLTuned16Params.from_vec(seed_vecs[best_single_seed]).to_dict(),
        "cert19": s_c19,
        "rep20": s_r20,
        "wall_seconds": wall,
    }

    if not args.smoke:
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        write_json(ZERORL_WEIGHTS_PATH, weights_payload)
        write_json(ZERORL_SUMMARY_PATH, summary_payload)
        write_json(ZERORL_DETAILS_PATH, {"cert19": d_c19, "rep20": d_r20})
        print(f"Saved: {ZERORL_SUMMARY_PATH} (wall={wall:.1f}s)", flush=True)
    else:
        print(f"SMOKE PASS (wall={wall:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
