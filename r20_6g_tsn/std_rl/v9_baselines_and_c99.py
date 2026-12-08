r"""v9 Equal-Pool Baselines (`LinearIdxV9_46p`, `HardPLC+PredVQ-v9`, `ShieldedPredVQ-v9`), ISO C99 Kernel, & C++17 Wrapper.

Zero modifications to any of the `326/326` frozen SHA-256 locked files (`v4..v8`).
"""
from __future__ import annotations

import ctypes
from dataclasses import replace
import json
import math
from pathlib import Path
import platform
import random
import subprocess
import time
from typing import Dict, List, Optional, Sequence, Tuple

from r20_6g_tsn.hetero_vq.config import CellConfig, MS, PERIOD_NS, SeedSplitConfig, make_v4_cell_config
from r20_6g_tsn.hetero_vq.env import GrantSpec, run_episode
from r20_6g_tsn.hetero_vq.feasibility_v4 import build_v4_drift_surge_episode
from r20_6g_tsn.hetero_vq.hlg_lex_cbf_v4 import lex_cbf_tier_for_budget
from r20_6g_tsn.hetero_vq.oarc_v3_clean_v4 import ExactFreedmanCausalCalibrator, OARCv3Config
from r20_6g_tsn.hetero_vq.physics import InFCorrelatedChannel, keyed_normal
from r20_6g_tsn.hetero_vq.sci_extensions_v4 import _softplus, order_slot_grants_general
from r20_6g_tsn.hetero_vq.stage_e3_1_v4 import StrictPrimalDualConfig, _strict_primal_score
from r20_6g_tsn.hetero_vq.stage_e3_7_v4 import E3_7_U1_DISCOUNT
from r20_6g_tsn.hetero_vq.vq_ledger import HeteroVQLedger
from r20_6g_tsn.std_rl.oarc_v45_crosslayer import CrossLayerCausalFrontendV45
from r20_6g_tsn.std_rl.safe_rl_algos import VAL_PAIRS_12, _select_lex_val
from r20_6g_tsn.std_rl.v6_1_core_refinement import OARC_V61_ADAPT_BASE_CFG
from r20_6g_tsn.std_rl.v7_oarc_v5_core import CausalSeparatedSINRChannel, OARCv5DualAdaptiveCalibrator
from r20_6g_tsn.std_rl.v8_predvq_core import ParametricTimingModel
from r20_6g_tsn.std_rl.v9_predvq_core import (
    CausalPerUeRiskTrackerV9,
    PredVQv9CausalPolicy,
    V9ArchConfig,
    V9_INPUT_DIM,
    V9_NUM_PARAMS,
    backlog_tightness_weight,
    compute_predvq_v9_terms,
    extract_v9_causal_features,
    randomize_training_contracts,
    v9_actor_forward_ue,
)

# ---------------------------------------------------------------------------
# 1. Equal-Feature, Equal-Pool `46`-Param Linear RL Baseline (`LinearIdxV9_46p`)
# ---------------------------------------------------------------------------

LIN_V9_PRB_OFF: int = 2 * (V9_INPUT_DIM + 1)      # 44
LIN_V9_VQ_OFF: int = 2 * (V9_INPUT_DIM + 1) + 1   # 45
LIN_V9_DIM: int = 2 * (V9_INPUT_DIM + 1) + 2      # 46


def linear_v9_forward_ue(w: Sequence[float], feat: Sequence[float]) -> Tuple[float, float]:
    s0 = w[V9_INPUT_DIM]
    off1 = V9_INPUT_DIM + 1
    s1 = w[off1 + V9_INPUT_DIM]
    for i in range(V9_INPUT_DIM):
        fi = feat[i]
        s0 += w[i] * fi
        s1 += w[off1 + i] * fi
    return s0, s1


class LinearIdxV9Policy:
    """`46`-parameter Linear Priority Index sharing the exact `21`-dim `v9` features, `PredVQ v9`, & risk tracker."""

    def __init__(
        self,
        weights: Sequence[float],
        name: str = "linear_idx_v9",
        fixed_risk_s: Optional[float] = None,
        arch: V9ArchConfig = V9ArchConfig(),
        oarc_cfg: OARCv3Config = OARC_V61_ADAPT_BASE_CFG,
    ):
        if len(weights) != LIN_V9_DIM:
            raise ValueError(f"Expected {LIN_V9_DIM} weights, got {len(weights)}")
        self.weights: Tuple[float, ...] = tuple(float(x) for x in weights)
        self.name = name
        self.fixed_risk_s = float(fixed_risk_s) if fixed_risk_s is not None else None
        self.arch = arch
        self.base_oarc_cfg = oarc_cfg
        self.v_max = float(oarc_cfg.v_max)
        self.prb_weight = 0.08 * _softplus(max(-10.0, min(10.0, self.weights[LIN_V9_PRB_OFF])))
        self.vq_drift_weight = _softplus(max(-10.0, min(10.0, self.weights[LIN_V9_VQ_OFF])))
        self._tmodel: Optional[ParametricTimingModel] = None
        self.calibrator = ExactFreedmanCausalCalibrator(oarc_cfg)
        self.risk_tracker = CausalPerUeRiskTrackerV9(arch)
        self.frontend = CrossLayerCausalFrontendV45(enable_tscai_track=True, enable_pure_dyn_la=True, enable_la_vq_term=True)

    def reset(self, cfg: CellConfig) -> None:
        self._tmodel = ParametricTimingModel.from_cell_config(cfg)
        param_ocfg = replace(self.base_oarc_cfg, fb_rtt_thresh_ms=self._tmodel.fb_rtt_anom_ms, enable_pred_cbf=False, r_min=-1)
        self.calibrator = ExactFreedmanCausalCalibrator(param_ocfg)
        self.calibrator.reset(cfg)
        self.risk_tracker.reset(cfg)
        self.frontend.reset(cfg)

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

            next_tscai = self._count_next_tscai(cut_ns, ledger, cfg)
            n_elig = len(elig)
            max_prot_debt = max(
                (q_rc[j] * backlog_tightness_weight(ledger.ues[j].spec.sla_target_timely, self.arch)
                 for j in range(cfg.num_ues) if ledger.ues[j].spec.is_protected_sla),
                default=0.0,
            )
            ue_info: Dict[int, tuple] = {}
            fresh_flags: Dict[int, bool] = {}
            for u in elig:
                st = ledger.ues[u]
                feat, (n_u0, pi_u0, n_u1, pi_u1, pi_skip) = extract_v9_causal_features(
                    u=u, elig_count=n_elig, next_tscai_count=next_tscai,
                    max_prot_debt=max_prot_debt, q_u=q_rc[u], b_hat=b_hat, risk_s_u=risk_vec[u],
                    tmodel=self._tmodel, batch=batch, cut_ns=cut_ns, ledger=ledger, channel=channel, cfg=cfg,
                    arch=self.arch, use_vq=True,
                )
                dl0, dl1 = linear_v9_forward_ue(self.weights, feat)
                est_b, _ = st.estimate()
                m_now = channel.public_mcs(u, batch)
                rem_ms = st.estimated_remaining_ns(cut_ns) / float(MS)
                is_fresh = self.frontend.is_fresh_tscai(u, rem_ms, ledger)
                fresh_flags[u] = is_fresh
                drift_act = self.frontend.drift_slot_action(u, is_fresh)
                ue_info[u] = (dl0, dl1, est_b, m_now, rem_ms, n_u0, pi_u0, n_u1, pi_u1, pi_skip, drift_act, risk_vec[u])

            chosen: List[Tuple[int, int, int]] = []
            used: set[int] = set()
            free = [cfg.channel.prbs_per_slot, cfg.channel.prbs_per_slot]
            cnt = [0, 0]
            inv_vt = 1.0 / v_t
            inv_prb = 1.0 / float(cfg.channel.prbs_per_slot)

            for _ in range(cfg.channel.max_grants_per_batch):
                best_sc = 0.0
                best_pick = None
                for pos in (0, 1):
                    if cnt[pos] >= cfg.channel.max_grants_per_slot or free[pos] <= 0:
                        continue
                    for u in elig:
                        if u in used:
                            continue
                        dl0, dl1, est_b, m_now, rem_ms, n_u0, pi_u0, n_u1, pi_u1, pi_skip, drift_act, s_u = ue_info[u]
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
                        dl_u = max(dl0, dl1) if (drift_act == 1 and pos == 1) else (dl0 if pos == 0 else dl1)
                        base_u = (self.v_max * math.tanh(dl_u / self.v_max)) if (st.spec.is_protected_sla and dl_u >= 0.0) else (v_t * math.tanh(dl_u * inv_vt))
                        q_term = 0.0
                        if st.spec.is_periodic and st.spec.is_protected_sla and n_u0 > 0:
                            cap_full = channel.width_table(m_now)[cfg.channel.prbs_per_slot]
                            if cap_b < est_b and cap_full >= est_b:
                                cap_bar = channel.width_table(channel.public_mean_mcs(u))[cfg.channel.prbs_per_slot]
                                n_p, pi_p = self._tmodel.slot_attempts_and_miss_prob(
                                    est_b, rem_ms, cap_b, cap_full, cap_bar, st.retry_debt_bytes > 0,
                                    b_hat, cfg.channel.bler_retx_factor, 0 if is_prim else 1,
                                )
                            else:
                                n_p, pi_p = (n_u0, pi_u0) if is_prim else (n_u1, pi_u1)
                            q0_e, q1_e = compute_predvq_v9_terms(
                                is_protected=True, sla_target=st.spec.sla_target_timely, q_settled=q_rc[u],
                                n_att_u0=(n_p if is_prim else n_u0), pi_u0=(pi_p if is_prim else pi_u0),
                                n_att_u1=(n_p if not is_prim else n_u1), pi_u1=(pi_p if not is_prim else pi_u1),
                                pi_skip=pi_skip, finishes_u0=(fin if is_prim else (cap_full >= est_b)), finishes_u1=fin,
                                risk_s=s_u, arch=self.arch,
                            )
                            q_term = self.vq_drift_weight * (q0_e if is_prim else q1_e)
                        sc = base_u * (0.35 + 0.65 * frac) - self.prb_weight * (w * inv_prb) + q_term
                        if sc > best_sc:
                            best_sc = sc
                            best_pick = (u, pos, w, cap_b)
                if best_pick is None:
                    break
                u, pos, w, cap_b = best_pick
                chosen.append((u, pos, cap_b))
                used.add(u)
                cnt[pos] += 1
                free[pos] -= w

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


def train_linear_v9_cem_seed(
    seed: int,
    arch: V9ArchConfig = V9ArchConfig(),
    smoke: bool = False,
) -> Tuple[List[float], dict]:
    """Train 1 seed of `46`-param `LinearIdxV9Policy` via budget-matched Primal-Dual CEM-ES on exact `v9` pool."""
    pcfg = StrictPrimalDualConfig()
    sc = SeedSplitConfig()
    dim = LIN_V9_DIM
    ns = f"v9_lin46_cem_s{seed}"
    t_base = make_v4_cell_config(pcfg.train_episode_ms * MS)
    val_cfg = make_v4_cell_config((2_000 if smoke else pcfg.val_episode_ms) * MS)
    rng = random.Random(20261207 + 6131 * seed)

    mean = [0.08 * keyed_normal(ns, 0, "init", d) for d in range(dim)]
    mean[V9_INPUT_DIM] = 0.30
    mean[2 * V9_INPUT_DIM + 1] = 0.15
    mean[LIN_V9_PRB_OFF] = 0.0
    mean[LIN_V9_VQ_OFF] = 1.55
    sigma = [pcfg.init_sigma] * dim
    lam_sla, lam_met = pcfg.lambda_init, pcfg.lam_met_init

    n_gens = 2 if smoke else 28
    pop_sz = 6 if smoke else 16
    n_elite = max(2, int(round(pop_sz * pcfg.elite_frac)))
    half_pop = pop_sz // 2
    val_gens = {0, 1} if smoke else {8, 12, 16, 20, 23, 25, 27}
    val_records: List[Tuple[float, float, float, float, float, int, List[float]]] = []
    risk_grid = arch.train_risk_grid if arch.use_consistent_predvq_train else (0.0,)

    for gen in range(n_gens):
        ep0, ep1 = (gen * 2) % 900, (gen * 2 + 1) % 900
        rg0 = "nominal_inf" if (gen % 3 != 2) else "harsh_clutter_inf"
        rg1 = "harsh_clutter_inf" if (gen % 2 == 0) else "drift_surge_inf"
        c0 = randomize_training_contracts(t_base, rng, arch) if (arch.enable_contract_rand and rng.random() < arch.contract_rand_prob) else t_base
        c1 = randomize_training_contracts(t_base, rng, arch) if (arch.enable_contract_rand and rng.random() < arch.contract_rand_prob) else t_base
        rs0 = risk_grid[(gen * 2) % len(risk_grid)]
        rs1 = risk_grid[(gen * 2 + 1) % len(risk_grid)]

        cands: List[List[float]] = []
        for p_idx in range(half_pop):
            eps_vec = [keyed_normal(ns, gen + 1, p_idx, d) for d in range(dim)]
            cands.append([mean[d] + sigma[d] * eps_vec[d] for d in range(dim)])
            cands.append([mean[d] - sigma[d] * eps_vec[d] for d in range(dim)])

        scored = []
        for cand in cands:
            objs, sfs, misses, asys = [], [], [], []
            for ep_id, rg, ep_c, rs_i in ((ep0, rg0, c0, rs0), (ep1, rg1, c1, rs1)):
                pol = LinearIdxV9Policy(cand, "cand_lin_v9", fixed_risk_s=rs_i, arch=arch)
                cm, cc, so = None, None, (-2.0 if rg == "harsh_clutter_inf" else 0.0)
                if rg == "drift_surge_inf":
                    cm, cc = build_v4_drift_surge_episode("train", ep_id, ep_c)
                r = run_episode("train", ep_id, ep_c, pol, sc, False, sinr_offset_db=so, custom_messages=cm, custom_channel=cc)
                objs.append(_strict_primal_score(r, lam_sla, lam_met, pcfg))
                sfs.append(r.sla_shortfall_sum)
                misses.append(0.0 if r.all_protected_slas_met else 1.0)
                asys.append(r.class_timely_rate["async_event"])
            scored.append((sum(objs) / 2.0, sum(sfs) / 2.0, sum(misses) / 2.0, sum(asys) / 2.0, cand))

        scored.sort(key=lambda x: -x[0])
        elites = scored[:n_elite]
        new_mean = [sum(e[4][d] for e in elites) / float(n_elite) for d in range(dim)]
        for d in range(dim):
            var_d = sum((e[4][d] - new_mean[d]) ** 2 for e in elites) / float(n_elite)
            sigma[d] = 0.68 * sigma[d] + 0.32 * max(pcfg.min_sigma, math.sqrt(var_d + 1e-6))
            mean[d] = (1.0 - pcfg.lr_mean) * mean[d] + pcfg.lr_mean * new_mean[d]
        lam_sla = max(pcfg.lambda_min, min(pcfg.lambda_max, lam_sla + pcfg.lambda_lr * (sum(e[1] for e in elites) / n_elite - pcfg.sla_tol)))
        lam_met = max(pcfg.lam_met_min, min(pcfg.lam_met_max, lam_met + pcfg.lam_met_lr * (sum(e[2] for e in elites) / n_elite - pcfg.miss_tol)))

        if gen in val_gens:
            pol_v = LinearIdxV9Policy(mean, "val_lin_v9", fixed_risk_s=0.0, arch=arch)
            mets, sfs_v, asys_v, wues_v = [], [], [], []
            for ep_v, rg_v in VAL_PAIRS_12:
                cm, cc, so = None, None, (-2.0 if rg_v == "harsh_clutter_inf" else 0.0)
                if rg_v == "drift_surge_inf":
                    cm, cc = build_v4_drift_surge_episode("train", ep_v, val_cfg)
                rv = run_episode("train", ep_v, val_cfg, pol_v, sc, False, sinr_offset_db=so, custom_messages=cm, custom_channel=cc)
                mets.append(1.0 if rv.all_protected_slas_met else 0.0)
                sfs_v.append(rv.sla_shortfall_sum)
                asys_v.append(rv.class_timely_rate["async_event"])
                wues_v.append(rv.class_worst_ue_rate["async_event"])
            nv = float(len(mets))
            mm, ms, ma, mw = sum(mets) / nv, sum(sfs_v) / nv, sum(asys_v) / nv, sum(wues_v) / nv
            val_records.append((mm, ms, ma, mw, ma + 0.25 * mw, gen, list(mean)))

    _, best = _select_lex_val(val_records)
    return list(best[6]), {"seed": seed, "best_gen": int(best[5]), "val_sla": float(best[0]), "val_async": float(best[2])}


# ---------------------------------------------------------------------------
# 2. Internal Hybrid (`HardPLC+PredVQ-v9`) & Optional Shielded (`Lex-BBF`) Counterpart
# ---------------------------------------------------------------------------

class HardPLCPredVQHybridV9Policy(PredVQv9CausalPolicy):
    """Hard deterministic `motion_plc -> U0` first, then `PredVQ-RL v9` schedules remaining UEs/slots."""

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

            next_tscai = self._count_next_tscai(cut_ns, ledger, cfg)
            n_elig = len(elig)
            max_prot_debt = max(
                (q_rc[j] * backlog_tightness_weight(ledger.ues[j].spec.sla_target_timely, self.arch)
                 for j in range(cfg.num_ues) if ledger.ues[j].spec.is_protected_sla),
                default=0.0,
            )
            ue_info: Dict[int, tuple] = {}
            fresh_flags: Dict[int, bool] = {}
            for u in elig:
                st = ledger.ues[u]
                feat, (n_u0, pi_u0, n_u1, pi_u1, pi_skip) = extract_v9_causal_features(
                    u=u, elig_count=n_elig, next_tscai_count=next_tscai,
                    max_prot_debt=max_prot_debt, q_u=q_rc[u], b_hat=b_hat, risk_s_u=risk_vec[u],
                    tmodel=self._tmodel, batch=batch, cut_ns=cut_ns, ledger=ledger, channel=channel, cfg=cfg,
                    arch=self.arch, use_vq=True,
                )
                _, (l_u0, l_u1, l_skip) = v9_actor_forward_ue(self.theta, feat)
                est_b, _ = st.estimate()
                m_now = channel.public_mcs(u, batch)
                rem_ms = st.estimated_remaining_ns(cut_ns) / float(MS)
                is_fresh = self.frontend.is_fresh_tscai(u, rem_ms, ledger)
                fresh_flags[u] = is_fresh
                drift_act = self.frontend.drift_slot_action(u, is_fresh)
                ue_info[u] = (l_u0, l_u1, l_skip, est_b, m_now, rem_ms, n_u0, pi_u0, n_u1, pi_u1, pi_skip, drift_act, risk_vec[u])

            chosen: List[Tuple[int, int, int]] = []
            used: set[int] = set()
            free = [cfg.channel.prbs_per_slot, cfg.channel.prbs_per_slot]
            cnt = [0, 0]

            plc_cands = [u for u in elig if ledger.ues[u].spec.name == "motion_plc" and ue_info[u][6] > 0]
            plc_cands.sort(key=lambda u: (-(1 if ledger.ues[u].retry_debt_bytes > 0 else 0), ue_info[u][5], u))
            for u in plc_cands:
                if len(chosen) >= cfg.channel.max_grants_per_batch:
                    break
                _, _, _, est_b, m_now, _, n_u0, _, n_u1, _, _, drift_act, _ = ue_info[u]
                if drift_act == 2:
                    continue
                pref_slots = (1,) if drift_act == 1 else ((0, 1) if n_u1 > 0 else (0,))
                for pos in pref_slots:
                    if cnt[pos] < cfg.channel.max_grants_per_slot and free[pos] > 0:
                        w = channel.min_width_for_bytes(m_now, est_b, free[pos])
                        cap_b = channel.width_table(m_now)[w]
                        if cap_b > 0:
                            chosen.append((u, pos, cap_b))
                            used.add(u)
                            cnt[pos] += 1
                            free[pos] -= w
                            break

            inv_vt = 1.0 / v_t
            inv_prb = 1.0 / float(cfg.channel.prbs_per_slot)
            while len(chosen) < cfg.channel.max_grants_per_batch:
                best_sc = 0.0
                best_pick = None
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
                            q0_e, q1_e = compute_predvq_v9_terms(
                                is_protected=True, sla_target=st.spec.sla_target_timely, q_settled=q_rc[u],
                                n_att_u0=(n_p if is_prim else n_u0), pi_u0=(pi_p if is_prim else pi_u0),
                                n_att_u1=(n_p if not is_prim else n_u1), pi_u1=(pi_p if not is_prim else pi_u1),
                                pi_skip=pi_skip, finishes_u0=(fin if is_prim else (cap_full >= est_b)), finishes_u1=fin,
                                risk_s=s_u, arch=self.arch,
                            )
                            q_term = self.vq_drift_weight * (q0_e if is_prim else q1_e)
                        sc = base_u * (0.35 + 0.65 * frac) - self.prb_weight * (w * inv_prb) + q_term
                        if sc > best_sc:
                            best_sc = sc
                            best_pick = (u, pos, w, cap_b)
                if best_pick is None:
                    break
                u, pos, w, cap_b = best_pick
                chosen.append((u, pos, cap_b))
                used.add(u)
                cnt[pos] += 1
                free[pos] -= w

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
# 3. ISO C99 `v9` Native Kernel Compilation & Bit-Identity Wrapper
# ---------------------------------------------------------------------------

C99_V9_DIR = Path(__file__).resolve().parent / "c_kernel"
C99_V9_SRC = C99_V9_DIR / "predvq_native_kernel_v9.c"
C99_V9_HDR = C99_V9_DIR / "predvq_native_kernel_v9.h"
C99_V9_LIB = C99_V9_DIR / ("predvq_native_kernel_v9.dll" if platform.system() == "Windows" else "libpredvq_native_kernel_v9.so")


class _CV9Ctx(ctypes.Structure):
    _fields_ = [
        ("w1", (ctypes.c_double * 21) * 10),
        ("b1", ctypes.c_double * 10),
        ("w2", (ctypes.c_double * 10) * 3),
        ("b2", ctypes.c_double * 3),
        ("prb_weight", ctypes.c_double),
        ("vq_drift_weight", ctypes.c_double),
        ("v_max", ctypes.c_double),
        ("eta_pred", ctypes.c_double),
        ("pert_coef", ctypes.c_double),
        ("contract_weight_exp", ctypes.c_double),
        ("u1_drift_discount", ctypes.c_double),
        ("period_ms", ctypes.c_double),
        ("deliv_u0_ms", ctypes.c_double),
        ("deliv_u1_ms", ctypes.c_double),
        ("retx_factor", ctypes.c_double),
        ("kappa_u0", ctypes.c_int32),
        ("kappa_u1", ctypes.c_int32),
        ("prbs_per_slot", ctypes.c_int32),
        ("max_grants_slot", ctypes.c_int32),
        ("max_grants_batch", ctypes.c_int32),
        ("mode_code", ctypes.c_int32),
        ("mask_class_identity", ctypes.c_int32),
        ("use_contract_weight", ctypes.c_int32),
        ("split_backlog_pert_weight", ctypes.c_int32),
        ("use_log_f1", ctypes.c_int32),
        ("use_risk_input_feat", ctypes.c_int32),
        ("_pad0", ctypes.c_int32),
    ]


class _CV9UeIn(ctypes.Structure):
    _fields_ = [
        ("ue_id", ctypes.c_int32),
        ("est_b", ctypes.c_int32),
        ("is_per", ctypes.c_int32),
        ("is_prot", ctypes.c_int32),
        ("cls_code", ctypes.c_int32),
        ("m_now", ctypes.c_int32),
        ("m_bar", ctypes.c_int32),
        ("retry_debt_bytes", ctypes.c_int32),
        ("drift_act", ctypes.c_int32),
        ("allowed_bud", ctypes.c_int32),
        ("public_missed", ctypes.c_int32),
        ("nom_ip_b", ctypes.c_int32),
        ("acked_since_empty", ctypes.c_int32),
        ("_pad0", ctypes.c_int32),
        ("rem_ns", ctypes.c_int64),
        ("nom_dl_ns", ctypes.c_int64),
        ("sla_target", ctypes.c_double),
        ("q_rc", ctypes.c_double),
        ("vq_starvation", ctypes.c_double),
        ("risk_s", ctypes.c_double),
    ]


class _CV9GrantOut(ctypes.Structure):
    _fields_ = [
        ("ordered_ue_id", ctypes.c_int32),
        ("ordered_slot_pos", ctypes.c_int32),
        ("raw_ue_id", ctypes.c_int32),
        ("raw_slot_pos", ctypes.c_int32),
        ("raw_cap_bytes", ctypes.c_int32),
    ]


_V9_WTAB_TYPE = (ctypes.c_int32 * 129) * 21
_V9_ELIG_ARR = _CV9UeIn * 64
_V9_OUT_ARR = _CV9GrantOut * 16


def compile_v9_c99_kernel(out_lib: Path = C99_V9_LIB, force: bool = False) -> Path:
    from r20_6g_tsn.std_rl.v7_3_surgical_core import IS_WINDOWS, MINGW_BIN_DIR, MINGW_REL_LINK_PREFIXES, _is_binary_fresh
    import os
    import shutil

    if not force and _is_binary_fresh(out_lib, (C99_V9_SRC, C99_V9_HDR)):
        return out_lib
    root_dir = Path(__file__).resolve().parents[2]
    src_rel = C99_V9_SRC.resolve().relative_to(root_dir).as_posix()
    out_rel = out_lib.resolve().relative_to(root_dir).as_posix() if out_lib.resolve().is_relative_to(root_dir) else out_lib.as_posix()

    if IS_WINDOWS:
        gcc_bin = str(MINGW_BIN_DIR / "gcc.exe")
        b_flags: List[str] = []
        for pref in MINGW_REL_LINK_PREFIXES:
            b_flags.extend(["-B", pref])
        cmd = [
            gcc_bin, "-std=c99", "-O3", "-fno-fast-math", "-ffp-contract=off",
            "-Wall", "-Wextra", "-Werror", "-shared", "-static-libgcc",
            *b_flags, "-o", out_rel, src_rel, "-lm",
        ]
    else:
        gcc_bin = os.environ.get("CC") or shutil.which("gcc") or "gcc"
        cmd = [
            gcc_bin, "-std=c99", "-O3", "-fno-fast-math", "-ffp-contract=off",
            "-Wall", "-Wextra", "-Werror", "-fPIC", "-shared",
            "-o", out_rel, src_rel, "-lm",
        ]
    r_c = subprocess.run(cmd, cwd=str(root_dir), capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=90)
    if r_c.returncode != 0:
        raise RuntimeError(f"v9 C99 kernel build failed:\nSTDOUT: {r_c.stdout}\nSTDERR: {r_c.stderr}")
    return out_lib


def load_v9_c99_lib(lib_path: Path = C99_V9_LIB) -> ctypes.CDLL:
    if not lib_path.exists():
        compile_v9_c99_kernel(lib_path)
    lib = ctypes.CDLL(str(lib_path))
    lib.predvq_v9_sizeof_ctx.restype = ctypes.c_int32
    lib.predvq_v9_analytical_wcop.argtypes = [ctypes.c_int32, ctypes.c_int32]
    lib.predvq_v9_analytical_wcop.restype = ctypes.c_int32
    lib.predvq_v9_init_ctx.argtypes = [
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.POINTER(_CV9Ctx),
    ]
    lib.predvq_v9_step_256.argtypes = [
        ctypes.POINTER(_CV9Ctx),
        ctypes.POINTER(ctypes.c_int32 * 129),
        ctypes.POINTER(_CV9UeIn),
        ctypes.c_int32, ctypes.c_int32,
        ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.POINTER(_CV9GrantOut),
        ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.predvq_v9_step_256.restype = ctypes.c_int32
    if lib.predvq_v9_sizeof_ctx() != ctypes.sizeof(_CV9Ctx):
        raise AssertionError(f"C99 PredVqV9Ctx size mismatch: C={lib.predvq_v9_sizeof_ctx()} vs py={ctypes.sizeof(_CV9Ctx)}")
    return lib


class PredVQv9NativeC99Policy(PredVQv9CausalPolicy):
    """ISO C99 kernel-backed `PredVQv9CausalPolicy` verifying 100.000% bit-identity and recording `kernel_ns`."""

    def __init__(self, *args, lib_path: Path = C99_V9_LIB, **kwargs):
        self._lib_path = Path(lib_path)
        self.kernel_latencies_ns: List[int] = []
        self._init_c99_buffers()
        super().__init__(*args, **kwargs)

    def _init_c99_buffers(self) -> None:
        self._lib = load_v9_c99_lib(self._lib_path)
        self._c_ctx = _CV9Ctx()
        self._c_wtab = _V9_WTAB_TYPE()
        self._c_elig = _V9_ELIG_ARR()
        self._c_out = _V9_OUT_ARR()
        self._c_ns = ctypes.c_uint64(0)
        self._wtab_key: Optional[Tuple[int, int, int, int, int]] = None

    def __getstate__(self) -> dict:
        state = self.__dict__.copy()
        for k in ("_lib", "_c_ctx", "_c_wtab", "_c_elig", "_c_out", "_c_ns"):
            state.pop(k, None)
        state["_wtab_key"] = None
        return state

    def __setstate__(self, state: dict) -> None:
        self.__dict__.update(state)
        self._init_c99_buffers()

    def reset(self, cfg: CellConfig) -> None:
        super().reset(cfg)
        assert self._tmodel is not None
        self.kernel_latencies_ns.clear()
        c_th = (ctypes.c_double * V9_NUM_PARAMS)(*self.theta)
        mode_c = 0 if self.mode == "pred_vq" else (1 if self.mode == "settled_vq" else 2)
        a = self.arch
        self._lib.predvq_v9_init_ctx(
            c_th, mode_c,
            1 if a.mask_class_identity else 0,
            1 if a.use_contract_weight else 0,
            1 if a.split_backlog_pert_weight else 0,
            1 if a.use_log_f1 else 0,
            1 if a.use_risk_input_feat else 0,
            float(self.v_max), float(a.eta_pred), float(a.pert_coef), float(a.contract_weight_exp),
            float(E3_7_U1_DISCOUNT),
            float(self._tmodel.period_ms), float(self._tmodel.deliv_u0_ms), float(self._tmodel.deliv_u1_ms),
            float(cfg.channel.bler_retx_factor), int(self._tmodel.kappa_u0), int(self._tmodel.kappa_u1),
            int(cfg.channel.prbs_per_slot), int(cfg.channel.max_grants_per_slot), int(cfg.channel.max_grants_per_batch),
            ctypes.byref(self._c_ctx),
        )
        self._wtab_key = None

    def _ensure_wtab(self, channel: InFCorrelatedChannel, cfg: CellConfig) -> None:
        key = (
            cfg.channel.prbs_per_slot,
            cfg.channel.min_mcs,
            cfg.channel.max_mcs,
            int(channel.width_table(3)[cfg.channel.prbs_per_slot]),
            int(channel.width_table(15)[cfg.channel.prbs_per_slot]),
        )
        if self._wtab_key == key:
            return
        for m in range(21):
            wt = channel.width_table(m)
            for p in range(cfg.channel.prbs_per_slot + 1):
                self._c_wtab[m][p] = int(wt[p])
        self._wtab_key = key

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
            self._ensure_wtab(channel, cfg)
            q_rc, v_t, _, b_hat, _ = self.calibrator.observe_and_update(ledger, cfg)
            self.frontend.pre_select_update(batch, cut_ns, ledger, channel, cfg, q_rc, self.calibrator.last_excess_bler)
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

            next_tscai = self._count_next_tscai(cut_ns, ledger, cfg)
            max_prot_debt = 0.0 if not self.use_vq else max(
                (q_rc[j] * backlog_tightness_weight(ledger.ues[j].spec.sla_target_timely, self.arch)
                 for j in range(cfg.num_ues) if ledger.ues[j].spec.is_protected_sla),
                default=0.0,
            )

            fresh_flags: Dict[int, bool] = {}
            n_el = len(elig)
            for i, u in enumerate(elig):
                st = ledger.ues[u]
                est_b, _ = st.estimate()
                rem_ns = st.estimated_remaining_ns(cut_ns)
                rem_ms = rem_ns / float(MS)
                is_fresh = self.frontend.is_fresh_tscai(u, rem_ms, ledger)
                fresh_flags[u] = is_fresh
                drift_act = self.frontend.drift_slot_action(u, is_fresh)
                s_in = self._c_elig[i]
                s_in.ue_id = u
                s_in.est_b = est_b
                s_in.is_per = 1 if st.spec.is_periodic else 0
                s_in.is_prot = 1 if (st.spec.is_periodic and st.spec.is_protected_sla) else 0
                s_in.cls_code = 0 if st.spec.name == "motion_plc" else (1 if st.spec.name == "vision_sensor" else 2)
                s_in.m_now = channel.public_mcs(u, batch)
                s_in.m_bar = channel.public_mean_mcs(u)
                s_in.retry_debt_bytes = st.retry_debt_bytes
                s_in.drift_act = drift_act
                s_in.allowed_bud = self.calibrator._allowed_budget[u]
                s_in.public_missed = st.public_missed_periods
                s_in.nom_ip_b = st.nominal_msg_ip_bytes
                s_in.acked_since_empty = st.acked_bytes_since_empty
                s_in.rem_ns = rem_ns
                s_in.nom_dl_ns = st.nominal_deadline_ns
                s_in.sla_target = st.spec.sla_target_timely
                s_in.q_rc = q_rc[u]
                s_in.vq_starvation = st.vq_starvation
                s_in.risk_s = float(risk_vec[u])

            n_out = self._lib.predvq_v9_step_256(
                ctypes.byref(self._c_ctx),
                self._c_wtab,
                self._c_elig,
                n_el,
                next_tscai,
                float(v_t),
                float(b_hat),
                float(max_prot_debt),
                self._c_out,
                ctypes.byref(self._c_ns),
            )
            self.kernel_latencies_ns.append(int(self._c_ns.value))

            plan: List[GrantSpec] = [(int(self._c_out[k].ordered_ue_id), int(self._c_out[k].ordered_slot_pos)) for k in range(n_out)]
            chosen_full: List[Tuple[int, int, int]] = [
                (int(self._c_out[k].raw_ue_id), int(self._c_out[k].raw_slot_pos), int(self._c_out[k].raw_cap_bytes))
                for k in range(n_out)
            ]

            self.frontend.post_select_commit(batch, cut_ns, chosen_full, fresh_flags, ledger, cfg)
            self.calibrator.commit_observation(plan, ledger)
            self.risk_tracker.commit(plan, ledger, cfg)
            return plan
        finally:
            if is_sep and orig_set is not None:
                channel.set_la_risk_offset = orig_set  # type: ignore[method-assign]


# ---------------------------------------------------------------------------
# 4. Standalone C++17 `v9` Stack Compiler & Runner
# ---------------------------------------------------------------------------

CPP_V9_SRC = C99_V9_DIR / "indep_nr_tsn_stack_sim_v9.cpp"
CPP_V9_EXE = C99_V9_DIR / ("indep_nr_tsn_stack_sim_v9.exe" if platform.system() == "Windows" else "indep_nr_tsn_stack_sim_v9")


def compile_v9_cpp_stack(out_exe: Path = CPP_V9_EXE, force: bool = False) -> Dict[str, str]:
    from r20_6g_tsn.std_rl.v7_3_surgical_core import IS_WINDOWS, MINGW_BIN_DIR, MINGW_REL_LINK_PREFIXES, _is_binary_fresh
    import os
    import shutil

    out_exe.parent.mkdir(parents=True, exist_ok=True)
    if not force and _is_binary_fresh(out_exe, (CPP_V9_SRC,)):
        return {"platform": platform.system(), "cpp17_exe": out_exe.as_posix()}
    root_dir = Path(__file__).resolve().parents[2]
    src_rel = CPP_V9_SRC.resolve().relative_to(root_dir).as_posix()
    out_rel = out_exe.resolve().relative_to(root_dir).as_posix() if out_exe.resolve().is_relative_to(root_dir) else out_exe.as_posix()

    if IS_WINDOWS:
        gpp_bin = str(MINGW_BIN_DIR / "g++.exe")
        b_flags: List[str] = []
        for pref in MINGW_REL_LINK_PREFIXES:
            b_flags.extend(["-B", pref])
        cmd = [
            gpp_bin, "-std=c++17", "-O3", "-fno-fast-math", "-ffp-contract=off",
            "-Wall", "-Wextra", "-Werror", "-static",
            *b_flags, "-o", out_rel, src_rel,
        ]
    else:
        gpp_bin = os.environ.get("CXX") or shutil.which("g++") or "g++"
        cmd = [
            gpp_bin, "-std=c++17", "-O3", "-fno-fast-math", "-ffp-contract=off",
            "-Wall", "-Wextra", "-Werror",
            "-o", out_rel, src_rel, "-lm",
        ]
    r_p = subprocess.run(cmd, cwd=str(root_dir), capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=120)
    if r_p.returncode != 0:
        raise RuntimeError(f"v9 C++17 stack build failed:\nSTDOUT: {r_p.stdout}\nSTDERR: {r_p.stderr}")
    return {"platform": platform.system(), "cpp17_exe": out_rel, "gpp_flags": " ".join(cmd[1:8])}


def run_standalone_cpp17_stack_v9(
    policy_specs: Sequence[dict],
    out_json_path: Path,
    ep_start: int = 1016,
    ep_count: int = 64,
    regime: str = "all",
    sync_episodes_path: Optional[Path] = None,
    exe_path: Path = CPP_V9_EXE,
) -> dict:
    compile_v9_cpp_stack(out_exe=exe_path)
    out_json_path.parent.mkdir(parents=True, exist_ok=True)
    pol_in = out_json_path.with_name(out_json_path.stem + "_policies_in.json")
    pol_in.write_text(json.dumps(list(policy_specs)), encoding="utf-8")
    cmd = [
        str(exe_path.resolve()),
        "--policies", str(pol_in.resolve()),
        "--out", str(out_json_path.resolve()),
        "--ep-start", str(int(ep_start)),
        "--ep-count", str(int(ep_count)),
        "--regime", str(regime),
    ]
    if sync_episodes_path is not None:
        cmd.extend(["--sync-episodes", str(sync_episodes_path.resolve())])
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=1200)
    pol_in.unlink(missing_ok=True)
    if r.returncode != 0:
        raise RuntimeError(f"v9 C++17 simulator failed ({r.returncode}):\nSTDOUT: {r.stdout}\nSTDERR: {r.stderr}")
    return json.loads(out_json_path.read_text(encoding="utf-8"))


def verify_cross_language_grant_parity_v9(
    arm_specs_and_py_policies: Sequence[Tuple[dict, object]],
    tmp_dir: Path,
    arch: V9ArchConfig = V9ArchConfig(),
    split_nm: str = "train",
    ep_id: int = 0,
    n_snapshots: int = 48,
) -> dict:
    """Verify `0` per-batch grant mismatches between Python and `indep_nr_tsn_stack_sim_v9` across all policy families."""
    from r20_6g_tsn.hetero_vq.stage_c8_v4_freeze_v4 import make_pure_sla_tighten_cfg

    compile_v9_cpp_stack()
    sc = SeedSplitConfig()
    base_16 = make_v4_cell_config(episode_duration_ns=3_000 * MS)
    cfg_16_b20 = replace(base_16, channel=replace(base_16.channel, bler_init=0.20, min_mcs=5))
    cfg_16_tight = make_pure_sla_tighten_cfg(base_16)

    snapshots: List[dict] = []
    py_expected: Dict[str, List[List[List[int]]]] = {sp["arm"]: [] for sp, _ in arm_specs_and_py_policies}

    ref_th = [0.05 * math.sin(i + 1) for i in range(V9_NUM_PARAMS)]
    ref_th[254] = 0.0
    ref_th[255] = 1.45

    per_cfg_cap = max(4, n_snapshots // 3)
    for cfg in (base_16, cfg_16_b20, cfg_16_tight):
        ref_pol = PredVQv9CausalPolicy(ref_th, "ref_v9_snap", arch=arch)
        orig_sel = ref_pol.select_grants
        snap_here = 0

        def _probe_sel(b, c_ns, led, ch, c_obj, _orig=orig_sel):
            nonlocal snap_here
            if snap_here < per_cfg_cap and b >= 6 and (b % 9 == 0):
                cal_tmp = OARCv5DualAdaptiveCalibrator(OARC_V61_ADAPT_BASE_CFG, r_stress=5)
                cal_tmp.reset(c_obj)
                q_rc, v_t, r_h, b_hat, l_stress = cal_tmp.observe_and_update(led, c_obj)
                exc_b = cal_tmp.last_excess_bler
                # Synthesize non-trivial per-UE risk_s values matching stress / tightened budgets
                base_s = 1.35 if c_obj.channel.bler_init >= 0.15 else 0.00
                ue_risk_vec = [
                    min(1.50, base_s + (0.75 if (led.ues[u].spec.is_protected_sla and led.ues[u].spec.sla_target_timely >= 0.985) else 0.0))
                    for u in range(c_obj.num_ues)
                ]
                cut_next = c_ns + PERIOD_NS
                nx = 0
                for u in range(c_obj.num_ues):
                    st_u = led.ues[u]
                    if st_u.spec.is_periodic and st_u.phase_anchor_ns is not None and cut_next >= st_u.phase_anchor_ns + 400_000:
                        kc = (cut_next - 400_000 - st_u.phase_anchor_ns) // st_u.spec.period_ns
                        rk = st_u.phase_anchor_ns + kc * st_u.spec.period_ns
                        if 0 <= rk < c_obj.episode_duration_ns and c_ns < rk + 400_000 <= cut_next:
                            nx += 1
                elig_ids = led.eligible_ues(b, set())
                if len(elig_ids) >= 2:
                    max_q_v9 = max(
                        (q_rc[j] * backlog_tightness_weight(led.ues[j].spec.sla_target_timely, arch)
                         for j in range(c_obj.num_ues) if led.ues[j].spec.is_protected_sla),
                        default=0.0,
                    )
                    stride = c_obj.channel.prbs_per_slot + 1
                    wf: List[int] = []
                    for m in range(21):
                        wt = ch.width_table(m)
                        wf.extend(int(wt[p]) for p in range(stride))
                    cls_map = {"motion_plc": 0, "vision_sensor": 1, "async_event": 2}
                    elig_objs: List[dict] = []
                    for u in elig_ids:
                        st = led.ues[u]
                        eb, _ = st.estimate()
                        elig_objs.append({
                            "ue_id": int(u),
                            "cls_code": cls_map[st.spec.name],
                            "is_per": bool(st.spec.is_periodic),
                            "is_prot": bool(st.spec.is_protected_sla),
                            "nom_dl_ns": int(st.nominal_deadline_ns),
                            "nom_ip_b": int(st.nominal_msg_ip_bytes),
                            "sla_target": float(st.spec.sla_target_timely),
                            "est_b": int(eb),
                            "rem_ns": int(st.estimated_remaining_ns(c_ns)),
                            "m_now": int(ch.public_mcs(u, b)),
                            "m_bar": int(ch.public_mean_mcs(u)),
                            "acked_since_empty": int(st.acked_bytes_since_empty),
                            "retry_debt_bytes": int(st.retry_debt_bytes),
                            "pub_comp": int(st.public_completed_periods),
                            "pub_miss": int(st.public_missed_periods),
                            "allowed_bud": int(cal_tmp._allowed_budget[u]),
                            "r_hard": int(r_h[u]),
                            "drift_act": 0,
                            "q_rc": float(q_rc[u]),
                            "q_lyap": float(q_rc[u]),
                            "vq_starvation": float(st.vq_starvation),
                            "ema_rate": 40.0,
                            "risk_s": float(ue_risk_vec[u]),
                        })
                    snapshots.append({
                        "batch": int(b),
                        "num_ues": int(c_obj.num_ues),
                        "prbs_per_slot": int(c_obj.channel.prbs_per_slot),
                        "max_grants_slot": int(c_obj.channel.max_grants_per_slot),
                        "max_grants_batch": int(c_obj.channel.max_grants_per_batch),
                        "min_mcs": int(c_obj.channel.min_mcs),
                        "max_mcs": int(c_obj.channel.max_mcs),
                        "temporal_rho": float(c_obj.channel.temporal_rho),
                        "next_tscai": int(nx),
                        "v_t": float(v_t),
                        "b_hat": float(b_hat),
                        "last_excess_bler": float(exc_b),
                        "risk_s": float(base_s),
                        "max_prot_debt": float(max_q_v9),
                        "link_stress": 1 if l_stress else 0,
                        "wtab_flat": wf,
                        "elig": elig_objs,
                    })

                    for sp, py_pol in arm_specs_and_py_policies:
                        py_pol.reset(c_obj)
                        if hasattr(py_pol, "calibrator"):
                            def _mock_obs(_l, _c, _q=list(q_rc), _vt=v_t, _rh=list(r_h), _bh=b_hat, _ls=l_stress):
                                return list(_q), float(_vt), list(_rh), float(_bh), bool(_ls)
                            py_pol.calibrator.observe_and_update = _mock_obs
                            py_pol.calibrator.last_excess_bler = float(exc_b)
                            py_pol.calibrator._allowed_budget = list(cal_tmp._allowed_budget)
                        if hasattr(py_pol, "frontend"):
                            py_pol.frontend.enable_pure_dyn_la = False
                            py_pol.frontend.drift_state = [0] * c_obj.num_ues
                        if hasattr(py_pol, "risk_tracker"):
                            def _mock_rk(_l, _ch, _fe, _q, _ab, _c, fixed_risk_s=None, _rv=list(ue_risk_vec)):
                                return [float(fixed_risk_s)] * len(_rv) if fixed_risk_s is not None else list(_rv)
                            py_pol.risk_tracker.observe_and_compute_per_ue_risk = _mock_rk
                        if hasattr(py_pol, "cusum_tracker"):
                            py_pol.cusum_tracker.override_risk_s = float(base_s)
                        g_py = py_pol.select_grants(b, c_ns, led, ch, c_obj)
                        py_expected[sp["arm"]].append([[int(u_g), int(p_g)] for u_g, p_g in g_py])
                    snap_here += 1
            return _orig(b, c_ns, led, ch, c_obj)

        ref_pol.select_grants = _probe_sel  # type: ignore[method-assign]
        run_episode(split_nm, ep_id, cfg, ref_pol, sc, allow_cert=False)

    tmp_dir.mkdir(parents=True, exist_ok=True)
    in_p = tmp_dir / "v9_parity_snaps_in.json"
    out_p = tmp_dir / "v9_parity_snaps_out.json"
    in_p.write_text(json.dumps({"policies": [sp for sp, _ in arm_specs_and_py_policies], "snapshots": snapshots}), encoding="utf-8")
    r_v = subprocess.run([str(CPP_V9_EXE.resolve()), "--verify-parity", str(in_p.resolve()), str(out_p.resolve())], capture_output=True, text=True, timeout=120)
    if r_v.returncode != 0:
        raise RuntimeError(f"C++17 v9 --verify-parity failed: {r_v.stderr}")
    cpp_out = json.loads(out_p.read_text(encoding="utf-8"))["decisions"]

    per_arm: Dict[str, dict] = {}
    tot_mis = 0
    for sp, _ in arm_specs_and_py_policies:
        arm = sp["arm"]
        exp_l = py_expected[arm]
        got_l = cpp_out[arm]
        mis = sum(1 for a, b in zip(exp_l, got_l) if a != b)
        tot_mis += mis
        per_arm[arm] = {"n_snapshots": len(exp_l), "mismatches": mis, "exact_match_rate": (len(exp_l) - mis) / float(max(1, len(exp_l)))}
    if tot_mis != 0:
        raise AssertionError(f"Cross-language grant parity mismatch in v9: {per_arm}")
    return {"n_snapshots": len(snapshots), "n_arms_tested": len(per_arm), "total_mismatches": tot_mis, "per_arm": per_arm}
