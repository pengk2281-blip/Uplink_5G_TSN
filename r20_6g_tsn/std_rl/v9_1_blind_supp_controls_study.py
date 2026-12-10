r"""Read-Only Supplementary Blind RL-Necessity, Multi-Batch Lookahead, & Non-Causal Oracle Study (`CERT19` + `REP20`).

Closes four peer-review / red-team evidentiary gaps in a strictly ONE-SHOT, read-only pass on BOTH
frozen 104-episode blind slices (`CERT19 = cert[3000..3103]` and `REP20 = cert[4000..4103]`, `N = 104` each)
with ZERO RL retraining, ZERO new blind slices (`NO CERT21`), and ZERO edits to any of the `392/392` prior
SHA-256 locked files:

  1. **Optimizer-Matched Linear RL on Both Blind Sets (`Linear46_CPPO_BestVal` & `Linear46_CPPO_FinalIter`, 10 seeds)**:
     Reuses the ALREADY-LOCKED 10-seed `Linear46_CPPO` checkpoints (`v9_1_dev64_rl_attrib_10seeds.json`,
     trained strictly on `TRAIN [0..911]` with `allow_cert=False` under the identical CPPO-PID + cross-batch
     survival credit + `355.2k`-batch budget as `PredVQ-RL`), eliminating the CEM-ES vs. CPPO-PID optimizer
     confounder on BOTH blind sets (`Panel A`, `EESM-Nom`, `EESM-BLER20`, plus `CERT19` `mix_plc_heavy`,
     `congested_32ue`, and `unaligned_2hop_tsn`).
  2. **Zero-RL Contract-Only `PredVQ` 1-Batch Combinatorial Solver (`PredVQ_1Batch_BnB`, `0` learned params, `0.00%` override)**:
     Plugs the EXACT `PredVQ` virtual queue (`compute_predvq_v9_terms`), 4-observer per-UE risk `s_u(b)`,
     `unmask_vt_v91`, `ParametricTimingModel`, and shared `CrossLayerCausalFrontendV45` (`CausalTSCAI v2` + `VQ-LA`)
     into a steel-manned exact 1-batch combinatorial Branch-and-Bound solver (`w_vq=24.0, base_prot=4.0`, calibrated
     strictly on `TRAIN [0..15]`, zero blind peeking). Directly tests whether zero-RL `PredVQ + 1-Batch B&B` can
     replace RL (`Panel A`, `EESM-Nom`, `EESM-BLER20`, plus `CERT19` `mix_plc_heavy`, `congested_32ue`, `unaligned_2hop_tsn`).
  3. **Zero-RL Multi-Batch Lookahead Solvers (`PredVQ_2Batch_BnB` & `Causal_3Batch_RHC_LP`, `0` RL weights, `0.00%` override)**:
     - `PredVQ_2Batch_BnB`: 2-batch (4-slot: `U0(b), U1(b), U0(b+1), U1(b+1)`) receding-horizon combinatorial B&B
       powered by the same contract-only `PredVQ` + causal next-batch TSCAI arrivals + AR(1) MCS (`future_disc=0.65,
       g_max_b1=2`, calibrated strictly on `TRAIN [0..15]`).
     - `Causal_3Batch_RHC_LP`: Independent 3-batch (6-slot) receding-horizon LP-relaxation + PRB-rounding solver
       (`ExtRHCLP3StepPolicy`) using ALREADY-LOCKED `TRAIN[0..39]`-tuned params (`v71_ext_rhc_lp_train160_tuned.json`).
  4. **Non-Deployable Non-Causal SLA-Feasible Upper Bound (`NonCausal_SLAFeasible_Oracle_BnB`)**:
     Peeks at exact `actual_mcs` (zero CQI lag) and exact `decode_succeeds` (zero BLER surprise) on stateless
     `IN_DIST_REGIMES` (`nominal_inf`, `harsh_clutter_inf`, `drift_surge_inf`) across BOTH blind sets, quantifying
     how much of the remaining `~24%` nominal Async gap is irreducible causal CQI/BLER + TDD resource limit vs.
     causal scheduling headroom.

Epistemic & cryptographic discipline:
  - `epistemic_status = "read_only_supplementary_controls_non_confirmatory"`: strictly separated from the frozen
    pre-registered confirmatory Holm-Bonferroni families (`CERT19 m = 6`, `REP20 m = 5`).
  - Pre-registered protocol (`PROTOCOL_BLIND_SUPP_CONTROLS_LOCKED.md`) + irreversible ONE-SHOT execution receipt
    (`EXECUTION_RECEIPT_BLIND_SUPP_CONTROLS.json`) + permanent SHA-256 lock (`392 + 5 = 397` total locks).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import tempfile
import time
from typing import Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from r20_6g_tsn.hetero_vq.config import (
    CellConfig,
    MS,
    PERIOD_NS,
    SeedSplitConfig,
    UDP_IPV4_BYTES,
    make_v4_cell_config,
    sha256_file,
    write_json,
)
from r20_6g_tsn.hetero_vq.env import GrantSpec, run_episode
from r20_6g_tsn.hetero_vq.external_validity_c6_v4 import make_shifted_mix_cfg, run_episode_c6_custom_tsn
from r20_6g_tsn.hetero_vq.fair_baselines_and_offpol_c7_v4 import UnalignedTwoHopTandemTSNPort
from r20_6g_tsn.hetero_vq.oarc_v3_clean_v4 import ExactFreedmanCausalCalibrator
from r20_6g_tsn.hetero_vq.physics import InFCorrelatedChannel
from r20_6g_tsn.hetero_vq.sci_extensions_v4 import order_slot_grants_general
from r20_6g_tsn.hetero_vq.stage_c5_oarc_dynv_closure_v4 import C5_STRESS_3
from r20_6g_tsn.hetero_vq.stage_c8_v4_freeze_v4 import C8_SHIFTS, _run_c8_regime_eps
from r20_6g_tsn.hetero_vq.stage_e3_v4 import E3_SEEDS_10 as ORIG_SEEDS_10, IN_DIST_REGIMES
from r20_6g_tsn.hetero_vq.vq_ledger import HeteroVQLedger
from r20_6g_tsn.std_rl.oarc_v45_crosslayer import (
    CrossLayerCausalFrontendV45,
    make_congested_scaled_cell_config,
)
from r20_6g_tsn.std_rl.v5_1_unified_dev64_study import (
    _mat_ind,
    _mat_shift,
    _mat_stress3,
    clustered_mean_ci95,
)
from r20_6g_tsn.std_rl.v6_1_core_refinement import (
    NonCausalSLAFeasibleOracleBnB,
    OARC_V61_ADAPT_BASE_CFG,
)
from r20_6g_tsn.std_rl.v7_1_core_and_eesm import (
    ExtRHCLP3StepPolicy,
    make_indep_eesm_cfg_and_channel,
)
from r20_6g_tsn.std_rl.v7_5_cert17_core_and_study import paired_dual_stats_v75
from r20_6g_tsn.std_rl.v7_oarc_v5_core import CausalSeparatedSINRChannel
from r20_6g_tsn.std_rl.v8_cert18_core_and_study import _run_episode_indep_eesm_v8
from r20_6g_tsn.std_rl.v8_predvq_core import ParametricTimingModel
from r20_6g_tsn.std_rl.v9_1_baselines_and_c99 import LinearIdxV91Policy
from r20_6g_tsn.std_rl.v9_1_blind_indep_retrain_study import (
    BLIND_INDEP_DETAILS_PATH,
    BLIND_INDEP_LOCK_PATH,
    BLIND_INDEP_SUMMARY_PATH,
    _episode_cluster_clean_stats,
    _failure_reduction_pct,
    clopper_pearson_lower_pct,
    verify_all_387_prior_locks_untouched,
)
from r20_6g_tsn.std_rl.v9_1_cert19_study import (
    CERT19_DETAILS_PATH,
    CERT19_EPISODES,
    CERT19_SUMMARY_PATH,
)
from r20_6g_tsn.std_rl.v9_1_dev104_study import V91_FROZEN_ARCH, V91_STAGE2_BUNDLE
from r20_6g_tsn.std_rl.v9_1_dev64_rl_attrib_and_joint_sens import RL_ATTRIB_WEIGHTS_PATH
from r20_6g_tsn.std_rl.v9_1_ext_lyap_cppo_study import (
    _aggregate_panel_a_arm,
    _load_json_or_gz,
)
from r20_6g_tsn.std_rl.v9_1_predvq_core import (
    CausalPerUeRiskTrackerV91,
    V91ArchConfig,
    unmask_vt_v91,
)
from r20_6g_tsn.std_rl.v9_1_rep20_replication_study import (
    REP20_DETAILS_PATH,
    REP20_EPISODES,
    REP20_SUMMARY_PATH,
    _seed_dispersion_stats,
)
from r20_6g_tsn.std_rl.v9_predvq_core import (
    compute_predvq_v9_terms,
    contract_tightness_weight,
)

BLIND_SUPP_OUT_DIR = Path("r20_6g_tsn/artifacts/v9_1_blind_supp_controls_20261210")
BLIND_SUPP_PROTOCOL_PATH = BLIND_SUPP_OUT_DIR / "PROTOCOL_BLIND_SUPP_CONTROLS_LOCKED.md"
BLIND_SUPP_RECEIPT_PATH = BLIND_SUPP_OUT_DIR / "EXECUTION_RECEIPT_BLIND_SUPP_CONTROLS.json"
BLIND_SUPP_SUMMARY_PATH = BLIND_SUPP_OUT_DIR / "summary_v9_1_blind_supp_controls.json"
BLIND_SUPP_DETAILS_PATH = BLIND_SUPP_OUT_DIR / "v9_1_blind_supp_controls_details.json"
BLIND_SUPP_LOCK_PATH = BLIND_SUPP_OUT_DIR / "V9_1_BLIND_SUPP_CONTROLS_SHA256_LOCK.json"

REL_BLIND_SUPP_STUDY = Path("r20_6g_tsn/std_rl/v9_1_blind_supp_controls_study.py")
REL_V71_RHC_PARAMS = Path("r20_6g_tsn/artifacts/v7_1_maintrack_closure_20261204/v71_ext_rhc_lp_train160_tuned.json")

# TRAIN[0..15]-calibrated zero-RL contract-only PredVQ B&B hyperparameters (ZERO blind peeking)
PREDVQ_BNB_W_VQ = 24.0
PREDVQ_BNB_BASE_PROT = 4.0
PREDVQ_2B_FUTURE_DISC = 0.65
PREDVQ_2B_G_MAX_B1 = 2
PREDVQ_BNB_NODE_CAP = 5000

CERT19_EXTRA_GEN_SCENARIOS = ("mix_plc_heavy", "congested_32ue", "unaligned_2hop_tsn")


# ---------------------------------------------------------------------------
# Zero-RL Contract-Only PredVQ Combinatorial Solvers (1-Batch & 2-Batch B&B)
# ---------------------------------------------------------------------------

def _solve_1batch_exact_bnb(
    ue_opts: List[Tuple[int, int, int, int, float, float, bool, bool]],
    W_slot: int,
    G_slot: int,
    G_max: int,
    channel: InFCorrelatedChannel,
    node_cap: int = PREDVQ_BNB_NODE_CAP,
) -> Tuple[float, List[Tuple[int, int, int]], int, bool]:
    """Exact 1-batch (2-slot) combinatorial B&B with warm-start and slot-separated upper bounds.

    At 16 UEs (`G_slot=2, G_max=4`), explores tens of nodes (never hits `node_cap`, 100% exact).
    At 32 UEs (`G_slot=4, G_max=6`), `node_cap` bounds worst-case combinatorial runtime while
    explicitly logging `hit_cap` so scaling blowup is measured honestly.
    """
    ue_opts.sort(key=lambda x: max(x[4], x[5]), reverse=True)
    n_opt = len(ue_opts)
    if n_opt == 0:
        return 0.0, [], 1, False

    best_sc = [max(0.0, x[4], x[5]) for x in ue_opts]
    pref = [0.0] * (n_opt + 1)
    for i in range(n_opt):
        pref[i + 1] = pref[i] + best_sc[i]

    suf0 = [[0.0] * (G_slot + 1) for _ in range(n_opt + 1)]
    suf1 = [[0.0] * (G_slot + 1) for _ in range(n_opt + 1)]
    top0: List[float] = []
    top1: List[float] = []
    for i in range(n_opt - 1, -1, -1):
        _, _, _, _, s0i, s1i, a0i, a1i = ue_opts[i]
        if a0i and s0i > 0.0:
            top0.append(s0i)
            top0.sort(reverse=True)
            if len(top0) > G_slot:
                top0.pop()
        if a1i and s1i > 0.0:
            top1.append(s1i)
            top1.sort(reverse=True)
            if len(top1) > G_slot:
                top1.pop()
        acc = 0.0
        for k in range(1, G_slot + 1):
            if k <= len(top0):
                acc += top0[k - 1]
            suf0[i][k] = acc
        acc = 0.0
        for k in range(1, G_slot + 1):
            if k <= len(top1):
                acc += top1[k - 1]
            suf1[i][k] = acc

    # Greedy warm start for immediate tight incumbent
    g_c0 = g_c1 = 0
    g_r0 = g_r1 = W_slot
    g_s = 0.0
    g_p: List[Tuple[int, int, int]] = []
    for u, est_b, m_now, w_full, sc0, sc1, al0, al1 in ue_opts:
        if g_c0 + g_c1 >= G_max:
            break
        cands: List[Tuple[float, int, int]] = []
        if al0 and g_c0 < G_slot and g_r0 > 0:
            w0 = w_full if g_r0 >= w_full else channel.min_width_for_bytes(m_now, est_b, g_r0)
            if w0 > 0:
                cands.append((sc0 * (w0 / float(w_full)) if w0 < w_full else sc0, 0, w0))
        if al1 and g_c1 < G_slot and g_r1 > 0:
            w1 = w_full if g_r1 >= w_full else channel.min_width_for_bytes(m_now, est_b, g_r1)
            if w1 > 0:
                cands.append((sc1 * (w1 / float(w_full)) if w1 < w_full else sc1, 1, w1))
        if cands:
            cands.sort(reverse=True)
            sv, pp, ww = cands[0]
            if sv > 0.0:
                g_s += sv
                g_p.append((u, pp, ww))
                if pp == 0:
                    g_c0 += 1
                    g_r0 -= ww
                else:
                    g_c1 += 1
                    g_r1 -= ww

    best_val = g_s
    best_picks = g_p
    cur_picks: List[Tuple[int, int, int]] = []
    nodes = 0
    hit_cap = False

    def dfs(idx: int, c0: int, c1: int, rem0: int, rem1: int, cur_s: float) -> None:
        nonlocal best_val, best_picks, nodes, hit_cap
        nodes += 1
        if cur_s > best_val:
            best_val = cur_s
            best_picks = list(cur_picks)
        if nodes >= node_cap:
            hit_cap = True
            return
        rem_slots = G_max - (c0 + c1)
        if idx >= n_opt or rem_slots <= 0:
            return
        r0 = min(G_slot - c0, rem_slots) if rem0 > 0 else 0
        r1 = min(G_slot - c1, rem_slots) if rem1 > 0 else 0
        if r0 + r1 == 0:
            return
        ub1 = pref[min(n_opt, idx + rem_slots)] - pref[idx]
        ub2 = suf0[idx][r0] + suf1[idx][r1]
        if cur_s + (ub1 if ub1 < ub2 else ub2) <= best_val + 1e-9:
            return
        u, est_b, m_now, w_full, sc0, sc1, al0, al1 = ue_opts[idx]
        if al0 and r0 > 0:
            if al1 and r1 > 0 and sc1 > sc0:
                order = ((1, sc1, rem1), (0, sc0, rem0))
            elif al1 and r1 > 0:
                order = ((0, sc0, rem0), (1, sc1, rem1))
            else:
                order = ((0, sc0, rem0),)
        elif al1 and r1 > 0:
            order = ((1, sc1, rem1),)
        else:
            order = ()
        for pos, s_add, rem_p in order:
            if rem_p >= w_full:
                w, su = w_full, s_add
            else:
                w = channel.min_width_for_bytes(m_now, est_b, rem_p)
                if w <= 0:
                    continue
                su = s_add * (w / float(w_full))
            if su <= 0.0:
                continue
            cur_picks.append((u, pos, w))
            if pos == 0:
                dfs(idx + 1, c0 + 1, c1, rem0 - w, rem1, cur_s + su)
            else:
                dfs(idx + 1, c0, c1 + 1, rem0, rem1 - w, cur_s + su)
            cur_picks.pop()
            if hit_cap:
                return
        dfs(idx + 1, c0, c1, rem0, rem1, cur_s)

    dfs(0, 0, 0, W_slot, W_slot, 0.0)
    return best_val, best_picks, nodes, hit_cap


def _solve_2batch_4slot_bnb(
    items_4s: List[Tuple[int, int, int, int, int, int, Tuple[float, float, float, float], Tuple[bool, bool, bool, bool]]],
    W_slot: int,
    G_slot: int,
    G_max_b0: int,
    G_max_b1: int,
    channel: InFCorrelatedChannel,
    node_cap: int = PREDVQ_BNB_NODE_CAP,
) -> Tuple[float, List[Tuple[int, int, int]], int, bool]:
    """2-Batch (4-slot: `U0(b), U1(b), U0(b+1), U1(b+1)`) receding-horizon combinatorial B&B."""
    items_4s.sort(key=lambda x: max(x[6]), reverse=True)
    n_opt = len(items_4s)
    if n_opt == 0:
        return 0.0, [], 1, False

    best_per = [max(0.0, max(x[6])) for x in items_4s]
    pref = [0.0] * (n_opt + 1)
    for i in range(n_opt):
        pref[i + 1] = pref[i] + best_per[i]

    sufs = [[[0.0] * (G_slot + 1) for _ in range(n_opt + 1)] for _ in range(4)]
    tops: List[List[float]] = [[] for _ in range(4)]
    for i in range(n_opt - 1, -1, -1):
        scs, als = items_4s[i][6], items_4s[i][7]
        for s in range(4):
            if als[s] and scs[s] > 0.0:
                tops[s].append(scs[s])
                tops[s].sort(reverse=True)
                if len(tops[s]) > G_slot:
                    tops[s].pop()
            acc = 0.0
            for k in range(1, G_slot + 1):
                if k <= len(tops[s]):
                    acc += tops[s][k - 1]
                sufs[s][i][k] = acc

    gc = [0, 0, 0, 0]
    gr = [W_slot, W_slot, W_slot, W_slot]
    gs = 0.0
    gp: List[Tuple[int, int, int]] = []
    for u, est_b, m_b, m_n, w_b, w_n, scs, als in items_4s:
        cands: List[Tuple[float, int, int]] = []
        for s in range(4):
            if not als[s] or scs[s] <= 0.0 or gc[s] >= G_slot or gr[s] <= 0:
                continue
            if (s < 2 and gc[0] + gc[1] >= G_max_b0) or (s >= 2 and gc[2] + gc[3] >= G_max_b1):
                continue
            m_s, wf = (m_b, w_b) if s < 2 else (m_n, w_n)
            w = wf if gr[s] >= wf else channel.min_width_for_bytes(m_s, est_b, gr[s])
            if w > 0:
                cands.append((scs[s] * (w / float(wf)) if w < wf else scs[s], s, w))
        if cands:
            cands.sort(reverse=True)
            sv, ss, ww = cands[0]
            if sv > 0.0:
                gs += sv
                gc[ss] += 1
                gr[ss] -= ww
                if ss < 2:
                    gp.append((u, ss, ww))

    best_val = gs
    best_b_picks = gp
    cur_b_picks: List[Tuple[int, int, int]] = []
    nodes = 0
    hit_cap = False

    def dfs(idx: int, c0: int, c1: int, c2: int, c3: int, r0: int, r1: int, r2: int, r3: int, cur_s: float) -> None:
        nonlocal best_val, best_b_picks, nodes, hit_cap
        nodes += 1
        if cur_s > best_val:
            best_val = cur_s
            best_b_picks = list(cur_b_picks)
        if nodes >= node_cap:
            hit_cap = True
            return
        rem_b0 = G_max_b0 - (c0 + c1)
        rem_b1 = G_max_b1 - (c2 + c3)
        rem_tot = rem_b0 + rem_b1
        if idx >= n_opt or rem_tot <= 0:
            return
        k0 = min(G_slot - c0, rem_b0) if r0 > 0 else 0
        k1 = min(G_slot - c1, rem_b0) if r1 > 0 else 0
        k2 = min(G_slot - c2, rem_b1) if r2 > 0 else 0
        k3 = min(G_slot - c3, rem_b1) if r3 > 0 else 0
        ub1 = pref[min(n_opt, idx + rem_tot)] - pref[idx]
        ub2 = sufs[0][idx][k0] + sufs[1][idx][k1] + sufs[2][idx][k2] + sufs[3][idx][k3]
        if cur_s + (ub1 if ub1 < ub2 else ub2) <= best_val + 1e-9:
            return
        u, est_b, m_b, m_n, w_b, w_n, scs, als = items_4s[idx]
        order = []
        if als[0] and k0 > 0 and scs[0] > 0.0:
            order.append((scs[0], 0, m_b, w_b, r0))
        if als[1] and k1 > 0 and scs[1] > 0.0:
            order.append((scs[1], 1, m_b, w_b, r1))
        if als[2] and k2 > 0 and scs[2] > 0.0:
            order.append((scs[2], 2, m_n, w_n, r2))
        if als[3] and k3 > 0 and scs[3] > 0.0:
            order.append((scs[3], 3, m_n, w_n, r3))
        if len(order) > 1:
            order.sort(reverse=True)
        for s_add, s, m_s, wf, rem_p in order:
            if rem_p >= wf:
                w, su = wf, s_add
            else:
                w = channel.min_width_for_bytes(m_s, est_b, rem_p)
                if w <= 0:
                    continue
                su = s_add * (w / float(wf))
            if su <= 0.0:
                continue
            if s == 0:
                cur_b_picks.append((u, 0, w))
                dfs(idx + 1, c0 + 1, c1, c2, c3, r0 - w, r1, r2, r3, cur_s + su)
                cur_b_picks.pop()
            elif s == 1:
                cur_b_picks.append((u, 1, w))
                dfs(idx + 1, c0, c1 + 1, c2, c3, r0, r1 - w, r2, r3, cur_s + su)
                cur_b_picks.pop()
            elif s == 2:
                dfs(idx + 1, c0, c1, c2 + 1, c3, r0, r1, r2 - w, r3, cur_s + su)
            else:
                dfs(idx + 1, c0, c1, c2, c3 + 1, r0, r1, r2, r3 - w, cur_s + su)
            if hit_cap:
                return
        dfs(idx + 1, c0, c1, c2, c3, r0, r1, r2, r3, cur_s)

    dfs(0, 0, 0, 0, 0, W_slot, W_slot, W_slot, W_slot, 0.0)
    return best_val, best_b_picks, nodes, hit_cap


class PredVQZeroRLBnBPolicy:
    """Zero-RL Contract-Only `PredVQ` + 1-Batch or 2-Batch (4-Slot) Combinatorial B&B (`0` learned weights, `0.00%` override).

    Shares the EXACT `PredVQ` virtual queue (`compute_predvq_v9_terms`), 4-observer per-UE risk `s_u(b)`,
    `unmask_vt_v91`, `ParametricTimingModel`, and `CrossLayerCausalFrontendV45` (`CausalTSCAI v2` + `VQ-LA`)
    with `PredVQ-RL`, replacing ONLY the learned actor with exact combinatorial B&B over analytical utilities.
    """

    def __init__(
        self,
        lookahead_2batch: bool = False,
        w_vq: float = PREDVQ_BNB_W_VQ,
        base_prot: float = PREDVQ_BNB_BASE_PROT,
        future_disc: float = PREDVQ_2B_FUTURE_DISC,
        g_max_b1: int = PREDVQ_2B_G_MAX_B1,
        arch: V91ArchConfig = V91_FROZEN_ARCH,
        name: Optional[str] = None,
    ):
        self.lookahead_2batch = bool(lookahead_2batch)
        self.w_vq = float(w_vq)
        self.base_prot = float(base_prot)
        self.future_disc = float(future_disc)
        self.g_max_b1 = int(g_max_b1)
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
        self.name = name or ("PredVQ_2Batch_BnB" if lookahead_2batch else "PredVQ_1Batch_BnB")
        self.batch_nodes: List[int] = []
        self.cap_hits: int = 0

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
        fixed_urg_ref: Optional[float] = None,
    ) -> Tuple[float, float, bool, bool]:
        assert self._tmodel is not None
        fin = cap_full >= est_b
        frac = min(1.0, cap_full / float(max(1, est_b)))
        rem_for_urg = fixed_urg_ref if fixed_urg_ref is not None else rem_ms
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
            urg_p = 1.0 + 0.25 * (15.0 / max(4.5, rem_for_urg))
            u1_drop = max(0.0, pi_u1 - pi_u0)
            skip_gain0 = max(0.0, pi_skip - pi_u0)
            skip_gain1 = max(0.0, pi_skip - pi_u1)
            base_p = self.base_prot * om_p * (1.0 + (0.45 if is_retx else 0.0)) * urg_p
            allow0 = drift_act != 1
            allow1 = (drift_act == 1) or (n_u1 > 0) or (not fin)
            sc0 = (
                p_succ * (base_p * (1.0 + 2.5 * skip_gain0)) * (0.35 + 0.65 * frac)
                + self.w_vq * q0_e
                - 0.15 * (w_full * inv_prb)
                if allow0
                else -1e9
            )
            q_eff1 = q0_e if (drift_act == 1) else q1_e
            eff_u1_pen = 1.0 if (drift_act == 1 or not fin) else max(0.25, 0.85 - 2.5 * u1_drop)
            sc1 = (
                p_succ * (base_p * (1.0 + 2.5 * skip_gain1) * eff_u1_pen) * (0.35 + 0.65 * frac)
                + self.w_vq * q_eff1
                - 0.15 * (w_full * inv_prb)
                if allow1
                else -1e9
            )
            if fixed_urg_ref is not None:
                sc0 *= max(0.05, 1.0 - pi_u0)
                sc1 *= max(0.05, 1.0 - pi_u1)
            return (sc0, sc1, allow0 and sc0 > 0.0, allow1 and sc1 > 0.0)

        fair_mult = 1.0 + 1.10 * min(3.0, starv)
        rel_ch = max(0.55, 1.0 + 0.08 * (m_now - m_bar))
        needs_u0_a = fin and (4.65 <= rem_ms < 9.65)
        sp0 = 0.35 if (fin and rem_ms < 4.65) else 1.0
        sp1 = 0.35 if (fin and rem_ms < 9.65) else 1.0
        if fixed_urg_ref is not None and fin and rem_ms < 4.65:
            return (-1e9, -1e9, False, False)
        u0 = 1.0 + 0.16 * (15.0 / max(4.5, rem_for_urg)) + (0.75 if needs_u0_a else 0.0)
        u1 = 1.0 + 0.16 * (15.0 / max(4.5, rem_for_urg)) + (0.35 if (fin and rem_ms >= 9.65) else 0.0)
        vb = 4.5 * v_scale * p_succ * fair_mult * rel_ch * (1.0 if fin else 0.28 * frac)
        sc0 = vb * u0 * sp0 - 0.15 * (w_full * inv_prb)
        sc1 = vb * u1 * sp1 * 0.96 - 0.15 * (w_full * inv_prb)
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
                ledger, channel, self.frontend, q_rc, self.calibrator._allowed_budget, cfg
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
            rho = cfg.channel.temporal_rho
            min_m, max_m = cfg.channel.min_mcs, cfg.channel.max_mcs
            fresh_flags: Dict[int, bool] = {}

            if not self.lookahead_2batch:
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
                _, best_picks, nodes, hit_cap = _solve_1batch_exact_bnb(ue_opts, W_slot, G_slot, G_max, channel)
            else:
                items_4s = []
                seen = set()
                for u in elig:
                    st = ledger.ues[u]
                    est_b, _ = st.estimate()
                    if est_b <= 0:
                        continue
                    m_now = channel.public_mcs(u, batch)
                    m_bar = channel.public_mean_mcs(u)
                    w_b = channel.min_width_for_bytes(m_now, est_b, W_slot)
                    cap_b = channel.width_table(m_now)[w_b]
                    if w_b <= 0 or cap_b <= 0:
                        continue
                    rem_ms = st.estimated_remaining_ns(cut_ns) / float(MS)
                    is_fresh = self.frontend.is_fresh_tscai(u, rem_ms, ledger)
                    fresh_flags[u] = is_fresh
                    drift_act = self.frontend.drift_slot_action(u, is_fresh)
                    if drift_act == 2:
                        continue
                    is_prot = bool(st.spec.is_periodic and st.spec.is_protected_sla)
                    sc0, sc1, al0, al1 = self._score_pair(
                        is_prot,
                        st.spec.sla_target_timely,
                        q_rc[u],
                        risk_vec[u],
                        est_b,
                        rem_ms,
                        m_now,
                        m_bar,
                        w_b,
                        cap_b,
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
                    m_n = max(min_m, min(max_m, int(round(rho * m_now + (1.0 - rho) * m_bar))))
                    w_n = channel.min_width_for_bytes(m_n, est_b, W_slot)
                    cap_n = channel.width_table(m_n)[w_n]
                    sc2 = sc3 = -1e9
                    al2 = al3 = False
                    can_defer = True
                    if is_prot:
                        n_next = (
                            self._tmodel.slot_attempts_and_miss_prob(
                                est_b,
                                rem_ms - 5.0,
                                cap_n,
                                channel.width_table(m_n)[W_slot],
                                channel.width_table(m_bar)[W_slot],
                                st.retry_debt_bytes > 0,
                                b_hat,
                                retx_fac,
                                0,
                            )[0]
                            if (w_n > 0 and cap_n > 0)
                            else 0
                        )
                        if n_next < 2:
                            can_defer = False
                    if can_defer and w_n > 0 and cap_n > 0 and (rem_ms - 5.0) >= 4.65:
                        s2r, s3r, a2r, a3r = self._score_pair(
                            is_prot,
                            st.spec.sla_target_timely,
                            q_rc[u],
                            risk_vec[u],
                            est_b,
                            rem_ms - 5.0,
                            m_n,
                            m_bar,
                            w_n,
                            cap_n,
                            channel.width_table(m_n)[W_slot],
                            channel.width_table(m_bar)[W_slot],
                            st.retry_debt_bytes > 0,
                            st.vq_starvation,
                            0,
                            b_hat,
                            retx_fac,
                            v_scale,
                            p_succ,
                            inv_prb,
                            fixed_urg_ref=rem_ms,
                        )
                        cap_hi = self.future_disc * max(0.0, sc0 if al0 else 0.0, sc1 if al1 else 0.0)
                        if a2r and s2r > 0.0:
                            sc2 = min(cap_hi, self.future_disc * s2r) if (al0 or al1) else self.future_disc * s2r
                            al2 = sc2 > 0.0
                        if a3r and s3r > 0.0:
                            sc3 = min(cap_hi * 0.96, self.future_disc * s3r) if (al0 or al1) else self.future_disc * s3r
                            al3 = sc3 > 0.0
                    if al0 or al1 or al2 or al3:
                        items_4s.append((u, est_b, m_now, m_n, w_b, w_n, (sc0, sc1, sc2, sc3), (al0, al1, al2, al3)))
                        seen.add(u)

                cut_next = cut_ns + PERIOD_NS
                for u in range(cfg.num_ues):
                    if u in seen:
                        continue
                    st = ledger.ues[u]
                    if not (st.spec.is_periodic and st.spec.is_protected_sla):
                        continue
                    if st.phase_anchor_ns is None or cut_next < st.phase_anchor_ns + 400_000:
                        continue
                    k_per = (cut_next - 400_000 - st.phase_anchor_ns) // st.spec.period_ns
                    rel_k = st.phase_anchor_ns + k_per * st.spec.period_ns
                    if 0 <= rel_k < cfg.episode_duration_ns and cut_ns < rel_k + 400_000 <= cut_next:
                        m_now_u = channel.public_mcs(u, batch)
                        m_bar_u = channel.public_mean_mcs(u)
                        m_n = max(min_m, min(max_m, int(round(rho * m_now_u + (1.0 - rho) * m_bar_u))))
                        pay_b = int(st.spec.payload_choices_B[0]) + UDP_IPV4_BYTES
                        rem_n = max(4.5, (rel_k + st.nominal_deadline_ns - cut_next) / float(MS))
                        w_n = channel.min_width_for_bytes(m_n, pay_b, W_slot)
                        cap_n = channel.width_table(m_n)[w_n]
                        if w_n <= 0 or cap_n <= 0:
                            continue
                        s2r, s3r, a2r, a3r = self._score_pair(
                            True,
                            st.spec.sla_target_timely,
                            q_rc[u],
                            risk_vec[u],
                            pay_b,
                            rem_n,
                            m_n,
                            m_bar_u,
                            w_n,
                            cap_n,
                            channel.width_table(m_n)[W_slot],
                            channel.width_table(m_bar_u)[W_slot],
                            False,
                            0.0,
                            0,
                            b_hat,
                            retx_fac,
                            v_scale,
                            p_succ,
                            inv_prb,
                        )
                        sc2 = self.future_disc * s2r if a2r else -1e9
                        sc3 = self.future_disc * s3r if a3r else -1e9
                        if (a2r and sc2 > 0.0) or (a3r and sc3 > 0.0):
                            items_4s.append(
                                (u, pay_b, m_now_u, m_n, w_n, w_n, (-1e9, -1e9, sc2, sc3), (False, False, a2r and sc2 > 0.0, a3r and sc3 > 0.0))
                            )
                _, best_picks, nodes, hit_cap = _solve_2batch_4slot_bnb(
                    items_4s, W_slot, G_slot, G_max, min(G_max, self.g_max_b1), channel
                )

            self.batch_nodes.append(nodes)
            if hit_cap:
                self.cap_hits += 1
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
# Lock Cascade (`392/392`) & Pre-Registration Helpers
# ---------------------------------------------------------------------------

def verify_all_392_prior_locks_untouched() -> Dict[str, int]:
    """Verify all `387/387` pre-blind-indep locks PLUS `5/5` blind-indep locks = `392/392` untouched."""
    prior387 = verify_all_387_prior_locks_untouched()
    assert prior387["total_all_prior"] == 387
    bi_doc = json.loads((ROOT / BLIND_INDEP_LOCK_PATH).read_text(encoding="utf-8"))
    bi_files = bi_doc["files"]
    assert len(bi_files) == 5
    for rel_p, exp_h in bi_files.items():
        cur_h = sha256_file(ROOT / rel_p)
        if cur_h != exp_h:
            raise AssertionError(
                f"SHA-256 mismatch on locked blind indep-retrain file {rel_p}: expected {exp_h}, got {cur_h}"
            )
    out = dict(prior387)
    out["v9_1_blind_indep_retrain"] = len(bi_files)
    out["total_all_prior"] = 387 + len(bi_files)
    assert out["total_all_prior"] == 392
    return out


def _required_blind_supp_pre_lock_inputs() -> Tuple[Path, ...]:
    return (
        REL_BLIND_SUPP_STUDY,
        RL_ATTRIB_WEIGHTS_PATH.relative_to(ROOT),
        REL_V71_RHC_PARAMS,
        V91_STAGE2_BUNDLE,
        CERT19_SUMMARY_PATH,
        REP20_SUMMARY_PATH,
        BLIND_INDEP_SUMMARY_PATH,
    )


def _load_and_verify_supp_inputs() -> Tuple[dict, dict]:
    w_doc = json.loads(RL_ATTRIB_WEIGHTS_PATH.read_text(encoding="utf-8"))
    assert w_doc["allow_cert"] is False, "Linear46_CPPO weights must have been trained with allow_cert=False!"
    assert str(w_doc["train_split"]).startswith("train[0..911]")
    assert w_doc["batches_per_seed"] == 355200
    assert list(w_doc["seeds"]) == list(ORIG_SEEDS_10)
    for sd in ORIG_SEEDS_10:
        sk = str(sd)
        assert len(w_doc["checkpoints_best_val"]["linear46_cppo"][sk]) == 46
        assert len(w_doc["checkpoints_final_iter"]["linear46_cppo"][sk]) == 46
    rhc_doc = json.loads((ROOT / REL_V71_RHC_PARAMS).read_text(encoding="utf-8"))
    rhc_params = dict(rhc_doc["best_rhc_lp"]["params"])
    assert "prot_weight" in rhc_params and "dual_iters" in rhc_params
    return w_doc, rhc_params


def _make_supp_policy(arm_nm: str, sd: int, payload: Optional[object]):
    if arm_nm in ("Linear46_CPPO_BestVal", "Linear46_CPPO_FinalIter"):
        assert isinstance(payload, list)
        return LinearIdxV91Policy(payload, name=f"{arm_nm}_s{sd}", arch=V91_FROZEN_ARCH)
    if arm_nm == "PredVQ_1Batch_BnB":
        return PredVQZeroRLBnBPolicy(lookahead_2batch=False, name=arm_nm)
    if arm_nm == "PredVQ_2Batch_BnB":
        return PredVQZeroRLBnBPolicy(lookahead_2batch=True, name=arm_nm)
    if arm_nm == "Causal_3Batch_RHC_LP":
        assert isinstance(payload, dict)
        return ExtRHCLP3StepPolicy(payload, name=arm_nm)
    if arm_nm == "NonCausal_SLAFeasible_Oracle_BnB":
        return NonCausalSLAFeasibleOracleBnB(name=arm_nm)
    raise ValueError(f"Unknown supplementary arm: {arm_nm}")


def _panel_a_worker(args):
    arm_nm, sd, payload, rg_kind, rg, split_nm, eps, allow_cert, cert_hi, chunk_idx = args
    pol = _make_supp_policy(arm_nm, sd, payload)
    base_cfg = make_v4_cell_config()
    seed_cfg = SeedSplitConfig(cert_episodes=(2000, cert_hi)) if allow_cert else SeedSplitConfig()
    _, rows = _run_c8_regime_eps(rg, pol, split_nm, eps, allow_cert, base_cfg, seed_cfg)
    return arm_nm, sd, rg_kind, rg, chunk_idx, rows


def _eesm_worker(args) -> Tuple[str, str, int, int, List[float], List[float], List[float]]:
    scen, arm_nm, sd, payload, split_nm, eps, allow_cert, cert_hi, chunk_idx = args
    pol = _make_supp_policy(arm_nm, sd, payload)
    sc = SeedSplitConfig(cert_episodes=(2000, cert_hi)) if allow_cert else SeedSplitConfig()
    mm = {"eesm_nom": "eesm_nom", "eesm_bler20": "eesm_bler20"}
    mets, asys, prbs = [], [], []
    for ep in eps:
        ce, che = make_indep_eesm_cfg_and_channel(mm[scen], split_nm, ep)
        r = _run_episode_indep_eesm_v8(split_nm, ep, ce, pol, sc, che, allow_cert)
        mets.append(1.0 if r.all_protected_slas_met else 0.0)
        asys.append(float(r.class_timely_rate["async_event"]))
        prbs.append(float(r.prb_utilization))
    return scen, arm_nm, sd, chunk_idx, mets, asys, prbs


def _extra_gen_worker(args) -> Tuple[str, str, int, int, List[float], List[float], List[float]]:
    scen, arm_nm, sd, payload, split_nm, eps, allow_cert, cert_hi, chunk_idx = args
    pol = _make_supp_policy(arm_nm, sd, payload)
    sc = SeedSplitConfig(cert_episodes=(2000, cert_hi)) if allow_cert else SeedSplitConfig()
    if scen == "mix_plc_heavy":
        cfg = make_shifted_mix_cfg("mix_plc_heavy")
    elif scen == "congested_32ue":
        cfg = make_congested_scaled_cell_config("congested_32ue")
    elif scen == "unaligned_2hop_tsn":
        cfg = make_v4_cell_config(5_000 * MS)
    else:
        raise ValueError(f"Unsupported extra scenario: {scen}")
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
    return scen, arm_nm, sd, chunk_idx, mets, asys, prbs


def _chunk_eps(eps: Sequence[int], n_chunks: int) -> List[Tuple[int, Tuple[int, ...]]]:
    n = len(eps)
    k = max(1, min(n_chunks, n))
    sz = (n + k - 1) // k
    return [(ci, tuple(eps[i : i + sz])) for ci, i in enumerate(range(0, n, sz))]


def _profile_python_latency(arm_nm: str, payload: Optional[object], cfg: CellConfig, n_eps: int) -> dict:
    """Measure non-blind per-batch Python `select_grants` latency & B&B node stats on `train[0..n_eps-1]`."""
    pol = _make_supp_policy(arm_nm, 11, payload)
    orig_fn = pol.select_grants
    us_list: List[float] = []

    def _timed_select(batch, cut_ns, ledger, channel, cfg_):
        t0 = time.perf_counter_ns()
        out = orig_fn(batch, cut_ns, ledger, channel, cfg_)
        us_list.append((time.perf_counter_ns() - t0) / 1000.0)
        return out

    pol.select_grants = _timed_select  # type: ignore[method-assign]
    sc = SeedSplitConfig()
    for ep in range(n_eps):
        run_episode("train", ep, cfg, pol, sc, allow_cert=False)
    us_list.sort()
    n = len(us_list)
    res = {
        "n_batches": n,
        "p50_us": round(us_list[int(0.50 * (n - 1))], 2) if n else 0.0,
        "p99_us": round(us_list[int(0.99 * (n - 1))], 2) if n else 0.0,
        "max_us": round(us_list[-1], 2) if n else 0.0,
        "exceed_500us_pct": round(sum(1 for x in us_list if x > 500.0) / max(1, n) * 100.0, 2),
    }
    if isinstance(pol, PredVQZeroRLBnBPolicy) and pol.batch_nodes:
        bn = sorted(pol.batch_nodes)
        res["mean_nodes"] = round(sum(bn) / len(bn), 2)
        res["p99_nodes"] = int(bn[int(0.99 * (len(bn) - 1))])
        res["max_nodes"] = int(bn[-1])
        res["node_cap_hit_pct"] = round(pol.cap_hits / len(bn) * 100.0, 2)
    return res


def _oracle_in_dist_summary(ind_by_sd: Dict[str, list], eps: Sequence[int], seed_base: int) -> dict:
    sla_m = _mat_ind(ind_by_sd, eps, "met")
    asy_m = _mat_ind(ind_by_sd, eps, "async")
    wue_m = _mat_ind(ind_by_sd, eps, "wue")
    n_tot = len(ind_by_sd["11"])
    n_viol = sum(1 for r in ind_by_sd["11"] if r["met"] < 0.5)
    return {
        "n_seeds": 1,
        "non_causal_not_deployable": True,
        "nom_sla": clustered_mean_ci95(sla_m, seed=seed_base),
        "nom_async": clustered_mean_ci95(asy_m, seed=seed_base + 1),
        "nom_wue": clustered_mean_ci95(wue_m, seed=seed_base + 2),
        "nom_violations": int(n_viol),
        "nom_total_rollouts": int(n_tot),
    }


# ---------------------------------------------------------------------------
# Phase 1: Pre-Register Read-Only Protocol
# ---------------------------------------------------------------------------

def freeze_blind_supp_controls_protocol() -> dict:
    locks = verify_all_392_prior_locks_untouched()
    _load_and_verify_supp_inputs()
    for out_p in (BLIND_SUPP_RECEIPT_PATH, BLIND_SUPP_SUMMARY_PATH, BLIND_SUPP_DETAILS_PATH, BLIND_SUPP_LOCK_PATH):
        if (ROOT / out_p).exists():
            raise RuntimeError(f"Pre-registration violated: {out_p} already exists before protocol freeze!")

    hashes = {p.as_posix(): sha256_file(ROOT / p) for p in _required_blind_supp_pre_lock_inputs()}
    lines = [
        "# Pre-Registered Read-Only Supplementary Blind RL-Necessity, Lookahead, & Oracle Controls Protocol (`CERT19` + `REP20`)",
        "",
        f"- **UTC Timestamp Locked**: `{datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')}`",
        "- **Scientific Objective**:",
        "  - Closes four peer-review / red-team evidentiary gaps in ONE read-only supplementary pass on BOTH frozen 104-episode blind slices (`CERT19 = cert[3000..3103]` and `REP20 = cert[4000..4103]`) with ZERO RL retraining and ZERO new blind slices (`NO CERT21`):",
        "    1. **Optimizer-Matched Linear RL (`Linear46_CPPO_BestVal` & `Linear46_CPPO_FinalIter`, 10 seeds)**: Reuses ALREADY-LOCKED `v9_1_dev64_rl_attrib_10seeds.json` (`allow_cert=False`, `TRAIN [0..911]`, exact same CPPO-PID + cross-batch survival credit + `355.2k` budget) on Panel A, `EESM-Nom`, `EESM-BLER20`, and `CERT19` `mix_plc_heavy`/`congested_32ue`/`unaligned_2hop_tsn`.",
        f"    2. **Zero-RL Contract-Only `PredVQ + 1-Batch B&B` (`PredVQ_1Batch_BnB`, `0` learned params, `0.00%` override)**: Exact `PredVQ` + 4-observer risk `s_u(b)` + shared `CausalTSCAI v2`/`VQ-LA` inside exact 1-batch combinatorial B&B (`w_vq={PREDVQ_BNB_W_VQ}, base_prot={PREDVQ_BNB_BASE_PROT}`, calibrated strictly on `TRAIN [0..15]`).",
        f"    3. **Zero-RL Multi-Batch Lookahead (`PredVQ_2Batch_BnB` [4-slot, `future_disc={PREDVQ_2B_FUTURE_DISC}, g_max_b1={PREDVQ_2B_G_MAX_B1}`] & `Causal_3Batch_RHC_LP` [6-slot, locked `v7_1` `TRAIN`-tuned params], `0` RL weights, `0.00%` override)**.",
        "    4. **Non-Deployable Non-Causal SLA-Feasible Upper Bound (`NonCausal_SLAFeasible_Oracle_BnB`)**: Evaluated on stateless `IN_DIST_REGIMES` (`nominal_inf`, `harsh_clutter_inf`, `drift_surge_inf`) across BOTH blind sets to bound irreducible causal CQI/BLER + TDD resource loss on nominal Async & W-UE.",
        "- **Strict Non-Modification, Epistemic Tiering, & Honest-Reporting Discipline**:",
        "  - **Epistemic Status**: `read_only_supplementary_controls_non_confirmatory` (strictly distinct from frozen primary Holm families `CERT19 m = 6` and `REP20 m = 5`).",
        "  - **ZERO edits to `392/392` prior locked files** and **ZERO changes** to Table I/II locked main-arm entries.",
        "  - **Binding One-Shot Honest-Reporting Rule**: Guarded by irreversible receipt (`EXECUTION_RECEIPT_BLIND_SUPP_CONTROLS.json`). Once executed, ALL empirical metrics, paired dual-p tests (whether positive, null, or negative), failure reductions, and latency/node-count profiles MUST be reported transparently and permanently SHA-256 locked (`392 + 5 = 397`).",
        f"- **Prior Locks Verified Untouched**: `{json.dumps(locks)}`",
        "",
        "## Pre-Execution Input SHA-256 Hashes (`0` Post-Lock Edits Enforced)",
        "",
    ] + [f"- `{k}`: `{v}`" for k, v in hashes.items()]

    (ROOT / BLIND_SUPP_OUT_DIR).mkdir(parents=True, exist_ok=True)
    (ROOT / BLIND_SUPP_PROTOCOL_PATH).write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {
        "protocol_path": BLIND_SUPP_PROTOCOL_PATH.as_posix(),
        "protocol_sha256": sha256_file(ROOT / BLIND_SUPP_PROTOCOL_PATH),
        "inputs": hashes,
    }


def verify_blind_supp_pre_exec_hashes() -> str:
    txt = (ROOT / BLIND_SUPP_PROTOCOL_PATH).read_text(encoding="utf-8")
    for p in _required_blind_supp_pre_lock_inputs():
        cur = sha256_file(ROOT / p)
        if f"- `{p.as_posix()}`: `{cur}`" not in txt:
            raise RuntimeError(f"Post-lock modification detected for {p.as_posix()} against {BLIND_SUPP_PROTOCOL_PATH}!")
    return sha256_file(ROOT / BLIND_SUPP_PROTOCOL_PATH)


# ---------------------------------------------------------------------------
# Phase 2: One-Shot Read-Only Execution on Frozen `CERT19` + `REP20`
# ---------------------------------------------------------------------------

def execute_blind_supp_controls_once(workers: int = 56, smoke_dir: Optional[Path] = None) -> dict:
    t0 = time.perf_counter()
    smoke_mode = smoke_dir is not None
    out_dir = smoke_dir if smoke_dir is not None else (ROOT / BLIND_SUPP_OUT_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)

    full_repo = (ROOT / "r20_6g_tsn" / "artifacts" / "hetero_vq_v4_stage_e3_3_20261125").exists()
    locks = verify_all_392_prior_locks_untouched() if (not smoke_mode or full_repo) else {"standalone_smoke": 1}
    w_doc, rhc_params = _load_and_verify_supp_inputs()
    prot_sha = "SMOKE_DRY_RUN" if smoke_mode else verify_blind_supp_pre_exec_hashes()

    receipt_p = out_dir / BLIND_SUPP_RECEIPT_PATH.name
    details_p = out_dir / BLIND_SUPP_DETAILS_PATH.name
    summary_p = out_dir / BLIND_SUPP_SUMMARY_PATH.name
    lock_p = out_dir / BLIND_SUPP_LOCK_PATH.name

    if not smoke_mode:
        if receipt_p.exists():
            raise RuntimeError(f"ONE-SHOT GUARD TRIGGERED: {receipt_p} already exists! Refusing to re-run!")
        write_json(receipt_p, {
            "status": "STARTED",
            "utc_started": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "slices": ["cert[3000..3103]", "cert[4000..4103]"],
            "n_episodes_per_slice": 104,
            "allow_cert": True,
            "protocol_sha256": prot_sha,
        })

    lin_best = w_doc["checkpoints_best_val"]["linear46_cppo"]
    lin_final = w_doc["checkpoints_final_iter"]["linear46_cppo"]
    seeds_lin = list(ORIG_SEEDS_10[:2] if smoke_mode else ORIG_SEEDS_10)
    sd_strs_lin = [str(s) for s in seeds_lin]

    split_nm = "train" if smoke_mode else "cert"
    allow_cert = not smoke_mode
    c19_eps: Tuple[int, ...] = (0, 1) if smoke_mode else CERT19_EPISODES
    r20_eps: Tuple[int, ...] = (2, 3) if smoke_mode else REP20_EPISODES

    full_arms_specs: List[Tuple[str, List[int], Dict[str, object]]] = [
        ("Linear46_CPPO_BestVal", seeds_lin, lin_best),
        ("Linear46_CPPO_FinalIter", seeds_lin, lin_final),
        ("PredVQ_1Batch_BnB", [11], {"11": None}),
        ("PredVQ_2Batch_BnB", [11], {"11": None}),
        ("Causal_3Batch_RHC_LP", [11], {"11": rhc_params}),
    ]

    c19_ind_chunks: Dict[str, Dict[str, Dict[str, Dict[int, list]]]] = {}
    c19_sh_chunks: Dict[str, Dict[str, Dict[str, Dict[int, list]]]] = {}
    r20_ind_chunks: Dict[str, Dict[str, Dict[str, Dict[int, list]]]] = {}
    r20_sh_chunks: Dict[str, Dict[str, Dict[str, Dict[int, list]]]] = {}
    c19_ee_chunks: Dict[str, Dict[str, Dict[str, Dict[int, Tuple[List[float], List[float], List[float]]]]]] = {"eesm_nom": {}, "eesm_bler20": {}}
    r20_ee_chunks: Dict[str, Dict[str, Dict[str, Dict[int, Tuple[List[float], List[float], List[float]]]]]] = {"eesm_nom": {}, "eesm_bler20": {}}
    c19_ex_chunks: Dict[str, Dict[str, Dict[str, Dict[int, Tuple[List[float], List[float], List[float]]]]]] = {sc_n: {} for sc_n in CERT19_EXTRA_GEN_SCENARIOS}

    with ProcessPoolExecutor(max_workers=max(1, workers)) as pool:
        f_c19_pa = {}
        f_r20_pa = {}
        f_c19_ee = {}
        f_r20_ee = {}
        f_c19_ex = {}

        for arm_nm, s_list, p_map in full_arms_specs:
            n_ch = 1 if (smoke_mode or len(s_list) > 1) else 8
            c19_ch = _chunk_eps(c19_eps, n_ch)
            r20_ch = _chunk_eps(r20_eps, n_ch)
            for sd in s_list:
                pl = p_map[str(sd)]
                for rg in IN_DIST_REGIMES:
                    for ci, ep_sub in c19_ch:
                        f_c19_pa[pool.submit(_panel_a_worker, (arm_nm, sd, pl, "ind", rg, split_nm, ep_sub, allow_cert, 3104, ci))] = 1
                    for ci, ep_sub in r20_ch:
                        f_r20_pa[pool.submit(_panel_a_worker, (arm_nm, sd, pl, "ind", rg, split_nm, ep_sub, allow_cert, 4104, ci))] = 1
                for rg in C8_SHIFTS:
                    for ci, ep_sub in c19_ch:
                        f_c19_pa[pool.submit(_panel_a_worker, (arm_nm, sd, pl, "sh", rg, split_nm, ep_sub, allow_cert, 3104, ci))] = 1
                    for ci, ep_sub in r20_ch:
                        f_r20_pa[pool.submit(_panel_a_worker, (arm_nm, sd, pl, "sh", rg, split_nm, ep_sub, allow_cert, 4104, ci))] = 1
                for scen in ("eesm_nom", "eesm_bler20"):
                    for ci, ep_sub in c19_ch:
                        f_c19_ee[pool.submit(_eesm_worker, (scen, arm_nm, sd, pl, split_nm, ep_sub, allow_cert, 3104, ci))] = 1
                    for ci, ep_sub in r20_ch:
                        f_r20_ee[pool.submit(_eesm_worker, (scen, arm_nm, sd, pl, split_nm, ep_sub, allow_cert, 4104, ci))] = 1

        # Non-Causal SLA-Feasible Oracle on stateless IN_DIST_REGIMES only
        n_ch_or = 1 if smoke_mode else 4
        for rg in IN_DIST_REGIMES:
            for ci, ep_sub in _chunk_eps(c19_eps, n_ch_or):
                f_c19_pa[pool.submit(_panel_a_worker, ("NonCausal_SLAFeasible_Oracle_BnB", 11, None, "ind", rg, split_nm, ep_sub, allow_cert, 3104, ci))] = 1
            for ci, ep_sub in _chunk_eps(r20_eps, n_ch_or):
                f_r20_pa[pool.submit(_panel_a_worker, ("NonCausal_SLAFeasible_Oracle_BnB", 11, None, "ind", rg, split_nm, ep_sub, allow_cert, 4104, ci))] = 1

        # CERT19 generalization probes for Linear46_CPPO_BestVal, PredVQ_1Batch_BnB, & PredVQ_2Batch_BnB (mix_plc_heavy)
        n_ch_ex = 1 if smoke_mode else 8
        for scen in CERT19_EXTRA_GEN_SCENARIOS:
            for sd in seeds_lin:
                f_c19_ex[pool.submit(_extra_gen_worker, (scen, "Linear46_CPPO_BestVal", sd, lin_best[str(sd)], split_nm, c19_eps, allow_cert, 3104, 0))] = 1
            for ci, ep_sub in _chunk_eps(c19_eps, n_ch_ex):
                f_c19_ex[pool.submit(_extra_gen_worker, (scen, "PredVQ_1Batch_BnB", 11, None, split_nm, ep_sub, allow_cert, 3104, ci))] = 1
        for ci, ep_sub in _chunk_eps(c19_eps, n_ch_ex):
            f_c19_ex[pool.submit(_extra_gen_worker, ("mix_plc_heavy", "PredVQ_2Batch_BnB", 11, None, split_nm, ep_sub, allow_cert, 3104, ci))] = 1

        for f in as_completed(f_c19_pa):
            arm_nm, sd, rg_kind, rg, ci, rows = f.result()
            if rg_kind == "ind":
                c19_ind_chunks.setdefault(arm_nm, {}).setdefault(str(sd), {}).setdefault(rg, {})[ci] = rows
            else:
                c19_sh_chunks.setdefault(arm_nm, {}).setdefault(str(sd), {}).setdefault(rg, {})[ci] = rows
        for f in as_completed(f_r20_pa):
            arm_nm, sd, rg_kind, rg, ci, rows = f.result()
            if rg_kind == "ind":
                r20_ind_chunks.setdefault(arm_nm, {}).setdefault(str(sd), {}).setdefault(rg, {})[ci] = rows
            else:
                r20_sh_chunks.setdefault(arm_nm, {}).setdefault(str(sd), {}).setdefault(rg, {})[ci] = rows

        def _reassemble_rows(ch_map: Dict[int, list]) -> list:
            out_r = []
            for ci in sorted(ch_map.keys()):
                out_r.extend(ch_map[ci])
            return out_r

        c19_ind = {
            arm_nm: {ss: [r for rg in IN_DIST_REGIMES for r in _reassemble_rows(rg_map[rg])] for ss, rg_map in sd_map.items()}
            for arm_nm, sd_map in c19_ind_chunks.items()
        }
        r20_ind = {
            arm_nm: {ss: [r for rg in IN_DIST_REGIMES for r in _reassemble_rows(rg_map[rg])] for ss, rg_map in sd_map.items()}
            for arm_nm, sd_map in r20_ind_chunks.items()
        }
        c19_sh = {
            arm_nm: {ss: {rg: _reassemble_rows(cm) for rg, cm in rg_map.items()} for ss, rg_map in sd_map.items()}
            for arm_nm, sd_map in c19_sh_chunks.items()
        }
        r20_sh = {
            arm_nm: {ss: {rg: _reassemble_rows(cm) for rg, cm in rg_map.items()} for ss, rg_map in sd_map.items()}
            for arm_nm, sd_map in r20_sh_chunks.items()
        }
        print(f"  [DONE] CERT19 + REP20 Panel A & Non-Causal Oracle in {time.perf_counter()-t0:.1f}s", flush=True)

        for f in as_completed(f_c19_ee):
            scen, arm_nm, sd, ci, ms, asys, prbs = f.result()
            c19_ee_chunks[scen].setdefault(arm_nm, {}).setdefault(str(sd), {})[ci] = (ms, asys, prbs)
        for f in as_completed(f_r20_ee):
            scen, arm_nm, sd, ci, ms, asys, prbs = f.result()
            r20_ee_chunks[scen].setdefault(arm_nm, {}).setdefault(str(sd), {})[ci] = (ms, asys, prbs)

        def _reassemble_vecs(ch_map: Dict[int, Tuple[List[float], List[float], List[float]]]) -> dict:
            ms_o, as_o, pr_o = [], [], []
            for ci in sorted(ch_map.keys()):
                ms_o.extend(ch_map[ci][0])
                as_o.extend(ch_map[ci][1])
                pr_o.extend(ch_map[ci][2])
            return {"sla": ms_o, "async": as_o, "prb": pr_o}

        c19_eesm_raw = {
            scen: {arm_nm: {ss: _reassemble_vecs(cm) for ss, cm in sd_map.items()} for arm_nm, sd_map in a_map.items()}
            for scen, a_map in c19_ee_chunks.items()
        }
        r20_eesm_raw = {
            scen: {arm_nm: {ss: _reassemble_vecs(cm) for ss, cm in sd_map.items()} for arm_nm, sd_map in a_map.items()}
            for scen, a_map in r20_ee_chunks.items()
        }
        print(f"  [DONE] CERT19 + REP20 Python 6-Subband EESM in {time.perf_counter()-t0:.1f}s", flush=True)

        for f in as_completed(f_c19_ex):
            scen, arm_nm, sd, ci, ms, asys, prbs = f.result()
            c19_ex_chunks[scen].setdefault(arm_nm, {}).setdefault(str(sd), {})[ci] = (ms, asys, prbs)
        c19_extra_raw = {
            scen: {arm_nm: {ss: _reassemble_vecs(cm) for ss, cm in sd_map.items()} for arm_nm, sd_map in a_map.items()}
            for scen, a_map in c19_ex_chunks.items()
        }
        print(f"  [DONE] CERT19 Extra Generalization Regimes in {time.perf_counter()-t0:.1f}s", flush=True)

    # Non-blind Python per-batch latency & B&B node-count profiling on train[0..n_lat-1]
    n_lat = 1 if smoke_mode else 12
    cfg16 = make_v4_cell_config()
    cfg32 = make_congested_scaled_cell_config("congested_32ue")
    lat_profiles = {
        "Linear46_CPPO_16ue": _profile_python_latency("Linear46_CPPO_BestVal", lin_best["11"], cfg16, n_lat),
        "PredVQ_1Batch_BnB_16ue": _profile_python_latency("PredVQ_1Batch_BnB", None, cfg16, n_lat),
        "PredVQ_1Batch_BnB_32ue": _profile_python_latency("PredVQ_1Batch_BnB", None, cfg32, min(4, n_lat)),
        "PredVQ_2Batch_BnB_16ue": _profile_python_latency("PredVQ_2Batch_BnB", None, cfg16, n_lat),
        "Causal_3Batch_RHC_LP_16ue": _profile_python_latency("Causal_3Batch_RHC_LP", rhc_params, cfg16, n_lat),
    }
    print(f"  [DONE] Non-blind Python latency & B&B node profiling in {time.perf_counter()-t0:.1f}s", flush=True)

    # Aggregate Panel A & Oracle
    c19_panel_a: Dict[str, dict] = {}
    r20_panel_a: Dict[str, dict] = {}
    for idx, (arm_nm, s_list, _) in enumerate(full_arms_specs):
        c19_panel_a[arm_nm] = _aggregate_panel_a_arm(c19_ind[arm_nm], c19_sh[arm_nm], c19_eps, len(s_list), seed_base=500 + 20 * idx)
        r20_panel_a[arm_nm] = _aggregate_panel_a_arm(r20_ind[arm_nm], r20_sh[arm_nm], r20_eps, len(s_list), seed_base=1500 + 20 * idx)
    c19_oracle = _oracle_in_dist_summary(c19_ind["NonCausal_SLAFeasible_Oracle_BnB"], c19_eps, seed_base=650)
    r20_oracle = _oracle_in_dist_summary(r20_ind["NonCausal_SLAFeasible_Oracle_BnB"], r20_eps, seed_base=1650)

    # Aggregate EESM & Extra Gen
    c19_eesm_sum: Dict[str, Dict[str, dict]] = {}
    r20_eesm_sum: Dict[str, Dict[str, dict]] = {}
    for scen in ("eesm_nom", "eesm_bler20"):
        c19_eesm_sum[scen] = {}
        r20_eesm_sum[scen] = {}
        for idx, (arm_nm, s_list, _) in enumerate(full_arms_specs):
            ss_l = [str(s) for s in s_list]
            c19_eesm_sum[scen][arm_nm] = {
                "n_seeds": len(s_list),
                "sla": clustered_mean_ci95([c19_eesm_raw[scen][arm_nm][ss]["sla"] for ss in ss_l], seed=700 + 10 * idx),
                "async_timely": clustered_mean_ci95([c19_eesm_raw[scen][arm_nm][ss]["async"] for ss in ss_l], seed=701 + 10 * idx),
                "prb_util": clustered_mean_ci95([c19_eesm_raw[scen][arm_nm][ss]["prb"] for ss in ss_l], seed=702 + 10 * idx),
            }
            r20_eesm_sum[scen][arm_nm] = {
                "n_seeds": len(s_list),
                "sla": clustered_mean_ci95([r20_eesm_raw[scen][arm_nm][ss]["sla"] for ss in ss_l], seed=1700 + 10 * idx),
                "async_timely": clustered_mean_ci95([r20_eesm_raw[scen][arm_nm][ss]["async"] for ss in ss_l], seed=1701 + 10 * idx),
                "prb_util": clustered_mean_ci95([r20_eesm_raw[scen][arm_nm][ss]["prb"] for ss in ss_l], seed=1702 + 10 * idx),
            }

    c19_extra_sum: Dict[str, Dict[str, dict]] = {}
    for scen in CERT19_EXTRA_GEN_SCENARIOS:
        c19_extra_sum[scen] = {}
        for idx, arm_nm in enumerate(c19_extra_raw[scen].keys()):
            ss_l = sorted(c19_extra_raw[scen][arm_nm].keys(), key=int)
            c19_extra_sum[scen][arm_nm] = {
                "n_seeds": len(ss_l),
                "sla": clustered_mean_ci95([c19_extra_raw[scen][arm_nm][ss]["sla"] for ss in ss_l], seed=760 + 10 * idx),
                "async_timely": clustered_mean_ci95([c19_extra_raw[scen][arm_nm][ss]["async"] for ss in ss_l], seed=761 + 10 * idx),
                "prb_util": clustered_mean_ci95([c19_extra_raw[scen][arm_nm][ss]["prb"] for ss in ss_l], seed=762 + 10 * idx),
            }

    # Linear46_CPPO cross-seed dispersion & combined CP bounds
    def _build_disp(ind_d: dict, sh_d: dict, eps_seq: Sequence[int]) -> dict:
        return {
            "nom_sla": _seed_dispersion_stats([sum(r["met"] for r in ind_d[ss]) / len(ind_d[ss]) * 100.0 for ss in sd_strs_lin]),
            "nom_async": _seed_dispersion_stats([sum(r["async"] for r in ind_d[ss]) / len(ind_d[ss]) * 100.0 for ss in sd_strs_lin]),
            "stress3_sla": _seed_dispersion_stats([sum(r["met"] for rg in C5_STRESS_3 for r in sh_d[ss][rg]) / (3 * len(eps_seq)) * 100.0 for ss in sd_strs_lin]),
            "tighten_sla": _seed_dispersion_stats([sum(r["met"] for r in sh_d[ss]["ood_sla_tighten_pure"]) / len(eps_seq) * 100.0 for ss in sd_strs_lin]),
        }

    lin_disp_c19 = {a: _build_disp(c19_ind[a], c19_sh[a], c19_eps) for a in ("Linear46_CPPO_BestVal", "Linear46_CPPO_FinalIter")}
    lin_disp_r20 = {a: _build_disp(r20_ind[a], r20_sh[a], r20_eps) for a in ("Linear46_CPPO_BestVal", "Linear46_CPPO_FinalIter")}
    cp_c19_lin = {a: _episode_cluster_clean_stats(c19_ind[a], c19_eps) for a in ("Linear46_CPPO_BestVal", "Linear46_CPPO_FinalIter")}
    cp_r20_lin = {a: _episode_cluster_clean_stats(r20_ind[a], r20_eps) for a in ("Linear46_CPPO_BestVal", "Linear46_CPPO_FinalIter")}

    def _comb_cp(a: dict, b: dict) -> dict:
        n_ep = a["n_episodes"] + b["n_episodes"]
        clean_ep = a["clean_episodes"] + b["clean_episodes"]
        viol = a["nom_violations"] + b["nom_violations"]
        tot = a["nom_total_rollouts"] + b["nom_total_rollouts"]
        return {
            "n_episodes": int(n_ep),
            "clean_episodes": int(clean_ep),
            "violated_episodes": int(n_ep - clean_ep),
            "nom_violations": int(viol),
            "nom_total_rollouts": int(tot),
            "combined_nom_sla_pct": round((1.0 - viol / max(1, tot)) * 100.0, 2),
            "two_sided_95_cp_lb_pct": round(clopper_pearson_lower_pct(clean_ep, n_ep, 0.025), 2),
            "one_sided_95_cp_lb_pct": round(clopper_pearson_lower_pct(clean_ep, n_ep, 0.05), 2),
        }

    comb_cp_lin = {a: _comb_cp(cp_c19_lin[a], cp_r20_lin[a]) for a in ("Linear46_CPPO_BestVal", "Linear46_CPPO_FinalIter")}

    # Exact 10,000-draw paired dual-p comparisons against locked frozen PredVQ-RL & IndepRetrain
    nb_h2h = 500 if smoke_mode else 10000
    c19_h2h: Dict[str, dict] = {}
    r20_h2h: Dict[str, dict] = {}
    c19_extra_h2h: Dict[str, dict] = {}
    c19_fail_red: Dict[str, dict] = {}
    r20_fail_red: Dict[str, dict] = {}

    if not smoke_mode:
        c19_det = _load_json_or_gz(ROOT / CERT19_DETAILS_PATH)
        r20_det = _load_json_or_gz(ROOT / REP20_DETAILS_PATH)
        bi_det = _load_json_or_gz(ROOT / BLIND_INDEP_DETAILS_PATH)
        s19_lock = json.loads((ROOT / CERT19_SUMMARY_PATH).read_text(encoding="utf-8"))
        r20_lock = json.loads((ROOT / REP20_SUMMARY_PATH).read_text(encoding="utf-8"))
        orig_sd_strs = [str(s) for s in ORIG_SEEDS_10]
        indep_sd_strs = [str(s) for s in bi_det["indep_retrain_seeds"]]

        def _eesm_mat(raw_map: dict, arm_key: str, metric_key: str, s_list: List[str]) -> List[List[float]]:
            return [[float(x) for x in raw_map[arm_key][ss][metric_key]] for ss in s_list]

        for sl_nm, ind_new, sh_new, eesm_new, det_ref, eesm_ref_root, bi_ref, eps_sl, h2h_out, f_out, s_lock_pa, pa_new, sbase in (
            ("cert19", c19_ind, c19_sh, c19_eesm_raw, c19_det, c19_det["gen_raw"], bi_det["cert19"], c19_eps, c19_h2h, c19_fail_red, s19_lock["panel_a_cert19_16ue"], c19_panel_a, 900),
            ("rep20", r20_ind, r20_sh, r20_eesm_raw, r20_det, r20_det["eesm_raw"], bi_det["rep20"], r20_eps, r20_h2h, r20_fail_red, r20_lock["panel_a_rep20_16ue"], r20_panel_a, 1900),
        ):
            oa = "PredVQ_v9_1_Adapt"
            ofi = "PredVQ_v9_1_FinalIter"
            ia = "IndepRetrain_Adapt"
            # Frozen PredVQ_v9_1_Adapt vs every supplementary control
            for idx_c, (comp_nm, s_list, _) in enumerate(full_arms_specs):
                c_ss = [str(s) for s in s_list]
                sb = sbase + idx_c * 15
                h2h_out[f"adapt_vs_{comp_nm}_nom_sla"] = paired_dual_stats_v75(_mat_ind(det_ref["ind_r_by"][oa], eps_sl, "met"), _mat_ind(ind_new[comp_nm], eps_sl, "met"), n_boot=nb_h2h, seed=sb + 1)
                h2h_out[f"adapt_vs_{comp_nm}_nom_async"] = paired_dual_stats_v75(_mat_ind(det_ref["ind_r_by"][oa], eps_sl, "async"), _mat_ind(ind_new[comp_nm], eps_sl, "async"), n_boot=nb_h2h, seed=sb + 2)
                h2h_out[f"adapt_vs_{comp_nm}_nom_wue"] = paired_dual_stats_v75(_mat_ind(det_ref["ind_r_by"][oa], eps_sl, "wue"), _mat_ind(ind_new[comp_nm], eps_sl, "wue"), n_boot=nb_h2h, seed=sb + 3)
                h2h_out[f"adapt_vs_{comp_nm}_stress3_sla"] = paired_dual_stats_v75(_mat_stress3(det_ref["sh_r_by"][oa]), _mat_stress3(sh_new[comp_nm]), n_boot=nb_h2h, seed=sb + 4)
                h2h_out[f"adapt_vs_{comp_nm}_tighten_sla"] = paired_dual_stats_v75(_mat_shift(det_ref["sh_r_by"][oa], "ood_sla_tighten_pure", "met"), _mat_shift(sh_new[comp_nm], "ood_sla_tighten_pure", "met"), n_boot=nb_h2h, seed=sb + 5)
                h2h_out[f"adapt_vs_{comp_nm}_eesm_nom_async"] = paired_dual_stats_v75(_eesm_mat(eesm_ref_root["eesm_nom"], oa, "async", orig_sd_strs), _eesm_mat(eesm_new["eesm_nom"], comp_nm, "async", c_ss), n_boot=nb_h2h, seed=sb + 6)
                h2h_out[f"adapt_vs_{comp_nm}_eesm_bler20_sla"] = paired_dual_stats_v75(_eesm_mat(eesm_ref_root["eesm_bler20"], oa, "sla", orig_sd_strs), _eesm_mat(eesm_new["eesm_bler20"], comp_nm, "sla", c_ss), n_boot=nb_h2h, seed=sb + 7)
                # Failure reductions (normalized to same rollout rate when 1-seed vs 10-seed)
                ref_s3_rate = 1.0 - float(s_lock_pa[oa]["stress3_sla"]["mean"])
                cmp_s3_rate = 1.0 - float(pa_new[comp_nm]["stress3_sla"]["mean"])
                ref_ti_rate = 1.0 - float(s_lock_pa[oa]["tighten_sla"]["mean"])
                cmp_ti_rate = 1.0 - float(pa_new[comp_nm]["tighten_sla"]["mean"])
                f_out[f"adapt_vs_{comp_nm}"] = {
                    "stress3_failure_reduction_pct": round((1.0 - ref_s3_rate / cmp_s3_rate) * 100.0, 2) if cmp_s3_rate > 1e-12 else 0.0,
                    "tighten_failure_reduction_pct": round((1.0 - ref_ti_rate / cmp_ti_rate) * 100.0, 2) if cmp_ti_rate > 1e-12 else 0.0,
                }

            # Symmetric FinalIter vs Linear46_CPPO_FinalIter & IndepRetrain_Adapt vs Linear46_CPPO_BestVal / PredVQ_1Batch_BnB
            h2h_out["final_vs_Linear46_CPPO_FinalIter_nom_async"] = paired_dual_stats_v75(_mat_ind(det_ref["ind_r_by"][ofi], eps_sl, "async"), _mat_ind(ind_new["Linear46_CPPO_FinalIter"], eps_sl, "async"), n_boot=nb_h2h, seed=sbase + 81)
            h2h_out["final_vs_Linear46_CPPO_FinalIter_stress3_sla"] = paired_dual_stats_v75(_mat_stress3(det_ref["sh_r_by"][ofi]), _mat_stress3(sh_new["Linear46_CPPO_FinalIter"]), n_boot=nb_h2h, seed=sbase + 82)
            h2h_out["final_vs_Linear46_CPPO_FinalIter_tighten_sla"] = paired_dual_stats_v75(_mat_shift(det_ref["sh_r_by"][ofi], "ood_sla_tighten_pure", "met"), _mat_shift(sh_new["Linear46_CPPO_FinalIter"], "ood_sla_tighten_pure", "met"), n_boot=nb_h2h, seed=sbase + 83)
            h2h_out["indep_adapt_vs_Linear46_CPPO_BestVal_nom_async"] = paired_dual_stats_v75(_mat_ind(bi_ref["ind_r_by"][ia], eps_sl, "async"), _mat_ind(ind_new["Linear46_CPPO_BestVal"], eps_sl, "async"), n_boot=nb_h2h, seed=sbase + 84)
            h2h_out["indep_adapt_vs_Linear46_CPPO_BestVal_stress3_sla"] = paired_dual_stats_v75(_mat_stress3(bi_ref["sh_r_by"][ia]), _mat_stress3(sh_new["Linear46_CPPO_BestVal"]), n_boot=nb_h2h, seed=sbase + 85)
            h2h_out["indep_adapt_vs_Linear46_CPPO_BestVal_tighten_sla"] = paired_dual_stats_v75(_mat_shift(bi_ref["sh_r_by"][ia], "ood_sla_tighten_pure", "met"), _mat_shift(sh_new["Linear46_CPPO_BestVal"], "ood_sla_tighten_pure", "met"), n_boot=nb_h2h, seed=sbase + 86)
            h2h_out["indep_adapt_vs_Linear46_CPPO_BestVal_eesm_nom_async"] = paired_dual_stats_v75(_eesm_mat(bi_ref["eesm_raw"]["eesm_nom"], ia, "async", indep_sd_strs), _eesm_mat(eesm_new["eesm_nom"], "Linear46_CPPO_BestVal", "async", sd_strs_lin), n_boot=nb_h2h, seed=sbase + 87)
            h2h_out["indep_adapt_vs_Linear46_CPPO_BestVal_eesm_bler20_sla"] = paired_dual_stats_v75(_eesm_mat(bi_ref["eesm_raw"]["eesm_bler20"], ia, "sla", indep_sd_strs), _eesm_mat(eesm_new["eesm_bler20"], "Linear46_CPPO_BestVal", "sla", sd_strs_lin), n_boot=nb_h2h, seed=sbase + 88)
            h2h_out["indep_adapt_vs_PredVQ_1Batch_BnB_nom_async"] = paired_dual_stats_v75(_mat_ind(bi_ref["ind_r_by"][ia], eps_sl, "async"), _mat_ind(ind_new["PredVQ_1Batch_BnB"], eps_sl, "async"), n_boot=nb_h2h, seed=sbase + 89)
            h2h_out["indep_adapt_vs_PredVQ_1Batch_BnB_stress3_sla"] = paired_dual_stats_v75(_mat_stress3(bi_ref["sh_r_by"][ia]), _mat_stress3(sh_new["PredVQ_1Batch_BnB"]), n_boot=nb_h2h, seed=sbase + 90)
            h2h_out["oracle_minus_adapt_nom_async"] = paired_dual_stats_v75(_mat_ind(ind_new["NonCausal_SLAFeasible_Oracle_BnB"], eps_sl, "async"), _mat_ind(det_ref["ind_r_by"][oa], eps_sl, "async"), n_boot=nb_h2h, seed=sbase + 91)
            h2h_out["oracle_minus_adapt_nom_wue"] = paired_dual_stats_v75(_mat_ind(ind_new["NonCausal_SLAFeasible_Oracle_BnB"], eps_sl, "wue"), _mat_ind(det_ref["ind_r_by"][oa], eps_sl, "wue"), n_boot=nb_h2h, seed=sbase + 92)

        # CERT19 Extra Gen paired h2h vs frozen PredVQ_v9_1_Adapt
        for idx_s, scen in enumerate(CERT19_EXTRA_GEN_SCENARIOS):
            for idx_a, arm_nm in enumerate(c19_extra_raw[scen].keys()):
                a_ss = sorted(c19_extra_raw[scen][arm_nm].keys(), key=int)
                c19_extra_h2h[f"{scen}_adapt_vs_{arm_nm}_sla"] = paired_dual_stats_v75(
                    _eesm_mat(c19_det["gen_raw"][scen], "PredVQ_v9_1_Adapt", "sla", orig_sd_strs),
                    _eesm_mat(c19_extra_raw[scen], arm_nm, "sla", a_ss),
                    n_boot=nb_h2h, seed=2100 + idx_s * 20 + idx_a * 2,
                )
                c19_extra_h2h[f"{scen}_adapt_vs_{arm_nm}_async"] = paired_dual_stats_v75(
                    _eesm_mat(c19_det["gen_raw"][scen], "PredVQ_v9_1_Adapt", "async", orig_sd_strs),
                    _eesm_mat(c19_extra_raw[scen], arm_nm, "async", a_ss),
                    n_boot=nb_h2h, seed=2101 + idx_s * 20 + idx_a * 2,
                )

    details_doc = {
        "version": "v9_1_blind_supp_controls_20261210",
        "smoke_mode": smoke_mode,
        "cert19": {
            "ind_r_by": c19_ind,
            "sh_r_by": c19_sh,
            "eesm_raw": c19_eesm_raw,
            "extra_gen_raw": c19_extra_raw,
        },
        "rep20": {
            "ind_r_by": r20_ind,
            "sh_r_by": r20_sh,
            "eesm_raw": r20_eesm_raw,
        },
    }
    write_json(details_p, details_doc)

    summary_doc = {
        "version": "v9_1_blind_supp_controls_20261210",
        "smoke_mode": smoke_mode,
        "epistemic_status": "read_only_supplementary_controls_non_confirmatory",
        "allow_cert": allow_cert,
        "slices": [f"{split_nm}[{c19_eps[0]}..{c19_eps[-1]}]", f"{split_nm}[{r20_eps[0]}..{r20_eps[-1]}]"],
        "n_episodes_per_slice": len(c19_eps),
        "protocol_sha256": prot_sha,
        "prior_locks_verified": locks,
        "wall_seconds": round(time.perf_counter() - t0, 2),
        "zero_rl_bnb_hyperparams_train_calibrated": {
            "w_vq": PREDVQ_BNB_W_VQ,
            "base_prot": PREDVQ_BNB_BASE_PROT,
            "future_disc_2batch": PREDVQ_2B_FUTURE_DISC,
            "g_max_b1_2batch": PREDVQ_2B_G_MAX_B1,
            "node_cap": PREDVQ_BNB_NODE_CAP,
            "runtime_override_pct": 0.0,
        },
        "rhc_3batch_locked_params": rhc_params,
        "python_latency_profiles_non_blind": lat_profiles,
        "combined_cert19_rep20_clopper_pearson_linear46_cppo": comb_cp_lin,
        "cert19": {
            "slice": f"{split_nm}[{c19_eps[0]}..{c19_eps[-1]}]",
            "panel_a_16ue": c19_panel_a,
            "non_causal_oracle_in_dist": c19_oracle,
            "linear46_cppo_seed_dispersion": lin_disp_c19,
            "linear46_cppo_clopper_pearson": cp_c19_lin,
            "panel_eesm_python": c19_eesm_sum,
            "extra_generalization_python": c19_extra_sum,
            "paired_h2h": c19_h2h,
            "extra_gen_paired_h2h": c19_extra_h2h,
            "failure_reductions": c19_fail_red,
        },
        "rep20": {
            "slice": f"{split_nm}[{r20_eps[0]}..{r20_eps[-1]}]",
            "panel_a_16ue": r20_panel_a,
            "non_causal_oracle_in_dist": r20_oracle,
            "linear46_cppo_seed_dispersion": lin_disp_r20,
            "linear46_cppo_clopper_pearson": cp_r20_lin,
            "panel_eesm_python": r20_eesm_sum,
            "paired_h2h": r20_h2h,
            "failure_reductions": r20_fail_red,
        },
    }
    write_json(summary_p, summary_doc)

    if not smoke_mode:
        write_json(receipt_p, {
            "status": "COMPLETED_ONCE",
            "utc_completed": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "slices": ["cert[3000..3103]", "cert[4000..4103]"],
            "n_episodes_per_slice": 104,
            "allow_cert": True,
            "protocol_sha256": prot_sha,
            "summary_sha256": sha256_file(summary_p),
            "details_sha256": sha256_file(details_p),
            "wall_seconds": summary_doc["wall_seconds"],
        })
        lock_files = {
            REL_BLIND_SUPP_STUDY.as_posix(): sha256_file(ROOT / REL_BLIND_SUPP_STUDY),
            BLIND_SUPP_PROTOCOL_PATH.as_posix(): sha256_file(ROOT / BLIND_SUPP_PROTOCOL_PATH),
            BLIND_SUPP_RECEIPT_PATH.as_posix(): sha256_file(receipt_p),
            BLIND_SUPP_SUMMARY_PATH.as_posix(): sha256_file(summary_p),
            BLIND_SUPP_DETAILS_PATH.as_posix(): sha256_file(details_p),
        }
        write_json(lock_p, {
            "version": "v9_1_blind_supp_controls_20261210",
            "prior_locks_verified": 392,
            "new_locks": len(lock_files),
            "total_locks": 392 + len(lock_files),
            "files": lock_files,
        })

    print(f"[BLIND SUPP CONTROLS {'SMOKE' if smoke_mode else 'COMPLETE'}] wall={summary_doc['wall_seconds']}s", flush=True)
    for sl_lbl, pa_d, or_d in (("CERT19", c19_panel_a, c19_oracle), ("REP20", r20_panel_a, r20_oracle)):
        print(f"  {sl_lbl} Oracle (Non-Causal): SLA={or_d['nom_sla']['mean']*100:.2f}% Async={or_d['nom_async']['mean']*100:.2f}% W-UE={or_d['nom_wue']['mean']*100:.2f}%", flush=True)
        for arm_nm, _, _ in full_arms_specs:
            a = pa_d[arm_nm]
            print(
                f"  {sl_lbl} {arm_nm:24s}: SLA={a['nom_sla']['mean']*100:6.2f}% ({a['nom_violations']:2d}) "
                f"Asy={a['nom_async']['mean']*100:5.2f}% WUE={a['nom_wue']['mean']*100:5.2f}% "
                f"3Str={a['stress3_sla']['mean']*100:5.2f}% Tight={a['tighten_sla']['mean']*100:5.2f}%",
                flush=True,
            )
    return summary_doc


def main() -> None:
    ap = argparse.ArgumentParser(description="Read-only blind supplementary RL-necessity, lookahead, & oracle controls on CERT19 + REP20.")
    ap.add_argument("--freeze-protocol", action="store_true", help="Lock pre-execution SHA-256 protocol before running.")
    ap.add_argument("--execute-blind-once", action="store_true", help="Execute irreversible ONE-SHOT read-only blind eval.")
    ap.add_argument("--dry-run-smoke", action="store_true", help="Run non-blind train[0..7] dry-run smoke test.")
    ap.add_argument("--workers", type=int, default=56, help="Parallel CPU workers.")
    args = ap.parse_args()

    if args.dry_run_smoke:
        with tempfile.TemporaryDirectory(prefix="v91_blind_supp_smoke_") as td:
            execute_blind_supp_controls_once(workers=min(args.workers, 8), smoke_dir=Path(td))
        return
    if args.freeze_protocol:
        res = freeze_blind_supp_controls_protocol()
        print(f"FROZEN PROTOCOL: {res['protocol_path']} | sha256={res['protocol_sha256']}")
        return
    if args.execute_blind_once:
        execute_blind_supp_controls_once(workers=args.workers, smoke_dir=None)
        return
    ap.error("Specify one of --dry-run-smoke, --freeze-protocol, or --execute-blind-once.")


if __name__ == "__main__":
    main()
