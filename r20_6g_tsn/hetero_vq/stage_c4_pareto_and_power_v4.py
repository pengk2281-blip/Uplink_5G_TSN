"""Stage C4 Equal-Operating-Point Pareto Frontier, Powered N=64 Confirmatory Test & Full Statistical Rigor.

Directly addresses every remaining red-team critique from the Stage C3 audit (ZERO edits to any locked
E4 / E4.1 / E5 / C1 / C2 / C3 file):
1. Shared Physical Base (`M_base = Static_A430_r2`): Places `always_430ms = True` in the shared base
   so ALL comparisons isolate ONLY online risk calibration (`M4_dynv`) and exact Freedman predictive
   barrier (`M5_oarc_c4`) cleanly on top of identical 4.30 ms physical feasibility.
2. Equal-Operating-Point 2D Pareto Frontier:
   - Sweeps static `NoVQ` (`b_prot in {-1.2, -0.5, 0.0}`) and static `Always430` (`lex_r_hard in {2,3,4,5}`)
     directly alongside `M4_dynv` and `M5_oarc_c4` (`gamma_v=4.0, v_min=0.35`, selected on DEV).
3. Pre-Registered 4-Hypothesis Primary Gate (`H1..H4`) with Holm-Bonferroni Control & Clustered Bootstrap:
   - `clustered_paired_bootstrap`: Explicitly clusters the 3 in-dist regimes by base episode ID `ep`
     (eliminating intra-episode correlation underestimation) and NEVER claims to be an "exact" test.
   - `holm_bonferroni_adjust`: Applies step-down Holm-Bonferroni FWER control across the primary family.
   - Powered fresh blind confirmation on `CERT7 [2192..2255]` (`N = 64` episodes, 2x wider than CERT1..6).
4. Genuine Survival Metrics & Fixed Baselines/Scenarios:
   - Drops the flawed `max(100, max_completed)` cap imputation; reports `completed_msg_frac`,
     `completed_only_p99_ms`, fixed-cap finite per-class `plc_p99_survival_ms` (pure order statistic;
     `None` / `>100 ms` if drop rate >= 1%), and fixed-threshold E2E survival `P(T <= 15 ms)` / `P(T <= 20 ms)`.
   - `FairJointWindowReservationRule` (`JWR-PF`): Adds proportional-fairness/starvation weighting so the
     TSCAI-style periodic-reservation baseline shares the same worst-UE fairness objective.
   - Overflow wired cross-traffic TSN (`~90%` TAS wire load = 200 us wired + ~90 us wireless inside real
     320 us window + per-cycle ±15 us gPTP jitter, WITH true open-port `ends_open` so `tsn_gate_flips` is genuine!)
     + explicit evaluation of `M5_oarc_c4` on historical `tsn_128us_gptp`.
   - Extended 10-second bidirectional recovery (`0..2 s nom -> 2..4 s shock -> 4..10 s = 6 s recovery`)
     to test full convergence of `V(t)`, `r_hard`, `theta_crc`, and `Async%`.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import json
import math
from pathlib import Path
import random
import time
from typing import Dict, List, Optional, Sequence, Tuple

from r20_6g_tsn.hetero_vq.c3_realism_and_baselines_v4 import (
    BidirectionalBLERChannel,
    OLLAInspiredChannel,
    PerCycleJitterCrossTrafficTSNPort,
    format_boot_p,
    generate_wired_cross_traffic_packets,
    make_pure_sla_tighten_cfg,
    rtt_shock_recovery_delay_fn,
    run_episode_c3_extended,
)
from r20_6g_tsn.hetero_vq.config import (
    CellConfig,
    MS,
    SeedSplitConfig,
    make_v4_cell_config,
    sha256_file,
    write_json,
)
from r20_6g_tsn.hetero_vq.feasibility_v4 import build_v4_drift_surge_episode
from r20_6g_tsn.hetero_vq.hlg_lex_cbf_v4 import DEFAULT_LEX_R_HARD, causal_periodic_feasibility
from r20_6g_tsn.hetero_vq.oarc_v2_exact_v4 import build_congested_tsn_cfg
from r20_6g_tsn.hetero_vq.oarc_v3_clean_v4 import (
    OARCv3CleanPolicy,
    OARCv3Config,
    OARCv3RuleAdapter,
)
from r20_6g_tsn.hetero_vq.physics import InFCorrelatedChannel, TSNEgressPort
from r20_6g_tsn.hetero_vq.probes_e1 import DEV_EPISODES
from r20_6g_tsn.hetero_vq.sci_extensions_v4 import (
    ScalableProtectedFirstWitness,
    make_impairment_cfg_and_channel,
    order_slot_grants_general,
)
from r20_6g_tsn.hetero_vq.stage_c3_rigor_v4 import verify_all_prior_locks_incl_c2
from r20_6g_tsn.hetero_vq.stage_e3_7_v4 import E3_7_OUT_DIR
from r20_6g_tsn.hetero_vq.stage_e3_v4 import E3_SEEDS_10, IN_DIST_REGIMES, _mean_std
from r20_6g_tsn.hetero_vq.stage_e5_sci_journal_v4 import _benchmark_policy_us
from r20_6g_tsn.hetero_vq.vq_ledger import HeteroVQLedger


C4_OUT_DIR = Path("r20_6g_tsn/artifacts/hetero_vq_v4_stage_c4_pareto_and_power_20261126")
CERT7_EPISODES: Tuple[int, ...] = tuple(range(2192, 2256))  # 64 brand-new untouched blind episodes!

# DEV-selected clean Stage C4 OARC configuration (shared Always430 base + deeper V_min=0.35, gamma_v=4.0)
C4_M_BASE_CFG = OARCv3Config(
    enable_stress_430ms=False,
    enable_harq_u0=False,
    enable_cliff_phys=False,
    enable_adapt_kappa=False,
    enable_dyn_v=False,
    enable_pred_cbf=False,
    always_430ms=True,
    r_min=DEFAULT_LEX_R_HARD,
)
C4_M4_DYNV_CFG = replace(
    OARCv3Config(),
    always_430ms=True,
    gamma_v=4.0,
    v_min=0.35,
    enable_pred_cbf=False,
)
C4_M5_FULL_CFG = replace(
    OARCv3Config(),
    always_430ms=True,
    gamma_v=4.0,
    v_min=0.35,
    enable_pred_cbf=True,
)

C4_STRESS_3: Tuple[str, ...] = ("imp_high_bler_20pct", "ns_bler_recover_long", "phy_olla_inspired_shock")
C4_ALL_SHIFTS: Tuple[str, ...] = (
    "ood_sla_tighten_pure",
    "imp_high_bler_20pct",
    "imp_harq_fb_delay_5ms",
    "ns_bler_recover_long",
    "ns_rtt_recover_long",
    "phy_olla_inspired_shock",
    "tsn_xtraffic_overflow_gptp",
    "tsn_128us_gptp",
)


def verify_all_prior_locks_incl_c3() -> Dict[str, int]:
    """Verify ALL 11 E4 + 13 E4.1 + 2 C1 + 3 C2 + 7 C3 = 36 frozen SHA-256 locks remain untouched."""
    prior = verify_all_prior_locks_incl_c2()
    c3_exp = {
        "r20_6g_tsn/hetero_vq/oarc_v3_clean_v4.py": "e4cbc9baf4e12b92841071f4b75d11606213cf60a19fa35d06cc3a0709294fc1",
        "r20_6g_tsn/hetero_vq/c3_realism_and_baselines_v4.py": "604989cfd9c735106e8c16180af3ab31361b42bccde093c6aeaf64da544481a8",
        "r20_6g_tsn/hetero_vq/safe_rl_fair_c3_v4.py": "79a3b120509a01e111b3018111f8c0f9208ef220f931aa2d6803d12e6c3628c2",
        "r20_6g_tsn/hetero_vq/stage_c3_rigor_v4.py": "8b3116e74115bac61251e63763db71ed22c52291d5b1f4db11c844c70df313e2",
        "r20_6g_tsn/tests/test_stage_c3_rigor.py": "9b775b995faa70c56d3346e07c6d96f9d497793292db85b9e711f7f43e826c0d",
        "r20_6g_tsn/artifacts/hetero_vq_v4_stage_c3_rigor_20261126/THEORY_MECHANISM_CLEAN.md": "293b1fa3c65c5267f5761345137d0e53cd5d75fe880e6b7898c3e9156e94d8e3",
        "r20_6g_tsn/artifacts/hetero_vq_v4_stage_c3_rigor_20261126/c3_saferl_aligned_checkpoints.json": "96696add90b4585ef0ecbc242cc91b13b59fa5229cc675af44a70e36b64293e7",
    }
    for rel, exp in c3_exp.items():
        got = sha256_file(Path(rel))
        if got != exp:
            raise RuntimeError(f"Frozen C3 lock mismatch for {rel}: {got} != {exp}")
    prior["c3_locks"] = len(c3_exp)
    return prior


# ---------------------------------------------------------------------------
# 1. Fairness-Aligned TSCAI Periodic-Reservation Baseline (`JWR-PF`) & Swept NoVQ
# ---------------------------------------------------------------------------

class FairJointWindowReservationRule:
    """Fairness-aligned Becker/TSCAI-inspired periodic window reservation + standard Proportional-Fairness
    (PF: instantaneous rate / EWMA served throughput + urgency) residual aperiodic packing baseline.

    Stage 1 reserves `U0`/`U1` grants for periodic protected UEs entering their reservation window
    (`needs_u0`, active HARQ retry, `rem_ms <= reserve_slack_ms`, or multi-TB vision needing head start).
    Stage 2 allocates strictly residual grant slots and PRBs to `async_event` UEs via classic
    Proportional Fairness (`eff / ema_served_u` scaled by deadline urgency and starvation), eliminating
    single-UE starvation so the baseline shares the same worst-UE fairness objective as the main method.
    """

    def __init__(self, name: str = "jwr_pf_fair", reserve_slack_ms: float = 30.5, pf_beta: float = 0.05):
        self.name = name
        self.reserve_slack_ms = float(reserve_slack_ms)
        self.pf_beta = float(pf_beta)
        self._ema_grants: List[float] = []

    def reset(self, cfg: CellConfig) -> None:
        self._ema_grants = [0.15] * cfg.num_ues

    def select_grants(
        self,
        batch: int,
        cut_ns: int,
        ledger: HeteroVQLedger,
        channel: InFCorrelatedChannel,
        cfg: CellConfig,
    ) -> List[Tuple[int, int]]:
        if len(self._ema_grants) != cfg.num_ues:
            self.reset(cfg)
        elig = ledger.eligible_ues(batch, set())
        if not elig:
            return []

        urgent_prot: List[Tuple[int, int, float, int, bool, bool]] = []
        deferred_prot: List[Tuple[int, float, int, bool]] = []
        async_cands: List[Tuple[float, int, float]] = []

        for u in elig:
            st = ledger.ues[u]
            est_b, _ = st.estimate()
            if est_b <= 0:
                continue
            rem_ms = st.estimated_remaining_ns(cut_ns) / float(MS)
            m_now = channel.public_mcs(u, batch)
            cap_full = channel.width_table(m_now)[cfg.channel.prbs_per_slot]
            fin_full = cap_full >= est_b
            if st.spec.is_protected_sla and st.spec.is_periodic:
                uncomp, needs_u0 = causal_periodic_feasibility(u, batch, cut_ns, ledger, channel, cfg)
                if uncomp:
                    continue
                is_retx = st.retry_debt_bytes > 0
                is_plc = st.spec.name == "motion_plc"
                if needs_u0 or is_retx or rem_ms <= self.reserve_slack_ms or (not fin_full and rem_ms <= 25.0):
                    prio = 0 if (needs_u0 or (is_plc and is_retx)) else (1 if is_plc else 2)
                    urgent_prot.append((prio, 0 if is_retx else 1, rem_ms, u, needs_u0, fin_full))
                else:
                    deferred_prot.append((0 if is_plc else 1, rem_ms, u, fin_full))
            else:
                # True Proportional Fairness + EDF + starvation weighting (NEVER drop async from ledger!)
                pf_weight = 1.0 / max(0.015, self._ema_grants[u])
                urg = 15.0 / max(4.5, rem_ms)
                starv = 1.0 + 1.0 * min(4.0, st.vq_starvation)
                sc = pf_weight * urg * starv
                async_cands.append((-sc, u, rem_ms))

        urgent_prot.sort()
        deferred_prot.sort()
        async_cands.sort()

        chosen: List[Tuple[int, int]] = []
        used: set[int] = set()
        free = [cfg.channel.prbs_per_slot, cfg.channel.prbs_per_slot]
        cnt = [0, 0]

        def try_place(u: int, pref_slots: Tuple[int, ...]) -> bool:
            if u in used or len(chosen) >= cfg.channel.max_grants_per_batch:
                return False
            est_b, _ = ledger.ues[u].estimate()
            m_now = channel.public_mcs(u, batch)
            for pos in pref_slots:
                if cnt[pos] >= cfg.channel.max_grants_per_slot or free[pos] <= 0:
                    continue
                w = channel.min_width_for_bytes(m_now, est_b, free[pos])
                if w <= 0 or channel.width_table(m_now)[w] <= 0:
                    continue
                chosen.append((u, pos))
                used.add(u)
                cnt[pos] += 1
                free[pos] -= w
                return True
            return False

        for _, _, _, u, needs_u0, fin_full in urgent_prot:
            try_place(u, (0,) if needs_u0 else ((0, 1) if fin_full else (1, 0)))
        for _, u, rem_ms in async_cands:
            try_place(u, (0, 1))
        for _, _, u, fin_full in deferred_prot:
            try_place(u, (0, 1) if fin_full else (1, 0))

        # Causal PF EWMA update over ALL async UEs every batch
        for u in range(cfg.num_ues):
            if not ledger.ues[u].spec.is_protected_sla:
                got = 1.0 if u in used else 0.0
                self._ema_grants[u] = (1.0 - self.pf_beta) * self._ema_grants[u] + self.pf_beta * got

        u0_l = [u for u, p in chosen if p == 0]
        u1_l = [u for u, p in chosen if p == 1]
        return order_slot_grants_general(u0_l, 0, batch, ledger, channel, cfg) + order_slot_grants_general(
            u1_l, 1, batch, ledger, channel, cfg
        )


class SweptNoVQPolicy(OARCv3CleanPolicy):
    """Static NoVQ + Always430 base with swept protected-vs-async utility offset `b_prot`
    to trace the full equal-operating-point Pareto frontier of NoVQ (answers Red-Team A2)."""

    def __init__(self, theta: Sequence[float], b_prot: float, name: str = "novq_swept"):
        super().__init__(
            theta=theta,
            use_vq=False,
            name=name,
            ablation_mode="no_vq",
            oarc_cfg=C4_M_BASE_CFG,
            allow_lex_cbf_when_novq=True,
        )
        self.b_prot = float(b_prot)

    def _forward_ue(self, feat: Sequence[float]) -> Tuple[float, float, float]:
        l0, l1, ls = super()._forward_ue(feat)
        if feat[0] > 0.5 or feat[1] > 0.5:
            return l0 + self.b_prot, l1 + self.b_prot, ls
        return l0, l1, ls


# ---------------------------------------------------------------------------
# 2. Clustered Paired Bootstrap & Holm-Bonferroni FWER Adjustment (Fixes B2, B3)
# ---------------------------------------------------------------------------

def clustered_paired_bootstrap(
    arm_a_seed_cluster: Sequence[Sequence[float]],
    arm_b_seed_cluster: Sequence[Sequence[float]],
    n_boot: int = 4000,
    seed: int = 20261126,
) -> dict:
    """Two-level clustered paired percentile bootstrap resampling training seeds AND base episode clusters.

    - For 3-regime in-dist comparisons, each cluster `e` averages the 3 regimes of base episode `ep_e`
      so cross-regime correlation on the same episode is preserved (fixes Red-Team B3).
    - If `len(arm_b_seed_cluster) == 1` (deterministic rule), resamples `S_a` RL seeds and `E` episode
      clusters WITHOUT fake seed replication (`n_seeds_b = 1`).
    - Explicitly labeled as finite-resample bootstrap approximation (`B = 4000`), NOT an exact test.
    """
    s_a = len(arm_a_seed_cluster)
    s_b = len(arm_b_seed_cluster)
    n_cl = len(arm_a_seed_cluster[0])
    assert s_a > 0 and s_b > 0 and all(len(r) == n_cl for r in arm_a_seed_cluster) and all(len(r) == n_cl for r in arm_b_seed_cluster)
    assert s_a == s_b or s_b == 1 or s_a == 1

    if s_a == s_b:
        diff_mat = [[float(arm_a_seed_cluster[s][e]) - float(arm_b_seed_cluster[s][e]) for e in range(n_cl)] for s in range(s_a)]
    elif s_b == 1:
        diff_mat = [[float(arm_a_seed_cluster[s][e]) - float(arm_b_seed_cluster[0][e]) for e in range(n_cl)] for s in range(s_a)]
    else:
        diff_mat = [[float(arm_a_seed_cluster[0][e]) - float(arm_b_seed_cluster[s][e]) for e in range(n_cl)] for s in range(s_b)]

    n_rows = len(diff_mat)
    obs_mean = sum(sum(r) for r in diff_mat) / float(n_rows * n_cl)
    rng = random.Random(seed)
    boots: List[float] = []
    for _ in range(n_boot):
        s_idx = [rng.randrange(n_rows) for _ in range(n_rows)] if n_rows > 1 else [0]
        e_idx = [rng.randrange(n_cl) for _ in range(n_cl)]
        tot = 0.0
        for s in s_idx:
            row = diff_mat[s]
            for e in e_idx:
                tot += row[e]
        boots.append(tot / float(n_rows * n_cl))

    boots.sort()
    lo = boots[int(0.025 * n_boot)]
    hi = boots[int(0.975 * n_boot)]
    p_le0 = sum(1 for v in boots if v <= 0.0) / float(n_boot)
    p_ge0 = sum(1 for v in boots if v >= 0.0) / float(n_boot)
    p_two = min(1.0, 2.0 * min(p_le0, p_ge0))
    return {
        "method": "clustered_paired_bootstrap_percentile",
        "n_seeds_a": s_a,
        "n_seeds_b": s_b,
        "n_episode_clusters": n_cl,
        "n_boot": n_boot,
        "mean_diff": round(obs_mean, 6),
        "ci95_low": round(lo, 6),
        "ci95_high": round(hi, 6),
        "boot_p_raw": round(p_two, 6),
        "boot_p_raw_str": format_boot_p(p_two, n_boot),
    }


def holm_bonferroni_adjust(p_raw_map: Dict[str, float], n_boot: int = 4000) -> Dict[str, dict]:
    """Exact step-down Holm-Bonferroni FWER p-value adjustment across a comparison family.

    Note: for finite bootstrap `B`, a zero tail hit has conservative upper bound `p_upper = 1 / B`;
    we compute Holm-adjusted bounds using `max(p_raw, 1 / B)` so adjusted bounds never claim `0`.
    """
    m = len(p_raw_map)
    if m == 0:
        return {}
    p_floor = 1.0 / float(n_boot)
    items = sorted(((k, float(v)) for k, v in p_raw_map.items()), key=lambda kv: (kv[1], kv[0]))
    out: Dict[str, dict] = {}
    running_max = 0.0
    for rank, (k, p_raw) in enumerate(items):
        mult = m - rank
        p_eff = max(p_raw, p_floor)
        adj = min(1.0, max(running_max, p_eff * mult))
        running_max = adj
        is_bound = p_raw <= 0.0
        out[k] = {
            "p_raw": round(p_raw, 6),
            "p_raw_str": format_boot_p(p_raw, n_boot),
            "p_holm_upper": round(adj, 6),
            "p_holm_str": (f"< {adj:.2e}" if is_bound and adj < 1.0 else (f"{adj:.2e}" if adj < 1e-3 else f"{adj:.4f}")),
            "family_size": m,
            "sig_005": adj < 0.05,
        }
    return out


# ---------------------------------------------------------------------------
# 3. Genuine Survival Quantile Helper & Overflow TSN Runner (Fixes B4 & D)
# ---------------------------------------------------------------------------

def _finite_survival_p99_ms(plc_completed_delays: Sequence[float], n_plc_total: int) -> Tuple[Optional[float], float]:
    """Compute true survival-function 99th percentile for a class without `max_completed` contamination.

    Dropped/uncompleted messages have survival time `+inf`. If `n_completed / n_total <= 0.99`,
    the 99th percentile is right-censored (`None`, i.e., `> deadline / censored`).
    Otherwise, it is the exact `ceil(0.99 * n_total) - 1` order statistic of completed delays!
    """
    if n_plc_total <= 0:
        return 0.0, 1.0
    comp_frac = len(plc_completed_delays) / float(n_plc_total)
    idx = int(math.ceil(0.99 * n_plc_total)) - 1
    if idx >= len(plc_completed_delays):
        return None, comp_frac
    s = sorted(plc_completed_delays)
    return float(s[max(0, idx)]), comp_frac


def _run_c4_regime_eps(
    rg: str,
    pol: object,
    split: str,
    episodes: Tuple[int, ...],
    allow_cert: bool,
    base_cfg: CellConfig,
    seed_cfg: SeedSplitConfig,
    capture_trace: bool = False,
) -> Tuple[dict, List[dict], List[Tuple[dict, ...]]]:
    rows: List[dict] = []
    traces: List[Tuple[dict, ...]] = []
    long_cfg = make_v4_cell_config(episode_duration_ns=10_000 * MS)

    for ep in episodes:
        rec_tr = capture_trace and rg in ("ns_bler_recover_long", "ns_rtt_recover_long")
        if rg in IN_DIST_REGIMES:
            cm, cc, so = None, None, (-2.0 if rg == "harsh_clutter_inf" else 0.0)
            if rg == "drift_surge_inf":
                cm, cc = build_v4_drift_surge_episode(split, ep, base_cfg)
            e = run_episode_c3_extended(
                split, ep, base_cfg, pol, seed_cfg, allow_cert, sinr_offset_db=so, custom_messages=cm, custom_channel=cc
            )  # type: ignore[arg-type]
        elif rg == "ood_sla_tighten_pure":
            e = run_episode_c3_extended(split, ep, make_pure_sla_tighten_cfg(base_cfg), pol, seed_cfg, allow_cert)  # type: ignore[arg-type]
        elif rg in ("imp_high_bler_20pct", "imp_harq_fb_delay_5ms"):
            c_use, cc = make_impairment_cfg_and_channel(rg, split, ep)
            e = run_episode_c3_extended(split, ep, c_use, pol, seed_cfg, allow_cert, custom_channel=cc)  # type: ignore[arg-type]
        elif rg == "ns_bler_recover_long":
            # 10 s episode: [0..2s] nominal (0..400), [2..4s] 25% BLER shock (400..800), [4..10s] 6 s recovery!
            cc = BidirectionalBLERChannel(split, ep, long_cfg.num_ues, long_cfg.total_batches, long_cfg.channel, 0.10, 0.25, 400, 800)
            e = run_episode_c3_extended(
                split, ep, long_cfg, pol, seed_cfg, allow_cert, custom_channel=cc, record_window_trace=rec_tr, trace_window_batches=100
            )  # type: ignore[arg-type]
        elif rg == "ns_rtt_recover_long":
            # 10 s episode: [0..2s] 0.5 ms, [2..4s] 5.5 ms shock, [4..10s] 6 s recovery back to 0.5 ms!
            e = run_episode_c3_extended(
                split,
                ep,
                long_cfg,
                pol,
                seed_cfg,
                allow_cert,
                feedback_delay_fn=rtt_shock_recovery_delay_fn(400, 800, 0.5, 5.5),
                record_window_trace=rec_tr,
                trace_window_batches=100,
            )  # type: ignore[arg-type]
        elif rg == "phy_olla_inspired_shock":
            cc = OLLAInspiredChannel(split, ep, base_cfg.num_ues, base_cfg.total_batches, base_cfg.channel)
            e = run_episode_c3_extended(split, ep, base_cfg, pol, seed_cfg, allow_cert, custom_channel=cc)  # type: ignore[arg-type]
        elif rg == "tsn_xtraffic_overflow_gptp":
            # True overflow-stressed TSN: 5 x 500 B = 2,500 B/cycle = 200 us wired + ~90 us wireless = ~290 us / 320 us (~91% TAS load!)
            # plus independent per-cycle +-15 us gPTP jitter!
            e = run_episode_c3_extended(
                split, ep, base_cfg, pol, seed_cfg, allow_cert, gptp_jitter_us=15, wired_xt_frames_per_cycle=5, wired_xt_wire_bytes=500, verify_batch_tsn=False
            )  # type: ignore[arg-type]
        elif rg == "tsn_128us_gptp":
            c_use = build_congested_tsn_cfg(split, ep, wire_load_scale=2.5, gptp_jitter_us=15)
            e = run_episode_c3_extended(split, ep, c_use, pol, seed_cfg, allow_cert)  # type: ignore[arg-type]
        else:
            raise ValueError(f"Unknown C4 regime {rg!r}")

        # Pure PLC finite survival check: if plc_p99_censored_ms >= 99.9 it was right-censored (>1% dropped)
        plc_surv_finite = None if e.plc_p99_censored_ms >= 99.9 else e.plc_p99_censored_ms
        rows.append(
            {
                "rg": rg,
                "ep": ep,
                "met": 1.0 if e.base.all_protected_slas_met else 0.0,
                "sf": e.base.sla_shortfall_sum,
                "plc": e.base.class_timely_rate["motion_plc"],
                "vis": e.base.class_timely_rate["vision_sensor"],
                "async": e.base.class_timely_rate["async_event"],
                "wue": e.base.class_worst_ue_rate["async_event"],
                "comp_frac": e.completed_msg_frac,
                "p99_comp": e.base.p99_e2e_delay_ms,
                "plc_p99_surv": plc_surv_finite,
                "plc_p99_comp": e.plc_p99_completed_ms,
                "prb": e.base.prb_utilization,
            }
        )
        if rec_tr and e.window_trace:
            traces.append(e.window_trace)

    n = float(max(1, len(rows)))
    plc_fin_vals = [r["plc_p99_surv"] for r in rows if r["plc_p99_surv"] is not None]
    agg = {
        "n_episodes": len(rows),
        "all_slas_met_frac": round(sum(r["met"] for r in rows) / n, 5),
        "mean_sla_shortfall": round(sum(r["sf"] for r in rows) / n, 6),
        "motion_plc_rate": round(sum(r["plc"] for r in rows) / n, 5),
        "vision_sensor_rate": round(sum(r["vis"] for r in rows) / n, 5),
        "async_event_rate": round(sum(r["async"] for r in rows) / n, 5),
        "async_worst_ue": round(sum(r["wue"] for r in rows) / n, 5),
        "completed_msg_frac": round(sum(r["comp_frac"] for r in rows) / n, 5),
        "p99_completed_ms": round(sum(r["p99_comp"] for r in rows) / n, 4),
        "plc_p99_completed_ms": round(sum(r["plc_p99_comp"] for r in rows) / n, 4),
        "plc_p99_survival_finite_frac": round(len(plc_fin_vals) / n, 4),
        "plc_p99_survival_ms": round(sum(plc_fin_vals) / len(plc_fin_vals), 4) if plc_fin_vals else None,
        "prb_utilization": round(sum(r["prb"] for r in rows) / n, 5),
    }
    return agg, rows, traces


def _c4_worker(
    args: Tuple[str, int, object, Tuple[str, ...], str, Tuple[int, ...], Tuple[int, ...], bool, bool]
) -> Tuple[str, int, dict, List[dict], Dict[str, dict], Dict[str, List[dict]], Dict[str, List[Tuple[dict, ...]]]]:
    arm, sd, pol, shift_rgs, split, primary_eps, diag_eps, allow_cert, cap_tr = args
    base_cfg = make_v4_cell_config()
    seed_cfg = SeedSplitConfig()
    by_rg: Dict[str, dict] = {}
    ind_rows: List[dict] = []
    for rg in IN_DIST_REGIMES:
        agg, rows, _ = _run_c4_regime_eps(rg, pol, split, primary_eps, allow_cert, base_cfg, seed_cfg, False)
        by_rg[rg] = agg
        ind_rows.extend(rows)

    keys = (
        "all_slas_met_frac",
        "mean_sla_shortfall",
        "motion_plc_rate",
        "vision_sensor_rate",
        "async_event_rate",
        "async_worst_ue",
        "completed_msg_frac",
        "p99_completed_ms",
        "plc_p99_completed_ms",
        "plc_p99_survival_finite_frac",
        "prb_utilization",
    )
    ind_3reg = {k: round(sum(by_rg[rg][k] for rg in IN_DIST_REGIMES) / 3.0, 5) for k in keys}
    ps_vals = [by_rg[rg]["plc_p99_survival_ms"] for rg in IN_DIST_REGIMES if by_rg[rg]["plc_p99_survival_ms"] is not None]
    ind_3reg["plc_p99_survival_ms"] = round(sum(ps_vals) / len(ps_vals), 4) if len(ps_vals) == 3 else None

    sh_agg: Dict[str, dict] = {}
    sh_rows: Dict[str, List[dict]] = {}
    sh_tr: Dict[str, List[Tuple[dict, ...]]] = {}
    for rg in shift_rgs:
        eps_use = primary_eps if rg in C4_STRESS_3 else diag_eps
        agg, rows, trs = _run_c4_regime_eps(rg, pol, split, eps_use, allow_cert, base_cfg, seed_cfg, cap_tr)
        sh_agg[rg] = agg
        sh_rows[rg] = rows
        if trs:
            sh_tr[rg] = trs
    return arm, sd, ind_3reg, ind_rows, sh_agg, sh_rows, sh_tr


def _avg_traces(all_traces: List[Tuple[dict, ...]]) -> List[dict]:
    if not all_traces:
        return []
    n_w = min(len(t) for t in all_traces)
    ks = ("b_hat", "b_thresh", "obs_rtt_ms", "v_t", "r_hard_plc", "motion_plc_rate", "vision_sensor_rate", "async_event_rate")
    return [
        {
            "t_end_s": all_traces[0][w]["t_end_s"],
            **{k: round(sum(t[w][k] for t in all_traces if k in t[w]) / float(len(all_traces)), 5) for k in ks},
        }
        for w in range(n_w)
    ]


def _cluster_ind_by_ep(ind_rows: List[dict], episodes: Tuple[int, ...], key: str) -> List[float]:
    """Collapse 3 in-dist regimes sharing the same base episode ID into ONE cluster mean per episode!"""
    by_ep: Dict[int, List[float]] = {ep: [] for ep in episodes}
    for r in ind_rows:
        by_ep[r["ep"]].append(float(r[key]))
    return [sum(by_ep[ep]) / float(len(by_ep[ep])) for ep in episodes]


def _agg_arms(raw_map: Dict[str, Dict[str, dict]]) -> dict:
    ks = (
        "all_slas_met_frac",
        "mean_sla_shortfall",
        "motion_plc_rate",
        "vision_sensor_rate",
        "async_event_rate",
        "async_worst_ue",
        "completed_msg_frac",
        "p99_completed_ms",
        "plc_p99_completed_ms",
        "plc_p99_survival_finite_frac",
        "prb_utilization",
    )
    out = {}
    for arm, sdm in raw_map.items():
        recs = list(sdm.values())
        d: Dict[str, object] = {"n_seeds": len(recs)}
        for k in ks:
            m, sd = _mean_std([r[k] for r in recs])
            d[f"{k}_mean"] = round(m, 5)
            d[f"{k}_std"] = round(sd, 5)
        ps = [r["plc_p99_survival_ms"] for r in recs if r["plc_p99_survival_ms"] is not None]
        d["plc_p99_survival_ms_mean"] = round(sum(ps) / len(ps), 4) if ps else None
        out[arm] = d
    return out


def _agg_shifts(sh_raw: Dict[str, Dict[str, Dict[str, dict]]], rgs: Sequence[str]) -> dict:
    ks = ("all_slas_met_frac", "mean_sla_shortfall", "motion_plc_rate", "vision_sensor_rate", "async_event_rate", "async_worst_ue", "completed_msg_frac", "p99_completed_ms")
    out: Dict[str, Dict[str, dict]] = {rg: {} for rg in rgs}
    for rg in rgs:
        for arm, sdm in sh_raw.items():
            recs = [v[rg] for v in sdm.values() if rg in v]
            if not recs:
                continue
            d: Dict[str, object] = {"n_seeds": len(recs)}
            for k in ks:
                m, sd = _mean_std([r[k] for r in recs])
                d[f"{k}_mean"] = round(m, 5)
                d[f"{k}_std"] = round(sd, 5)
            out[rg][arm] = d
    return out


def run_stage_c4(phase: str, out_dir: Path = C4_OUT_DIR, max_workers: int = 8) -> dict:
    t0 = time.perf_counter()
    locks = verify_all_prior_locks_incl_c3()
    c4_hash = sha256_file(Path("r20_6g_tsn/hetero_vq/stage_c4_pareto_and_power_v4.py"))
    ckpts = json.loads((E3_7_OUT_DIR / "e3_7_checkpoints.json").read_text(encoding="utf-8"))["checkpoints"]

    if phase == "dev":
        split, episodes, diag_episodes, allow_cert, tag = "dev", DEV_EPISODES, DEV_EPISODES, False, "dev"
    elif phase == "cert7":
        split, episodes, diag_episodes, allow_cert, tag = "cert", CERT7_EPISODES, CERT7_EPISODES[:32], True, "cert7"
    else:
        raise ValueError(phase)

    out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = out_dir / f"c4_main_{tag}.json"
    if cache_path.exists():
        saved = json.loads(cache_path.read_text(encoding="utf-8"))
        ind_raw, ind_ep, sh_raw, sh_ep, traces_avg = (
            saved["ind_raw"], saved["ind_ep"], saved["sh_raw"], saved["sh_ep"], saved["traces_avg"]
        )
        print(f"[C4 {tag.upper()}] Loaded cached C4 results.", flush=True)
    else:
        # Core confirmatory arms: FULL 10 seeds x N=64 episodes on ALL primary endpoints (In-Dist + 3-Stress)
        # + 32 episodes on secondary diagnostics; auxiliary Pareto curve points: 5 seeds x N=64 episodes!
        jobs = [
            ("protected_first_witness", -1, ScalableProtectedFirstWitness("pf_wit"), C4_ALL_SHIFTS, split, episodes, diag_episodes, allow_cert, False),
            ("jwr_pf_fair", -1, FairJointWindowReservationRule("jwr_pf"), C4_ALL_SHIFTS, split, episodes, diag_episodes, allow_cert, False),
            ("oarc_c4_rule", -1, OARCv3RuleAdapter("o4r", C4_M5_FULL_CFG), C4_ALL_SHIFTS, split, episodes, diag_episodes, allow_cert, False),
        ]
        pareto_aux_seeds = set(E3_SEEDS_10[:5]) if phase == "cert7" else set(E3_SEEDS_10)
        for sd in E3_SEEDS_10:
            s = str(sd)
            th_vq = ckpts["bu4_hlg_buf_vq_rl"][s]
            th_nv = ckpts["bu4_rl_no_vq_buf_train"][s]
            jobs.append(("M_base_A430_r2", sd, OARCv3CleanPolicy(th_vq, True, f"mb_{sd}", "full", C4_M_BASE_CFG), C4_ALL_SHIFTS, split, episodes, diag_episodes, allow_cert, False))
            jobs.append(("Static_A430_r5", sd, OARCv3CleanPolicy(th_vq, True, f"sr5_{sd}", "full", replace(C4_M_BASE_CFG, r_min=5)), C4_ALL_SHIFTS, split, episodes, diag_episodes, allow_cert, False))
            jobs.append(("M4_dynv_c4", sd, OARCv3CleanPolicy(th_vq, True, f"m4_{sd}", "full", C4_M4_DYNV_CFG), C4_ALL_SHIFTS, split, episodes, diag_episodes, allow_cert, False))
            jobs.append(("M5_oarc_c4", sd, OARCv3CleanPolicy(th_vq, True, f"m5_{sd}", "full", C4_M5_FULL_CFG), C4_ALL_SHIFTS, split, episodes, diag_episodes, allow_cert, True))
            jobs.append(("NoVQ_b0_0", sd, SweptNoVQPolicy(th_nv, 0.0, f"nv0_{sd}"), C4_ALL_SHIFTS, split, episodes, diag_episodes, allow_cert, False))
            if sd in pareto_aux_seeds:
                jobs.append(("Static_A430_r3", sd, OARCv3CleanPolicy(th_vq, True, f"sr3_{sd}", "full", replace(C4_M_BASE_CFG, r_min=3)), C4_STRESS_3, split, episodes, diag_episodes, allow_cert, False))
                jobs.append(("Static_A430_r4", sd, OARCv3CleanPolicy(th_vq, True, f"sr4_{sd}", "full", replace(C4_M_BASE_CFG, r_min=4)), C4_STRESS_3, split, episodes, diag_episodes, allow_cert, False))
                jobs.append(("NoVQ_b_05", sd, SweptNoVQPolicy(th_nv, -0.5, f"nv05_{sd}"), C4_STRESS_3, split, episodes, diag_episodes, allow_cert, False))
                jobs.append(("NoVQ_b_12", sd, SweptNoVQPolicy(th_nv, -1.2, f"nv12_{sd}"), C4_STRESS_3, split, episodes, diag_episodes, allow_cert, False))

        ind_raw, ind_ep, sh_raw, sh_ep = {}, {}, {}, {}
        tr_bkt: Dict[str, Dict[str, List[Tuple[dict, ...]]]] = {}
        with ProcessPoolExecutor(max_workers=max_workers) as pool:
            for arm, sd, i3, ie, sa, se, tr in pool.map(_c4_worker, jobs):
                ind_raw.setdefault(arm, {})[str(sd)] = i3
                ind_ep.setdefault(arm, {})[str(sd)] = ie
                sh_raw.setdefault(arm, {})[str(sd)] = sa
                sh_ep.setdefault(arm, {})[str(sd)] = se
                for rg, trs in tr.items():
                    tr_bkt.setdefault(arm, {}).setdefault(rg, []).extend(trs)
        traces_avg = {a: {rg: _avg_traces(trs) for rg, trs in m.items()} for a, m in tr_bkt.items()}
        write_json(cache_path, {"ind_raw": ind_raw, "ind_ep": ind_ep, "sh_raw": sh_raw, "sh_ep": sh_ep, "traces_avg": traces_avg})
        print(f"[C4 {tag.upper()}] Finished {len(jobs)} arm-seeds in {time.perf_counter()-t0:.1f}s.", flush=True)

    # ---- Clustered Paired Bootstrap Helpers ----
    def _ind_cl(arm: str, key: str) -> List[List[float]]:
        if "-1" in ind_ep[arm]:
            return [_cluster_ind_by_ep(ind_ep[arm]["-1"], episodes, key)]
        return [_cluster_ind_by_ep(ind_ep[arm][str(sd)], episodes, key) for sd in E3_SEEDS_10]

    def _sh_ep(arm: str, rg: str, key: str) -> List[List[float]]:
        if "-1" in sh_ep[arm]:
            return [[r[key] for r in sh_ep[arm]["-1"][rg]]]
        return [[r[key] for r in sh_ep[arm][str(sd)][rg]] for sd in E3_SEEDS_10]

    def _stress3_cl(arm: str, key: str) -> List[List[float]]:
        """Cluster the 3 stress regimes per base episode ID for composite 3-stress test."""
        if "-1" in sh_ep[arm]:
            return [[sum(sh_ep[arm]["-1"][rg][i][key] for rg in C4_STRESS_3) / 3.0 for i in range(len(episodes))]]
        return [
            [sum(sh_ep[arm][str(sd)][rg][i][key] for rg in C4_STRESS_3) / 3.0 for i in range(len(episodes))]
            for sd in E3_SEEDS_10
        ]

    # ---- Pre-Registered Primary Hypothesis Family (6 tests -> Holm-Bonferroni FWER <= 0.05) ----
    primary_boots = {
        "H1a_ind_M5_vs_Static_r5_async": clustered_paired_bootstrap(_ind_cl("M5_oarc_c4", "async"), _ind_cl("Static_A430_r5", "async")),
        "H1b_ind_M5_vs_NoVQ_async": clustered_paired_bootstrap(_ind_cl("M5_oarc_c4", "async"), _ind_cl("NoVQ_b0_0", "async")),
        "H2a_bler20_M5_vs_M_base_met": clustered_paired_bootstrap(_sh_ep("M5_oarc_c4", "imp_high_bler_20pct", "met"), _sh_ep("M_base_A430_r2", "imp_high_bler_20pct", "met")),
        "H2b_stress3_M5_vs_M_base_met": clustered_paired_bootstrap(_stress3_cl("M5_oarc_c4", "met"), _stress3_cl("M_base_A430_r2", "met")),
        "H3_bler20_M5_vs_M4_predcbf_met": clustered_paired_bootstrap(_sh_ep("M5_oarc_c4", "imp_high_bler_20pct", "met"), _sh_ep("M4_dynv_c4", "imp_high_bler_20pct", "met")),
        "H4_ind_M5_vs_JWR_PF_async": clustered_paired_bootstrap(_ind_cl("M5_oarc_c4", "async"), _ind_cl("jwr_pf_fair", "async")),
    }
    primary_holm = holm_bonferroni_adjust({k: v["boot_p_raw"] for k, v in primary_boots.items()})
    for k, adj in primary_holm.items():
        primary_boots[k].update({"p_holm_upper": adj["p_holm_upper"], "p_holm_str": adj["p_holm_str"], "sig_holm_005": adj["sig_005"]})

    # Secondary / Exploratory Comparisons (separately Holm-adjusted)
    sec_boots = {
        "sec_ind_M5_vs_M_base_async": clustered_paired_bootstrap(_ind_cl("M5_oarc_c4", "async"), _ind_cl("M_base_A430_r2", "async")),
        "sec_ind_M5_vs_rule_async": clustered_paired_bootstrap(_ind_cl("M5_oarc_c4", "async"), _ind_cl("oarc_c4_rule", "async")),
        "sec_ind_M5_vs_JWR_PF_wue": clustered_paired_bootstrap(_ind_cl("M5_oarc_c4", "wue"), _ind_cl("jwr_pf_fair", "wue")),
        "sec_stress3_M5_vs_M4_met": clustered_paired_bootstrap(_stress3_cl("M5_oarc_c4", "met"), _stress3_cl("M4_dynv_c4", "met")),
        "sec_olla_M5_vs_Static_r5_met": clustered_paired_bootstrap(_sh_ep("M5_oarc_c4", "phy_olla_inspired_shock", "met"), _sh_ep("Static_A430_r5", "phy_olla_inspired_shock", "met")),
        "sec_olla_M5_vs_M_base_met": clustered_paired_bootstrap(_sh_ep("M5_oarc_c4", "phy_olla_inspired_shock", "met"), _sh_ep("M_base_A430_r2", "phy_olla_inspired_shock", "met")),
        "sec_recov_M5_vs_M_base_met": clustered_paired_bootstrap(_sh_ep("M5_oarc_c4", "ns_bler_recover_long", "met"), _sh_ep("M_base_A430_r2", "ns_bler_recover_long", "met")),
        "sec_recov_M5_vs_M4_met": clustered_paired_bootstrap(_sh_ep("M5_oarc_c4", "ns_bler_recover_long", "met"), _sh_ep("M4_dynv_c4", "ns_bler_recover_long", "met")),
        "sec_overflow_tsn_M5_vs_rule_async": clustered_paired_bootstrap(_sh_ep("M5_oarc_c4", "tsn_xtraffic_overflow_gptp", "async"), _sh_ep("oarc_c4_rule", "tsn_xtraffic_overflow_gptp", "async")),
        "sec_overflow_tsn_M5_vs_JWR_PF_async": clustered_paired_bootstrap(_sh_ep("M5_oarc_c4", "tsn_xtraffic_overflow_gptp", "async"), _sh_ep("jwr_pf_fair", "tsn_xtraffic_overflow_gptp", "async")),
    }
    sec_holm = holm_bonferroni_adjust({k: v["boot_p_raw"] for k, v in sec_boots.items()})
    for k, adj in sec_holm.items():
        sec_boots[k].update({"p_holm_upper": adj["p_holm_upper"], "p_holm_str": adj["p_holm_str"], "sig_holm_005": adj["sig_005"]})

    ind_sum = _agg_arms(ind_raw)
    sh_sum = _agg_shifts(sh_raw, C4_ALL_SHIFTS)

    # Pre-registered Primary Pass/Fail Gates (Holm-Bonferroni controlled, ZERO ambiguity!)
    h1_pass = (
        ind_sum["M5_oarc_c4"]["all_slas_met_frac_mean"] >= 0.99
        and sec_boots["sec_ind_M5_vs_M_base_async"]["mean_diff"] >= -0.005
        and primary_boots["H1a_ind_M5_vs_Static_r5_async"]["mean_diff"] >= 0.020
        and primary_boots["H1a_ind_M5_vs_Static_r5_async"]["sig_holm_005"]
        and primary_boots["H1b_ind_M5_vs_NoVQ_async"]["mean_diff"] >= 0.080
        and primary_boots["H1b_ind_M5_vs_NoVQ_async"]["sig_holm_005"]
    )
    h2_pass = (
        primary_boots["H2a_bler20_M5_vs_M_base_met"]["mean_diff"] > 0.0
        and primary_boots["H2a_bler20_M5_vs_M_base_met"]["sig_holm_005"]
        and primary_boots["H2b_stress3_M5_vs_M_base_met"]["mean_diff"] > 0.0
        and primary_boots["H2b_stress3_M5_vs_M_base_met"]["sig_holm_005"]
    )
    h3_pass = (
        primary_boots["H3_bler20_M5_vs_M4_predcbf_met"]["mean_diff"] > 0.0
        and primary_boots["H3_bler20_M5_vs_M4_predcbf_met"]["sig_holm_005"]
    )
    h4_pass = (
        primary_boots["H4_ind_M5_vs_JWR_PF_async"]["mean_diff"] > 0.0
        and primary_boots["H4_ind_M5_vs_JWR_PF_async"]["sig_holm_005"]
        and ind_sum["M5_oarc_c4"]["async_worst_ue_mean"] > ind_sum["jwr_pf_fair"]["async_worst_ue_mean"]
    )

    # 10-second bidirectional recovery convergence check
    recov_10s = {}
    for rg in ("ns_bler_recover_long", "ns_rtt_recover_long"):
        tr = traces_avg.get("M5_oarc_c4", {}).get(rg, [])
        if tr:
            pre = [r for r in tr if r["t_end_s"] <= 2.0]
            shk = [r for r in tr if 2.5 <= r["t_end_s"] <= 4.0]
            rec_early = [r for r in tr if 4.5 <= r["t_end_s"] <= 6.0]
            rec_late = [r for r in tr if 8.0 <= r["t_end_s"] <= 10.0]
            def _pm(rs: List[dict], k: str) -> float:
                return round(sum(r[k] for r in rs) / float(max(1, len(rs))), 4)
            recov_10s[rg] = {
                "pre_0_2s": {k: _pm(pre, k) for k in ("b_hat", "obs_rtt_ms", "v_t", "r_hard_plc", "motion_plc_rate", "async_event_rate")},
                "shock_2p5_4s": {k: _pm(shk, k) for k in ("b_hat", "obs_rtt_ms", "v_t", "r_hard_plc", "motion_plc_rate", "async_event_rate")},
                "recov_early_4p5_6s": {k: _pm(rec_early, k) for k in ("b_hat", "obs_rtt_ms", "v_t", "r_hard_plc", "motion_plc_rate", "async_event_rate")},
                "recov_late_8_10s": {k: _pm(rec_late, k) for k in ("b_hat", "obs_rtt_ms", "v_t", "r_hard_plc", "motion_plc_rate", "async_event_rate")},
            }

    # Kernel latency benchmark (explicitly labeled as Python `select_grants()` kernel time)
    cfg16 = make_v4_cell_config()
    th11 = ckpts["bu4_hlg_buf_vq_rl"]["11"]
    lat_base = _benchmark_policy_us(cfg16, OARCv3CleanPolicy(th11, True, "lb", "full", C4_M_BASE_CFG), 250)
    lat_m5 = _benchmark_policy_us(cfg16, OARCv3CleanPolicy(th11, True, "lm5", "full", C4_M5_FULL_CFG), 250)
    lat_jwr = _benchmark_policy_us(cfg16, FairJointWindowReservationRule("lj"), 250)

    summary = {
        "artifact_id": out_dir.name,
        "phase": tag,
        "split": split,
        "episodes": [episodes[0], episodes[-1]],
        "n_episodes": len(episodes),
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "prior_locks_verified": locks,
        "c4_module_sha256": c4_hash,
        "kernel_latency_us": {
            "note": "Python select_grants() kernel execution time only (excludes RRC/MAC/PHY/TSN stack).",
            "M_base_A430_r2": lat_base,
            "M5_oarc_c4": lat_m5,
            "jwr_pf_fair": lat_jwr,
        },
        "primary_gates_holm_005": {
            "H1_nominal_zero_tax_vs_static_r5_and_novq": bool(h1_pass),
            "H2_online_gain_over_same_430ms_base": bool(h2_pass),
            "H3_independent_predcbf_gain_M5_vs_M4_bler20": bool(h3_pass),
            "H4_beats_fair_JWR_PF": bool(h4_pass),
            "C4_PRIMARY_ALL_PASS": bool(h1_pass and h2_pass and h3_pass and h4_pass),
        },
        "indist_3reg": ind_sum,
        "shifts": sh_sum,
        "recovery_10s_phases": recov_10s,
        "traces_avg": traces_avg,
        "primary_bootstrap_holm": primary_boots,
        "secondary_bootstrap_holm": sec_boots,
    }
    write_json(out_dir / f"summary_{tag}.json", summary)
    _write_c4_report(out_dir / f"REPORT_{tag.upper()}.md", summary)
    g = summary["primary_gates_holm_005"]
    print(
        f"[C4 {tag.upper()}] DONE in {summary['elapsed_seconds']}s | "
        f"H1={g['H1_nominal_zero_tax_vs_static_r5_and_novq']} H2={g['H2_online_gain_over_same_430ms_base']} "
        f"H3={g['H3_independent_predcbf_gain_M5_vs_M4_bler20']} H4={g['H4_beats_fair_JWR_PF']} -> ALL_PASS={g['C4_PRIMARY_ALL_PASS']}",
        flush=True,
    )
    return summary


def _write_c4_report(path: Path, s: dict) -> None:
    g = s["primary_gates_holm_005"]
    ind = s["indist_3reg"]
    sh = s["shifts"]
    lat = s["kernel_latency_us"]
    lines = [
        f"# Stage C4 Equal-Operating-Point Pareto & Powered Confirmatory Report — `{s['phase'].upper()}` (`{s['split']} [{s['episodes'][0]}..{s['episodes'][1]}]`, `N = {s['n_episodes']}` Eps)",
        "",
        f"- **Elapsed**: `{s['elapsed_seconds']} s` | **Python `select_grants()` Kernel Time**: `M5_oarc_c4 = {lat['M5_oarc_c4']:.1f} µs` vs `M_base = {lat['M_base_A430_r2']:.1f} µs`, `JWR-PF = {lat['jwr_pf_fair']:.1f} µs` (kernel only; excludes RRC/MAC/PHY/TSN stack).",
        f"- **Pre-Registered Primary Gates (Holm-Bonferroni FWER <= 0.05)**: `H1={g['H1_nominal_zero_tax_vs_static_r5_and_novq']}`, `H2={g['H2_online_gain_over_same_430ms_base']}`, `H3={g['H3_independent_predcbf_gain_M5_vs_M4_bler20']}`, `H4={g['H4_beats_fair_JWR_PF']}` -> **`C4_PRIMARY_ALL_PASS={g['C4_PRIMARY_ALL_PASS']}`**",
        "",
        "## 1. Equal-Operating-Point 2D Pareto Frontier (In-Dist 3-Regime vs 3-Stress Composite)",
        "",
        "| Arm (Seeds) | In-Dist Met% | In-Dist Async% | In-Dist W-UE% | Completed% | P99 Comp (ms) | PLC P99 Surv (ms) | `BLER20` Met/Asy | `Recov10s` Met/Asy | `OLLA` Met/Asy | **3-Stress Mean Met / Asy** |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    pareto_order = (
        "NoVQ_b_12", "NoVQ_b_05", "NoVQ_b0_0",
        "M_base_A430_r2", "Static_A430_r3", "Static_A430_r4", "Static_A430_r5",
        "M4_dynv_c4", "M5_oarc_c4",
        "oarc_c4_rule", "jwr_pf_fair", "protected_first_witness",
    )
    for arm in pareto_order:
        ri = ind[arm]
        s_m = sum(sh[rg][arm]["all_slas_met_frac_mean"] for rg in C4_STRESS_3) / 3.0 * 100.0
        s_a = sum(sh[rg][arm]["async_event_rate_mean"] for rg in C4_STRESS_3) / 3.0 * 100.0
        plc_s = f"{ri['plc_p99_survival_ms_mean']:.2f}" if ri["plc_p99_survival_ms_mean"] is not None else ">100 (cens)"
        lines.append(
            f"| `{arm}` ({ri['n_seeds']}) | {ri['all_slas_met_frac_mean']*100:.1f}% | {ri['async_event_rate_mean']*100:.2f}% | "
            f"{ri['async_worst_ue_mean']*100:.2f}% | {ri['completed_msg_frac_mean']*100:.2f}% | {ri['p99_completed_ms_mean']:.2f} | {plc_s} | "
            f"{sh['imp_high_bler_20pct'][arm]['all_slas_met_frac_mean']*100:.1f}%/{sh['imp_high_bler_20pct'][arm]['async_event_rate_mean']*100:.1f}% | "
            f"{sh['ns_bler_recover_long'][arm]['all_slas_met_frac_mean']*100:.1f}%/{sh['ns_bler_recover_long'][arm]['async_event_rate_mean']*100:.1f}% | "
            f"{sh['phy_olla_inspired_shock'][arm]['all_slas_met_frac_mean']*100:.1f}%/{sh['phy_olla_inspired_shock'][arm]['async_event_rate_mean']*100:.1f}% | "
            f"**{s_m:.1f}% / {s_a:.1f}%** |"
        )

    lines += [
        "",
        "## 2. Additional Diagnostic Regimes (Pure Tighten, RTT +5ms, 10s RTT Recovery, Overflow ~91% TSN & Historical 128 us TSN)",
        "",
        "| Regime | `M_base_A430_r2` | `Static_A430_r5` | `M4_dynv_c4` | **`M5_oarc_c4`** | `NoVQ_b0_0` | `oarc_c4_rule` | `jwr_pf_fair` | `PF-Wit` (ref) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    core_arms = ("M_base_A430_r2", "Static_A430_r5", "M4_dynv_c4", "M5_oarc_c4", "NoVQ_b0_0", "oarc_c4_rule", "jwr_pf_fair", "protected_first_witness")
    for rg in ("ood_sla_tighten_pure", "imp_harq_fb_delay_5ms", "ns_rtt_recover_long", "tsn_xtraffic_overflow_gptp", "tsn_128us_gptp"):
        cells = []
        for a in core_arms:
            r = sh[rg][a]
            txt = f"{r['all_slas_met_frac_mean']*100:.1f}% / {r['async_event_rate_mean']*100:.1f}%"
            cells.append(f"**{txt}**" if a == "M5_oarc_c4" else txt)
        lines.append(f"| `{rg}` | " + " | ".join(cells) + " |")

    lines += [
        "",
        "## 3. Extended 10-Second Bidirectional Recovery Convergence (`M5_oarc_c4`, 6 s Post-Shock Window)",
        "",
        "| Scenario | Phase | `b_hat` | `obs_rtt (ms)` | `V(t)` | `r_hard_plc` | PLC% | Async% |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for rg, pm in s["recovery_10s_phases"].items():
        for pn, d in pm.items():
            lines.append(
                f"| `{rg}` | `{pn}` | {d['b_hat']:.4f} | {d['obs_rtt_ms']:.2f} | {d['v_t']:.3f} | "
                f"{d['r_hard_plc']:.2f} | {d['motion_plc_rate']*100:.2f}% | {d['async_event_rate']*100:.2f}% |"
            )

    lines += [
        "",
        "## 4. Pre-Registered Primary Hypothesis Tests (Clustered Paired Bootstrap `B = 4000`, Holm-Bonferroni FWER <= 0.05)",
        "",
        "| Primary Test | Clusters (`S_a`v`S_b`, `E`) | Mean Diff | 95% CI | Raw Boot p | **Holm Adj p** | Pass (0.05) |",
        "|---|---|---:|---|---:|---:|:---:|",
    ]
    for k, b in s["primary_bootstrap_holm"].items():
        lines.append(
            f"| `{k}` | `{b['n_seeds_a']}v{b['n_seeds_b']}, E={b['n_episode_clusters']}` | {b['mean_diff']*100:+.2f} pp | "
            f"[{b['ci95_low']*100:+.2f}, {b['ci95_high']*100:+.2f}] pp | `{b['boot_p_raw_str']}` | **`{b['p_holm_str']}`** | `{b['sig_holm_005']}` |"
        )

    lines += [
        "",
        "## 5. Secondary Exploratory Comparisons (Separately Holm-Adjusted)",
        "",
        "| Exploratory Test | Clusters (`S_a`v`S_b`, `E`) | Mean Diff | 95% CI | Raw Boot p | Holm Adj p |",
        "|---|---|---:|---|---:|---:|",
    ]
    for k, b in s["secondary_bootstrap_holm"].items():
        lines.append(
            f"| `{k}` | `{b['n_seeds_a']}v{b['n_seeds_b']}, E={b['n_episode_clusters']}` | {b['mean_diff']*100:+.2f} pp | "
            f"[{b['ci95_low']*100:+.2f}, {b['ci95_high']*100:+.2f}] pp | `{b['boot_p_raw_str']}` | `{b['p_holm_str']}` |"
        )

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage C4 Equal-Operating-Point Pareto & Powered N=64 Suite")
    parser.add_argument("--phase", choices=("dev", "cert7"), required=True)
    parser.add_argument("--i-confirm-approved-one-shot-c4-cert7", action="store_true")
    parser.add_argument("--max-workers", type=int, default=8)
    args = parser.parse_args()
    if args.phase == "cert7" and not args.i_confirm_approved_one_shot_c4_cert7:
        raise SystemExit("Refusing to unlock CERT7 [2192..2255] without --i-confirm-approved-one-shot-c4-cert7.")
    run_stage_c4(args.phase, max_workers=args.max_workers)


if __name__ == "__main__":
    main()
