"""Pure Read-Only Inference-Only Supplementary Audit on Frozen `v4.5-StdRL` (`CPPO-PID-DualGAE`) Weights.

ZERO retraining (`0` training episodes, `0` hyperparameter/threshold edits).
ZERO edits to ANY of the `63` frozen `v4` files or `8` frozen `v4.5-StdRL` files (`71/71` locks verified!).

Completes 100% `CPPO-PID-DualGAE`-unified manuscript tables by auditing ONLY the missing inference-time
ablation & zero-retrain transfer pillars directly on the frozen `v45_stdrl_trained_bundle.json` weights:
  1. Suite A1 (Complete 7-Way Unified LOO Table, `10` seeds x Full `N = 64` `CERT12 [2512..2575]`):
     Evaluates the 4 missing inference-time LOO arms (`-CRC`, `-CBF`, `-4.30ms`, `-BoundedUtil (k=1x)`)
     on BOTH `CPPO_DynV_r5` (Safety-First Default) AND `CPPO_DynV_r3` (Efficiency-First), paired 1-to-1
     episode-by-episode against the immutable cached `v45_main_cert12.json` reference rows (`-DynV`, `-VQ`,
     `-RL`), with exact `PLC P99 Survival (ms)` 95% CIs, miss-consequence breakdown, and Holm-Bonferroni FWER.
  2. Suite A2 (Proposition 1 Bounded-Utility OOD Logit-Amplification Curve `k in {1, 2, 4, 8}`):
     Exact `10`-seed `CPPO` same-state worst-case dominance + live `BLER20` stress curve (`5` seeds x `N = 32`
     eps `[2512..2543]`) for `V(t)*tanh` vs linear scaling at BOTH `r = 5` and `r = 3`.
  3. Suite A3 (Multi-Scale Zero-Retraining Transfer `load_20ue`, `bw30_24ue`, `bw40_32ue`):
     `5` paired seeds x `N = 32` eps `[2512..2543]` across `Nominal`, `BLER20`, `OLLA` (`2-Stress Mean`)
     for `CPPO_DynV_r5/r3`, `CPPO_Static_r5/r3`, frozen `CEM_DynV_r5/r3`, and 3GPP `CG_Type1_PF`, with
     exact clustered paired bootstrap + Holm-Bonferroni FWER!
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import json
from pathlib import Path
import time
from typing import Dict, List, Sequence, Tuple

from r20_6g_tsn.hetero_vq.c3_realism_and_baselines_v4 import (
    OLLAInspiredChannel,
    run_episode_c3_extended,
)
from r20_6g_tsn.hetero_vq.config import SeedSplitConfig, make_v4_cell_config, sha256_file, write_json
from r20_6g_tsn.hetero_vq.external_baselines_c6_v4 import CGType1PFBaseline
from r20_6g_tsn.hetero_vq.fair_baselines_and_offpol_c7_v4 import (
    LogitScaledOARCDynVPolicy,
    measure_prop1_same_state_dominance,
)
from r20_6g_tsn.hetero_vq.oarc_v3_clean_v4 import OARCv3CleanPolicy, OARCv3Config
from r20_6g_tsn.hetero_vq.sci_extensions_v4 import make_scaled_cell_config
from r20_6g_tsn.hetero_vq.stage_c4_pareto_and_power_v4 import (
    _agg_arms,
    _agg_shifts,
    _cluster_ind_by_ep,
)
from r20_6g_tsn.hetero_vq.stage_c5_oarc_dynv_closure_v4 import (
    C5_OARC_DYNV_NOCRC_R3_CFG,
    C5_OARC_DYNV_R3_CFG,
    C5_SCALES,
    C5_STATIC_R3_CFG,
    C5_STATIC_R5_CFG,
    C5_STRESS_3,
)
from r20_6g_tsn.hetero_vq.stage_c6_icc_globecom_v4 import (
    C6_LOO_NO430_CFG,
    C6_LOO_NOCBF_CFG,
    _apply_holm_inplace,
    clustered_paired_bootstrap_es,
)
from r20_6g_tsn.hetero_vq.stage_c7_hardening_v4 import (
    C7_OARC_DYNV_R5_CFG,
    _run_c7_regime_eps,
)
from r20_6g_tsn.hetero_vq.stage_c8_v4_freeze_v4 import (
    C8_SHIFTS,
    _c8_main_worker,
    clustered_mean_ci,
    compute_miss_consequence_breakdown,
)
from r20_6g_tsn.hetero_vq.stage_e3_7_v4 import E3_7_OUT_DIR
from r20_6g_tsn.hetero_vq.stage_e3_v4 import E3_SEEDS_10
from r20_6g_tsn.hetero_vq.verify_v4_final_freeze import _check_protocol_hashes
from r20_6g_tsn.std_rl.stage_v45_stdrl_successor import (
    CERT12_EPISODES,
    V45_OUT_DIR,
    V45_SEEDS_5,
    V45_TRAINED_BUNDLE,
    verify_all_v4_63_locks_untouched,
)


AUDIT_OUT_DIR = Path("r20_6g_tsn/artifacts/v45_stdrl_readonly_audit_20261128")

# Exact `r=5` LOO configs matching `r=3` (`C5_OARC_DYNV_NOCRC_R3_CFG`, `C6_LOO_NO430_CFG`, `C6_LOO_NOCBF_CFG`)
LOO_NOCRC_R5_CFG = replace(C7_OARC_DYNV_R5_CFG, c_crc=0.0)
LOO_NO430_R5_CFG = replace(C7_OARC_DYNV_R5_CFG, always_430ms=False)
LOO_NOCBF_DYNV_CFG = C6_LOO_NOCBF_CFG  # r_min = -1, enable_dyn_v = True, always_430ms = True


def verify_all_71_prior_locks_untouched() -> Tuple[int, int]:
    """Verify ALL 63 frozen `v4` locks + ALL 8 frozen `v4.5-StdRL` locks = 71 total untouched."""
    v4_n = verify_all_v4_63_locks_untouched()
    v45_n = _check_protocol_hashes(V45_OUT_DIR / "PROTOCOL.md")
    if v45_n != 8:
        raise RuntimeError(f"Expected 8 frozen v4.5-StdRL locks, got {v45_n}")
    return v4_n, v45_n


# ---------------------------------------------------------------------------
# Workers (Suites A2 & A3; Suite A1 reuses `_c8_main_worker` directly!)
# ---------------------------------------------------------------------------

def _prop1_logit_worker(args):
    tag, r_val, bounded, k_val, sd, theta, split, episodes, allow_cert = args
    base_cfg = make_v4_cell_config()
    seed_cfg = SeedSplitConfig()
    ocfg = C7_OARC_DYNV_R5_CFG if r_val == 5 else C5_OARC_DYNV_R3_CFG
    pol = LogitScaledOARCDynVPolicy(theta, bounded=bounded, logit_scale=k_val, name=f"p1_{tag}_{sd}", oarc_cfg=ocfg)
    agg, rows = _run_c7_regime_eps("imp_high_bler_20pct", pol, split, episodes, allow_cert, base_cfg, seed_cfg)
    return tag, sd, agg["all_slas_met_frac"], agg["async_event_rate"], [r["met"] for r in rows]


def _scale_audit_worker(args):
    sc_name, arm, sd, pol, split, episodes, allow_cert = args
    cfg = make_scaled_cell_config(sc_name)
    c_bler = replace(cfg, channel=replace(cfg.channel, bler_init=0.20))
    seed_cfg = SeedSplitConfig()
    nom_m, nom_a, nom_w = [], [], []
    bler_m, bler_a = [], []
    olla_m, olla_a = [], []
    for ep in episodes:
        e0 = run_episode_c3_extended(split, ep, cfg, pol, seed_cfg, allow_cert)
        nom_m.append(1.0 if e0.base.all_protected_slas_met else 0.0)
        nom_a.append(e0.base.class_timely_rate["async_event"])
        nom_w.append(e0.base.class_worst_ue_rate["async_event"])

        e1 = run_episode_c3_extended(split, ep, c_bler, pol, seed_cfg, allow_cert)
        bler_m.append(1.0 if e1.base.all_protected_slas_met else 0.0)
        bler_a.append(e1.base.class_timely_rate["async_event"])

        cc2 = OLLAInspiredChannel(split, ep, cfg.num_ues, cfg.total_batches, cfg.channel)
        e2 = run_episode_c3_extended(split, ep, cfg, pol, seed_cfg, allow_cert, custom_channel=cc2)
        olla_m.append(1.0 if e2.base.all_protected_slas_met else 0.0)
        olla_a.append(e2.base.class_timely_rate["async_event"])

    n = float(len(episodes))
    s2_ep = [0.5 * (bler_m[i] + olla_m[i]) for i in range(len(episodes))]
    agg = {
        "nom_met": round(sum(nom_m) / n, 5),
        "nom_async": round(sum(nom_a) / n, 5),
        "nom_wue": round(sum(nom_w) / n, 5),
        "bler20_met": round(sum(bler_m) / n, 5),
        "bler20_async": round(sum(bler_a) / n, 5),
        "olla_met": round(sum(olla_m) / n, 5),
        "olla_async": round(sum(olla_a) / n, 5),
        "stress2_met": round(sum(s2_ep) / n, 5),
    }
    ep_rec = {
        "nom_met": nom_m,
        "nom_async": nom_a,
        "nom_wue": nom_w,
        "bler20_met": bler_m,
        "olla_met": olla_m,
        "stress2_met": s2_ep,
    }
    return sc_name, arm, sd, agg, ep_rec


# ---------------------------------------------------------------------------
# Main Read-Only Audit Orchestrator
# ---------------------------------------------------------------------------

def run_v45_readonly_audit(out_dir: Path = AUDIT_OUT_DIR, max_workers: int = 16) -> dict:
    t0 = time.perf_counter()
    v4_n, v45_n = verify_all_71_prior_locks_untouched()
    print(f"[v4.5 Audit] Verified {v4_n} frozen v4 locks + {v45_n} frozen v4.5 locks = {v4_n + v45_n} untouched.", flush=True)

    bundle = json.loads(V45_TRAINED_BUNDLE.read_text(encoding="utf-8"))
    cppo_vq = bundle["checkpoints"]["cppo_pid_bal_vq"]
    ckpts_e37 = json.loads((E3_7_OUT_DIR / "e3_7_checkpoints.json").read_text(encoding="utf-8"))["checkpoints"]
    cem_vq = ckpts_e37["bu4_hlg_buf_vq_rl"]
    v45_cert12 = json.loads((V45_OUT_DIR / "v45_main_cert12.json").read_text(encoding="utf-8"))

    split = "cert"
    episodes = CERT12_EPISODES
    sub_eps = CERT12_EPISODES[:32]
    allow_cert = True

    out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = out_dir / "audit_cache_cert12.json"

    if cache_path.exists():
        saved = json.loads(cache_path.read_text(encoding="utf-8"))
        loo_ind_raw = saved["loo_ind_raw"]
        loo_ind_ep = saved["loo_ind_ep"]
        loo_sh_raw = saved["loo_sh_raw"]
        loo_sh_ep = saved["loo_sh_ep"]
        prop1_dom = saved["prop1_dom"]
        prop1_curve = saved["prop1_curve"]
        scale_raw = saved["scale_raw"]
        scale_ep = saved["scale_ep"]
        print("[v4.5 Audit] Loaded cached audit results.", flush=True)
    else:
        # ---- Suite A1: Missing 4-Way LOO Ablations on Frozen CPPO (10 seeds x N=64, BOTH r=5 & r=3) ----
        t1 = time.perf_counter()
        loo_jobs = []
        for sd in E3_SEEDS_10:
            th = cppo_vq[str(sd)]
            loo_jobs.append(("CPPO_LOO_NoCRC_r5", sd, OARCv3CleanPolicy(th, True, f"nc5_{sd}", "full", LOO_NOCRC_R5_CFG), C8_SHIFTS, split, episodes, allow_cert))
            loo_jobs.append(("CPPO_LOO_NoCRC_r3", sd, OARCv3CleanPolicy(th, True, f"nc3_{sd}", "full", C5_OARC_DYNV_NOCRC_R3_CFG), C8_SHIFTS, split, episodes, allow_cert))
            loo_jobs.append(("CPPO_LOO_NoCBF_DynV", sd, OARCv3CleanPolicy(th, True, f"nb_{sd}", "full", LOO_NOCBF_DYNV_CFG), C8_SHIFTS, split, episodes, allow_cert))
            loo_jobs.append(("CPPO_LOO_No430ms_r5", sd, OARCv3CleanPolicy(th, True, f"n45_{sd}", "full", LOO_NO430_R5_CFG), C8_SHIFTS, split, episodes, allow_cert))
            loo_jobs.append(("CPPO_LOO_No430ms_r3", sd, OARCv3CleanPolicy(th, True, f"n43_{sd}", "full", C6_LOO_NO430_CFG), C8_SHIFTS, split, episodes, allow_cert))
            loo_jobs.append(("CPPO_LOO_LinearUtil_r5", sd, LogitScaledOARCDynVPolicy(th, False, 1.0, f"lu5_{sd}", C7_OARC_DYNV_R5_CFG), C8_SHIFTS, split, episodes, allow_cert))
            loo_jobs.append(("CPPO_LOO_LinearUtil_r3", sd, LogitScaledOARCDynVPolicy(th, False, 1.0, f"lu3_{sd}", C5_OARC_DYNV_R3_CFG), C8_SHIFTS, split, episodes, allow_cert))

        loo_ind_raw, loo_ind_ep, loo_sh_raw, loo_sh_ep = {}, {}, {}, {}
        print(f"[v4.5 Audit] Running Suite A1: {len(loo_jobs)} LOO jobs (10 seeds x N=64, 7 regimes)...", flush=True)
        with ProcessPoolExecutor(max_workers=max_workers) as pool:
            for arm, sd, i3, ie, sa, se in pool.map(_c8_main_worker, loo_jobs):
                loo_ind_raw.setdefault(arm, {})[str(sd)] = i3
                loo_ind_ep.setdefault(arm, {})[str(sd)] = ie
                loo_sh_raw.setdefault(arm, {})[str(sd)] = sa
                loo_sh_ep.setdefault(arm, {})[str(sd)] = se
        print(f"[v4.5 Audit] Suite A1 LOO done in {time.perf_counter() - t1:.1f}s.", flush=True)

        # ---- Suite A2: Proposition 1 Same-State Dominance (10 seeds) + OOD Logit-Scale Stress Curve (r=5 & r=3, 5 seeds x N=32) ----
        t2 = time.perf_counter()
        thetas_10 = [cppo_vq[str(sd)] for sd in E3_SEEDS_10]
        prop1_dom = measure_prop1_same_state_dominance(thetas_10)
        p1_jobs = []
        for r_val in (5, 3):
            for k_val in (1.0, 2.0, 4.0, 8.0):
                for bounded, pref in ((True, "bounded_tanh"), (False, "linear_scaled")):
                    tag = f"r{r_val}_{pref}_k{int(k_val)}"
                    for sd in V45_SEEDS_5:
                        p1_jobs.append((tag, r_val, bounded, k_val, sd, cppo_vq[str(sd)], split, sub_eps, allow_cert))
        p1_bkt: Dict[str, List[Tuple[float, float]]] = {}
        p1_ep_bkt: Dict[str, Dict[str, List[float]]] = {}
        print(f"[v4.5 Audit] Running Suite A2: {len(p1_jobs)} Prop. 1 OOD logit-scale jobs (N=32)...", flush=True)
        with ProcessPoolExecutor(max_workers=max_workers) as pool:
            for tag, sd, mv, av, m_ep in pool.map(_prop1_logit_worker, p1_jobs):
                p1_bkt.setdefault(tag, []).append((mv, av))
                p1_ep_bkt.setdefault(tag, {})[str(sd)] = m_ep
        prop1_curve = {
            tag: {
                "bler20_met": round(sum(x[0] for x in vs) / len(vs), 5),
                "bler20_async": round(sum(x[1] for x in vs) / len(vs), 5),
                "ep_met": p1_ep_bkt[tag],
            }
            for tag, vs in p1_bkt.items()
        }
        print(f"[v4.5 Audit] Suite A2 Prop. 1 done in {time.perf_counter() - t2:.1f}s.", flush=True)

        # ---- Suite A3: Multi-Scale Zero-Retraining Transfer (20/24/32 UE, 5 paired seeds x N=32) ----
        t3 = time.perf_counter()
        sc_jobs = []
        for sc in C5_SCALES:
            sc_jobs.append((sc, "CG_Type1_PF", -1, CGType1PFBaseline(f"cg_{sc}"), split, sub_eps, allow_cert))
            for sd in V45_SEEDS_5:
                s = str(sd)
                th_c = cppo_vq[s]
                th_e = cem_vq[s]
                sc_jobs.append((sc, "CPPO_DynV_r5", sd, OARCv3CleanPolicy(th_c, True, f"cd5_{sc}_{sd}", "full", C7_OARC_DYNV_R5_CFG), split, sub_eps, allow_cert))
                sc_jobs.append((sc, "CPPO_Static_r5", sd, OARCv3CleanPolicy(th_c, True, f"cs5_{sc}_{sd}", "full", C5_STATIC_R5_CFG), split, sub_eps, allow_cert))
                sc_jobs.append((sc, "CPPO_DynV_r3", sd, OARCv3CleanPolicy(th_c, True, f"cd3_{sc}_{sd}", "full", C5_OARC_DYNV_R3_CFG), split, sub_eps, allow_cert))
                sc_jobs.append((sc, "CPPO_Static_r3", sd, OARCv3CleanPolicy(th_c, True, f"cs3_{sc}_{sd}", "full", C5_STATIC_R3_CFG), split, sub_eps, allow_cert))
                sc_jobs.append((sc, "CEM_Frozen_DynV_r5", sd, OARCv3CleanPolicy(th_e, True, f"ed5_{sc}_{sd}", "full", C7_OARC_DYNV_R5_CFG), split, sub_eps, allow_cert))
                sc_jobs.append((sc, "CEM_Frozen_DynV_r3", sd, OARCv3CleanPolicy(th_e, True, f"ed3_{sc}_{sd}", "full", C5_OARC_DYNV_R3_CFG), split, sub_eps, allow_cert))

        scale_raw: Dict[str, Dict[str, Dict[str, dict]]] = {}
        scale_ep: Dict[str, Dict[str, Dict[str, dict]]] = {}
        print(f"[v4.5 Audit] Running Suite A3: {len(sc_jobs)} cross-scale transfer jobs (20/24/32 UE, N=32)...", flush=True)
        with ProcessPoolExecutor(max_workers=max_workers) as pool:
            for sc, arm, sd, agg, ep_rec in pool.map(_scale_audit_worker, sc_jobs):
                scale_raw.setdefault(sc, {}).setdefault(arm, {})[str(sd)] = agg
                scale_ep.setdefault(sc, {}).setdefault(arm, {})[str(sd)] = ep_rec
        print(f"[v4.5 Audit] Suite A3 cross-scale transfer done in {time.perf_counter() - t3:.1f}s.", flush=True)

        write_json(
            cache_path,
            {
                "loo_ind_raw": loo_ind_raw,
                "loo_ind_ep": loo_ind_ep,
                "loo_sh_raw": loo_sh_raw,
                "loo_sh_ep": loo_sh_ep,
                "prop1_dom": prop1_dom,
                "prop1_curve": prop1_curve,
                "scale_raw": scale_raw,
                "scale_ep": scale_ep,
            },
        )

    # Merge immutable cached `v45_main_cert12.json` reference rows with newly audited LOO arms
    ind_raw_all = {**v45_cert12["ind_raw"], **loo_ind_raw}
    ind_ep_all = {**v45_cert12["ind_ep"], **loo_ind_ep}
    sh_raw_all = {**v45_cert12["sh_raw"], **loo_sh_raw}
    sh_ep_all = {**v45_cert12["sh_ep"], **loo_sh_ep}

    ind_sum = _agg_arms(ind_raw_all)
    sh_sum = _agg_shifts(sh_raw_all, C8_SHIFTS)

    # Exact `PLC P99 Survival (ms)` 95% CIs & Miss-Consequence Breakdown for all newly audited LOO arms + anchors
    plc_p99_ci: Dict[str, dict] = {}
    miss_cons: Dict[str, dict] = {}
    audit_arms_list = (
        "CPPO_DynV_r5",
        "CPPO_Static_r5",
        "CPPO_LOO_NoCRC_r5",
        "CPPO_LOO_NoCBF_DynV",
        "CPPO_LOO_No430ms_r5",
        "CPPO_NoVQ_DynV_r5",
        "CPPO_LOO_LinearUtil_r5",
        "Tuned120_VQDPP_r5_native",
        "CPPO_DynV_r3",
        "CPPO_Static_r3",
        "CPPO_LOO_NoCRC_r3",
        "CPPO_LOO_No430ms_r3",
        "CPPO_NoVQ_DynV_r3",
        "CPPO_LOO_LinearUtil_r3",
        "Tuned120_VQDPP_r3",
        "CG_Type1_PF",
    )
    for arm in audit_arms_list:
        sds = ["-1"] if "-1" in ind_ep_all[arm] else [str(sd) for sd in E3_SEEDS_10]
        mat = []
        for s in sds:
            by_e: Dict[int, List[float]] = {ep: [] for ep in episodes}
            for r in ind_ep_all[arm][s]:
                if r.get("plc_p99_surv") is not None:
                    by_e[int(r["ep"])].append(float(r["plc_p99_surv"]))
            mat.append([sum(by_e[ep]) / float(len(by_e[ep])) if by_e[ep] else 100.0 for ep in episodes])
        plc_p99_ci[arm] = clustered_mean_ci(mat)
        miss_cons[arm] = compute_miss_consequence_breakdown(ind_ep_all[arm])

    # ---- Clustered Paired Bootstrap Helpers (Exact 1-to-1 Pairing on `CERT12 [2512..2575]`) ----
    def _ind_cl(arm: str, key: str, sds: Sequence[int] = E3_SEEDS_10) -> List[List[float]]:
        if "-1" in ind_ep_all[arm]:
            return [_cluster_ind_by_ep(ind_ep_all[arm]["-1"], episodes, key)]
        return [_cluster_ind_by_ep(ind_ep_all[arm][str(sd)], episodes, key) for sd in sds]

    def _s3_cl(arm: str, key: str = "met", sds: Sequence[int] = E3_SEEDS_10) -> List[List[float]]:
        if "-1" in sh_ep_all[arm]:
            return [[sum(sh_ep_all[arm]["-1"][rg][i][key] for rg in C5_STRESS_3) / 3.0 for i in range(len(episodes))]]
        return [[sum(sh_ep_all[arm][str(sd)][rg][i][key] for rg in C5_STRESS_3) / 3.0 for i in range(len(episodes))] for sd in sds]

    def _sh_rg(arm: str, rg: str, key: str = "met", sds: Sequence[int] = E3_SEEDS_10) -> List[List[float]]:
        if "-1" in sh_ep_all[arm]:
            return [[r[key] for r in sh_ep_all[arm]["-1"][rg]]]
        return [[r[key] for r in sh_ep_all[arm][str(sd)][rg]] for sd in sds]

    # Family L1: Complete LOO Tests for BOTH `r=5` and `r=3` (`14` tests, Holm-Bonferroni FWER <= 0.05)
    loo_boots = {
        "LOO_r5_minus_DynV_stress3": clustered_paired_bootstrap_es(_s3_cl("CPPO_DynV_r5"), _s3_cl("CPPO_Static_r5")),
        "LOO_r5_minus_CRC_olla": clustered_paired_bootstrap_es(_sh_rg("CPPO_DynV_r5", "phy_olla_inspired_shock"), _sh_rg("CPPO_LOO_NoCRC_r5", "phy_olla_inspired_shock")),
        "LOO_r5_minus_CRC_stress3": clustered_paired_bootstrap_es(_s3_cl("CPPO_DynV_r5"), _s3_cl("CPPO_LOO_NoCRC_r5")),
        "LOO_r5_minus_CBF_stress3": clustered_paired_bootstrap_es(_s3_cl("CPPO_DynV_r5"), _s3_cl("CPPO_LOO_NoCBF_DynV")),
        "LOO_r5_minus_CBF_tighten": clustered_paired_bootstrap_es(_sh_rg("CPPO_DynV_r5", "ood_sla_tighten_pure"), _sh_rg("CPPO_LOO_NoCBF_DynV", "ood_sla_tighten_pure")),
        "LOO_r5_minus_430ms_stress3": clustered_paired_bootstrap_es(_s3_cl("CPPO_DynV_r5"), _s3_cl("CPPO_LOO_No430ms_r5")),
        "LOO_r5_minus_VQ_async": clustered_paired_bootstrap_es(_ind_cl("CPPO_DynV_r5", "async"), _ind_cl("CPPO_NoVQ_DynV_r5", "async")),
        "LOO_r5_minus_BoundedUtil_k1_stress3": clustered_paired_bootstrap_es(_s3_cl("CPPO_DynV_r5"), _s3_cl("CPPO_LOO_LinearUtil_r5")),
        "LOO_r3_minus_DynV_stress3": clustered_paired_bootstrap_es(_s3_cl("CPPO_DynV_r3"), _s3_cl("CPPO_Static_r3")),
        "LOO_r3_minus_CRC_olla": clustered_paired_bootstrap_es(_sh_rg("CPPO_DynV_r3", "phy_olla_inspired_shock"), _sh_rg("CPPO_LOO_NoCRC_r3", "phy_olla_inspired_shock")),
        "LOO_r3_minus_CBF_tighten": clustered_paired_bootstrap_es(_sh_rg("CPPO_DynV_r3", "ood_sla_tighten_pure"), _sh_rg("CPPO_LOO_NoCBF_DynV", "ood_sla_tighten_pure")),
        "LOO_r3_minus_CBF_stress3": clustered_paired_bootstrap_es(_s3_cl("CPPO_DynV_r3"), _s3_cl("CPPO_LOO_NoCBF_DynV")),
        "LOO_r3_minus_430ms_stress3": clustered_paired_bootstrap_es(_s3_cl("CPPO_DynV_r3"), _s3_cl("CPPO_LOO_No430ms_r3")),
        "LOO_r3_minus_BoundedUtil_k1_stress3": clustered_paired_bootstrap_es(_s3_cl("CPPO_DynV_r3"), _s3_cl("CPPO_LOO_LinearUtil_r3")),
    }
    _apply_holm_inplace(loo_boots)

    # Family L2: Proposition 1 OOD `k=8` Bounded vs Linear + Cross-Scale Zero-Retrain Tests (`11` tests)
    def _p1_cl(tag: str) -> List[List[float]]:
        return [prop1_curve[tag]["ep_met"][str(sd)] for sd in V45_SEEDS_5]

    def _sc_cl(sc: str, arm: str, key: str) -> List[List[float]]:
        if "-1" in scale_ep[sc][arm]:
            return [scale_ep[sc][arm]["-1"][key]]
        return [scale_ep[sc][arm][str(sd)][key] for sd in V45_SEEDS_5]

    prop1_and_scale_boots = {
        "PROP1_r5_k8_Bounded_vs_Linear_bler20": clustered_paired_bootstrap_es(_p1_cl("r5_bounded_tanh_k8"), _p1_cl("r5_linear_scaled_k8")),
        "PROP1_r3_k8_Bounded_vs_Linear_bler20": clustered_paired_bootstrap_es(_p1_cl("r3_bounded_tanh_k8"), _p1_cl("r3_linear_scaled_k8")),
        "SCALE_20ue_CPPO_r5_DynV_vs_Static_s2": clustered_paired_bootstrap_es(_sc_cl("load_20ue", "CPPO_DynV_r5", "stress2_met"), _sc_cl("load_20ue", "CPPO_Static_r5", "stress2_met")),
        "SCALE_20ue_CPPO_r3_DynV_vs_Static_s2": clustered_paired_bootstrap_es(_sc_cl("load_20ue", "CPPO_DynV_r3", "stress2_met"), _sc_cl("load_20ue", "CPPO_Static_r3", "stress2_met")),
        "SCALE_20ue_CPPO_r5_vs_CG_nom_async": clustered_paired_bootstrap_es(_sc_cl("load_20ue", "CPPO_DynV_r5", "nom_async"), _sc_cl("load_20ue", "CG_Type1_PF", "nom_async")),
        "SCALE_24ue_CPPO_r5_DynV_vs_Static_s2": clustered_paired_bootstrap_es(_sc_cl("bw30_24ue", "CPPO_DynV_r5", "stress2_met"), _sc_cl("bw30_24ue", "CPPO_Static_r5", "stress2_met")),
        "SCALE_24ue_CPPO_r3_DynV_vs_Static_s2": clustered_paired_bootstrap_es(_sc_cl("bw30_24ue", "CPPO_DynV_r3", "stress2_met"), _sc_cl("bw30_24ue", "CPPO_Static_r3", "stress2_met")),
        "SCALE_24ue_CPPO_r5_vs_CG_nom_async": clustered_paired_bootstrap_es(_sc_cl("bw30_24ue", "CPPO_DynV_r5", "nom_async"), _sc_cl("bw30_24ue", "CG_Type1_PF", "nom_async")),
        "SCALE_32ue_CPPO_r5_DynV_vs_Static_s2": clustered_paired_bootstrap_es(_sc_cl("bw40_32ue", "CPPO_DynV_r5", "stress2_met"), _sc_cl("bw40_32ue", "CPPO_Static_r5", "stress2_met")),
        "SCALE_32ue_CPPO_r3_DynV_vs_Static_s2": clustered_paired_bootstrap_es(_sc_cl("bw40_32ue", "CPPO_DynV_r3", "stress2_met"), _sc_cl("bw40_32ue", "CPPO_Static_r3", "stress2_met")),
        "SCALE_32ue_CPPO_r5_vs_CG_nom_async": clustered_paired_bootstrap_es(_sc_cl("bw40_32ue", "CPPO_DynV_r5", "nom_async"), _sc_cl("bw40_32ue", "CG_Type1_PF", "nom_async")),
    }
    _apply_holm_inplace(prop1_and_scale_boots)

    # Aggregate multi-scale table nicely
    scale_sum: Dict[str, Dict[str, dict]] = {}
    for sc in C5_SCALES:
        scale_sum[sc] = {}
        for arm, sd_map in scale_raw[sc].items():
            recs = list(sd_map.values())
            n = float(len(recs))
            scale_sum[sc][arm] = {
                "n_seeds": len(recs),
                **{k: round(sum(float(r[k]) for r in recs) / n, 5) for k in recs[0].keys()},
            }

    # Strip heavy per-episode arrays from compact summary JSON (full raw arrays remain in `audit_cache_cert12.json`)
    prop1_curve_compact = {
        k: {"bler20_met": v["bler20_met"], "bler20_async": v["bler20_async"]}
        for k, v in prop1_curve.items()
    }

    summary = {
        "audit_type": "READ_ONLY_INFERENCE_ONLY_ZERO_RETRAIN_SUPPLEMENTARY_AUDIT",
        "frozen_bundle_sha256": sha256_file(V45_TRAINED_BUNDLE),
        "v4_locks_verified": v4_n,
        "v45_locks_verified": v45_n,
        "episodes_loo": [episodes[0], episodes[-1], len(episodes)],
        "episodes_prop1_and_scale": [sub_eps[0], sub_eps[-1], len(sub_eps)],
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "ind_summary": {k: ind_sum[k] for k in audit_arms_list},
        "shift_summary": {k: {rg: sh_sum[rg][k] for rg in C8_SHIFTS} for k in audit_arms_list},
        "plc_p99_ci": plc_p99_ci,
        "miss_consequence": miss_cons,
        "prop1_same_state_dominance_10sd": prop1_dom,
        "prop1_ood_logit_curve_n32": prop1_curve_compact,
        "scale_summary_n32": scale_sum,
        "loo_boots": loo_boots,
        "prop1_and_scale_boots": prop1_and_scale_boots,
    }
    write_json(out_dir / "summary_readonly_audit.json", summary)
    _write_audit_report(out_dir / "REPORT_READONLY_AUDIT.md", summary)
    print(f"[v4.5 Audit] DONE in {summary['elapsed_seconds']}s -> {out_dir / 'REPORT_READONLY_AUDIT.md'}", flush=True)
    return summary


def _write_audit_report(path: Path, s: dict) -> None:
    ind = s["ind_summary"]
    sh = s["shift_summary"]
    p99 = s["plc_p99_ci"]
    mc = s["miss_consequence"]
    dom = s["prop1_same_state_dominance_10sd"]
    p1c = s["prop1_ood_logit_curve_n32"]
    sc = s["scale_summary_n32"]

    def s3_mean(arm: str) -> float:
        return sum(sh[arm][rg]["all_slas_met_frac_mean"] for rg in C5_STRESS_3) / 3.0

    lines = [
        "# Stage `v4.5-StdRL` Pure Read-Only Inference-Only Supplementary Audit (`0` Retraining)",
        "",
        f"- **Elapsed**: `{s['elapsed_seconds']} s` | **Frozen Bundle SHA-256**: `{s['frozen_bundle_sha256']}`",
        f"- **Prior Frozen Locks Untouched**: `{s['v4_locks_verified']}` `v4` + `{s['v45_locks_verified']}` `v4.5-StdRL` = **`{s['v4_locks_verified'] + s['v45_locks_verified']} / 71`**",
        f"- **Data Scope**: Pure inference-only evaluation of ALREADY FROZEN `CPPO-PID-DualGAE` weights on `CERT12 [{s['episodes_loo'][0]}..{s['episodes_loo'][1]}]` (`N = {s['episodes_loo'][2]}` for LOO; `N = {s['episodes_prop1_and_scale'][2]}` for Prop. 1 & Cross-Scale). **Zero weights, hyperparameters, or gates were modified.**",
        "",
        "## 1. Unified 7-Way Leave-One-Out (LOO) Ablation Table on `CPPO-PID-DualGAE` (`10` Seeds x `N = 64`)",
        "",
        "### 1.1 Safety-First Default (`CPPO_DynV_r5`, `r_min = 5`)",
        "",
        "| Variant | Removed Pillar | In-Dist Met% | Slips / Total | Async% | PLC P99 [95% CI] (ms) | `BLER20` | `OLLA` | `Recov28%` | **3-Stress Mean** | `SLA Tighten` |",
        "|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|",
    ]
    r5_rows = [
        ("CPPO_DynV_r5", "None (**Full Default**)"),
        ("CPPO_Static_r5", "`-DynV` (Prop. 1–3 online modulation)"),
        ("CPPO_LOO_NoCRC_r5", "`-CRC` (Prop. 3 conformal risk term `c_crc=0`)"),
        ("CPPO_LOO_NoCBF_DynV", "`-CBF` (`r_min=-1`, Lex-CBF barrier OFF)"),
        ("CPPO_LOO_No430ms_r5", "`-4.30ms` (exact periodic feasibility OFF)"),
        ("CPPO_NoVQ_DynV_r5", "`-VQ` (Lyapunov virtual queue OFF)"),
        ("CPPO_LOO_LinearUtil_r5", "`-BoundedUtil` (linear scaling `k=1x`)"),
        ("Tuned120_VQDPP_r5_native", "`-RL` (native 120-ep VQ-DPP rule)"),
    ]
    for arm, desc in r5_rows:
        im = ind[arm]
        c = p99[arm]
        m = mc[arm]
        b = sh[arm]["imp_high_bler_20pct"]["all_slas_met_frac_mean"]
        o = sh[arm]["phy_olla_inspired_shock"]["all_slas_met_frac_mean"]
        r = sh[arm]["ns_bler_recover_28pct_10s"]["all_slas_met_frac_mean"]
        t = sh[arm]["ood_sla_tighten_pure"]["all_slas_met_frac_mean"]
        p99_s = f"{c['mean']:.2f} [{c['ci95_low']:.2f}, {c['ci95_high']:.2f}]" if c["mean"] is not None else ">100"
        lines.append(
            f"| `{arm}` | {desc} | {im['all_slas_met_frac_mean']*100:.1f}% | "
            f"{m['slipped_episodes']}/{m['total_rollouts']} ({m['slip_rate_pct']:.2f}%) | "
            f"{im['async_event_rate_mean']*100:.2f}% | {p99_s} | {b*100:.1f}% | {o*100:.1f}% | {r*100:.1f}% | "
            f"**{s3_mean(arm)*100:.1f}%** | {t*100:.1f}% |"
        )

    lines.extend([
        "",
        "### 1.2 Efficiency-First Operating Point (`CPPO_DynV_r3`, `r_min = 3`)",
        "",
        "| Variant | Removed Pillar | In-Dist Met% | Slips / Total | Async% | PLC P99 [95% CI] (ms) | `BLER20` | `OLLA` | `Recov28%` | **3-Stress Mean** | `SLA Tighten` |",
        "|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|",
    ])
    r3_rows = [
        ("CPPO_DynV_r3", "None (**Full Efficiency**)"),
        ("CPPO_Static_r3", "`-DynV` (Prop. 1–3 online modulation)"),
        ("CPPO_LOO_NoCRC_r3", "`-CRC` (Prop. 3 conformal risk term `c_crc=0`)"),
        ("CPPO_LOO_NoCBF_DynV", "`-CBF` (`r_min=-1`, Lex-CBF barrier OFF)"),
        ("CPPO_LOO_No430ms_r3", "`-4.30ms` (exact periodic feasibility OFF)"),
        ("CPPO_NoVQ_DynV_r3", "`-VQ` (Lyapunov virtual queue OFF)"),
        ("CPPO_LOO_LinearUtil_r3", "`-BoundedUtil` (linear scaling `k=1x`)"),
        ("Tuned120_VQDPP_r3", "`-RL` (120-ep VQ-DPP rule)"),
    ]
    for arm, desc in r3_rows:
        im = ind[arm]
        c = p99[arm]
        m = mc[arm]
        b = sh[arm]["imp_high_bler_20pct"]["all_slas_met_frac_mean"]
        o = sh[arm]["phy_olla_inspired_shock"]["all_slas_met_frac_mean"]
        r = sh[arm]["ns_bler_recover_28pct_10s"]["all_slas_met_frac_mean"]
        t = sh[arm]["ood_sla_tighten_pure"]["all_slas_met_frac_mean"]
        p99_s = f"{c['mean']:.2f} [{c['ci95_low']:.2f}, {c['ci95_high']:.2f}]" if c["mean"] is not None else ">100"
        lines.append(
            f"| `{arm}` | {desc} | {im['all_slas_met_frac_mean']*100:.1f}% | "
            f"{m['slipped_episodes']}/{m['total_rollouts']} ({m['slip_rate_pct']:.2f}%) | "
            f"{im['async_event_rate_mean']*100:.2f}% | {p99_s} | {b*100:.1f}% | {o*100:.1f}% | {r*100:.1f}% | "
            f"**{s3_mean(arm)*100:.1f}%** | {t*100:.1f}% |"
        )

    lines.extend([
        "",
        "## 2. LOO Paired Clustered Bootstrap & Holm-Bonferroni FWER (`14` Tests, `4,000` Resamples)",
        "",
        "| Test (`Full - Ablated`) | Mean Diff | 95% CI | **Cohen's d_z** | Ep W/T/L | Raw p | **Holm p** | Sig |",
        "|---|---:|---|---:|---:|---:|---:|:---:|",
    ])
    for k, b in s["loo_boots"].items():
        lines.append(
            f"| `{k}` | {b['mean_diff']*100:+.2f} pp | [{b['ci95_low']*100:+.2f}, {b['ci95_high']*100:+.2f}] pp | "
            f"**{b['cohens_dz']:+.2f}** | `{b['ep_win_tie_loss']}` | `{b['boot_p_raw_str']}` | **`{b['p_holm_str']}`** | `{b['sig_holm_005']}` |"
        )

    lines.extend([
        "",
        "## 3. Proposition 1 Bounded-Utility (`V(t)*tanh`) vs Linear Scaling Under OOD Logit Surge (`CPPO` Weights)",
        "",
        "| Scale `k` | Same-State VQ Dom (`10` sd): `V*tanh` vs `Linear` | `r=5` `BLER20` Met: `V*tanh` vs `Linear` | `r=3` `BLER20` Met: `V*tanh` vs `Linear` |",
        "|---:|---:|---:|---:|",
    ])
    for k in (1, 2, 4, 8):
        db = dom["bounded_tanh"][f"k_{k}"] * 100.0
        dl = dom["linear_scaled"][f"k_{k}"] * 100.0
        r5b = p1c[f"r5_bounded_tanh_k{k}"]["bler20_met"] * 100.0
        r5l = p1c[f"r5_linear_scaled_k{k}"]["bler20_met"] * 100.0
        r3b = p1c[f"r3_bounded_tanh_k{k}"]["bler20_met"] * 100.0
        r3l = p1c[f"r3_linear_scaled_k{k}"]["bler20_met"] * 100.0
        lines.append(f"| `{k}x` | **{db:.1f}%** vs {dl:.1f}% | **{r5b:.1f}%** vs {r5l:.1f}% | **{r3b:.1f}%** vs {r3l:.1f}% |")

    lines.extend([
        "",
        "## 4. Multi-Scale Zero-Retraining Transfer (`20 / 24 / 32 UE`, `5` Paired Seeds x `N = 32`)",
        "",
        "| Scale | Arm | Nom Met% | Nom Async% | Nom W-UE% | `BLER20` Met% | `OLLA` Met% | **2-Stress Mean** |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ])
    scale_order = ("CPPO_DynV_r5", "CPPO_Static_r5", "CPPO_DynV_r3", "CPPO_Static_r3", "CEM_Frozen_DynV_r5", "CEM_Frozen_DynV_r3", "CG_Type1_PF")
    for sc_name in C5_SCALES:
        for arm in scale_order:
            r = sc[sc_name][arm]
            lines.append(
                f"| `{sc_name}` | `{arm}` | {r['nom_met']*100:.1f}% | {r['nom_async']*100:.2f}% | "
                f"{r['nom_wue']*100:.2f}% | {r['bler20_met']*100:.1f}% | {r['olla_met']*100:.1f}% | **{r['stress2_met']*100:.1f}%** |"
            )

    lines.extend([
        "",
        "## 5. Prop. 1 (`k=8x`) & Cross-Scale Paired Clustered Bootstrap (`11` Tests, Holm-Bonferroni FWER)",
        "",
        "| Test | Mean Diff | 95% CI | **Cohen's d_z** | Ep W/T/L | Raw p | **Holm p** | Sig |",
        "|---|---:|---|---:|---:|---:|---:|:---:|",
    ])
    for k, b in s["prop1_and_scale_boots"].items():
        lines.append(
            f"| `{k}` | {b['mean_diff']*100:+.2f} pp | [{b['ci95_low']*100:+.2f}, {b['ci95_high']*100:+.2f}] pp | "
            f"**{b['cohens_dz']:+.2f}** | `{b['ep_win_tie_loss']}` | `{b['boot_p_raw_str']}` | **`{b['p_holm_str']}`** | `{b['sig_holm_005']}` |"
        )

    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Read-Only Inference-Only Supplementary Audit on Frozen v4.5-StdRL CPPO Weights")
    parser.add_argument("--max-workers", type=int, default=16)
    args = parser.parse_args()
    run_v45_readonly_audit(max_workers=args.max_workers)


if __name__ == "__main__":
    main()
