"""Round-2 `DEV [1000..1015]` Verification for `P1-1` Exact Delayed Credit + Calibrated `T1` (`T4` & `T5`).

ZERO `CERT` access! ZERO edits to any of the `74/74` frozen locks or `v4.6-R1` artifacts!
Reuses cached `v4.5`, `CEM`, and `T1` DEV metrics directly from `summary_v46_dev.json` to save compute,
and trains ONLY `2` arms x `5` paired seeds `11..55` (`10` parallel jobs, `960` eps exact, strictly `16 UE` 3 regimes):
  - `T4_ExactCredit_Calib`: `T1` + calibrated `cost_adv_std_floor=0.18` & `safe_integral_decay=0.965`
                            + `P1-1` exact `grant_batch` async & `prot_skip_hist` miss back-attribution;
  - `T5_ExactCredit_Robust`: `T4` + risk-averse physical safety cost weights (`miss=1.85, pos_drift=0.14`,
                             `lam_min=0.40`) + light `wd=5e-4` & `scalar_lr_scale=0.60`.

Strict Pre-Registered Dual-Axis Pareto Dominance Gate on `DEV [1000..1015]` (`5` seeds):
  1. `r=5` `In-Dist Met == 100.0%` AND `Async >= 70.0%` (`>= +1.45 pp` over `v4.5 68.55%`) with `Spread <= 3.0 pp`;
  2. `r=5` `3-Stress Mean >= 91.5%` (within `1.4 pp` of `v4.5 92.9%` AND `> CEM 89.6%` AND `> T1 90.0%`);
  3. `r=5` `mix_plc_heavy >= 66.5%` (`> CEM 66.28%` and `>> v4.5 63.24%`) AND `multicell_ici >= 96.0%`;
  4. `r=3` `Async >= 76.0%` AND `3-Stress >= 82.0%`.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
from pathlib import Path
import statistics
import time
from typing import Dict, List

from r20_6g_tsn.hetero_vq.config import write_json
from r20_6g_tsn.hetero_vq.oarc_v3_clean_v4 import OARCv3CleanPolicy
from r20_6g_tsn.hetero_vq.probes_e1 import DEV_EPISODES
from r20_6g_tsn.hetero_vq.stage_c4_pareto_and_power_v4 import _agg_arms, _agg_shifts
from r20_6g_tsn.hetero_vq.stage_c5_oarc_dynv_closure_v4 import (
    C5_OARC_DYNV_R3_CFG,
    C5_SCALES,
    C5_STATIC_R5_CFG,
    C5_STRESS_3,
)
from r20_6g_tsn.hetero_vq.stage_c7_hardening_v4 import C7_OARC_DYNV_R5_CFG
from r20_6g_tsn.hetero_vq.stage_c8_v4_freeze_v4 import C8_SHIFTS, _c8_main_worker
from r20_6g_tsn.hetero_vq.verify_v4_final_freeze import _check_protocol_hashes
from r20_6g_tsn.std_rl.cppo_exact_credit_v46r2 import (
    CPPOExactCreditR2Config,
    train_cppo_exact_credit_v46r2,
)
from r20_6g_tsn.std_rl.stage_v45_readonly_audit import (
    AUDIT_OUT_DIR,
    _scale_audit_worker,
    verify_all_71_prior_locks_untouched,
)
from r20_6g_tsn.std_rl.stage_v45_stdrl_successor import (
    V45_EXTVAL_REGIMES,
    V45_SEEDS_5,
    _extval_worker,
)
from r20_6g_tsn.std_rl.stage_v46_dev_tuning import V46_DEV_DIR


V46R2_DIR = Path("r20_6g_tsn/artifacts/v46r2_exact_credit_dev_20261128")
V46R2_BUNDLE = V46R2_DIR / "v46r2_dev_trained_bundle.json"

CFG_T4_EXACT_CALIB = CPPOExactCreditR2Config(
    cost_adv_std_floor=0.18,
    safe_integral_decay=0.965,
    lam_init=0.65,
    lam_min=0.25,
    lam_max=2.2,
    miss_cost_weight=1.40,
    pos_drift_weight=0.08,
    q_level_weight=0.015,
    actor_weight_decay=0.0,
    scalar_lr_scale=1.0,
)

CFG_T5_EXACT_ROBUST = CPPOExactCreditR2Config(
    cost_adv_std_floor=0.18,
    safe_integral_decay=0.975,
    lam_init=0.80,
    lam_min=0.40,
    lam_max=2.2,
    miss_cost_weight=1.85,
    pos_drift_weight=0.14,
    q_level_weight=0.022,
    actor_weight_decay=0.0005,
    scalar_lr_scale=0.60,
)

R2_CFGS: Dict[str, CPPOExactCreditR2Config] = {
    "T4_ExactCredit_Calib": CFG_T4_EXACT_CALIB,
    "T5_ExactCredit_Robust": CFG_T5_EXACT_ROBUST,
}


def _train_r2_worker(args):
    arm, sd = args
    th, meta = train_cppo_exact_credit_v46r2(seed=sd, cfg=R2_CFGS[arm], tag=arm)
    return arm, sd, th, meta


def run_v46r2_dev(max_workers: int = 12) -> dict:
    t0 = time.perf_counter()
    v4_n, v45_n = verify_all_71_prior_locks_untouched()
    aud_n = _check_protocol_hashes(AUDIT_OUT_DIR / "PROTOCOL.md")
    assert v4_n + v45_n + aud_n == 74
    print(f"[v4.6-R2 DEV] Verified ALL 74/74 prior frozen locks untouched.", flush=True)

    r1_summary = json.loads((V46_DEV_DIR / "summary_v46_dev.json").read_text(encoding="utf-8"))
    V46R2_DIR.mkdir(parents=True, exist_ok=True)

    if V46R2_BUNDLE.exists():
        bundle = json.loads(V46R2_BUNDLE.read_text(encoding="utf-8"))
        print(f"[v4.6-R2 DEV] Loaded cached R2 trained bundle: {V46R2_BUNDLE}", flush=True)
    else:
        jobs = [(arm, sd) for arm in R2_CFGS for sd in V45_SEEDS_5]
        ckpts: Dict[str, Dict[str, List[float]]] = {}
        metas: Dict[str, Dict[str, dict]] = {}
        print(f"[v4.6-R2 DEV] Training {len(jobs)} jobs (T4 & T5 x 5 seeds, 960 eps, TRAIN [0..911] ONLY)...", flush=True)
        with ProcessPoolExecutor(max_workers=max_workers) as pool:
            for arm, sd, th, meta in pool.map(_train_r2_worker, jobs):
                ckpts.setdefault(arm, {})[str(sd)] = th
                metas.setdefault(arm, {})[str(sd)] = meta
                print(
                    f"  [TRAIN] {arm} sd={sd} ({meta['wall_seconds']}s) | "
                    f"val={meta['train_val_all_met']*100:.1f}%/{meta['train_val_async']*100:.2f}% "
                    f"it={meta['selected_iter']}/{meta['last_iter']} lam={meta['final_pid_lam']} "
                    f"||w||={meta['mlp_w_norm']} attrs=({meta['exact_async_attrs']},{meta['exact_miss_attrs']})",
                    flush=True,
                )
        bundle = {
            "split": "TRAIN[0..911]_16UE_ONLY_ZERO_DEV_CERT_LEAKAGE",
            "elapsed_seconds": round(time.perf_counter() - t0, 2),
            "checkpoints": ckpts,
            "meta": metas,
        }
        write_json(V46R2_BUNDLE, bundle)
        print(f"[v4.6-R2 DEV] Training finished in {bundle['elapsed_seconds']}s.", flush=True)

    split, episodes, allow_cert = "dev", DEV_EPISODES, False

    # 1. Main `16 UE` DEV eval (`T4` & `T5` ONLY — `v4.5 / CEM / T1` loaded from immutable R1 summary!)
    t1 = time.perf_counter()
    main_jobs = []
    for fam in R2_CFGS:
        for sd in V45_SEEDS_5:
            th = bundle["checkpoints"][fam][str(sd)]
            main_jobs.append((f"{fam}_DynV_r5", sd, OARCv3CleanPolicy(th, True, f"m5_{fam}_{sd}", "full", C7_OARC_DYNV_R5_CFG), C8_SHIFTS, split, episodes, allow_cert))
            main_jobs.append((f"{fam}_DynV_r3", sd, OARCv3CleanPolicy(th, True, f"m3_{fam}_{sd}", "full", C5_OARC_DYNV_R3_CFG), C8_SHIFTS, split, episodes, allow_cert))
            main_jobs.append((f"{fam}_Static_r5", sd, OARCv3CleanPolicy(th, True, f"s5_{fam}_{sd}", "full", C5_STATIC_R5_CFG), C5_STRESS_3, split, episodes, allow_cert))

    ind_raw, sh_raw = {}, {}
    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        for arm, sd, i3, _, sa, _ in pool.map(_c8_main_worker, main_jobs):
            ind_raw.setdefault(arm, {})[str(sd)] = i3
            sh_raw.setdefault(arm, {})[str(sd)] = sa
    print(f"[v4.6-R2 DEV] Main DEV eval ({len(main_jobs)} jobs) done in {time.perf_counter() - t1:.1f}s.", flush=True)

    # 2. External Validity DEV
    t2 = time.perf_counter()
    ext_jobs = []
    for fam in R2_CFGS:
        for sd in V45_SEEDS_5:
            th = bundle["checkpoints"][fam][str(sd)]
            ext_jobs.append((f"{fam}_DynV_r5", sd, OARCv3CleanPolicy(th, True, f"e5_{fam}_{sd}", "full", C7_OARC_DYNV_R5_CFG), split, episodes, allow_cert))
            ext_jobs.append((f"{fam}_DynV_r3", sd, OARCv3CleanPolicy(th, True, f"e3_{fam}_{sd}", "full", C5_OARC_DYNV_R3_CFG), split, episodes, allow_cert))
    ext_raw = {}
    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        for arm, sd, amap, _ in pool.map(_extval_worker, ext_jobs):
            ext_raw.setdefault(arm, {})[str(sd)] = amap
    print(f"[v4.6-R2 DEV] External validity DEV done in {time.perf_counter() - t2:.1f}s.", flush=True)

    # 3. Multi-Scale Transfer DEV (`load_20ue`, `bw30_24ue`, `bw40_32ue`)
    t3 = time.perf_counter()
    sc_jobs = []
    for sc in C5_SCALES:
        for fam in R2_CFGS:
            for sd in V45_SEEDS_5:
                th = bundle["checkpoints"][fam][str(sd)]
                sc_jobs.append((sc, f"{fam}_DynV_r5", sd, OARCv3CleanPolicy(th, True, f"sc5_{fam}_{sc}_{sd}", "full", C7_OARC_DYNV_R5_CFG), split, episodes, allow_cert))
                sc_jobs.append((sc, f"{fam}_DynV_r3", sd, OARCv3CleanPolicy(th, True, f"sc3_{fam}_{sc}_{sd}", "full", C5_OARC_DYNV_R3_CFG), split, episodes, allow_cert))
    scale_raw: Dict[str, Dict[str, Dict[str, dict]]] = {}
    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        for sc, arm, sd, agg, _ in pool.map(_scale_audit_worker, sc_jobs):
            scale_raw.setdefault(sc, {}).setdefault(arm, {})[str(sd)] = agg
    print(f"[v4.6-R2 DEV] Cross-scale DEV done in {time.perf_counter() - t3:.1f}s.", flush=True)

    # Merge R2 with immutable R1 reference rows (`CPPO_v45_Base`, `CEM_v4_Frozen`, `T1_P01_P13`)
    ind_sum = {**r1_summary["ind_summary"], **_agg_arms(ind_raw)}
    sh_r2 = _agg_shifts(sh_raw, C8_SHIFTS)
    sh_sum = {rg: {**r1_summary["shift_summary"][rg], **sh_r2[rg]} for rg in C8_SHIFTS}
    ext_r2 = _agg_shifts(ext_raw, V45_EXTVAL_REGIMES)
    ext_sum = {rg: {**r1_summary["ext_summary"][rg], **ext_r2[rg]} for rg in V45_EXTVAL_REGIMES}

    seed_disp = dict(r1_summary["seed_dispersion"])
    for arm, sd_map in ind_raw.items():
        asys = [sd_map[str(sd)]["async_event_rate"] for sd in V45_SEEDS_5]
        s3s = [sum(sh_raw[arm][str(sd)][rg]["all_slas_met_frac"] for rg in C5_STRESS_3) / 3.0 for sd in V45_SEEDS_5]
        seed_disp[arm] = {
            "async_mean": round(sum(asys) / len(asys), 5),
            "async_std": round(statistics.stdev(asys), 5),
            "async_min": round(min(asys), 5),
            "async_max": round(max(asys), 5),
            "async_spread": round(max(asys) - min(asys), 5),
            "stress3_mean": round(sum(s3s) / len(s3s), 5),
            "per_seed_async": {str(sd): round(sd_map[str(sd)]["async_event_rate"], 5) for sd in V45_SEEDS_5},
        }

    scale_sum = {sc: dict(r1_summary["scale_summary"][sc]) for sc in C5_SCALES}
    for sc in C5_SCALES:
        for arm, sd_map in scale_raw[sc].items():
            recs = list(sd_map.values())
            n = float(len(recs))
            scale_sum[sc][arm] = {k: round(sum(float(r[k]) for r in recs) / n, 5) for k in recs[0].keys()}

    train_diag = dict(r1_summary["train_diagnostics"])
    for fam in R2_CFGS:
        recs = [bundle["meta"][fam][str(sd)] for sd in V45_SEEDS_5]
        train_diag[fam] = {
            "mean_wall_s": round(sum(r["wall_seconds"] for r in recs) / len(recs), 1),
            "mean_w_norm": round(sum(r["mlp_w_norm"] for r in recs) / len(recs), 2),
            "mean_w_vq": round(sum(r["learned_w_vq"] for r in recs) / len(recs), 3),
            "final_lams": [r["final_pid_lam"] for r in recs],
            "selected_iters": [r["selected_iter"] for r in recs],
            "strict_100pct_count": sum(1 for r in recs if r["selection_tier"] == "Strict_100pct_train_val"),
        }

    # Evaluate Pre-Registered Dual-Axis Pareto Dominance Gate on `T4` & `T5`
    gates: Dict[str, dict] = {}
    for fam in R2_CFGS:
        a5 = f"{fam}_DynV_r5"
        a3 = f"{fam}_DynV_r3"
        s3_r5 = sum(sh_sum[rg][a5]["all_slas_met_frac_mean"] for rg in C5_STRESS_3) / 3.0
        s3_r3 = sum(sh_sum[rg][a3]["all_slas_met_frac_mean"] for rg in C5_STRESS_3) / 3.0
        g1 = (ind_sum[a5]["all_slas_met_frac_mean"] >= 0.999) and (seed_disp[a5]["async_mean"] >= 0.700) and (seed_disp[a5]["async_spread"] <= 0.030)
        g2 = s3_r5 >= 0.915
        g3 = (ext_sum["mix_plc_heavy"][a5]["async_event_rate_mean"] >= 0.665) and (ext_sum["multicell_ici_surge"][a5]["all_slas_met_frac_mean"] >= 0.960)
        g4 = (seed_disp[a3]["async_mean"] >= 0.760) and (s3_r3 >= 0.820)
        gates[fam] = {
            "G1_r5_async_and_spread": bool(g1),
            "G2_r5_stress3_ge_915": bool(g2),
            "G3_ext_mix_and_ici": bool(g3),
            "G4_r3_async_and_stress3": bool(g4),
            "DUAL_AXIS_DOMINANCE_PASS": bool(g1 and g2 and g3 and g4),
        }

    summary = {
        "split": "DEV_1000_1015_N16_ROUND2_ZERO_CERT_ACCESS",
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "prior_locks_verified": 74,
        "gates": gates,
        "train_diagnostics": train_diag,
        "ind_summary": ind_sum,
        "shift_summary": sh_sum,
        "ext_summary": ext_sum,
        "scale_summary": scale_sum,
        "seed_dispersion": seed_disp,
    }
    write_json(V46R2_DIR / "summary_v46r2_dev.json", summary)
    _write_r2_report(V46R2_DIR / "REPORT_V46R2_DEV.md", summary)
    print(f"[v4.6-R2 DEV] DONE in {summary['elapsed_seconds']}s | Gates: {gates}", flush=True)
    return summary


def _write_r2_report(path: Path, s: dict) -> None:
    ind = s["ind_summary"]
    sh = s["shift_summary"]
    ext = s["ext_summary"]
    sc = s["scale_summary"]
    disp = s["seed_dispersion"]
    td = s["train_diagnostics"]
    gates = s["gates"]

    fams = ("CPPO_v45_Base", "CEM_v4_Frozen", "T1_P01_P13", "T4_ExactCredit_Calib", "T5_ExactCredit_Robust")

    lines = [
        "# Stage `v4.6-R2` `DEV [1000..1015]` Exact Delayed Credit (`P1-1`) + Calibrated `T1` Report",
        "",
        f"- **Elapsed**: `{s['elapsed_seconds']} s` | **Prior Frozen Locks Verified**: `74/74` untouched | **Zero `CERT` Access**",
        f"- **Pre-Registered Dual-Axis Dominance Gates**: `T4={gates['T4_ExactCredit_Calib']['DUAL_AXIS_DOMINANCE_PASS']}` ({gates['T4_ExactCredit_Calib']}) | `T5={gates['T5_ExactCredit_Robust']['DUAL_AXIS_DOMINANCE_PASS']}` ({gates['T5_ExactCredit_Robust']})",
        "",
        "## 1. Training Diagnostics (`5` Paired Seeds `11..55`, Equal `960` Eps, Strictly `16 UE`)",
        "",
        "| Family | Wall (s/sd) | Strict 100% Val | Mean `||w||_2` | Mean `w_vq` | `final_pid_lam` (5 sd) | `selected_iter` (5 sd) |",
        "|---|---:|---:|---:|---:|---|---|",
    ]
    for fam in ("CPPO_v45_Base", "T1_P01_P13", "T4_ExactCredit_Calib", "T5_ExactCredit_Robust"):
        d = td[fam]
        lines.append(
            f"| `{fam}` | {d['mean_wall_s']} | {d['strict_100pct_count']}/5 | {d['mean_w_norm']} | {d['mean_w_vq']} | `{d['final_lams']}` | `{d['selected_iters']}` |"
        )

    lines.extend([
        "",
        "## 2. `16 UE` `DEV (N=16)` Headline & Inter-Seed Dispersion (`r=5` Safety Default & `r=3` Efficiency)",
        "",
        "| Arm (`5` seeds) | Met% | Async Mean% | **Std / Spread** | Min–Max% | W-UE% | `BLER20` | `OLLA` | `Recov28%` | **3-Stress Mean** | `Tighten` |",
        "|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|",
    ])
    for r_tag in ("DynV_r5", "DynV_r3"):
        for fam in fams:
            arm = f"{fam}_{r_tag}"
            im = ind[arm]
            dp = disp[arm]
            b = sh["imp_high_bler_20pct"][arm]["all_slas_met_frac_mean"]
            o = sh["phy_olla_inspired_shock"][arm]["all_slas_met_frac_mean"]
            rv = sh["ns_bler_recover_28pct_10s"][arm]["all_slas_met_frac_mean"]
            tg = sh["ood_sla_tighten_pure"][arm]["all_slas_met_frac_mean"]
            s3 = (b + o + rv) / 3.0
            lines.append(
                f"| `{arm}` | {im['all_slas_met_frac_mean']*100:.1f}% | **{dp['async_mean']*100:.2f}%** | "
                f"{dp['async_std']*100:.2f} / {dp['async_spread']*100:.2f} pp | "
                f"{dp['async_min']*100:.2f}–{dp['async_max']*100:.2f}% | {im['async_worst_ue_mean']*100:.2f}% | "
                f"{b*100:.1f}% | {o*100:.1f}% | {rv*100:.1f}% | **{s3*100:.1f}%** | {tg*100:.1f}% |"
            )

    lines.extend([
        "",
        "### `DynV` vs `Static` Check on `T4 / T5` (`r=5`, `3-Stress Mean`)",
        "",
        "| Tuned Family | `DynV_r5` 3-Stress | `Static_r5` 3-Stress | `DynV` Gain |",
        "|---|---:|---:|---:|",
    ])
    for fam in R2_CFGS:
        d3 = sum(sh[rg][f"{fam}_DynV_r5"]["all_slas_met_frac_mean"] for rg in C5_STRESS_3) / 3.0 * 100.0
        s3 = sum(sh[rg][f"{fam}_Static_r5"]["all_slas_met_frac_mean"] for rg in C5_STRESS_3) / 3.0 * 100.0
        lines.append(f"| `{fam}` | {d3:.1f}% | {s3:.1f}% | **{d3 - s3:+.2f} pp** |")

    lines.extend([
        "",
        "## 3. External Validity (`DEV`, `N=16`: `mix_plc_heavy`, `tsn_2hop_unaligned`, `multicell_ici_surge`)",
        "",
        "| Arm | `mix_plc_heavy` (Met / Async) | `tsn_2hop_unaligned` (Met / Async) | `multicell_ici_surge` (Met / Async) |",
        "|---|---:|---:|---:|",
    ])
    for r_tag in ("DynV_r5", "DynV_r3"):
        for fam in fams:
            arm = f"{fam}_{r_tag}"
            m1 = ext["mix_plc_heavy"][arm]
            m2 = ext["tsn_2hop_tandem_unaligned"][arm]
            m3 = ext["multicell_ici_surge"][arm]
            lines.append(
                f"| `{arm}` | {m1['all_slas_met_frac_mean']*100:.1f}% / {m1['async_event_rate_mean']*100:.2f}% | "
                f"{m2['all_slas_met_frac_mean']*100:.1f}% / {m2['async_event_rate_mean']*100:.2f}% | "
                f"{m3['all_slas_met_frac_mean']*100:.1f}% / {m3['async_event_rate_mean']*100:.2f}% |"
            )

    lines.extend([
        "",
        "## 4. Multi-Scale Zero-Retrain Transfer (`DEV`, `N=16`: `load_20ue`, `bw30_24ue`, `bw40_32ue`)",
        "",
        "| Scale | Arm | Nom Met% | Nom Async% | `BLER20` Met% | `OLLA` Met% | **2-Stress Mean** |",
        "|---|---|---:|---:|---:|---:|---:|",
    ])
    for sc_name in C5_SCALES:
        for arm in (
            "CPPO_v45_Base_DynV_r5",
            "CEM_v4_Frozen_DynV_r5",
            "T1_P01_P13_DynV_r5",
            "T4_ExactCredit_Calib_DynV_r5",
            "T5_ExactCredit_Robust_DynV_r5",
            "CPPO_v45_Base_DynV_r3",
            "CEM_v4_Frozen_DynV_r3",
            "T4_ExactCredit_Calib_DynV_r3",
            "T5_ExactCredit_Robust_DynV_r3",
            "CG_Type1_PF",
        ):
            r = sc[sc_name][arm]
            lines.append(
                f"| `{sc_name}` | `{arm}` | {r['nom_met']*100:.1f}% | {r['nom_async']*100:.2f}% | "
                f"{r['bler20_met']*100:.1f}% | {r['olla_met']*100:.1f}% | **{r['stress2_met']*100:.1f}%** |"
            )

    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Round-2 DEV verification for P1-1 exact credit + calibrated T1")
    parser.add_argument("--max-workers", type=int, default=12)
    args = parser.parse_args()
    run_v46r2_dev(max_workers=args.max_workers)


if __name__ == "__main__":
    main()
