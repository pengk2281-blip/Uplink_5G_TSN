"""Pre-Registered `DEV [1000..1015]` Tuning Ablation for `CPPO-PID-DualGAE v4.6` (`P0-1 + P0-2 + P1-3`).

ZERO access to ANY `CERT` slice! Strictly trains on `TRAIN [0..911]` (`960` eps exact) and evaluates
on `DEV [1000..1015]` (`N = 16`, `5` paired seeds `11..55`) directly against frozen `v4.5 CPPO` and
frozen `v4 CEM-ES` across ALL 4 pain points identified in our `v4.5` & read-only audit diagnosis:
  1. `16 UE` In-Dist `r=5` & `r=3` (`Async`, `W-UE`, `PLC P99`, AND **inter-seed Min–Max & Std**);
  2. `16 UE` `3-Stress Mean` (`BLER20`, `OLLA`, `Recov28%`) + `SLA Tighten`;
  3. External Validity (`mix_plc_heavy`, `tsn_2hop_tandem_unaligned`, `multicell_ici_surge`);
  4. Multi-Scale Zero-Retrain Transfer (`load_20ue`, `bw30_24ue`, AND **100% UNSEEN `bw40_32ue`**)!

3 Clean Progressive Tuning Arms (`5` seeds each = `15` parallel training jobs):
  - `T1_P01_P13`: Pure `P0-1 + P1-3` (cost-adv noise floor + anti-windup PID + `12` ep/iter + `k3` KL + Norm/Huber Critics),
                  strictly on exact same `16 UE` 3 regimes (`960` eps);
  - `T2_P01_P02wd_P13`: `T1` + `P0-2a` (`AdamW` MLP weight decay `2.5e-3` + `0.4x` scalar LR),
                        strictly on exact same `16 UE` 3 regimes (`960` eps — 100% distribution-fair vs `CEM`/`v4.5`!);
  - `T3_Full_Plus_ScaleDR`: `T2` + `P0-2b` (mild `TRAIN`-only `20/24 UE` scale DR, `32 UE` & all OOD shocks 100% unseen).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import json
import math
from pathlib import Path
import statistics
import time
from typing import Dict, List, Sequence, Tuple

from r20_6g_tsn.hetero_vq.config import SeedSplitConfig, make_v4_cell_config, sha256_file, write_json
from r20_6g_tsn.hetero_vq.external_baselines_c6_v4 import CGType1PFBaseline
from r20_6g_tsn.hetero_vq.oarc_v3_clean_v4 import OARCv3CleanPolicy
from r20_6g_tsn.hetero_vq.probes_e1 import DEV_EPISODES
from r20_6g_tsn.hetero_vq.stage_c4_pareto_and_power_v4 import _agg_arms, _agg_shifts
from r20_6g_tsn.hetero_vq.stage_c5_oarc_dynv_closure_v4 import (
    C5_OARC_DYNV_R3_CFG,
    C5_SCALES,
    C5_STATIC_R3_CFG,
    C5_STATIC_R5_CFG,
    C5_STRESS_3,
)
from r20_6g_tsn.hetero_vq.stage_c7_hardening_v4 import C7_OARC_DYNV_R5_CFG
from r20_6g_tsn.hetero_vq.stage_c8_v4_freeze_v4 import C8_SHIFTS, _c8_main_worker
from r20_6g_tsn.hetero_vq.stage_e3_7_v4 import E3_7_OUT_DIR
from r20_6g_tsn.hetero_vq.verify_v4_final_freeze import _check_protocol_hashes
from r20_6g_tsn.std_rl.cppo_tuned_v46 import CPPOTunedV46Config, train_cppo_tuned_v46
from r20_6g_tsn.std_rl.stage_v45_readonly_audit import (
    AUDIT_OUT_DIR,
    _scale_audit_worker,
    verify_all_71_prior_locks_untouched,
)
from r20_6g_tsn.std_rl.stage_v45_stdrl_successor import (
    V45_EXTVAL_REGIMES,
    V45_SEEDS_5,
    V45_TRAINED_BUNDLE,
    _extval_worker,
)


V46_DEV_DIR = Path("r20_6g_tsn/artifacts/v46_cppo_tuned_dev_20261128")
V46_DEV_BUNDLE = V46_DEV_DIR / "v46_dev_trained_bundle.json"

CFG_T1_P01_P13 = CPPOTunedV46Config(
    actor_weight_decay=0.0,
    scalar_lr_scale=1.0,
    enable_scale_dr=False,
)
CFG_T2_P01_P02WD_P13 = CPPOTunedV46Config(
    actor_weight_decay=0.0025,
    scalar_lr_scale=0.40,
    enable_scale_dr=False,
)
CFG_T3_FULL_SCALE_DR = CPPOTunedV46Config(
    actor_weight_decay=0.0025,
    scalar_lr_scale=0.40,
    enable_scale_dr=True,
)

V46_ARM_CFGS: Dict[str, CPPOTunedV46Config] = {
    "T1_P01_P13": CFG_T1_P01_P13,
    "T2_P01_P02wd_P13": CFG_T2_P01_P02WD_P13,
    "T3_Full_ScaleDR": CFG_T3_FULL_SCALE_DR,
}


def _train_worker(args):
    arm, sd = args
    th, meta = train_cppo_tuned_v46(seed=sd, cfg=V46_ARM_CFGS[arm], use_vq=True, tag=arm)
    return arm, sd, th, meta


def run_v46_dev_tuning(max_workers: int = 15) -> dict:
    t0 = time.perf_counter()
    v4_n, v45_n = verify_all_71_prior_locks_untouched()
    aud_n = _check_protocol_hashes(AUDIT_OUT_DIR / "PROTOCOL.md")
    assert v4_n + v45_n + aud_n == 74, f"Expected 74 prior locks untouched, got {v4_n + v45_n + aud_n}"
    print(f"[v4.6 DEV] Verified ALL {v4_n + v45_n + aud_n}/74 prior frozen locks untouched.", flush=True)

    V46_DEV_DIR.mkdir(parents=True, exist_ok=True)
    if V46_DEV_BUNDLE.exists():
        bundle = json.loads(V46_DEV_BUNDLE.read_text(encoding="utf-8"))
        print(f"[v4.6 DEV] Loaded cached DEV trained bundle: {V46_DEV_BUNDLE}", flush=True)
    else:
        jobs = [(arm, sd) for arm in V46_ARM_CFGS for sd in V45_SEEDS_5]
        ckpts: Dict[str, Dict[str, List[float]]] = {}
        metas: Dict[str, Dict[str, dict]] = {}
        print(f"[v4.6 DEV] Training {len(jobs)} jobs (3 arms x 5 seeds, 960 eps each, TRAIN [0..911] ONLY)...", flush=True)
        with ProcessPoolExecutor(max_workers=max_workers) as pool:
            for arm, sd, th, meta in pool.map(_train_worker, jobs):
                ckpts.setdefault(arm, {})[str(sd)] = th
                metas.setdefault(arm, {})[str(sd)] = meta
                print(
                    f"  [TRAIN] {arm} sd={sd} ({meta['wall_seconds']}s) | "
                    f"val={meta['train_val_all_met']*100:.1f}%/{meta['train_val_async']*100:.2f}% "
                    f"it={meta['selected_iter']}/{meta['last_iter']} lam={meta['final_pid_lam']} "
                    f"||w||={meta['mlp_w_norm']} w_vq={meta['learned_w_vq']}",
                    flush=True,
                )
        bundle = {
            "split": "TRAIN[0..911]_ONLY_ZERO_DEV_CERT_LEAKAGE",
            "elapsed_seconds": round(time.perf_counter() - t0, 2),
            "checkpoints": ckpts,
            "meta": metas,
        }
        write_json(V46_DEV_BUNDLE, bundle)
        print(f"[v4.6 DEV] Training finished in {bundle['elapsed_seconds']}s.", flush=True)

    # Load frozen `v4.5 CPPO` and `v4 CEM-ES` references (same 5 seeds `11..55`!)
    v45_b = json.loads(V45_TRAINED_BUNDLE.read_text(encoding="utf-8"))
    e37_b = json.loads((E3_7_OUT_DIR / "e3_7_checkpoints.json").read_text(encoding="utf-8"))["checkpoints"]
    all_thetas: Dict[str, Dict[str, List[float]]] = {
        "CPPO_v45_Base": v45_b["checkpoints"]["cppo_pid_bal_vq"],
        "CEM_v4_Frozen": e37_b["bu4_hlg_buf_vq_rl"],
        **bundle["checkpoints"],
    }

    split = "dev"
    episodes = DEV_EPISODES
    allow_cert = False

    # 1. Main `16 UE` In-Dist + `3-Stress` + `SLA Tighten` on `DEV [1000..1015]` (`r=5` & `r=3`)
    t1 = time.perf_counter()
    main_jobs = []
    for fam, sd_map in all_thetas.items():
        for sd in V45_SEEDS_5:
            th = sd_map[str(sd)]
            main_jobs.append((f"{fam}_DynV_r5", sd, OARCv3CleanPolicy(th, True, f"m5_{fam}_{sd}", "full", C7_OARC_DYNV_R5_CFG), C8_SHIFTS, split, episodes, allow_cert))
            main_jobs.append((f"{fam}_DynV_r3", sd, OARCv3CleanPolicy(th, True, f"m3_{fam}_{sd}", "full", C5_OARC_DYNV_R3_CFG), C8_SHIFTS, split, episodes, allow_cert))
            if fam in V46_ARM_CFGS:
                main_jobs.append((f"{fam}_Static_r5", sd, OARCv3CleanPolicy(th, True, f"s5_{fam}_{sd}", "full", C5_STATIC_R5_CFG), C5_STRESS_3, split, episodes, allow_cert))

    ind_raw, sh_raw = {}, {}
    print(f"[v4.6 DEV] Running {len(main_jobs)} DEV main eval jobs (N=16)...", flush=True)
    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        for arm, sd, i3, _, sa, _ in pool.map(_c8_main_worker, main_jobs):
            ind_raw.setdefault(arm, {})[str(sd)] = i3
            sh_raw.setdefault(arm, {})[str(sd)] = sa
    print(f"[v4.6 DEV] Main DEV eval done in {time.perf_counter() - t1:.1f}s.", flush=True)

    # 2. External Validity (`mix_plc_heavy`, `tsn_2hop_unaligned`, `multicell_ici_surge`) on `DEV [1000..1015]`
    t2 = time.perf_counter()
    ext_jobs = []
    for fam, sd_map in all_thetas.items():
        for sd in V45_SEEDS_5:
            th = sd_map[str(sd)]
            ext_jobs.append((f"{fam}_DynV_r5", sd, OARCv3CleanPolicy(th, True, f"e5_{fam}_{sd}", "full", C7_OARC_DYNV_R5_CFG), split, episodes, allow_cert))
            ext_jobs.append((f"{fam}_DynV_r3", sd, OARCv3CleanPolicy(th, True, f"e3_{fam}_{sd}", "full", C5_OARC_DYNV_R3_CFG), split, episodes, allow_cert))
    ext_raw = {}
    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        for arm, sd, amap, _ in pool.map(_extval_worker, ext_jobs):
            ext_raw.setdefault(arm, {})[str(sd)] = amap
    print(f"[v4.6 DEV] External validity DEV done in {time.perf_counter() - t2:.1f}s.", flush=True)

    # 3. Multi-Scale Transfer (`load_20ue`, `bw30_24ue`, & 100% UNSEEN `bw40_32ue`) on `DEV [1000..1015]`
    t3 = time.perf_counter()
    sc_jobs = []
    for sc in C5_SCALES:
        sc_jobs.append((sc, "CG_Type1_PF", -1, CGType1PFBaseline(f"cg_{sc}"), split, episodes, allow_cert))
        for fam, sd_map in all_thetas.items():
            for sd in V45_SEEDS_5:
                th = sd_map[str(sd)]
                sc_jobs.append((sc, f"{fam}_DynV_r5", sd, OARCv3CleanPolicy(th, True, f"sc5_{fam}_{sc}_{sd}", "full", C7_OARC_DYNV_R5_CFG), split, episodes, allow_cert))
                sc_jobs.append((sc, f"{fam}_DynV_r3", sd, OARCv3CleanPolicy(th, True, f"sc3_{fam}_{sc}_{sd}", "full", C5_OARC_DYNV_R3_CFG), split, episodes, allow_cert))
    scale_raw: Dict[str, Dict[str, Dict[str, dict]]] = {}
    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        for sc, arm, sd, agg, _ in pool.map(_scale_audit_worker, sc_jobs):
            scale_raw.setdefault(sc, {}).setdefault(arm, {})[str(sd)] = agg
    print(f"[v4.6 DEV] Cross-scale DEV done in {time.perf_counter() - t3:.1f}s.", flush=True)

    ind_sum = _agg_arms(ind_raw)
    sh_sum = _agg_shifts(sh_raw, C8_SHIFTS)
    ext_sum = _agg_shifts(ext_raw, V45_EXTVAL_REGIMES)

    # Inter-seed dispersion & training diagnostics summary
    seed_disp: Dict[str, dict] = {}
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

    scale_sum: Dict[str, Dict[str, dict]] = {}
    for sc in C5_SCALES:
        scale_sum[sc] = {}
        for arm, sd_map in scale_raw[sc].items():
            recs = list(sd_map.values())
            n = float(len(recs))
            scale_sum[sc][arm] = {k: round(sum(float(r[k]) for r in recs) / n, 5) for k in recs[0].keys()}

    train_diag: Dict[str, dict] = {}
    for fam in ("CPPO_v45_Base",) + tuple(V46_ARM_CFGS.keys()):
        m_map = v45_b["meta"]["cppo_pid_bal_vq"] if fam == "CPPO_v45_Base" else bundle["meta"][fam]
        recs = [m_map[str(sd)] for sd in V45_SEEDS_5]
        w_norms = [math.sqrt(sum(v * v for v in all_thetas[fam][str(sd)][:222])) for sd in V45_SEEDS_5]
        train_diag[fam] = {
            "mean_wall_s": round(sum(r["wall_seconds"] for r in recs) / len(recs), 1),
            "mean_w_norm": round(sum(w_norms) / len(w_norms), 2),
            "mean_w_vq": round(sum(r["learned_w_vq"] for r in recs) / len(recs), 3),
            "final_lams": [r["final_pid_lam"] for r in recs],
            "selected_iters": [r["selected_iter"] for r in recs],
            "strict_100pct_count": sum(1 for r in recs if r["selection_tier"] == "Strict_100pct_train_val"),
        }

    summary = {
        "split": "DEV_1000_1015_N16_ZERO_CERT_ACCESS",
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "prior_locks_verified": 74,
        "train_diagnostics": train_diag,
        "ind_summary": ind_sum,
        "shift_summary": sh_sum,
        "ext_summary": ext_sum,
        "scale_summary": scale_sum,
        "seed_dispersion": seed_disp,
    }
    write_json(V46_DEV_DIR / "summary_v46_dev.json", summary)
    _write_dev_report(V46_DEV_DIR / "REPORT_V46_DEV.md", summary)
    print(f"[v4.6 DEV] DONE in {summary['elapsed_seconds']}s -> {V46_DEV_DIR / 'REPORT_V46_DEV.md'}", flush=True)
    return summary


def _write_dev_report(path: Path, s: dict) -> None:
    ind = s["ind_summary"]
    sh = s["shift_summary"]
    ext = s["ext_summary"]
    sc = s["scale_summary"]
    disp = s["seed_dispersion"]
    td = s["train_diagnostics"]

    fams = ("CPPO_v45_Base", "CEM_v4_Frozen", "T1_P01_P13", "T2_P01_P02wd_P13", "T3_Full_ScaleDR")

    lines = [
        "# Stage `v4.6-CPPO-Tuned` `DEV [1000..1015]` Tuning Ablation Report (`P0-1 + P0-2 + P1-3`)",
        "",
        f"- **Elapsed**: `{s['elapsed_seconds']} s` | **Prior Frozen Locks Verified**: `{s['prior_locks_verified']}/74` untouched | **Zero `CERT` Access**",
        "- **Budget Parity**: All `T1/T2/T3` arms trained strictly on `TRAIN [0..911]` for **`960` eps** (`74 x 12 = 888` train + `72` val), identical `225`-param actor (`3.26 KB`).",
        "",
        "## 1. Training Diagnostics (`5` Paired Seeds `11..55`)",
        "",
        "| Family | Wall (s/seed) | Strict 100% Val | Mean `||w||_2` | Mean `w_vq` | `final_pid_lam` (5 sd) | `selected_iter` (5 sd) |",
        "|---|---:|---:|---:|---:|---|---|",
    ]
    for fam, d in td.items():
        lines.append(
            f"| `{fam}` | {d['mean_wall_s']} | {d['strict_100pct_count']}/5 | {d['mean_w_norm']} | {d['mean_w_vq']} | `{d['final_lams']}` | `{d['selected_iters']}` |"
        )

    lines.extend([
        "",
        "## 2. `16 UE` `DEV (N=16)` Headline & Inter-Seed Dispersion (`r=5` Safety Default & `r=3` Efficiency)",
        "",
        "| Arm (`5` seeds) | Met% | Async Mean% | **Async Std / Spread** | Async Min–Max% | W-UE% | `BLER20` | `OLLA` | `Recov28%` | **3-Stress Mean** | `Tighten` |",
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
        "### `DynV` vs `Static` Check on Tuned Arms (`r=5`, `3-Stress Mean`)",
        "",
        "| Tuned Family | `DynV_r5` 3-Stress | `Static_r5` 3-Stress | `DynV` Gain |",
        "|---|---:|---:|---:|",
    ])
    for fam in V46_ARM_CFGS:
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
        "## 4. Multi-Scale Zero-Retrain Transfer (`DEV`, `N=16`: `load_20ue`, `bw30_24ue`, & **100% UNSEEN `bw40_32ue`**)",
        "",
        "| Scale | Arm | Nom Met% | Nom Async% | `BLER20` Met% | `OLLA` Met% | **2-Stress Mean** |",
        "|---|---|---:|---:|---:|---:|---:|",
    ])
    for sc_name in C5_SCALES:
        for arm in (
            "CPPO_v45_Base_DynV_r5",
            "CEM_v4_Frozen_DynV_r5",
            "T1_P01_P13_DynV_r5",
            "T2_P01_P02wd_P13_DynV_r5",
            "T3_Full_ScaleDR_DynV_r5",
            "CPPO_v45_Base_DynV_r3",
            "CEM_v4_Frozen_DynV_r3",
            "T1_P01_P13_DynV_r3",
            "T2_P01_P02wd_P13_DynV_r3",
            "T3_Full_ScaleDR_DynV_r3",
            "CG_Type1_PF",
        ):
            r = sc[sc_name][arm]
            lines.append(
                f"| `{sc_name}` | `{arm}` | {r['nom_met']*100:.1f}% | {r['nom_async']*100:.2f}% | "
                f"{r['bler20_met']*100:.1f}% | {r['olla_met']*100:.1f}% | **{r['stress2_met']*100:.1f}%** |"
            )

    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Pre-registered DEV tuning ablation for CPPO v4.6 (P0-1 + P0-2 + P1-3)")
    parser.add_argument("--max-workers", type=int, default=15)
    args = parser.parse_args()
    run_v46_dev_tuning(max_workers=args.max_workers)


if __name__ == "__main__":
    main()
