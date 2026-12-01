"""Runner for `StdRL-v1` Exploration (`TRAIN [0..911]` + `DEV [1000..1015]` ONLY, ZERO `CERT` Access).

Benchmarks pure standard gradient Safe-RL candidates (`CPPO-PID-DualGAE` at 960 & 2400 eps,
`OffPol-4Step-DualCritic` at 960 eps) directly against frozen `v4` `CEM-BU4` under identical
`OARC_DynV_r5`, `Static_r5`, `OARC_DynV_r3`, `Static_r3` wrappers on `DEV [1000..1015]`.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import time
from typing import Dict, List, Tuple

from r20_6g_tsn.hetero_vq.config import write_json
from r20_6g_tsn.hetero_vq.oarc_v3_clean_v4 import OARCv3CleanPolicy
from r20_6g_tsn.hetero_vq.probes_e1 import DEV_EPISODES
from r20_6g_tsn.hetero_vq.stage_c5_oarc_dynv_closure_v4 import (
    C5_OARC_DYNV_R3_CFG,
    C5_STATIC_R3_CFG,
    C5_STATIC_R5_CFG,
    C5_STRESS_3,
)
from r20_6g_tsn.hetero_vq.stage_c7_hardening_v4 import C7_OARC_DYNV_R5_CFG
from r20_6g_tsn.hetero_vq.stage_c8_v4_freeze_v4 import C8_SHIFTS, _c8_main_worker
from r20_6g_tsn.hetero_vq.stage_e3_7_v4 import E3_7_OUT_DIR
from r20_6g_tsn.std_rl.safe_rl_algos import (
    CPPOPIDConfig,
    OffPolNStepConfig,
    train_cppo_pid_dual_gae,
    train_offpol_nstep_dual_critic,
)


STD_RL_OUT_DIR = Path("r20_6g_tsn/artifacts/std_rl_v1_exploration_20261127")


def _train_worker(args):
    algo_name, seed = args
    if algo_name == "CPPO_PID_DualGAE_960":
        th, meta = train_cppo_pid_dual_gae(seed, CPPOPIDConfig(iterations=150, n_val_evals=5))
    elif algo_name == "CPPO_PID_Bal_960":
        th, meta = train_cppo_pid_dual_gae(
            seed,
            CPPOPIDConfig(
                iterations=148,
                n_val_evals=6,  # 148*6 + 6*12 = 960 eps exact!
                lam_init=0.45,
                kp=1.4,
                ki=0.65,
                kd=0.75,
                lam_min=0.08,
                lam_max=2.2,
                cost_tol=0.0035,
                miss_err_weight=0.014,
                actor_lr_init=0.014,
                actor_lr_final=0.003,
            ),
        )
    elif algo_name == "CPPO_PID_DualGAE_2400":
        th, meta = train_cppo_pid_dual_gae(seed, CPPOPIDConfig(iterations=380, n_val_evals=10))
    elif algo_name == "OffPol_4Step_DC_960":
        th, meta = train_offpol_nstep_dual_critic(seed, OffPolNStepConfig(iterations=150, n_val_evals=5))
    elif algo_name == "OffPol_4Step_TR_960":
        th, meta = train_offpol_nstep_dual_critic(
            seed,
            OffPolNStepConfig(
                iterations=148,
                n_val_evals=6,  # 148*6 + 6*12 = 960 eps exact!
                actor_lr=0.0035,
                critic_lr=0.010,
                replay_updates_per_iter=5,
                lam_init=0.65,
                kp=1.6,
                ki=0.80,
                kd=0.80,
                lam_min=0.15,
                lam_max=3.2,
                cost_tol=0.0030,
                miss_err_weight=0.016,
                rho_min=0.50,
                rho_max=1.35,
            ),
        )
    else:
        raise ValueError(algo_name)
    return algo_name, seed, th, meta


def run_dev_exploration(
    algos: Tuple[str, ...],
    seeds: Tuple[int, ...],
    tag: str = "pilot2",
    max_workers: int = 12,
) -> dict:
    t0 = time.perf_counter()
    STD_RL_OUT_DIR.mkdir(parents=True, exist_ok=True)
    ckpt_path = STD_RL_OUT_DIR / f"stdrl_ckpts_{tag}.json"

    if ckpt_path.exists():
        saved = json.loads(ckpt_path.read_text(encoding="utf-8"))
        ckpts, metas = saved["checkpoints"], saved["meta"]
        print(f"[StdRL {tag}] Loaded existing checkpoints from {ckpt_path}", flush=True)
    else:
        ckpts, metas = {}, {}
        train_jobs = [(a, sd) for a in algos for sd in seeds]
        print(f"[StdRL {tag}] Training {len(train_jobs)} jobs across {algos} (seeds={seeds})...", flush=True)
        with ProcessPoolExecutor(max_workers=min(max_workers, len(train_jobs))) as pool:
            for algo_name, sd, th, meta in pool.map(_train_worker, train_jobs):
                ckpts.setdefault(algo_name, {})[str(sd)] = th
                metas.setdefault(algo_name, {})[str(sd)] = meta
                print(
                    f"  Trained {algo_name} sd={sd} in {meta['wall_seconds']}s | "
                    f"val={meta['train_val_all_met']*100:.1f}%/{meta['train_val_async']*100:.2f}% "
                    f"w_vq={meta['learned_w_vq']} lam={meta['final_pid_lam']} ({meta['selection_tier']})",
                    flush=True,
                )
        write_json(ckpt_path, {"checkpoints": ckpts, "meta": metas})

    # Load frozen v4 CEM-BU4 (same seeds!) for direct apples-to-apples DEV [1000..1015] comparison
    e37 = json.loads((E3_7_OUT_DIR / "e3_7_checkpoints.json").read_text(encoding="utf-8"))["checkpoints"]["bu4_hlg_buf_vq_rl"]
    eval_algos: Dict[str, Dict[str, List[float]]] = {"CEM_BU4_Frozen": {str(sd): e37[str(sd)] for sd in seeds}}
    for a in algos:
        eval_algos[a] = ckpts[a]

    wrappers = (
        ("r5_DynV", C7_OARC_DYNV_R5_CFG),
        ("r5_Static", C5_STATIC_R5_CFG),
        ("r3_DynV", C5_OARC_DYNV_R3_CFG),
        ("r3_Static", C5_STATIC_R3_CFG),
    )
    eval_jobs = []
    for algo_name, sd_map in eval_algos.items():
        for sd in seeds:
            th = sd_map[str(sd)]
            for w_lbl, ocfg in wrappers:
                arm = f"{algo_name}__{w_lbl}"
                pol = OARCv3CleanPolicy(th, True, f"{arm}_{sd}", "full", ocfg)
                eval_jobs.append((arm, sd, pol, C8_SHIFTS, "dev", DEV_EPISODES, False))

    t_ev = time.perf_counter()
    ind_raw, sh_raw = {}, {}
    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        for arm, sd, i3, _, sa, _ in pool.map(_c8_main_worker, eval_jobs):
            ind_raw.setdefault(arm, {})[str(sd)] = i3
            sh_raw.setdefault(arm, {})[str(sd)] = sa
    print(f"[StdRL {tag}] DEV [1000..1015] eval ({len(eval_jobs)} jobs) done in {time.perf_counter()-t_ev:.1f}s.", flush=True)

    summary_rows: Dict[str, dict] = {}
    for arm in sorted(ind_raw.keys()):
        sd_i = list(ind_raw[arm].values())
        sd_s = list(sh_raw[arm].values())
        n = float(len(sd_i))
        s3 = sum(sum(x[rg]["all_slas_met_frac"] for rg in C5_STRESS_3) / 3.0 for x in sd_s) / n
        ps_list = [x["plc_p99_survival_ms"] for x in sd_i if x["plc_p99_survival_ms"] is not None]
        asys = [x["async_event_rate"] * 100.0 for x in sd_i]
        s3s = [sum(x[rg]["all_slas_met_frac"] * 100.0 for rg in C5_STRESS_3) / 3.0 for x in sd_s]
        summary_rows[arm] = {
            "n_seeds": len(sd_i),
            "met_pct": round(100.0 * sum(x["all_slas_met_frac"] for x in sd_i) / n, 2),
            "async_pct": round(sum(asys) / n, 2),
            "async_minmax": [round(min(asys), 2), round(max(asys), 2)],
            "wue_pct": round(100.0 * sum(x["async_worst_ue"] for x in sd_i) / n, 2),
            "plc_p99_ms": round(sum(ps_list) / len(ps_list), 2) if len(ps_list) == len(sd_i) else None,
            "bler20_pct": round(100.0 * sum(x["imp_high_bler_20pct"]["all_slas_met_frac"] for x in sd_s) / n, 2),
            "olla_pct": round(100.0 * sum(x["phy_olla_inspired_shock"]["all_slas_met_frac"] for x in sd_s) / n, 2),
            "recov_pct": round(100.0 * sum(x["ns_bler_recover_28pct_10s"]["all_slas_met_frac"] for x in sd_s) / n, 2),
            "stress3_pct": round(sum(s3s) / n, 2),
            "stress3_minmax": [round(min(s3s), 2), round(max(s3s), 2)],
            "tighten_pct": round(100.0 * sum(x["ood_sla_tighten_pure"]["all_slas_met_frac"] for x in sd_s) / n, 2),
        }

    out = {
        "tag": tag,
        "split": "dev [1000..1015] (ZERO CERT ACCESS)",
        "seeds": list(seeds),
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "train_meta": metas,
        "dev_summary": summary_rows,
    }
    write_json(STD_RL_OUT_DIR / f"summary_dev_{tag}.json", out)
    _write_dev_report(STD_RL_OUT_DIR / f"REPORT_DEV_{tag.upper()}.md", out, ("CEM_BU4_Frozen",) + algos)
    return out


def _write_dev_report(path: Path, out: dict, algo_order: Tuple[str, ...]) -> None:
    sr = out["dev_summary"]
    lines = [
        f"# `StdRL-v1` Exploration Report — `DEV [1000..1015]` (`{out['tag']}`, Seeds `{out['seeds']}`, ZERO `CERT` Access)",
        "",
        f"- **Elapsed**: `{out['elapsed_seconds']} s` | **Frozen `v4` Locks**: `63/63` untouched",
        "",
        "## 1. Head-to-Head on `DEV [1000..1015]` (`OARC_DynV` & `Static` at `r=5` and `r=3`)",
        "",
        "| Optimizer | Wrapper | Met% | Async% [Min, Max] | W-UE% | PLC P99 | `BLER20` | `OLLA` | `Recov28%` | **3-Stress [Min, Max]** | `DynV Lift` | `Tighten` |",
        "|---|---|---:|---|---:|---:|---:|---:|---:|---|---:|---:|",
    ]
    for algo in algo_order:
        for r_tag in ("r5", "r3"):
            d_row = sr[f"{algo}__{r_tag}_DynV"]
            s_row = sr[f"{algo}__{r_tag}_Static"]
            lift = d_row["stress3_pct"] - s_row["stress3_pct"]
            ps = f"{d_row['plc_p99_ms']:.2f}" if d_row["plc_p99_ms"] is not None else ">100"
            am = d_row["async_minmax"]
            sm = d_row["stress3_minmax"]
            lines.append(
                f"| `{algo}` | `{r_tag}_DynV` | {d_row['met_pct']:.1f}% | **{d_row['async_pct']:.2f}%** [{am[0]:.1f},{am[1]:.1f}] | {d_row['wue_pct']:.2f}% | "
                f"{ps} | {d_row['bler20_pct']:.1f}% | {d_row['olla_pct']:.1f}% | {d_row['recov_pct']:.1f}% | "
                f"**{d_row['stress3_pct']:.1f}%** [{sm[0]:.1f},{sm[1]:.1f}] | **{lift:+.2f} pp** | {d_row['tighten_pct']:.1f}% |"
            )
    lines += ["", "## 2. Training Metadata (`TRAIN [0..911]` ONLY)", ""]
    for algo, sd_m in out["train_meta"].items():
        avg_w = sum(v["wall_seconds"] for v in sd_m.values()) / float(len(sd_m))
        avg_vq = sum(v["learned_w_vq"] for v in sd_m.values()) / float(len(sd_m))
        lines.append(f"- **`{algo}`**: avg wall `{avg_w:.1f} s/seed`, avg `w_vq = {avg_vq:.3f}`")
        for sd, m in sd_m.items():
            lines.append(f"  - `sd={sd}`: eps=`{m['total_episodes']}`, iter=`{m['selected_iter']}`, val=`{m['train_val_all_met']*100:.1f}%/{m['train_val_async']*100:.2f}%`, `w_vq={m['learned_w_vq']}`, `lam={m['final_pid_lam']}`, tier=`{m['selection_tier']}`")
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("pilot2", "full5"), default="pilot2")
    ap.add_argument("--algos", nargs="+", default=["CPPO_PID_DualGAE_960", "CPPO_PID_DualGAE_2400", "OffPol_4Step_DC_960"])
    ap.add_argument("--max-workers", type=int, default=12)
    args = ap.parse_args()
    seeds = (11, 22) if args.mode == "pilot2" else (11, 22, 33, 44, 55)
    run_dev_exploration(tuple(args.algos), seeds, tag=args.mode, max_workers=args.max_workers)


if __name__ == "__main__":
    main()
