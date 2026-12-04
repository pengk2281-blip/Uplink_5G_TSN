"""v6.1 Same-Collector Non-Buffered `Asym_NoVQ` Full 10-Seed Pareto Frontier Trainer (`lam_max in {4.0, 5.0, 6.0}`).

Completes the exact 5-point `NoVQ` safety-efficiency Pareto sweep strictly on `TRAIN [0..911]`
(`ZERO` `DEV`/`CERT` access):
  - `lam_max = 2.2` : frozen 10-seed `v5.3` bundle (`v53_asym_novq_samepid_bundle.json`)
  - `lam_max = 4.0` : 10 seeds trained here (same `AsymNoVQExactCollector` & `make_novq_pid_cfg`)
  - `lam_max = 5.0` : 10 seeds trained here
  - `lam_max = 6.0` : 10 seeds trained here
  - `lam_max = 8.0` : frozen 10-seed `v6` bundle (`v6_asym_novq_tunedpid_bundle.json`)

Preserves ALL `171/171` prior frozen locks (`153` v4..v5.3 + `18` v6 DEV) bit-for-bit untouched.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import time
from typing import Dict, List, Tuple

from r20_6g_tsn.hetero_vq.config import sha256_file, write_json
from r20_6g_tsn.hetero_vq.stage_e3_v4 import E3_SEEDS_10
from r20_6g_tsn.std_rl.v5_3_train_asym_novq import train_asym_novq_samepid_seed
from r20_6g_tsn.std_rl.v6_slot_aligned_and_novq_trainers import make_novq_pid_cfg
from r20_6g_tsn.std_rl.v6_unified_study import verify_all_153_prior_locks_untouched


V61_OUT_DIR = Path("r20_6g_tsn/artifacts/v6_1_refined_dev64_20261202")
V61_NOVQ_PARETO_BUNDLE = V61_OUT_DIR / "v61_novq_pareto_10seeds_bundle.json"
V6_DEV_LOCK_PATH = Path("r20_6g_tsn/artifacts/v6_hardened_dev64_20261201/V6_DEV_SHA256_LOCK.json")
PARETO_LAM_GRID: Tuple[float, ...] = (4.0, 5.0, 6.0)


def verify_all_171_prior_locks_untouched() -> Dict[str, int]:
    """Verify ALL 153 v4..v5.3 locks PLUS all 18 v6 DEV locks are bit-for-bit intact."""
    nf, nv52, nv53d, nv53c = verify_all_153_prior_locks_untouched()
    if not V6_DEV_LOCK_PATH.exists():
        raise RuntimeError(f"Missing v6 DEV lock manifest: {V6_DEV_LOCK_PATH}")
    lock_doc = json.loads(V6_DEV_LOCK_PATH.read_text(encoding="utf-8"))
    v6_cnt = 0
    for sec in ("code_sha256", "checkpoints_and_rules_sha256", "outputs_sha256"):
        for rel_p, exp_h in lock_doc.get(sec, {}).items():
            p = Path(rel_p)
            if not p.exists():
                raise RuntimeError(f"Frozen v6 DEV file missing: {rel_p}")
            got = sha256_file(p)
            if got != exp_h:
                raise RuntimeError(f"Frozen v6 DEV SHA-256 mismatch for {rel_p}: {got} != {exp_h}")
            v6_cnt += 1
    return {
        "frozen": nf,
        "v52": nv52,
        "v53_dev": nv53d,
        "v53_cert15": nv53c,
        "v6_dev": v6_cnt,
        "total": nf + nv52 + nv53d + nv53c + v6_cnt,
    }


def _train_novq_pareto_worker(args: Tuple[int, float]) -> Tuple[int, float, List[float], dict]:
    sd, lmax = args
    cfg = make_novq_pid_cfg(lmax)
    th, meta = train_asym_novq_samepid_seed(sd, cfg=cfg)
    meta["lam_max_grid"] = float(lmax)
    return sd, lmax, th, meta


def run_novq_pareto_10seeds(
    lam_grid: Tuple[float, ...] = PARETO_LAM_GRID,
    out_path: Path = V61_NOVQ_PARETO_BUNDLE,
    max_workers: int = 15,
) -> dict:
    locks = verify_all_171_prior_locks_untouched()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    jobs = [(sd, lm) for lm in lam_grid for sd in E3_SEEDS_10]
    print(
        f"[v6.1 NoVQ Pareto] Training {len(jobs)} jobs (lam_max={lam_grid} x 10 seeds) on TRAIN[0..911] "
        f"({locks['total']}/171 prior locks OK, workers={max_workers})...",
        flush=True,
    )
    ckpts: Dict[str, Dict[str, List[float]]] = {f"novq_lam_{lm:g}": {} for lm in lam_grid}
    metas: Dict[str, Dict[str, dict]] = {f"novq_lam_{lm:g}": {} for lm in lam_grid}
    with ProcessPoolExecutor(max_workers=min(max_workers, len(jobs))) as pool:
        for sd, lm, th, meta in pool.map(_train_novq_pareto_worker, jobs):
            k = f"novq_lam_{lm:g}"
            ckpts[k][str(sd)] = th
            metas[k][str(sd)] = meta
            print(
                f"  [NoVQ lm={lm:4.1f} s={sd:3d}] {meta['wall_seconds']:5.1f}s | tier={meta['selection_tier']} | "
                f"val_met={meta['train_val_all_met']*100:5.1f}% sf={meta['train_val_sf']:.5f} "
                f"aet={meta['train_val_async']*100:5.2f}% lam={meta['final_pid_lam']:.2f}",
                flush=True,
            )

    summary: Dict[str, dict] = {}
    for lm in lam_grid:
        k = f"novq_lam_{lm:g}"
        ms = [metas[k][str(sd)] for sd in E3_SEEDS_10]
        n = float(len(ms))
        summary[k] = {
            "lam_max": lm,
            "n_seeds": len(ms),
            "mean_val_met": round(sum(m["train_val_all_met"] for m in ms) / n, 5),
            "mean_val_sf": round(sum(m["train_val_sf"] for m in ms) / n, 6),
            "mean_val_aet": round(sum(m["train_val_async"] for m in ms) / n, 5),
            "mean_val_wue": round(sum(m["train_val_wue"] for m in ms) / n, 5),
            "n_strict_100": sum(1 for m in ms if m["train_val_all_met"] >= 0.999),
        }

    payload = {
        "bundle_version": "v61_asym_novq_pareto_10seeds_lam4_5_6",
        "prior_locks_verified": locks,
        "train_split": "TRAIN[0..911]_EXACT_960EPS_SAME_COLLECTOR_NONBUFFERED_ZERO_DEV_CERT_ACCESS",
        "lam_grid": list(lam_grid),
        "train_val_summary": summary,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "checkpoints": ckpts,
        "meta": metas,
    }
    write_json(out_path, payload)
    print(f"[v6.1 NoVQ Pareto DONE] {payload['elapsed_seconds']}s | sha256={sha256_file(out_path)}", flush=True)
    for k, rec in summary.items():
        print(f"  {k}: {rec}", flush=True)
    return payload


def main() -> None:
    ap = argparse.ArgumentParser(description="v6.1 Same-Collector Non-Buffered NoVQ 10-Seed Pareto Trainer")
    ap.add_argument("--workers", type=int, default=15)
    args = ap.parse_args()
    run_novq_pareto_10seeds(max_workers=args.workers)


if __name__ == "__main__":
    main()
