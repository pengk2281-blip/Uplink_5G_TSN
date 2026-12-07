"""Clean-Room Independent Reproducibility Verifier for `v8` `CERT18 [2896..2999]` (`PredVQ_RL_Adapt` & C99 Bit-Identity)."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from r20_6g_tsn.hetero_vq.config import SeedSplitConfig, make_v4_cell_config, write_json
from r20_6g_tsn.hetero_vq.env import run_episode
from r20_6g_tsn.std_rl.v8_baselines_and_c99 import PredVQv8NativeC99Policy, compile_v8_c99_kernel
from r20_6g_tsn.std_rl.v8_cert18_core_and_study import (
    V8_CERT18_EPISODES,
    V8_CLEANROOM_PATH,
    V8_DETAILS_PATH,
    V8_STAGE2_BUNDLE,
    V8_SUMMARY_PATH,
)
from r20_6g_tsn.std_rl.v8_predvq_core import PredVQCausalPolicy


def run_cleanroom_v8_check(n_sample_eps: int = 16) -> dict:
    t0 = time.perf_counter()
    compile_v8_c99_kernel()
    s2 = json.loads(V8_STAGE2_BUNDLE.read_text(encoding="utf-8"))
    details = json.loads(V8_DETAILS_PATH.read_text(encoding="utf-8"))
    summary = json.loads(V8_SUMMARY_PATH.read_text(encoding="utf-8"))

    seed0 = str(s2["seeds"][0])
    th0 = s2["checkpoints_best_val"]["predvq_ms"][seed0]
    pol_c99 = PredVQv8NativeC99Policy(th0, name="cr_c99", mode="pred_vq", fixed_risk_s=None)
    pol_py = PredVQCausalPolicy(th0, name="cr_py", mode="pred_vq", fixed_risk_s=None)

    sc = SeedSplitConfig()
    cfg = make_v4_cell_config()
    rec_rows = {int(r["ep"]): r for r in details["ind_r_by"]["PredVQ_RL_Adapt"][seed0] if r.get("rg", r.get("regime")) == "nominal_inf"}

    max_dev = 0.0
    sample_eps = V8_CERT18_EPISODES[:n_sample_eps]
    for idx, ep in enumerate(sample_eps):
        rc = run_episode("cert", ep, cfg, pol_c99, sc, allow_cert=True)
        if idx < 4:
            rp = run_episode("cert", ep, cfg, pol_py, sc, allow_cert=True)
            if rc.decision_trace_sha256 != rp.decision_trace_sha256:
                raise AssertionError(f"C99 vs Python SHA-256 mismatch on cert ep={ep}!")
        orig = rec_rows[ep]
        dev_a = abs(float(rc.class_timely_rate["async_event"]) - float(orig["async"]))
        dev_m = abs((1.0 if rc.all_protected_slas_met else 0.0) - float(orig["met"]))
        max_dev = max(max_dev, dev_a, dev_m)

    if max_dev > 1e-9:
        raise AssertionError(f"Cleanroom reproduction deviation {max_dev} > 1e-9!")

    doc = {
        "verified_study": summary["study"],
        "seed_checked": int(seed0),
        "n_episodes_reproduced": len(sample_eps),
        "c99_vs_python_bit_identical": True,
        "max_abs_deviation": max_dev,
        "wall_seconds": round(time.perf_counter() - t0, 2),
    }
    write_json(V8_CLEANROOM_PATH, doc)
    print(f"CLEANROOM V8 REPRO: PASS | eps={len(sample_eps)} | max_dev={max_dev:.2e} | C99_bit_identical=True")
    return doc


if __name__ == "__main__":
    run_cleanroom_v8_check()
