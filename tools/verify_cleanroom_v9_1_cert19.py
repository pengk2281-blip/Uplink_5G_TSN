"""Clean-Room Independent Reproducibility Verifier for `v9.1` `CERT19 = cert[3000..3103]` (`PredVQ_v9_1_Adapt` & C99 Bit-Identity)."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from r20_6g_tsn.hetero_vq.config import make_v4_cell_config, write_json
from r20_6g_tsn.hetero_vq.env import run_episode
from r20_6g_tsn.std_rl.v9_1_baselines_and_c99 import PredVQv91NativeC99Policy
from r20_6g_tsn.std_rl.v9_1_cert19_study import (
    CERT19_DETAILS_PATH,
    CERT19_EPISODES,
    CERT19_OUT_DIR,
    CERT19_SEED_CFG,
    CERT19_SUMMARY_PATH,
)
from r20_6g_tsn.std_rl.v9_1_dev104_study import V91_FROZEN_ARCH, V91_STAGE2_BUNDLE
from r20_6g_tsn.std_rl.v9_1_predvq_core import PredVQv91CausalPolicy
from r20_6g_tsn.std_rl.v9_baselines_and_c99 import compile_v9_c99_kernel

CERT19_CLEANROOM_PATH = CERT19_OUT_DIR / "CLEANROOM_V9_1_CERT19_REPRO_RECEIPT.json"
CERT19_CLEANROOM_16EP_REF_PATH = CERT19_OUT_DIR / "v9_1_cert19_cleanroom_16ep_ref.json"


def _load_nominal_seed0_reference(seed0: str) -> dict[int, dict]:
    if CERT19_DETAILS_PATH.exists():
        details = json.loads(CERT19_DETAILS_PATH.read_text(encoding="utf-8"))
        return {
            int(r["ep"]): r
            for r in details["ind_r_by"]["PredVQ_v9_1_Adapt"][seed0]
            if r.get("rg", r.get("regime")) == "nominal_inf"
        }
    if CERT19_CLEANROOM_16EP_REF_PATH.exists():
        ref_doc = json.loads(CERT19_CLEANROOM_16EP_REF_PATH.read_text(encoding="utf-8"))
        return {int(k): v for k, v in ref_doc["rows"].items()}
    raise FileNotFoundError(
        f"Neither {CERT19_DETAILS_PATH} nor standalone {CERT19_CLEANROOM_16EP_REF_PATH} exists!"
    )


def run_cleanroom_v91_cert19_check(n_sample_eps: int = 16, write_receipt: bool = False) -> dict:
    t0 = time.perf_counter()
    compile_v9_c99_kernel()
    s2 = json.loads(V91_STAGE2_BUNDLE.read_text(encoding="utf-8"))
    summary = json.loads(CERT19_SUMMARY_PATH.read_text(encoding="utf-8"))

    seed0 = str(s2["seeds"][0])
    th0 = s2["checkpoints_best_val"]["predvq_v9_1"][seed0]
    pol_c99 = PredVQv91NativeC99Policy(th0, name="cr_c99_v91", mode="pred_vq", fixed_risk_s=None, arch=V91_FROZEN_ARCH)
    pol_py = PredVQv91CausalPolicy(th0, name="cr_py_v91", mode="pred_vq", fixed_risk_s=None, arch=V91_FROZEN_ARCH)

    cfg = make_v4_cell_config()
    rec_rows = _load_nominal_seed0_reference(seed0)

    max_dev = 0.0
    sample_eps = CERT19_EPISODES[:n_sample_eps]
    for idx, ep in enumerate(sample_eps):
        rc = run_episode("cert", ep, cfg, pol_c99, CERT19_SEED_CFG, allow_cert=True)
        if idx < 4:
            rp = run_episode("cert", ep, cfg, pol_py, CERT19_SEED_CFG, allow_cert=True)
            if rc.decision_trace_sha256 != rp.decision_trace_sha256:
                raise AssertionError(f"C99 vs Python SHA-256 mismatch on CERT19 ep={ep}!")
        orig = rec_rows[ep]
        dev_a = abs(float(rc.class_timely_rate["async_event"]) - float(orig["async"]))
        dev_m = abs((1.0 if rc.all_protected_slas_met else 0.0) - float(orig["met"]))
        max_dev = max(max_dev, dev_a, dev_m)

    if max_dev > 1e-9:
        raise AssertionError(f"Cleanroom reproduction deviation {max_dev} > 1e-9!")

    doc = {
        "verified_study": summary["version"],
        "slice": summary["slice"],
        "seed_checked": int(seed0),
        "n_episodes_reproduced": len(sample_eps),
        "c99_vs_python_bit_identical": True,
        "max_abs_deviation": max_dev,
        "wall_seconds": round(time.perf_counter() - t0, 2),
    }
    if write_receipt or not CERT19_CLEANROOM_PATH.exists():
        write_json(CERT19_CLEANROOM_PATH, doc)
    print(f"CLEANROOM V9.1 CERT19 REPRO: PASS | eps={len(sample_eps)} | max_dev={max_dev:.2e} | C99_bit_identical=True")
    return doc


if __name__ == "__main__":
    run_cleanroom_v91_cert19_check(write_receipt=("--write-receipt" in sys.argv))
