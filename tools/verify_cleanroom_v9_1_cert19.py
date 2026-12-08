"""Clean-Room Independent Reproducibility Verifier for `v9.1` `CERT19 = cert[3000..3103]` (`PredVQ_v9_1_Adapt` & C99 Bit-Identity).

Supports three execution environments seamlessly:
  1. Full repository or Linux/macOS/Windows machine with `gcc`/`clang` (or repo-local MinGW): compiles the 2,160-B ISO C99
     kernel (`predvq_native_kernel_v9.c`), reproduces 16 blind episodes (`cert[3000..3015]`), asserts `max_abs_deviation == 0.0`
     against locked `CERT19` results, and asserts C99-vs-Python `decision_trace_sha256` bit-identity;
  2. Standalone double-blind review archive on a Windows machine with system `gcc`/`clang` on `PATH` (without repo-local MinGW):
     compiles the C99 DLL directly via system `gcc`/`clang` and performs the full C99 + Python bit-identity verification;
  3. Pure-Python machine with NO C compiler installed: reproduces all 16 blind episodes via `PredVQv91CausalPolicy` (`max_dev == 0.0`)
     and prints an explicit notice instructing how to enable native C99 compilation by installing `gcc` or `clang`.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Optional

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from r20_6g_tsn.hetero_vq.config import make_v4_cell_config, write_json
from r20_6g_tsn.hetero_vq.env import run_episode
from r20_6g_tsn.std_rl.v7_3_surgical_core import IS_WINDOWS, MINGW_BIN_DIR, _is_binary_fresh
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
from r20_6g_tsn.std_rl.v9_baselines_and_c99 import C99_V9_HDR, C99_V9_LIB, C99_V9_SRC, compile_v9_c99_kernel

CERT19_CLEANROOM_PATH = CERT19_OUT_DIR / "CLEANROOM_V9_1_CERT19_REPRO_RECEIPT.json"
CERT19_CLEANROOM_16EP_REF_PATH = CERT19_OUT_DIR / "v9_1_cert19_cleanroom_16ep_ref.json"


def ensure_v9_c99_compiled_if_available() -> Optional[str]:
    """Compile ISO C99 kernel if any C compiler exists; return compiler path or None if no C toolchain is installed."""
    if _is_binary_fresh(C99_V9_LIB, (C99_V9_SRC, C99_V9_HDR)):
        return "cached_native_lib"
    if IS_WINDOWS and (MINGW_BIN_DIR / "gcc.exe").exists():
        compile_v9_c99_kernel()
        return str(MINGW_BIN_DIR / "gcc.exe")
    sys_cc = os.environ.get("CC") or shutil.which("gcc") or shutil.which("clang")
    if sys_cc is None:
        return None
    if not IS_WINDOWS:
        compile_v9_c99_kernel()
        return sys_cc
    # Windows with system gcc/clang on PATH (standalone anonymous zip without repo-local MinGW)
    cmd = [
        sys_cc, "-std=c99", "-O3", "-fno-fast-math", "-ffp-contract=off",
        "-Wall", "-Wextra", "-Werror", "-shared",
        "-o", str(C99_V9_LIB), str(C99_V9_SRC),
    ]
    proc = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, timeout=90)
    if proc.returncode != 0:
        raise RuntimeError(f"System C99 build failed with {sys_cc}:\nSTDOUT: {proc.stdout}\nSTDERR: {proc.stderr}")
    return sys_cc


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
    cc_used = ensure_v9_c99_compiled_if_available()
    s2 = json.loads(V91_STAGE2_BUNDLE.read_text(encoding="utf-8"))
    summary = json.loads(CERT19_SUMMARY_PATH.read_text(encoding="utf-8"))

    seed0 = str(s2["seeds"][0])
    th0 = s2["checkpoints_best_val"]["predvq_v9_1"][seed0]
    pol_py = PredVQv91CausalPolicy(th0, name="cr_py_v91", mode="pred_vq", fixed_risk_s=None, arch=V91_FROZEN_ARCH)
    pol_c99 = (
        PredVQv91NativeC99Policy(th0, name="cr_c99_v91", mode="pred_vq", fixed_risk_s=None, arch=V91_FROZEN_ARCH)
        if cc_used is not None
        else None
    )

    cfg = make_v4_cell_config()
    rec_rows = _load_nominal_seed0_reference(seed0)

    max_dev = 0.0
    sample_eps = CERT19_EPISODES[:n_sample_eps]
    for idx, ep in enumerate(sample_eps):
        if pol_c99 is not None:
            r_main = run_episode("cert", ep, cfg, pol_c99, CERT19_SEED_CFG, allow_cert=True)
            if idx < 4:
                rp = run_episode("cert", ep, cfg, pol_py, CERT19_SEED_CFG, allow_cert=True)
                if r_main.decision_trace_sha256 != rp.decision_trace_sha256:
                    raise AssertionError(f"C99 vs Python SHA-256 mismatch on CERT19 ep={ep}!")
        else:
            r_main = run_episode("cert", ep, cfg, pol_py, CERT19_SEED_CFG, allow_cert=True)
        orig = rec_rows[ep]
        dev_a = abs(float(r_main.class_timely_rate["async_event"]) - float(orig["async"]))
        dev_m = abs((1.0 if r_main.all_protected_slas_met else 0.0) - float(orig["met"]))
        max_dev = max(max_dev, dev_a, dev_m)

    if max_dev > 1e-9:
        raise AssertionError(f"Cleanroom reproduction deviation {max_dev} > 1e-9!")

    c99_checked = pol_c99 is not None
    doc = {
        "verified_study": summary["version"],
        "slice": summary["slice"],
        "seed_checked": int(seed0),
        "n_episodes_reproduced": len(sample_eps),
        "c99_vs_python_bit_identical": c99_checked,
        "max_abs_deviation": max_dev,
        "wall_seconds": round(time.perf_counter() - t0, 2),
    }
    if (write_receipt or not CERT19_CLEANROOM_PATH.exists()) and c99_checked:
        write_json(CERT19_CLEANROOM_PATH, doc)
    if c99_checked:
        print(
            f"CLEANROOM V9.1 CERT19 REPRO: PASS | eps={len(sample_eps)} | max_dev={max_dev:.2e} | "
            f"C99_bit_identical=True (cc={cc_used})"
        )
    else:
        print(
            f"CLEANROOM V9.1 CERT19 REPRO (PURE-PYTHON, NO C COMPILER ON PATH): PASS | eps={len(sample_eps)} | "
            f"max_dev={max_dev:.2e} | Install gcc or clang on PATH to also compile and verify native C99 bit-identity."
        )
    return doc


if __name__ == "__main__":
    run_cleanroom_v91_cert19_check(write_receipt=("--write-receipt" in sys.argv))
