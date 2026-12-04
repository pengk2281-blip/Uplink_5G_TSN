"""Clean-Room Isolated Clone Reproduction Verifier (`P2-6`).

Creates a fresh isolated temporary directory containing ONLY the minimal scientific code,
tests, and `v7 / v7.1` manifests/artifacts (deliberately EXCLUDING historical `v4..v6` cache
directories such as `p1_3_4_credibility_20261130`, `v5_2_*`, `v5_3_cert15_*`, etc., and
excluding `research_runtime`), then executes inside that clean-room directory:
  1. `python tools/audit_v7_cert16.py`
  2. `python tools/audit_v7_1_maintrack.py --standalone`
  3. `python tools/generate_v7_cert16_figures.py`
  4. `python tools/generate_v7_1_maintrack_figures.py`
  5. Standalone `verify_standalone_v7_manifest` on BOTH `V7_CERT16_SHA256_LOCK.json` and `V71_SHA256_LOCK.json`

Writes a timestamped machine-verifiable receipt to:
  `r20_6g_tsn/artifacts/v7_1_maintrack_closure_20261204/CLEANROOM_REPRO_RECEIPT.json`
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time


ROOT = Path(__file__).resolve().parents[1]
RECEIPT_OUT = ROOT / "r20_6g_tsn" / "artifacts" / "v7_1_maintrack_closure_20261204" / "CLEANROOM_REPRO_RECEIPT.json"


def _copy_rel(src_root: Path, dst_root: Path, rel_path: str) -> None:
    src = src_root / rel_path
    dst = dst_root / rel_path
    dst.parent.mkdir(parents=True, exist_ok=True)
    if src.is_dir():
        shutil.copytree(
            src,
            dst,
            dirs_exist_ok=True,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
        )
    else:
        shutil.copy2(src, dst)


def main() -> int:
    t0 = time.perf_counter()
    py = sys.executable

    # Minimal standalone clone manifest: ONLY source packages, tools, and locked v7/v7.1 bundles
    rel_dirs = [
        "r20_6g_tsn/__init__.py",
        "r20_6g_tsn/hetero_vq",
        "r20_6g_tsn/research",
        "r20_6g_tsn/std_rl",
        "r20_6g_tsn/tests/test_v7_audit_closure.py",
        "r20_6g_tsn/tests/test_v7_1_maintrack_closure.py",
        "tools/audit_v7_cert16.py",
        "tools/audit_v7_1_maintrack.py",
        "tools/generate_v7_cert16_figures.py",
        "tools/generate_v7_1_maintrack_figures.py",
        "r20_6g_tsn/artifacts/v7_audit_closed_dev64_20261203",
        "r20_6g_tsn/artifacts/v7_cert16_final_20261203",
        "r20_6g_tsn/artifacts/v7_1_maintrack_closure_20261204",
    ]
    # Also copy the 5 frozen checkpoint JSONs listed in `V7_CERT16_SHA256_LOCK.json` (and ZERO historical eval caches!)
    cert_lock = json.loads((ROOT / "r20_6g_tsn/artifacts/v7_cert16_final_20261203/V7_CERT16_SHA256_LOCK.json").read_text(encoding="utf-8"))
    extra_ckpts = list(cert_lock["checkpoints_and_rules_sha256"].keys())

    steps_log = []
    with tempfile.TemporaryDirectory(prefix="cleanroom_v71_repro_") as tmp_str:
        tmp = Path(tmp_str)
        for rp in rel_dirs + extra_ckpts:
            _copy_rel(ROOT, tmp, rp)

        # Verify historical cache dirs do NOT exist in clean-room clone!
        absent_dirs = [
            "r20_6g_tsn/artifacts/p1_3_4_credibility_20261130",
            "r20_6g_tsn/artifacts/v5_2_oarc_v45_dev64_20261201",
            "r20_6g_tsn/artifacts/v5_3_cert15_20261201",
            "r20_6g_tsn/research_runtime",
        ]
        for ad in absent_dirs:
            if (tmp / ad).exists():
                raise RuntimeError(f"Clean-room violation: unexpected historical dir present: {ad}")

        cmds = [
            ("audit_v7_cert16", [py, "tools/audit_v7_cert16.py"]),
            ("audit_v7_1_standalone", [py, "tools/audit_v7_1_maintrack.py", "--standalone"]),
            ("regen_v7_cert16_figures", [py, "tools/generate_v7_cert16_figures.py"]),
            ("regen_v7_1_maintrack_figures", [py, "tools/generate_v7_1_maintrack_figures.py"]),
            (
                "standalone_manifest_api",
                [
                    py,
                    "-c",
                    "from pathlib import Path; from r20_6g_tsn.std_rl.v7_oarc_v5_core import verify_standalone_v7_manifest; "
                    "c1=verify_standalone_v7_manifest(Path('r20_6g_tsn/artifacts/v7_cert16_final_20261203/V7_CERT16_SHA256_LOCK.json')); "
                    "c2=verify_standalone_v7_manifest(Path('r20_6g_tsn/artifacts/v7_1_maintrack_closure_20261204/V71_SHA256_LOCK.json')); "
                    "assert c1['total_verified']==19 and c2['total_verified']==14; print('OK', c1['total_verified'], c2['total_verified'])",
                ],
            ),
        ]

        for name, cmd in cmds:
            st = time.perf_counter()
            proc = subprocess.run(cmd, cwd=tmp, capture_output=True, text=True, check=False)
            dt = round(time.perf_counter() - st, 2)
            steps_log.append(
                {
                    "step": name,
                    "returncode": proc.returncode,
                    "elapsed_seconds": dt,
                    "stdout_tail": proc.stdout.strip().splitlines()[-4:] if proc.stdout else [],
                    "stderr_tail": proc.stderr.strip().splitlines()[-4:] if proc.stderr else [],
                }
            )
            print(f"[CleanRoom {name}] rc={proc.returncode} ({dt}s)")
            if proc.returncode != 0:
                print(proc.stdout)
                print(proc.stderr, file=sys.stderr)
                return 1

    receipt = {
        "cleanroom_repro_passed": True,
        "utc_verified_at": datetime.now(timezone.utc).isoformat(),
        "excluded_historical_cache_dirs_verified_absent": absent_dirs,
        "steps": steps_log,
        "total_elapsed_seconds": round(time.perf_counter() - t0, 2),
    }
    RECEIPT_OUT.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(f"[CLEAN-ROOM REPRO PASS] Receipt -> {RECEIPT_OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
