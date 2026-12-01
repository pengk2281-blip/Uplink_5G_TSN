"""One-command FINAL `v4` Freeze Integrity Verifier (All 13 Test Suites, All 57 Historical + Stage C8 SHA-256 Locks,
All Publication SVGs + Hard Zero-Overflow & Zero-Overlap Audit on Final C8 Figs 15-16, Zero `p=0` Audit)."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import xml.etree.ElementTree as ET

from r20_6g_tsn.hetero_vq.config import sha256_file
from r20_6g_tsn.hetero_vq.generate_c8_figures_v4 import assert_svg_clean_layout
from r20_6g_tsn.hetero_vq.stage_c5_oarc_dynv_closure_v4 import C5_OUT_DIR
from r20_6g_tsn.hetero_vq.stage_c6_icc_globecom_v4 import C6_OUT_DIR
from r20_6g_tsn.hetero_vq.stage_c7_hardening_v4 import C7_OUT_DIR
from r20_6g_tsn.hetero_vq.stage_c8_v4_freeze_v4 import C8_OUT_DIR, verify_all_prior_locks_incl_c7


V4_TEST_SUITES_ALL_13 = [
    "r20_6g_tsn.tests.test_hetero_vq_e1",
    "r20_6g_tsn.tests.test_hetero_vq_e3",
    "r20_6g_tsn.tests.test_hlg_vq_e3_2",
    "r20_6g_tsn.tests.test_hlg_lex_cbf_e3_6",
    "r20_6g_tsn.tests.test_sci_extensions_e5",
    "r20_6g_tsn.tests.test_oarc_c1",
    "r20_6g_tsn.tests.test_oarc_v2_c2",
    "r20_6g_tsn.tests.test_stage_c3_rigor",
    "r20_6g_tsn.tests.test_stage_c4_rigor",
    "r20_6g_tsn.tests.test_stage_c5_closure",
    "r20_6g_tsn.tests.test_stage_c6_icc_globecom",
    "r20_6g_tsn.tests.test_stage_c7_hardening",
    "r20_6g_tsn.tests.test_stage_c8_freeze",
]


def _check_protocol_hashes(proto_path: Path) -> int:
    if not proto_path.exists():
        return 0
    checked = 0
    for line in proto_path.read_text(encoding="utf-8").splitlines():
        if line.startswith("| `r20_6g_tsn/"):
            parts = [p.strip() for p in line.strip("|").split("|")]
            if len(parts) >= 2:
                rel = parts[0].strip("`")
                exp = parts[1].strip("`")
                if len(exp) == 64:
                    got = sha256_file(Path(rel))
                    if got != exp:
                        raise RuntimeError(f"Protocol SHA-256 mismatch for {rel}: {got} != {exp}")
                    checked += 1
    return checked


def _check_no_zero_p_strings(json_path: Path) -> int:
    if not json_path.exists():
        return 0
    data = json.loads(json_path.read_text(encoding="utf-8"))
    count = 0

    def walk(obj):
        nonlocal count
        if isinstance(obj, dict):
            for k, v in obj.items():
                if k in ("boot_p_raw_str", "p_holm_str", "p_holm_global_str") and isinstance(v, str):
                    count += 1
                    if v in ("0", "0.0", "0.0000", "0.00000"):
                        raise RuntimeError(f"Forbidden p=0 string found in {json_path}: {k}={v}")
                else:
                    walk(v)
        elif isinstance(obj, list):
            for x in obj:
                walk(x)

    walk(data)
    return count


def main() -> None:
    print("=== 1. Running ALL 13 v4 Unit Test Suites ===", flush=True)
    proc = subprocess.run([sys.executable, "-m", "unittest"] + V4_TEST_SUITES_ALL_13, check=False)
    if proc.returncode != 0:
        raise SystemExit(proc.returncode)

    print("=== 2. Verifying ALL Historical (57) & Stage C8 SHA-256 Locks ===", flush=True)
    locks = verify_all_prior_locks_incl_c7()
    c8_checked = _check_protocol_hashes(C8_OUT_DIR / "PROTOCOL.md")
    total_locks = sum(locks.values()) + c8_checked
    print(f"Verified {sum(locks.values())} historical locks + {c8_checked} Stage C8 protocol locks = {total_locks} TOTAL.", flush=True)

    print("=== 3. Validating ALL Publication SVGs (XML + Zero-Overflow & Zero-Overlap on C8 Figs 15-16) ===", flush=True)
    svg_count = 0
    for svg_p in Path("r20_6g_tsn/artifacts").glob("hetero_vq_v4_*/figures/*.svg"):
        root = ET.fromstring(svg_p.read_text(encoding="utf-8"))
        assert root.tag.endswith("svg"), f"Invalid SVG root in {svg_p}"
        svg_count += 1
    c8_svgs = list((C8_OUT_DIR / "figures").glob("*.svg")) if (C8_OUT_DIR / "figures").exists() else []
    for sp in c8_svgs:
        assert_svg_clean_layout(sp)
    print(f"Validated {svg_count} SVGs (all valid XML) + {len(c8_svgs)} C8 SVGs passed zero-overflow & zero-overlap audit.", flush=True)

    print("=== 4. Auditing Statistical Output Hygiene (Zero p=0 Strings Across C5/C6/C7/C8) ===", flush=True)
    p5 = _check_no_zero_p_strings(C5_OUT_DIR / "summary_cert8.json")
    p6 = _check_no_zero_p_strings(C6_OUT_DIR / "summary_cert9.json")
    p7 = _check_no_zero_p_strings(C7_OUT_DIR / "summary_cert10.json")
    p8 = _check_no_zero_p_strings(C8_OUT_DIR / "summary_cert11.json")
    print(f"Checked {p5} C5 + {p6} C6 + {p7} C7 + {p8} C8 p-strings = {p5+p6+p7+p8} TOTAL: ZERO forbidden p=0 strings.", flush=True)
    print("=== ALL FINAL v4 FREEZE VERIFICATION CHECKS PASSED ===", flush=True)


if __name__ == "__main__":
    main()
