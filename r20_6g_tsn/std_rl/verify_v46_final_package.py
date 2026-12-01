"""One-Command FULL `v4` + `v4.5-StdRL` + `v4.6-ExactCredit-CPPO` Package Integrity Verifier.

Verifies:
  1. ALL 18/18 unit test suites (13 `v4` + 2 `v4.5` + 3 `v4.6`);
  2. ALL 74 prior frozen locks (63 `v4` + 8 `v4.5` + 3 `v4.5` audit) + ALL `v4.6` protocol SHA-256 locks;
  3. ALL publication SVGs (+ hard zero-overflow & zero-overlap on C8, v4.5, and v4.6 SVGs);
  4. ZERO forbidden `p=0` strings across `C5/C6/C7/C8/v4.5/v4.5-audit/v4.6`.
"""
from __future__ import annotations

from pathlib import Path
import subprocess
import sys
import xml.etree.ElementTree as ET

from r20_6g_tsn.hetero_vq.generate_c8_figures_v4 import assert_svg_clean_layout
from r20_6g_tsn.hetero_vq.stage_c5_oarc_dynv_closure_v4 import C5_OUT_DIR
from r20_6g_tsn.hetero_vq.stage_c6_icc_globecom_v4 import C6_OUT_DIR
from r20_6g_tsn.hetero_vq.stage_c7_hardening_v4 import C7_OUT_DIR
from r20_6g_tsn.hetero_vq.stage_c8_v4_freeze_v4 import C8_OUT_DIR
from r20_6g_tsn.hetero_vq.verify_v4_final_freeze import (
    V4_TEST_SUITES_ALL_13,
    _check_no_zero_p_strings,
    _check_protocol_hashes,
)
from r20_6g_tsn.std_rl.stage_v45_readonly_audit import AUDIT_OUT_DIR
from r20_6g_tsn.std_rl.stage_v45_stdrl_successor import V45_OUT_DIR
from r20_6g_tsn.std_rl.stage_v46_exact_credit_successor import (
    V46_OUT_DIR,
    verify_all_74_prior_locks_untouched,
)


def main() -> None:
    suites = list(V4_TEST_SUITES_ALL_13) + [
        "r20_6g_tsn.tests.test_std_rl_v1",
        "r20_6g_tsn.tests.test_v45_readonly_audit",
        "r20_6g_tsn.tests.test_cppo_tuned_v46",
        "r20_6g_tsn.tests.test_cppo_exact_credit_v46r2",
        "r20_6g_tsn.tests.test_v46_exact_credit_package",
    ]
    print(f"=== 1. Running ALL {len(suites)} Unit Test Suites (`v4` + `v4.5` + `v4.6`) ===", flush=True)
    proc = subprocess.run([sys.executable, "-m", "unittest"] + suites, check=False)
    if proc.returncode != 0:
        raise SystemExit(proc.returncode)

    print("=== 2. Verifying ALL 74 Prior Frozen Locks + `v4.6-ExactCredit-CPPO` SHA-256 Locks ===", flush=True)
    v4_n, v45_n, aud_n = verify_all_74_prior_locks_untouched()
    v46_n = _check_protocol_hashes(V46_OUT_DIR / "PROTOCOL.md")
    print(f"Verified {v4_n} v4 + {v45_n} v4.5 + {aud_n} audit + {v46_n} v4.6 = {v4_n + v45_n + aud_n + v46_n} TOTAL locks.", flush=True)

    print("=== 3. Validating ALL Publication SVGs (+ Zero-Overflow & Zero-Overlap on C8, v4.5 & v4.6) ===", flush=True)
    all_svgs = list(Path("r20_6g_tsn/artifacts").glob("*/figures/*.svg"))
    for sp in all_svgs:
        root = ET.fromstring(sp.read_text(encoding="utf-8"))
        assert root.tag.endswith("svg"), f"Invalid SVG root: {sp}"
    strict_svgs = (
        list((C8_OUT_DIR / "figures").glob("*.svg"))
        + list((V45_OUT_DIR / "figures").glob("*.svg"))
        + list((V46_OUT_DIR / "figures").glob("*.svg"))
    )
    for sp in strict_svgs:
        assert_svg_clean_layout(sp)
    print(f"Validated {len(all_svgs)} SVGs (all valid XML) + {len(strict_svgs)} C8/v4.5/v4.6 SVGs passed zero-overflow & zero-overlap.", flush=True)

    print("=== 4. Auditing Statistical Output Hygiene (Zero `p=0` Across C5..v4.6) ===", flush=True)
    p_tot = (
        _check_no_zero_p_strings(C5_OUT_DIR / "summary_cert8.json")
        + _check_no_zero_p_strings(C6_OUT_DIR / "summary_cert9.json")
        + _check_no_zero_p_strings(C7_OUT_DIR / "summary_cert10.json")
        + _check_no_zero_p_strings(C8_OUT_DIR / "summary_cert11.json")
        + _check_no_zero_p_strings(V45_OUT_DIR / "summary_cert12.json")
        + _check_no_zero_p_strings(AUDIT_OUT_DIR / "summary_readonly_audit.json")
        + _check_no_zero_p_strings(V46_OUT_DIR / "summary_cert13.json")
    )
    print(f"Checked {p_tot} total p-strings across C5..v4.6: ZERO forbidden p=0 strings.", flush=True)
    print("=== ALL `v4` + `v4.5` + `v4.6-ExactCredit-CPPO` VERIFICATION CHECKS PASSED ===", flush=True)


if __name__ == "__main__":
    main()
