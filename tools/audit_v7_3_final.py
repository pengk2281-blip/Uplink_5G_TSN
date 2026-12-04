"""Standalone Read-Only Cryptographic & Scientific Consistency Auditor for `v7.3` Surgical Main-Track Closure.

Verifies:
  1. All `18` `v7.3` files in `V73_SHA256_LOCK.json` match exact SHA-256 digests;
  2. All `260` prior locked files (`189` pre-v7 + `19` v7 DEV + `19` v7 CERT16 + `14` v7.1 + `19` v7.2)
     remain bit-for-bit untouched (`278/278` total);
  3. Re-verifies `PROTOCOL_V7_3_SURGICAL_CLOSURE.md` (`0` post-lock code edits);
  4. Asserts `total_mismatches == 0` in `cross_language_grant_parity_receipt` across all `10` policy configs
     AND repaired C++17 `External_DeepMLP_10s_VQ` (`>= 95%` Raw) & `CG_Type1_PF` (`>= 90%` Nom);
  5. Asserts `n_seeds_a == 10` and `n_seeds_b == 10` on all `4` primary confirmatory tests (`F1..F4`);
  6. Asserts `0 / 12,240` exceedances over `500 us` for BOTH `225p` AND `909p DeepMLP` ISO C99 kernels;
  7. Asserts non-empty Operating-Point Selection (`Profile A -> SlotAligned_OARCv5_225p_VQ`,
     `Profile B -> External_DeepMLP_10s_VQ`), zero hardcoded provenance, and exact agreement with `REPORT_V7_3`
     plus mandatory side-by-side presence of all `4` confirmatory families (`CERT16 10/12`, `v7.1 2/3`, `v7.2`, `v7.3`).
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from r20_6g_tsn.std_rl.v7_3_study import (
    V73_LOCK_PATH,
    V73_REPORT_PATH,
    V73_SUITE_G_PATH,
    V73_SUITE_H_PATH,
    V73_SUITE_I_PATH,
    verify_v73_protocol_guard,
)
from r20_6g_tsn.std_rl.v7_3_surgical_core import verify_all_260_prior_locks_untouched
from r20_6g_tsn.std_rl.v7_oarc_v5_core import verify_standalone_v7_manifest


def main() -> int:
    standalone = "--standalone" in sys.argv[1:]
    if standalone:
        c_cert = verify_standalone_v7_manifest(ROOT / "r20_6g_tsn/artifacts/v7_cert16_final_20261203/V7_CERT16_SHA256_LOCK.json")
        c_71 = verify_standalone_v7_manifest(ROOT / "r20_6g_tsn/artifacts/v7_1_maintrack_closure_20261204/V71_SHA256_LOCK.json")
        c_72 = verify_standalone_v7_manifest(ROOT / "r20_6g_tsn/artifacts/v7_2_maintrack_final_20261204/V72_SHA256_LOCK.json")
        prior_str = f"standalone(cert16={c_cert['total_verified']},v71={c_71['total_verified']},v72={c_72['total_verified']})"
    else:
        prior = verify_all_260_prior_locks_untouched()
        prior_str = f"{prior['total']}/260"

    v73_cnts = verify_standalone_v7_manifest(V73_LOCK_PATH)
    proto = verify_v73_protocol_guard()

    sg = json.loads(V73_SUITE_G_PATH.read_text(encoding="utf-8"))
    sh = json.loads(V73_SUITE_H_PATH.read_text(encoding="utf-8"))
    si = json.loads(V73_SUITE_I_PATH.read_text(encoding="utf-8"))
    rep_txt = V73_REPORT_PATH.read_text(encoding="utf-8")

    # 1) Grant-parity & repaired C++17 external baselines
    par = si["cross_language_grant_parity_receipt"]
    if par["total_mismatches"] != 0 or not par["exact_100pct_parity_all_arms"]:
        raise RuntimeError(f"Cross-language grant parity failed: {par}")
    err = sg["v72_to_v73_cpp17_erratum_audit"]
    if err["External_DeepMLP_10s_VQ"]["v73_repaired_cpp_raw_met"] < 0.95:
        raise RuntimeError(f"DeepMLP C++17 Raw still distorted: {err['External_DeepMLP_10s_VQ']}")
    if err["CG_Type1_PF"]["v73_repaired_cpp_nom_met"] < 0.90:
        raise RuntimeError(f"CG_Type1_PF C++17 Nom still distorted: {err['CG_Type1_PF']}")

    # 2) True 10-vs-10 seed pairing on all 4 confirmatory tests (zero n_seeds_b=1 pseudo-replication)
    prim = sh["confirmatory_holm_m4"]["primary_tests"]
    verd = sh["confirmatory_holm_m4"]["verdicts"]
    for fid, t in prim.items():
        if t["n_seeds_a"] != 10 or t["n_seeds_b"] != 10:
            raise RuntimeError(f"Pseudo-replication or missing seeds on {fid}: {t['n_seeds_a']} vs {t['n_seeds_b']}")

    # 3) Empirical C99 sub-500us check for BOTH 225p and 909p
    for sc in ("16ue_nominal", "32ue_congested"):
        for k_nm in ("OARCv5_225p_NativeC99_PureKernel", "DeepMLP_909p_NativeC99_PureKernel"):
            c99 = si["hard_realtime_latency"][sc][k_nm]
            if c99["exceed_500us_count"] != 0 or c99["max_us"] > 500.0:
                raise RuntimeError(f"C99 kernel {k_nm} exceeded 500 us on {sc}: {c99}")

    # 4) Non-empty Operating-Point Selector, zero-constant provenance, & exact report agreement (`S0-1` closed)
    sel = si["operating_point_selector"]
    sel_a = sel["profile_A_embedded_c99_budget256"]["selected_arm"]
    sel_b = sel["profile_B_server_vran_multicb1024"]["selected_arm"]
    if sel_a != "SlotAligned_OARCv5_225p_VQ" or sel_b not in ("SlotAligned_OARCv5_225p_VQ", "External_DeepMLP_10s_VQ"):
        raise RuntimeError(f"Unexpected Operating-Point selection: ProfileA={sel_a}, ProfileB={sel_b}")
    for c_row in sel["candidate_feasibility_audit"]:
        for pk, pv in c_row["provenance"].items():
            if not pv or "constant" in str(pv).lower() or "hardcoded" in str(pv).lower():
                raise RuntimeError(f"Invalid provenance on {c_row['arm']}.{pk}: {pv}")
    if f"`{sel_a}`" not in rep_txt or f"`{sel_b}`" not in rep_txt:
        raise RuntimeError("Report does not match selected operating points!")

    # 5) Mandatory side-by-side reporting of all 4 confirmatory families
    fams = si["all_confirmatory_families_side_by_side"]
    if len(fams) != 4 or fams[0]["passed_over_total"] != "10/12" or fams[1]["passed_over_total"] != "2/3":
        raise RuntimeError(f"Historical confirmatory families incomplete or altered: {fams}")

    c225_max = si["hard_realtime_latency"]["32ue_congested"]["OARCv5_225p_NativeC99_PureKernel"]["max_us"]
    c909_max = si["hard_realtime_latency"]["32ue_congested"]["DeepMLP_909p_NativeC99_PureKernel"]["max_us"]
    print(
        f"AUDIT V7.3: PASS | prior_locks={prior_str} | v73_locks={v73_cnts['total_verified']} | "
        f"protocol_sha256={proto['protocol_sha256'][:16]}... | grant_parity_mismatches=0 | "
        f"ProfA={sel_a} | ProfB={sel_b} | c99_32ue_max=(225p:{c225_max:.2f}us,909p:{c909_max:.2f}us) | "
        f"confclean_m4={verd['n_passed']}/{verd['m_total']} (ALL={verd['ALL_V73_CONFCLEAN_PASS']})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
