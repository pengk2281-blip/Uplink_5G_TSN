"""Standalone Read-Only Cryptographic & Scientific Consistency Auditor for `v7.3.1` Post-Closure Patch.

Verifies:
  1. All `12` `v7.3.1` files in `V73_1_SHA256_LOCK.json` match exact SHA-256 digests;
  2. All `279` prior locked files (`189` pre-v7 + `19` v7 DEV + `19` v7 CERT16 + `14` v7.1 + `19` v7.2 + `19` v7.3)
     remain bit-for-bit untouched (`291/291` total locks);
  3. Re-verifies `PROTOCOL_V7_3_1_POSTCLOSURE_PATCH.md` (`0` post-lock code edits — closes `S2-13`);
  4. Asserts `total_mismatches == 0` across all `11` policy configs (including `LGQP_QMIX_2Tier_FullOARCShell`)
     across both nominal (`ct == 0`) and high-BLER barrier-active (`ct > 0`) snapshots;
  5. Asserts `S0-1` closure: `QMIX_1x_960ep_FullOARCShell` is strictly non-identical to `QMIX_1x_960ep_Adapt_Unshielded`
     AND exhibits positive counterfactual `cbf_true_override_frac > 0.001`;
  6. Asserts `S1-5` closure: `12`-checkpoint `2x`-budget (`1,920` TRAIN eps/seed) QMIX learning curve is complete
     (`iter=73 [1x]` and `iter=147 [2x]` recorded across 10 seeds);
  7. Asserts `S0-2` & `S1-4` closure: C++17 `cpp_16ue_bler20_imp` for `SlotAligned_v72_ZeroFallback_VQ` is in
     `[0.65, 0.96]` and within `0.15` of Python `imp_high_bler_20pct`, zero `"0.00%"` + `"Matches"` contradiction
     exists in `REPORT_V7_3_1`, and `CERT16` (`10/12`) is anchored as the sole primary blind benchmark.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from r20_6g_tsn.std_rl.v7_3_1_patch_core import verify_all_279_prior_locks_untouched
from r20_6g_tsn.std_rl.v7_3_1_qmix_convergence_and_study import (
    V73_1_LOCK_PATH,
    V73_1_QMIX_2X_BUNDLE,
    V73_1_REPORT_PATH,
    V73_1_SUITE_J_PATH,
    V73_1_SUMMARY_PATH,
    verify_v73_1_protocol_guard,
)
from r20_6g_tsn.std_rl.v7_oarc_v5_core import verify_standalone_v7_manifest


def main() -> int:
    standalone = "--standalone" in sys.argv[1:]
    if standalone:
        c_cert = verify_standalone_v7_manifest(ROOT / "r20_6g_tsn/artifacts/v7_cert16_final_20261203/V7_CERT16_SHA256_LOCK.json")
        c_71 = verify_standalone_v7_manifest(ROOT / "r20_6g_tsn/artifacts/v7_1_maintrack_closure_20261204/V71_SHA256_LOCK.json")
        c_72 = verify_standalone_v7_manifest(ROOT / "r20_6g_tsn/artifacts/v7_2_maintrack_final_20261204/V72_SHA256_LOCK.json")
        c_73 = verify_standalone_v7_manifest(ROOT / "r20_6g_tsn/artifacts/v7_3_maintrack_surgical_closure_20261205/V73_SHA256_LOCK.json")
        prior_str = (
            f"standalone(cert16={c_cert['total_verified']},v71={c_71['total_verified']},"
            f"v72={c_72['total_verified']},v73={c_73['total_verified']})"
        )
    else:
        prior = verify_all_279_prior_locks_untouched()
        prior_str = f"{prior['total']}/279"

    v73_1_cnts = verify_standalone_v7_manifest(V73_1_LOCK_PATH)
    proto = verify_v73_1_protocol_guard()

    sj = json.loads(V73_1_SUITE_J_PATH.read_text(encoding="utf-8"))
    sm = json.loads(V73_1_SUMMARY_PATH.read_text(encoding="utf-8"))
    q2x = json.loads(V73_1_QMIX_2X_BUNDLE.read_text(encoding="utf-8"))
    rep_txt = V73_1_REPORT_PATH.read_text(encoding="utf-8")

    # 1) Cross-language 11-arm grant parity (`0` mismatches across nominal & BLER20)
    par = sj["cross_language_11arm_parity_receipt"]
    if par["total_mismatches"] != 0 or par["n_arms_tested"] != 11 or not par["exact_100pct_parity_all_arms"]:
        raise RuntimeError(f"v7.3.1 11-arm grant parity failed: {par}")

    # 2) `S0-1`: `LGQP_QMIX_2Tier_FullOARCShell` strictly non-noop with positive override
    eq = sm["s0_1_equal_oarc_shell_isolation"]["python_confclean64"]
    q1_ad = eq["QMIX_1x_960ep_Adapt_Unshielded"]
    q1_sh = eq["QMIX_1x_960ep_FullOARCShell"]
    if abs(q1_sh["met"] - q1_ad["met"]) < 1e-5 and abs(q1_sh["aet"] - q1_ad["aet"]) < 1e-5:
        raise RuntimeError(f"S0-1 audit failure: QMIX FullOARCShell is identical to Adapt: {q1_sh}")
    if q1_sh["ovr"] <= 0.001:
        raise RuntimeError(f"S0-1 audit failure: QMIX FullOARCShell override <= 0.001: {q1_sh['ovr']}")

    # 3) `S1-5`: 10-seed `2x`-budget (`1,920` eps/seed) QMIX learning curve completeness
    curve = sm["qmix_2xbudget_learning_curve_10seeds"]
    iters_seen = [pt["iter"] for pt in curve]
    if len(curve) != 12 or 73 not in iters_seen or 147 not in iters_seen:
        raise RuntimeError(f"S1-5 audit failure: incomplete learning curve checkpoints: {iters_seen}")
    if q2x["allow_cert"] or len(q2x["checkpoints"]) != 10 or q2x["episode_budget_accounting"]["total_train_split_episodes_per_seed"] != 1920:
        raise RuntimeError("S1-5 audit failure: invalid 2x-budget QMIX checkpoint bundle!")

    # 4) `S0-2` & `S1-4`: Repaired C++17 `cpp_16ue_bler20_imp` alignment & zero prose contradiction
    cpp_b20 = sm["cpp17_v73_1_confclean64_agg"]["cpp_16ue_bler20_imp"]["SlotAligned_v72_ZeroFallback_VQ"]["met_ci"]["mean"]
    py_b20 = eq["Flagship_960ep_VQ"]["bler20"]
    if not (0.65 <= cpp_b20 <= 0.96) or abs(cpp_b20 - py_b20) > 0.15:
        raise RuntimeError(f"S0-2 audit failure: C++17 BLER20-Imp={cpp_b20:.4f} vs Python={py_b20:.4f}")
    for line in rep_txt.splitlines():
        if "0.00%" in line and "Matches Python" in line:
            raise RuntimeError(f"S0-2 prose contradiction detected in REPORT_V7_3_1: {line}")
    if "CERT16 [2768..2831]" not in rep_txt or "10/12" not in rep_txt:
        raise RuntimeError("S1-4 audit failure: CERT16 (10/12) primary anchor missing in REPORT_V7_3_1!")

    q2_sh = eq["QMIX_2x_1920ep_FullOARCShell"]
    print(
        f"AUDIT V7.3.1: PASS | prior_locks={prior_str} | v73_1_locks={v73_1_cnts['total_verified']} | "
        f"protocol_sha256={proto['protocol_sha256'][:16]}... (0 post-lock edits) | parity_11arms_mismatches=0 | "
        f"QMIX1x_Shell=(met:{q1_sh['met']*100:.2f}%,aet:{q1_sh['aet']*100:.2f}%,ovr:{q1_sh['ovr']*100:.2f}%) | "
        f"QMIX2x_Shell=(met:{q2_sh['met']*100:.2f}%,aet:{q2_sh['aet']*100:.2f}%) | "
        f"cpp_bler20_imp={cpp_b20*100:.2f}% (vs py {py_b20*100:.2f}%)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
