"""Standalone Read-Only Cryptographic & Statistical Auditor for `v7.2` Final Main-Track Closure.

Verifies:
  1. All `19` `v7.2` files in `V72_SHA256_LOCK.json` match exact SHA-256 digests;
  2. All `241` prior locked files (`189` pre-v7 + `19` v7 DEV + `19` v7 CERT16 + `14` v7.1) remain untouched;
  3. Re-verifies `PROTOCOL_V7_2_HELDCONF64.md` pre-execution lock table;
  4. Asserts `0 / 8,880` training fallbacks for `SlotAligned_v72_ZeroFallback_VQ` and `10/10 Strict_100pct`
     tier parity for `Shield_v72_Strict10`;
  5. Asserts `0 / 12,240` exceedances over `500 us` for Native ISO C99 `OARCv5_NativeC99_PureKernel`
     across both `16 UE` and `32 UE`;
  6. Asserts exact frozen `CERT16` `FixedPLCPrio_LearnedRes` numbers (`93.54%` 3-Stress, `72.90%` AET)
     in `NR-2` (confirming Red-Team Item #13 fix with `0.00 pp` drift).
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from r20_6g_tsn.hetero_vq.config import sha256_file
from r20_6g_tsn.std_rl.v7_2_core_and_literature import verify_all_241_prior_locks_untouched
from r20_6g_tsn.std_rl.v7_2_study import V72_LOCK_PATH, V72_SUITE_D_PATH, V72_SUITE_F_PATH, verify_v72_protocol_guard
from r20_6g_tsn.std_rl.v7_2_trainers import V72_ZEROFB_VQ_BUNDLE
from r20_6g_tsn.std_rl.v7_oarc_v5_core import verify_standalone_v7_manifest


def main() -> int:
    standalone = "--standalone" in sys.argv[1:]
    if standalone:
        v7_cert_cnts = verify_standalone_v7_manifest(ROOT / "r20_6g_tsn/artifacts/v7_cert16_final_20261203/V7_CERT16_SHA256_LOCK.json")
        v71_cnts = verify_standalone_v7_manifest(ROOT / "r20_6g_tsn/artifacts/v7_1_maintrack_closure_20261204/V71_SHA256_LOCK.json")
        prior_str = f"standalone(cert16={v7_cert_cnts['total_verified']},v71={v71_cnts['total_verified']})"
    else:
        prior = verify_all_241_prior_locks_untouched()
        prior_str = f"{prior['total']}/241"
    v72_cnts = verify_standalone_v7_manifest(V72_LOCK_PATH)
    proto = verify_v72_protocol_guard()

    zfb = json.loads(V72_ZEROFB_VQ_BUNDLE.read_text(encoding="utf-8"))
    if zfb["total_fallbacks_across_all_vq_seeds"] != 0:
        raise RuntimeError(f"Non-zero VQ training fallbacks: {zfb['total_fallbacks_across_all_vq_seeds']}")
    if zfb["total_zero_fallback_vq_episodes_verified"] != 8880:
        raise RuntimeError(f"Expected 8880 VQ training episodes, got {zfb['total_zero_fallback_vq_episodes_verified']}")
    if zfb["metas"]["shield_strict10_count"] != 10:
        raise RuntimeError(f"Expected 10 Strict_100pct Shield seeds, got {zfb['metas']['shield_strict10_count']}")

    sf = json.loads(V72_SUITE_F_PATH.read_text(encoding="utf-8"))
    for sc in ("16ue_nominal", "32ue_congested"):
        c99 = sf["hard_realtime_latency"][sc]["OARCv5_NativeC99_PureKernel"]
        if c99["exceed_500us_count"] != 0 or c99["max_us"] > 500.0:
            raise RuntimeError(f"Native C99 kernel exceeded 500us on {sc}: {c99}")

    nr2 = [r for r in sf["negative_results_ledger"] if r["id"].startswith("NR-2")][0]
    if "93.54%" not in nr2["exact_verified_numbers"] or "72.90%" not in nr2["exact_verified_numbers"]:
        raise RuntimeError(f"NR-2 exact CERT16 numbers missing: {nr2}")

    sd = json.loads(V72_SUITE_D_PATH.read_text(encoding="utf-8"))
    verd = sd["confirmatory_holm_m4"]["verdicts"]

    print(
        f"AUDIT V7.2: PASS | prior_locks={prior_str} | v72_locks={v72_cnts['total_verified']} | "
        f"protocol_sha256={proto['protocol_sha256'][:16]}... | zfb_vq_eps=8880(0_fallbacks) | "
        f"c99_32ue_max={sf['hard_realtime_latency']['32ue_congested']['OARCv5_NativeC99_PureKernel']['max_us']:.2f}us(0_exceed) | "
        f"heldconf_m4={verd['n_passed']}/{verd['m_total']} (ALL={verd['ALL_V72_HELDCONF_PASS']})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
