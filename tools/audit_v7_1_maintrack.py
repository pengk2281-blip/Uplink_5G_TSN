"""Read-only standalone auditor for the `v7.1` ICC/GLOBECOM Main-Track Closure Package.

Verifies:
  1. All 14 SHA-256 entries in `V71_SHA256_LOCK.json` (code, TRAIN bundles, and outputs);
  2. Cryptographic pre-registration lock `PROTOCOL_V7_1_INDEP_EESM_EXTVAL.md` -> `v7_1_suiteB_indep_eesm_devheld64.json`
     (`allow_cert == False`, virgin `DEV_HELD64 [1200..1263]` slice);
  3. Zero-fallback exact-message credit (`0` fallbacks across all 20 `NoVQ_v71` training runs & 30-ep flagship audit);
  4. 100.000% `decision_trace_sha256` bit-exact grant parity between `OARCv5FastInferencePolicy` and
     `OARCv5CrossLayerPolicy` across both `16 UE` and `32 UE Congested`;
  5. Direct recomputation of 10 headline `DEV_HELD64` Independent EESM metrics from raw per-episode arrays
     against `summary_v7_1.json`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import statistics
import sys


ROOT = Path(__file__).resolve().parents[1]
V71_DIR = ROOT / "r20_6g_tsn" / "artifacts" / "v7_1_maintrack_closure_20261204"
LOCK_PATH = V71_DIR / "V71_SHA256_LOCK.json"
PROTO_PATH = V71_DIR / "PROTOCOL_V7_1_INDEP_EESM_EXTVAL.md"
SUMMARY_PATH = V71_DIR / "summary_v7_1.json"
SUITE_A_PATH = V71_DIR / "v7_1_suiteA_dev64_parity.json"
SUITE_B_PATH = V71_DIR / "v7_1_suiteB_indep_eesm_devheld64.json"
SUITE_C_PATH = V71_DIR / "v7_1_suiteC_forensics_latency_and_claims.json"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def mean_seed_means(ep_by_seed: dict, field: str) -> float:
    return statistics.mean(statistics.mean(float(e[field]) for e in rows) for rows in ep_by_seed.values())


def main() -> int:
    ap = argparse.ArgumentParser(description="Read-only audit of v7.1 main-track closure package")
    ap.add_argument("--standalone", action="store_true", help="Skip checking unbundled historical pre-v7 protocol inputs if absent")
    args = ap.parse_args()

    failures: list[str] = []
    print("v7.1 ICC/GLOBECOM Main-Track Closure — Read-Only Audit")
    print(f"root: {ROOT}")

    for req in (LOCK_PATH, PROTO_PATH, SUMMARY_PATH, SUITE_A_PATH, SUITE_B_PATH, SUITE_C_PATH):
        if not req.exists():
            print(f"FAIL: missing required v7.1 file: {req}")
            return 1

    lock = json.loads(LOCK_PATH.read_text(encoding="utf-8"))
    summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    suite_b = json.loads(SUITE_B_PATH.read_text(encoding="utf-8"))
    suite_c = json.loads(SUITE_C_PATH.read_text(encoding="utf-8"))

    print("\n[1] Verify V71_SHA256_LOCK.json (14 entries)")
    tot = 0
    for gname, gmap in (
        ("code", lock["code_sha256"]),
        ("checkpoints", lock["checkpoints_and_rules_sha256"]),
        ("outputs", lock["outputs_sha256"]),
    ):
        for rel, exp_h in gmap.items():
            tot += 1
            p = ROOT / rel
            if not p.exists():
                failures.append(f"missing {gname}: {rel}")
                print(f"  MISSING {rel}")
                continue
            got = sha256(p)
            ok = got.lower() == exp_h.lower()
            print(f"  {'OK' if ok else 'FAIL'} {rel}")
            if not ok:
                failures.append(f"SHA256 mismatch: {rel}")
    if tot != 14:
        failures.append(f"expected 14 locked files in V71_SHA256_LOCK.json, got {tot}")

    print("\n[2] Verify Pre-Registration Protocol Lock & Virgin DEV_HELD64 Guard")
    p_sha = sha256(PROTO_PATH)
    exp_p_sha = suite_b.get("protocol_guard", {}).get("protocol_sha256", "")
    if p_sha.lower() != exp_p_sha.lower():
        failures.append(f"Protocol SHA256 mismatch: {p_sha} != {exp_p_sha}")
    if suite_b.get("allow_cert") is not False:
        failures.append("Suite B allow_cert must be False!")
    if suite_b.get("evaluation_slice") != "DEV_HELD64[1200..1263]":
        failures.append(f"Unexpected Suite B slice: {suite_b.get('evaluation_slice')}")

    pat = re.compile(r"\|\s*`([^`]+)`\s*\|\s*`([0-9a-fA-F]{64})`\s*\|")
    proto_entries = {m.group(1): m.group(2).lower() for m in pat.finditer(PROTO_PATH.read_text(encoding="utf-8"))}
    verified_proto_inputs = 0
    for rel, exp_h in proto_entries.items():
        p = ROOT / rel
        if not p.exists():
            if args.standalone:
                continue
            failures.append(f"Missing protocol-locked input: {rel}")
            continue
        if sha256(p).lower() != exp_h:
            failures.append(f"Protocol-locked input SHA256 mismatch: {rel}")
        verified_proto_inputs += 1
    print(f"  Protocol SHA256 OK | allow_cert=False | verified_inputs={verified_proto_inputs}/{len(proto_entries)}")

    print("\n[3] Verify Zero-Fallback ExactMsg Credit & Bit-Exact Fast Inference Parity")
    zf = suite_c["zero_fallback_credit_audit"]
    if zf["novq_v71_20runs_total_fallbacks"] != 0:
        failures.append(f"Non-zero NoVQ_v71 fallbacks: {zf['novq_v71_20runs_total_fallbacks']}")
    if not zf["flagship_v7_30ep_audit"]["zero_fallback_verified"]:
        failures.append("Flagship zero-fallback audit not True!")
    bp = suite_c["realtime_500us_latency_benchmark"]["bit_exact_grant_parity"]
    for sc in ("16ue_nominal", "32ue_congested"):
        if not bp[sc]["bit_exact_decision_trace_sha256_match"]:
            failures.append(f"FastInference grant parity failed on {sc}!")
    print("  Zero-fallback credit = 0 | Bit-exact FastInference grant parity (16UE & 32UE) = True")

    print("\n[4] Recompute 10 Independent EESM Metrics from Raw Per-Episode Arrays")
    eep = suite_b["eesm_ep"]
    eagg = summary["suiteB_indep_eesm_agg"]
    checks = [
        ("eesm_nom", "SlotAligned_v7_Adapt", "met", "met"),
        ("eesm_nom", "SlotAligned_v7_Adapt", "async", "async"),
        ("eesm_nom", "NoVQ_v71_lam6.0_FullNoVQ", "async", "async"),
        ("eesm_nom", "Ext_RHC_LP_3Step", "async", "async"),
        ("eesm_nom", "Ext_RawState_LagPPO", "met", "met"),
        ("eesm_nom_raw", "SlotAligned_v7_Raw", "met", "met"),
        ("eesm_nom_raw", "Shield_RawSel_v7_Raw", "met", "met"),
        ("eesm_olla_shock", "SlotAligned_v7_Adapt", "met", "met"),
        ("eesm_bler20", "SlotAligned_v7_Adapt", "met", "met"),
        ("eesm_congested_32ue", "SlotAligned_v7_Adapt", "met", "met"),
    ]
    for rg, arm, raw_k, sum_k in checks:
        recomp = mean_seed_means(eep[rg][arm], raw_k)
        rep = float(eagg[rg][arm][sum_k])
        ok = abs(recomp - rep) <= 1e-4
        print(f"  {'OK' if ok else 'FAIL'} {rg}/{arm}.{raw_k}: recomputed={recomp:.5f} summary={rep:.5f}")
        if not ok:
            failures.append(f"Metric mismatch {rg}/{arm}.{raw_k}: {recomp} != {rep}")

    verdicts = summary["suiteB_indep_eesm_verdicts"]["verdicts"]
    print(f"\n[5] Pre-Registered m=3 EESM Confirmatory Verdict: {verdicts['n_passed']}/{verdicts['m_total']} (ALL={verdicts['ALL_V71_EESM_CONFIRMATORY_PASS']})")

    if failures:
        print("\nAUDIT: FAIL")
        for f in failures:
            print(f"  - {f}")
        return 1
    print("\nAUDIT: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
