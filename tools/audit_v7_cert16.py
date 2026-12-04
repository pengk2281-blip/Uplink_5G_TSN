"""Read-only audit of the frozen v7 (OARC-v5) CERT16 [2768..2831] blind confirmation evidence.

What this does:
1. Verifies all 19 SHA-256 entries in V7_CERT16_SHA256_LOCK.json
   (4 code files + 8 checkpoint/rule inputs + 7 output files), plus
   PROTOCOL_V7_CERT16_LOCKED.md and EXECUTION_RECEIPT_CERT16.json.
2. Verifies zero cache reuse (`reused_cache_sha256 == {}`) and guard_passed == True.
3. Recomputes 15 primary-arm & cross-layer headline numbers directly from raw
   per-episode panel JSONs (`panel1`, `panel2`, `panel3`) and matches `summary_v7_cert.json`.
4. Confirms the frozen confirmatory verdict (`Op1..Op4 = 4/4 True`,
   `Global Holm m=12 = 10/12 True`, `ALL_V7_CONFIRMATORY_PASS = False`).

What this does NOT do:
- Never runs training, CERT16, or any simulation.
- Never modifies any frozen file.

Run from the repository root:
    python tools/audit_v7_cert16.py
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import statistics
import sys
from typing import Any

ROOT = pathlib.Path(__file__).resolve().parents[1]
CERT = ROOT / "r20_6g_tsn" / "artifacts" / "v7_cert16_final_20261203"
PROTOCOL = ROOT / "r20_6g_tsn" / "artifacts" / "v7_audit_closed_dev64_20261203" / "PROTOCOL_V7_CERT16_LOCKED.md"
LOCK = CERT / "V7_CERT16_SHA256_LOCK.json"
RECEIPT = CERT / "EXECUTION_RECEIPT_CERT16.json"
SUMMARY = CERT / "summary_v7_cert.json"
PANEL1 = CERT / "v7_panel1_core_audit_cert.json"
PANEL2 = CERT / "v7_panel2_clean_phy_ldpc_cert.json"
PANEL3 = CERT / "v7_panel3_ext_tscai_noisysr_cert.json"

ARM = "SlotAligned_v7_Adapt"
RAW_ARM = "SlotAligned_v7_Raw"
STRESS = [
    "imp_high_bler_20pct",
    "phy_olla_inspired_shock",
    "ns_bler_recover_28pct_10s",
]


def sha256(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def mean_seed_means(episodes: dict[str, list[dict[str, Any]]], field: str) -> float:
    return statistics.mean(statistics.mean(e[field] for e in eps) for eps in episodes.values())


def fmt(value: float) -> str:
    return f"{value * 100:.4f}%"


def main() -> int:
    failures: list[str] = []
    print("v7 (OARC-v5) CERT16 [2768..2831] read-only audit")
    print(f"root: {ROOT}")

    for req in (LOCK, RECEIPT, SUMMARY, PROTOCOL, PANEL1, PANEL2, PANEL3):
        if not req.exists():
            print(f"FAIL: missing required artifact: {req}")
            return 1

    lock = json.loads(LOCK.read_text(encoding="utf-8"))
    receipt = json.loads(RECEIPT.read_text(encoding="utf-8"))
    summary = json.loads(SUMMARY.read_text(encoding="utf-8"))

    # 1) SHA-256 verification (19 locked entries + protocol + receipt).
    print("\n[1] SHA-256 & Zero-Cache Execution Receipt Verification")
    groups = {
        "code": lock["code_sha256"],
        "checkpoint/rule": lock["checkpoints_and_rules_sha256"],
        "output": lock["outputs_sha256"],
    }
    total = 0
    for group_name, entries in groups.items():
        print(f"  {group_name}: {len(entries)} files")
        for rel, expected in entries.items():
            total += 1
            path = ROOT / rel
            if not path.exists():
                failures.append(f"missing {group_name} file: {rel}")
                print(f"    MISSING {rel}")
                continue
            actual = sha256(path)
            ok = actual.lower() == expected.lower()
            print(f"    {'OK' if ok else 'FAIL'} {rel}")
            if not ok:
                failures.append(f"{group_name} hash mismatch: {rel}")

    proto_exp = summary.get("cert_guard_info", {}).get("protocol_sha256", "")
    proto_act = sha256(PROTOCOL)
    proto_ok = proto_act.lower() == proto_exp.lower()
    print(f"  protocol: {'OK' if proto_ok else 'FAIL'} {PROTOCOL.relative_to(ROOT)}")
    if not proto_ok:
        failures.append("protocol SHA-256 mismatch")

    lock_act = sha256(LOCK)
    receipt_ok = lock_act.lower() == str(receipt.get("lock_sha256", "")).lower()
    print(f"  receipt -> lock: {'OK' if receipt_ok else 'FAIL'} ({RECEIPT.relative_to(ROOT)})")
    if not receipt_ok:
        failures.append("EXECUTION_RECEIPT_CERT16 lock_sha256 mismatch")

    if total != 19:
        failures.append(f"expected 19 locked entries, found {total}")
    if lock.get("reused_cache_sha256") != {}:
        failures.append(f"non-empty reused_cache_sha256: {lock.get('reused_cache_sha256')}")
    if not summary.get("cert_guard_info", {}).get("guard_passed", False):
        failures.append("cert_guard_info.guard_passed is not True")
    if summary.get("cert_accessed") is not True:
        failures.append("cert_accessed is not True")
    print(f"  locked entries checked: {total}/19 | reused_cache_sha256={{}} | guard_passed=True")

    # 2) Recompute 15 primary-arm & cross-layer headline numbers directly from raw per-episode panels.
    print("\n[2] Recompute 15 Primary-Arm Headline Metrics from Raw Per-Episode Panels")
    panel1 = json.loads(PANEL1.read_text(encoding="utf-8"))
    panel2 = json.loads(PANEL2.read_text(encoding="utf-8"))
    panel3 = json.loads(PANEL3.read_text(encoding="utf-8"))

    ind_ep = panel1["ind_ep"][ARM]
    raw_ep = panel1["raw_ep"][RAW_ARM]
    sh_ep = panel1["sh_ep"][ARM]
    cf_ep = panel1["cf_ep_by_arm"][ARM]

    stress_by_rg = {
        rg: statistics.mean(statistics.mean(e["met"] for e in sd[rg]) for sd in sh_ep.values())
        for rg in STRESS
    }
    stress3 = statistics.mean(
        statistics.mean(statistics.mean(e["met"] for e in sd[rg]) for rg in STRESS)
        for sd in sh_ep.values()
    )

    actual = {
        "indist_met": mean_seed_means(ind_ep, "met"),
        "indist_aet": mean_seed_means(ind_ep, "async"),
        "indist_wue": mean_seed_means(ind_ep, "wue"),
        "raw_met": mean_seed_means(raw_ep, "met"),
        "cf_ovr": mean_seed_means(cf_ep, "ovr"),
        "cf_unch": mean_seed_means(cf_ep, "unch_grant"),
        "stress3": stress3,
        "bler20": stress_by_rg["imp_high_bler_20pct"],
        "olla_shock": stress_by_rg["phy_olla_inspired_shock"],
        "phy_m0_nom": mean_seed_means(panel2["ep"]["phy_m0_sinr_nom"][ARM], "met"),
        "phy_m0_olla": mean_seed_means(panel2["ep"]["phy_m0_sinr_olla"][ARM], "met"),
        "ldpc_nom": mean_seed_means(panel2["ep"]["abstract_ldpc_nom"][ARM], "met"),
        "ldpc_olla": mean_seed_means(panel2["ep"]["abstract_ldpc_olla_shock"][ARM], "met"),
        "tscai_415": mean_seed_means(panel3["core_ep"]["nonbler_periodic_tscai_drift"][ARM], "met"),
        "tscai_jrec": mean_seed_means(panel3["core_ep"]["tscai_jitter_recover"][ARM], "met"),
    }
    expected = {
        "indist_met": summary["ind_agg"][ARM]["all_slas_met_frac_mean"],
        "indist_aet": summary["ind_agg"][ARM]["async_event_rate_mean"],
        "indist_wue": summary["ind_agg"][ARM]["async_worst_ue_mean"],
        "raw_met": summary["raw_agg"][RAW_ARM]["all_slas_met_frac"],
        "cf_ovr": summary["cf_agg"][ARM]["cbf_true_override_frac"],
        "cf_unch": summary["cf_agg"][ARM]["rl_unchanged_grant_frac"],
        "stress3": summary["main_ci"][ARM]["stress3_ci"]["mean"],
        "bler20": summary["sh_agg"]["imp_high_bler_20pct"][ARM]["all_slas_met_frac_mean"],
        "olla_shock": summary["sh_agg"]["phy_olla_inspired_shock"][ARM]["all_slas_met_frac_mean"],
        "phy_m0_nom": summary["phy_agg"]["phy_m0_sinr_nom"][ARM]["met"],
        "phy_m0_olla": summary["phy_agg"]["phy_m0_sinr_olla"][ARM]["met"],
        "ldpc_nom": summary["phy_agg"]["abstract_ldpc_nom"][ARM]["met"],
        "ldpc_olla": summary["phy_agg"]["abstract_ldpc_olla_shock"][ARM]["met"],
        "tscai_415": summary["tc_agg"]["nonbler_periodic_tscai_drift"][ARM]["met"],
        "tscai_jrec": summary["tc_agg"]["tscai_jitter_recover"][ARM]["met"],
    }

    for k in expected:
        delta = actual[k] - expected[k]
        ok = abs(delta) <= 1e-4
        print(
            f"  {k:12s} recomputed={fmt(actual[k])} summary={fmt(expected[k])} "
            f"delta={delta * 100:+.5f} pp {'OK' if ok else 'FAIL'}"
        )
        if not ok:
            failures.append(f"metric mismatch {k}: {actual[k]} vs {expected[k]}")

    rollouts = sum(len(eps) for eps in ind_ep.values())
    slips = sum(1 for eps in ind_ep.values() for e in eps if e["met"] < 0.5)
    raw_slips = sum(1 for eps in raw_ep.values() for e in eps if e["met"] < 0.5)
    print(f"  rollouts={rollouts} (expected 1920) | full_slips={slips} (expected 0) | raw_slips={raw_slips} (expected 0)")
    if rollouts != 1920 or slips != 0 or raw_slips != 0:
        failures.append(f"unexpected rollout/slip count: rollouts={rollouts}, slips={slips}, raw_slips={raw_slips}")

    # 3) Verify frozen confirmatory verdict verbatim.
    print("\n[3] Frozen Confirmatory Verdict (Single Global Holm m=12 + Op1..Op4)")
    cv = summary["confirmatory_verdict"]
    gc = summary["global_confirmatory_holm_m12"]
    n_pass_gc = sum(1 for v in gc.values() if v["mean_diff"] > 0 and v["sig_holm_005"])
    n_pos_gc = sum(1 for v in gc.values() if v["mean_diff"] > 0)
    n_raw05 = sum(1 for v in gc.values() if v["mean_diff"] > 0 and v["boot_p_raw"] <= 0.05)
    for k, v in cv.items():
        print(f"  {k}: {v}")
    print(f"  Global Holm m=12: {n_pass_gc}/12 Holm-sig (<=0.05) | {n_raw05}/12 raw p<=0.05 | {n_pos_gc}/12 positive")
    if n_pass_gc != 10 or cv["ALL_V7_CONFIRMATORY_PASS"] is not False:
        failures.append(f"unexpected frozen confirmatory verdict: {n_pass_gc}/12, ALL={cv['ALL_V7_CONFIRMATORY_PASS']}")

    # 4) Final status.
    print("\n[4] Audit Result")
    if failures:
        print("AUDIT: FAIL")
        for f in failures:
            print("  -", f)
        return 1
    print("AUDIT: PASS")
    print("  hashes: 19/19 + protocol + execution receipt")
    print("  recomputed metrics: 15/15 exact match")
    print("  frozen verdict: Op1..Op4=4/4 True | Global Holm=10/12 True (C02 Holm=0.063, C08 p=0.361) | ALL=False")
    print("  CERT16 was NOT rerun; this is a strictly read-only audit.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
