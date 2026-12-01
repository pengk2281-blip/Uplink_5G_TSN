"""Read-only audit of the frozen v5.3 CERT15 evidence.

What this does:
1. Verifies the 18 SHA-256 entries in V53_CERT_SHA256_LOCK.json:
   6 code files + 6 checkpoint/rule inputs + 6 output files.
2. Recomputes the primary-arm headline numbers from the per-episode panels.
3. Checks that the frozen gate verdict is still ALL_4_COHERENT_GATES_PASS=False.

What this does NOT do:
- It never runs training, CERT15, or any experiment.
- It never overwrites the frozen artifacts.

Run from the repository root:
    python tools/audit_v53_cert15.py
"""

from __future__ import annotations

import hashlib
import json
import pathlib
import statistics
import sys
from typing import Any

ROOT = pathlib.Path(__file__).resolve().parents[1]
CERT = ROOT / "r20_6g_tsn" / "artifacts" / "v5_3_cert15_final_20261201"
PROTOCOL = CERT / "PROTOCOL_V5_3_CERT15.md"
LOCK = CERT / "V53_CERT_SHA256_LOCK.json"
SUMMARY = CERT / "summary_v53_cert.json"
PANEL1 = CERT / "v53_panel1_main_ablations_cert.json"
PANEL3 = CERT / "v53_panel3_nonbler_tscai_cert.json"

ARM = "Asym_v5_r5"
RAW_ARM = "Asym_v5_Raw"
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
    seed_values = [statistics.mean(e[field] for e in eps) for eps in episodes.values()]
    return statistics.mean(seed_values)


def seed_mean_for_field(episodes: dict[str, list[dict[str, Any]]], field: str) -> list[float]:
    return [statistics.mean(e[field] for e in eps) for eps in episodes.values()]


def fmt(value: float) -> str:
    return f"{value * 100:.4f}%"


def main() -> int:
    failures: list[str] = []
    print("v5.3 CERT15 read-only audit")
    print(f"root: {ROOT}")

    if not LOCK.exists():
        print(f"FAIL: missing lock file: {LOCK}")
        return 1
    lock = json.loads(LOCK.read_text(encoding="utf-8"))
    summary = json.loads(SUMMARY.read_text(encoding="utf-8"))

    # 1) Hash verification: 18 locked entries.
    print("\n[1] SHA-256 verification")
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
                failures.append(f"{group_name} hash mismatch: {rel} expected={expected} actual={actual}")

    protocol_expected = summary.get("cert_guard_info", {}).get("protocol_sha256")
    if PROTOCOL.exists() and protocol_expected:
        protocol_actual = sha256(PROTOCOL)
        ok = protocol_actual.lower() == protocol_expected.lower()
        print(f"  protocol: {'OK' if ok else 'FAIL'} {PROTOCOL.relative_to(ROOT)}")
        if not ok:
            failures.append(f"protocol hash mismatch: expected={protocol_expected} actual={protocol_actual}")
    print(f"  locked entries checked: {total}/18")
    if total != 18:
        failures.append(f"expected 18 locked entries, found {total}")
    if not summary.get("cert_guard_info", {}).get("guard_passed", False):
        failures.append("cert_guard_info.guard_passed is not True")

    # 2) Recompute headline numbers from per-episode panels.
    print("\n[2] Recompute primary-arm headline from per-episode panels")
    panel1 = json.loads(PANEL1.read_text(encoding="utf-8"))
    panel3 = json.loads(PANEL3.read_text(encoding="utf-8"))

    ind_ep = panel1["ind_ep"][ARM]
    raw_ep = panel1["raw_ep"][RAW_ARM]
    sh_ep = panel1["sh_ep"][ARM]
    cf_ep = panel1["cf_ep_by_arm"][ARM]

    nominal = mean_seed_means(ind_ep, "met")
    aet = mean_seed_means(ind_ep, "async")
    wue = mean_seed_means(ind_ep, "wue")
    raw_sla = mean_seed_means(raw_ep, "met")
    cf = mean_seed_means(cf_ep, "ovr")

    stress_by_regime = {}
    for regime in STRESS:
        stress_by_regime[regime] = statistics.mean(
            [statistics.mean(e["met"] for e in seed[regime]) for seed in sh_ep.values()]
        )
    stress3 = statistics.mean(
        [
            statistics.mean(
                [statistics.mean(e["met"] for e in seed[regime]) for regime in STRESS]
            )
            for seed in sh_ep.values()
        ]
    )
    bler20 = stress_by_regime["imp_high_bler_20pct"]
    olla = stress_by_regime["phy_olla_inspired_shock"]

    def panel3_mean(section: str, regime: str) -> float:
        return statistics.mean(
            [statistics.mean(e["met"] for e in seed_list) for seed_list in panel3[section][regime][ARM].values()]
        )

    tscai415 = panel3_mean("core_ep", "nonbler_periodic_tscai_drift")
    tscai6 = panel3_mean("sweep_ep", "tscai_pos_6ms")

    rollouts = sum(len(eps) for eps in ind_ep.values())
    slips = sum(1 for eps in ind_ep.values() for e in eps if e["met"] < 1.0)

    expected = {
        "nominal": summary["ind_agg"][ARM]["all_slas_met_frac_mean"],
        "aet": summary["ind_agg"][ARM]["async_event_rate_mean"],
        "wue": summary["ind_agg"][ARM]["async_worst_ue_mean"],
        "stress3": summary["main_ci"][ARM]["stress3_ci"]["mean"],
        "raw": summary["raw_agg"][RAW_ARM]["all_slas_met_frac"],
        "bler20": summary["sh_agg"]["imp_high_bler_20pct"][ARM]["all_slas_met_frac_mean"],
        "olla": summary["sh_agg"]["phy_olla_inspired_shock"][ARM]["all_slas_met_frac_mean"],
        "tscai415": summary["nb_agg"]["nonbler_periodic_tscai_drift"][ARM]["met"],
        "tscai6": summary["sw_agg"]["tscai_pos_6ms"][ARM]["met"],
        "cf": summary["cf_agg"][ARM]["cbf_true_override_frac"],
    }
    actual = {
        "nominal": nominal,
        "aet": aet,
        "wue": wue,
        "stress3": stress3,
        "raw": raw_sla,
        "bler20": bler20,
        "olla": olla,
        "tscai415": tscai415,
        "tscai6": tscai6,
        "cf": cf,
    }
    for key in expected:
        delta = actual[key] - expected[key]
        ok = abs(delta) <= 1e-4
        print(
            f"  {key:9s} recomputed={fmt(actual[key])} summary={fmt(expected[key])} "
            f"delta={delta * 100:+.5f} pp {'OK' if ok else 'FAIL'}"
        )
        if not ok:
            failures.append(f"headline mismatch: {key} recomputed={actual[key]} summary={expected[key]}")

    print(f"  rollouts: {rollouts} (expected 1920); slips: {slips} (expected 0)")
    print(f"  stress regimes: " + ", ".join(f"{k}={fmt(v)}" for k, v in stress_by_regime.items()))
    if rollouts != 1920:
        failures.append(f"rollout count mismatch: {rollouts} != 1920")
    if slips != 0:
        failures.append(f"nominal slips found: {slips} (expected 0)")

    # 3) Frozen gate verdict.
    print("\n[3] Frozen gate verdict")
    gates = summary["gates"]
    for key in [
        "Gate_V53_SingleArm_Core",
        "Gate_V53_Component_Ablations",
        "Gate_V53_PHY_CrossLayer",
        "Gate_V53_TSCAI_MultiRegime",
    ]:
        print(f"  {key}: {gates[key].get('PASS')}")
    all4 = gates.get("ALL_4_COHERENT_GATES_PASS")
    print(f"  ALL_4_COHERENT_GATES_PASS: {all4}")
    if all4 is not False:
        failures.append(f"frozen ALL_4 gate changed: expected False, got {all4}")

    # 4) Final status.
    print("\n[4] Result")
    if failures:
        print("AUDIT: FAIL")
        for item in failures:
            print("  -", item)
        return 1
    print("AUDIT: PASS")
    print(f"  hashes: {total}/18")
    print("  headline metrics: 10/10")
    print("  frozen gates: ALL_4=False")
    print("  CERT15 was not rerun; this is a read-only audit.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
