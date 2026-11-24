"""Compare archived observations at the first differing grant for 28-grant double delivery."""
import csv
import gzip
import json
from pathlib import Path


ARTIFACTS = Path(__file__).resolve().parents[1] / "r20_6g_tsn" / "artifacts"
PAIR = ARTIFACTS / "vibration_pair_feasibility_v1"
GLOBAL = ARTIFACTS / "vibration_global_v1"
OUT = ARTIFACTS / "vibration_late_review_v1" / "public.json"
MS = 1_000_000
SECOND = 1_000 * MS
GRANT = ("cut_ns", "order", "pos", "gateway", "width", "target_ip", "capacity_ip", "mask", "published_ns")


def load_archive(path):
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        return json.load(handle)


def observation(rows, when):
    snapshot = sorted((r for r in rows if r["cut_ns"] == when and r["order"] == -1),
                      key=lambda r: r["gateway"])
    assert [r["gateway"] for r in snapshot] == list(range(17))
    fields = ("estimate", "bsr_upper_ip", "sr_public_ns", "bsr_public_ns", "last_issue_ns",
              "last_empty_sample_ns", "last_service_public_ns", "service_since_release_ip",
              "inflight_from_release_ip", "public_mcs", "full_capacity_ip")
    # Ages rather than global time. An absent report stays null.
    features = {}
    for key in fields:
        if key.endswith("_ns"):
            features[key.removesuffix("_ns") + "_age_ms"] = [
                (when - r[key]) / MS if r[key] >= 0 else None for r in snapshot]
        else:
            features[key] = [r[key] for r in snapshot]
    features["mask"] = snapshot[0]["mask"]
    return features


def summarize(row, ref, global_log):
    seed, second = int(row["seed"]), int(row["collision_s"])
    cut = second * SECOND
    branch = load_archive(PAIR / str(seed) / f"{second}_protected.json.gz")
    assert branch["audit"]["prefix"]["grant_prefix_matches_reference"]
    assert branch["audit"]["prefix"]["grant_prefix_sha256"] == row["reference_prefix_sha256"]
    lost_ids = [message["id"] for message in branch["audit"]["lost"]]
    assert sorted(lost_ids) == sorted(int(i) for i in row["lost_ids"].split())
    base = [g for g in ref["choices"] if g["release_ns"] == cut]
    fork = branch["choices"]
    k = next(i for i, (a, b) in enumerate(zip(base, fork))
             if any(a[key] != b[key] for key in GRANT))
    a, b = base[k], fork[k]
    for key in ["cut_ns", "order", "pos", "mask"]:
        assert a[key] == b[key]
    assert a["gateway"] != b["gateway"]
    log = global_log[(a["cut_ns"], a["order"])]
    assert log["mask"] == a["mask"] and log["chosen"] == a["gateway"]
    assert log["last_public_0"] < a["cut_ns"] and log["last_public_1"] < a["cut_ns"]
    per_monitor = ["booked", "calendar_need", "feedback_need", "decoded", "wave_left", "pending"]
    decision = {name: [log[f"{name}_0"], log[f"{name}_1"]] for name in per_monitor}
    decision.update({key: log[key] for key in ["mask", "priority_group", "slots_left", "inherited"]})
    decision.update(reference=a["gateway"], protected=b["gateway"], elapsed_ms=(a["cut_ns"]-cut) / MS,
                    order=a["order"])
    early = observation(branch["public"], cut + 10 * MS)
    assert early == observation(ref["public"], cut + 10 * MS)
    return {"seed": seed, "second": second, "late_ids": lost_ids, "common_grants": k,
            "same_grant_prefix": branch["audit"]["prefix"]["grant_prefix_sha256"],
            "snapshot_plus_10ms": early, "first_divergence": decision}


def monitor_history(row):
    # Include age of the last empty cache sample, SR, BSR, grant and decoded service,
    # in addition to the published capacity. Applies only to both monitoring gateways.
    return {key: vals[:2] for key, vals in row["snapshot_plus_10ms"].items() if isinstance(vals, list)}


def main():
    with (PAIR / "collision_ledger.csv").open(newline="", encoding="utf-8") as handle:
        ledger = [r for r in csv.DictReader(handle) if int(r["monitor_grants_at_least"]) == 28]
    cases = []
    for seed in sorted({int(r["seed"]) for r in ledger}):
        ref = load_archive(PAIR / str(seed) / "reference.json.gz")
        with gzip.open(GLOBAL / f"choices_{seed}_global_feedback.csv.gz", "rt", newline="") as handle:
            records = [{k: int(v) for k, v in r.items()} for r in csv.DictReader(handle)]
        global_log = {(r["cut_ns"], r["order"]): r for r in records}
        cases.extend(summarize(r, ref, global_log) for r in ledger if int(r["seed"]) == seed)
    clean = [r for r in cases if not r["late_ids"]]
    late = [r for r in cases if r["late_ids"]]
    assert (len(clean), len(late)) == (28, 3)
    contrasts = []
    for bad in late:
        decision = bad["first_divergence"]
        matches = [r for r in clean if r["first_divergence"] == decision]
        same_history = [r for r in matches if monitor_history(r) == monitor_history(bad)]
        same_state = [
            r for r in clean if monitor_history(r) == monitor_history(bad)
            and all(r["first_divergence"][k] == val for k, val in decision.items()
                    if k not in ("reference", "protected", "inherited"))
        ]
        def ids(rows):
            return [[r["seed"], r["second"]] for r in rows]
        contrasts.append({"seed": bad["seed"], "second": bad["second"], "same_first_choice_summary": ids(matches),
                          "also_same_monitors_at_plus_10ms": ids(same_history),
                          "same_predecision_summaries_ignoring_suggested_or_chosen_id": ids(same_state)})
    result = {"sample": "All 31 protected forks with 28 minimum waveform/statistic grants",
              "observation_clock": "Plus 10 ms: full published state; first fork: common causal prefix, archived decision summary only",
              "monitor_history_comparison": "Ages relative to snapshot, both monitoring gateways. Absolute production second and older reports outside these fields are not matched.",
              "contrasts": contrasts, "cases": cases}
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(result, separators=(",", ":")) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
