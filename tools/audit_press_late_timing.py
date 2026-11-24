"""Pair the original pressure-station reports and time their two endpoint deliveries."""

import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path
from statistics import median

from tools.audit_vibration_time_coverage import read_events


ROOT = Path(__file__).resolve().parents[1] / "r20_6g_tsn" / "artifacts"
OUT = ROOT / "vibration_press_late_v1"
OLD = ROOT / "vibration_five_windows_v1"
SOURCE = ROOT / "vehicle_workcell_infeed_overlap_v1" / "inputs"
SEEDS = (1811, 1812)
STEP = 5_000_000
SECOND = 1_000_000_000
MS = 1_000_000
RECEIPT_FIELDS = ("id", "flow", "gateway", "born_ns", "deadline_ns", "first_cut_ns",
                  "final_cut_ns", "radio_start_ns", "radio_end_ns", "port_ready_ns", "end_ns",
                  "open_end_ns", "first_sr_sample_ns", "first_sr_public_ns", "first_sr_usable_cut_ns")


def csv_rows(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8-sig", newline="") as handle:
        yield from csv.DictReader(handle)


def write_csv(name, records):
    with (OUT / name).open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def inputs():
    source = json.loads((SOURCE / "source_meta.json").read_text(encoding="utf-8"))
    events, _ = read_events(source)
    old = defaultdict(dict)
    for row in csv_rows(OLD / "all_misses.csv"):
        if int(row["born_ns"]) < SECOND // 2:
            continue
        assert row["kind"] == "PressState" and row["cycle_targeted"] == "False"
        old[int(row["seed"])][int(row["id"])] = {k: int(row[k]) for k in RECEIPT_FIELDS}
    ids = set().union(*old.values())
    targets = [event for event in events if any(i in ids for _, i in event.copies)]
    assert len(targets) == 9 and set(i for e in targets for _, i in e.copies) == ids
    for event in targets:
        assert event.kind == "PressState" and len(event.copies) == 2
        for seed in SEEDS:
            pair_ids = [i for _, i in event.copies]
            assert sum(i in old[seed] for i in pair_ids) in (0, 2)
    normal_press = [e for e in events if e.kind == "PressState" and SECOND//2 <= e.ready < 44341*SECOND]
    born_in_joint = [e for e in normal_press if e.ready % (60*SECOND) < 100*MS]
    exposure = dict(normal_press_updates=len(normal_press), updates_born_in_joint_window=len(born_in_joint),
                    normal_minutes_with_such_updates=len({e.ready // (60*SECOND) for e in born_in_joint}),
                    joint_window="First 100 ms of each minute; events classified by actual generation time.")
    return old, targets, source["flows"], exposure


def ledgers(seed, ids, gateways):
    folder = OUT / str(seed)
    receipts = {}
    public = defaultdict(dict)
    grants = defaultdict(list)
    for row in csv_rows(folder / "receipts.csv.gz"):
        num = int(row["id"])
        if num in ids:
            assert num not in receipts
            receipts[num] = {k: int(row[k]) for k in RECEIPT_FIELDS}
    for row in csv_rows(folder / "five_public.csv.gz"):
        gw = int(row["gateway"])
        if gw in gateways:
            cut = int(row["cut_ns"])
            public[gw][cut] = {k: int(row[k]) for k in ("eligible", "demand_estimate",
                "sr_sample_ns", "sr_public_ns", "bsr_sample_ns", "bsr_public_ns",
                "press_short_recognized", "pending_capacity_ip", "waiting_since_ns", "last_empty_sample_ns")}
    for row in csv_rows(folder / "grants.csv.gz"):
        gw, cut = int(row["chosen"]), int(row["cut_ns"])
        if gw in gateways:
            grants[gw, cut].append({k: int(row[k]) for k in ("pos", "width", "capacity_ip", "short_ip")})
    assert set(receipts) == ids
    return receipts, public, grants


def pair_clocks(event, seed, old, ledgers_by_seed, catalog):
    receipts, observations, grants = ledgers_by_seed[seed]
    gw = event.gateway
    copies = [receipts[mid] for _, mid in event.copies]
    assert [r["born_ns"] for r in copies] == [t for t, _ in event.copies]
    assert len({catalog[r["flow"]]["dst"] for r in copies}) == 2
    for r in copies:
        assert r["gateway"] == gw and r["deadline_ns"] == r["born_ns"] + 50 * MS
        assert (r["end_ns"] > r["deadline_ns"]) == (r["id"] in old[seed])
        if r["id"] in old[seed]:
            assert old[seed][r["id"]] == r
    ready = event.ready
    own = observations[gw]
    first_grid = (ready // STEP + 1) * STEP
    first = min(r["first_cut_ns"] for r in copies)
    final = max(r["final_cut_ns"] for r in copies)
    end = max(r["end_ns"] for r in copies)
    cycle = ready // SECOND
    base = {"seed": seed, "cycle_s": cycle, "gateway": gw,
            "id1": copies[0]["id"], "id2": copies[1]["id"],
            "r1": catalog[copies[0]["flow"]]["dst"], "r2": catalog[copies[1]["flow"]]["dst"]}
    overlap = all(copies[0]["id"] in old[s] for s in SEEDS)
    late = copies[0]["id"] in old[seed]
    previous = first - STEP
    eligible = [c for c in range(first_grid, max(first_grid, first) + STEP, STEP) if own[c]["eligible"]]
    public_cut = eligible[0] if eligible else None
    first_pub = own[public_cut] if public_cut is not None else {}
    basis = "sr" if first_pub.get("demand_estimate", 0) < 0 else "bsr"
    first_public_ns = first_pub.get(basis + "_public_ns")
    first_sample_ns = first_pub.get(basis + "_sample_ns")
    if first_public_ns is not None:
        assert 0 <= first_public_ns < public_cut
    # Each pressure update has two 1000 B application copies; the frozen port
    # serializes 1070 B per frame at 1 Gb/s, reporting completion before the final 96 ns gap.
    assert all(catalog[r["flow"]]["size"] == 1000 for r in copies)
    minimum_endpoint = STEP + 2 * (1000 + 70) * 8 - 96
    earliest = previous + minimum_endpoint
    info = {**base, "both_seeds_late": overlap, "late_this_seed": late,
            "born_latest_ns": ready, "due_earliest_ns": event.due, "first_grid_after_birth_ns": first_grid,
            "gw_eligible_first_grid": own[first_grid]["eligible"],
            "first_eligible_cut_after_birth_ns": public_cut,
            "eligible_basis": basis if first_pub else "", "basis_sample_ns": first_sample_ns,
            "basis_public_ns": first_public_ns,
            "basis_sample_before_arrival": first_sample_ns < ready if first_pub else None,
            "event_class_recognized_first_eligibility": first_pub.get("press_short_recognized"),
            "born_to_first_eligible_ms": (public_cut - ready) / MS if public_cut is not None else None,
            "first_eligible_to_first_payload_cut_ms": (first - public_cut) / MS if public_cut is not None and public_cut <= first else None,
            "first_payload_cut_ns": first, "final_payload_cut_ns": final,
            "born_to_first_payload_cut_ms": (first - ready) / MS,
            "first_to_last_payload_cut_ms": (final - first) / MS,
            "last_payload_cut_to_pair_end_ms": (end - final) / MS,
            "pair_end_ns": end, "pair_delay_ms": (end - ready) / MS,
            "worst_lateness_ms": max(r["end_ns"]-r["deadline_ns"] for r in copies) / MS,
            "prior_cut_ns": previous, "prior_eligible": own[previous]["eligible"],
            "prior_press_short_recognized": own[previous]["press_short_recognized"],
            "optimistic_prior_endpoint_ns": earliest,
            "optimistic_prior_can_deliver_both": earliest <= event.due,
            "minimum_batches_earlier_than_baseline": max(0, (first+minimum_endpoint-event.due+STEP-1)//STEP)}
    rows = []
    for r in copies:
        g = [g for g in grants[gw,r["final_cut_ns"]] if r["radio_start_ns"] == r["final_cut_ns"]+4*MS+g["pos"]*MS//2]
        assert len(g) == 1 and g[0]["short_ip"] > 0
        assert r["radio_end_ns"] - r["radio_start_ns"] == r["port_ready_ns"] - r["radio_end_ns"] == MS // 2
        assert r["first_sr_public_ns"] == -1
        rows.append({**base, **r, "receiver": catalog[r["flow"]]["dst"],
                     "born_to_first_payload_cut_ms": (r["first_cut_ns"]-r["born_ns"]) / MS,
                     "first_to_final_cut_ms": (r["final_cut_ns"]-r["first_cut_ns"]) / MS,
                     "final_cut_to_radio_start_ms": (r["radio_start_ns"]-r["final_cut_ns"])/MS,
                     "radio_ms": (r["radio_end_ns"]-r["radio_start_ns"])/MS,
                     "radio_end_to_port_ready_ms": (r["port_ready_ns"]-r["radio_end_ns"])/MS,
                     "port_ready_to_end_ms": (r["end_ns"]-r["port_ready_ns"])/MS,
                     "gate_minus_open_end_ms": (r["end_ns"]-r["open_end_ns"])/MS,
                     "lateness_ms": (r["end_ns"]-r["deadline_ns"])/MS,
                     "final_pos": g[0]["pos"], "final_capacity_ip": g[0]["capacity_ip"],
                     "short_ip_on_grant": g[0]["short_ip"]})
    return info, rows


def main():
    old, targets, flows, exposure = inputs()
    ids = set().union(*old.values())
    ledgers_by_seed = {seed: ledgers(seed, ids, {event.gateway for event in targets}) for seed in SEEDS}
    pairs, copies = [], []
    for event in targets:
        for seed in SEEDS:
            pair, actual = pair_clocks(event, seed, old, ledgers_by_seed, flows)
            pairs.append(pair)
            copies.extend(actual)
    write_csv("paired_timing.csv", pairs)
    write_csv("receiver_timing.csv", copies)
    late = [r for r in pairs if r["late_this_seed"]]
    summary = {"source_exposure": exposure, "operations": len(targets), "paired_seed_occurrences": len(pairs),
               "late_seed_occurrences": len(late), "normal_late_per_seed": {s: len(old[s]) for s in SEEDS},
               "both_seed_late_cycles": sorted({r["cycle_s"] for r in late if r["both_seeds_late"]}),
               "only_late_cycles": {s:[r["cycle_s"] for r in late if r["seed"]==s and not r["both_seeds_late"]] for s in SEEDS},
               "one_batch_optimistically_timely": sum(r["optimistic_prior_can_deliver_both"] for r in late),
               "first_useful_public_source": "gateway aggregate demand after both copies were generated; a pre-existing positive does not reveal either message identity",
               "missed_pair_timing": {}}
    for key in ("born_to_first_eligible_ms", "first_eligible_to_first_payload_cut_ms", "born_to_first_payload_cut_ms",
                "first_to_last_payload_cut_ms", "last_payload_cut_to_pair_end_ms", "worst_lateness_ms"):
        values = [r[key] for r in late]
        summary["missed_pair_timing"][key] = dict(min=min(values), median=median(values), max=max(values))
    assert (len(pairs), len(late), len(copies)) == (18, 13, 36)
    (OUT/"timing_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
