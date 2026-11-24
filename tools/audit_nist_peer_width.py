"""Reconcile measured-source background and paired foreground grants without rescheduling."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import json
from itertools import zip_longest
from pathlib import Path

from tools.audit_vehicle_workcell_peer import BASE, endpoint_counts, json_rows, source_records, verify_receipts
from tools.replay_peer_width import minimum_widths


ROOT = BASE / "vehicle_workcell_nist_width_v1"
ORIGINAL = BASE / "vehicle_workcell_width_v1"
NIST_META = BASE / "workcell_residual_v1_20261115/inputs/nist.json"
ARMS = ("fit", "progress")
PROFILES = {"matched": 20, "wide": 28}


def intervals_and_cost(grants, capacities):
    slots = defaultdict(list)
    totals = Counter()
    for grant in grants:
        batch, pos = grant["batch"], grant["pos"]
        first, width = grant["first_prb"], grant["width"]
        used = grant["used_IP_B"]
        assert 0 <= batch < 121000 and pos in (0, 1)
        assert 0 <= first < first + width <= 106
        assert 0 <= used <= capacities[width]
        assert grant.get("capacity_IP_B", capacities[width]) == capacities[width]
        if "report_public_ns" in grant:
            assert grant["report_public_ns"] < batch * 5_000_000
        slots[batch, pos].append((first, first + width, grant.get("gateway"), used))
        totals["grants"] += 1
        totals["nonempty_grants"] += used > 0
        totals["empty_grants"] += used == 0
        totals["used_IP_B"] += used
        totals["PUSCH_PRB_symbols_granted"] += width * 12
    totals["CCE_charged"] = 4 * totals["grants"]
    totals["BSR_B_in_TB"] = 2 * totals["nonempty_grants"]
    return slots, totals


def shared_budget(foreground, background):
    batches = Counter()
    concurrent = Counter()
    for slot in foreground.keys() | background.keys():
        fg = foreground.get(slot, [])
        bg = background.get(slot, [])
        intervals = sorted((start, end) for start, end, _, _ in fg + bg)
        assert all(a[1] <= b[0] for a, b in zip(intervals, intervals[1:]))
        assert len({gw for _, _, gw, _ in fg}) == len(fg)
        batches[slot[0]] += len(intervals)
        if fg and bg:
            concurrent["slots_with_both"] += 1
            concurrent["foreground_IP_B"] += sum(used for _, _, _, used in fg)
            concurrent["background_IP_B"] += sum(used for _, _, _, used in bg)
            concurrent["foreground_PRB_symbols"] += sum((end - start) * 12 for start, end, _, _ in fg)
    assert max(batches.values(), default=0) <= 2
    concurrent["batches_with_two_DCI"] = sum(n == 2 for n in batches.values())
    return concurrent


def summarize(rows, covered_ns):
    table = endpoint_counts(rows)
    streaks = Counter()
    for m in sorted(rows.values(), key=lambda r: (r["born_ns"], r["id"])):
        if m["born_ns"] < 0:
            continue
        route = " / ".join([m["src"], m["dst"], m["kind"]])
        streaks[route] = 0 if m["timely"] else streaks[route] + 1
        group = table["by_route"][route]
        group["longest_consecutive_misses"] = max(group["longest_consecutive_misses"], streaks[route])
    # Full deadline window inside the capture, not merely birth before its end.
    covered = {i: m for i, m in rows.items() if m["deadline_ns"] <= covered_ns}
    return {"full": table, "deadline_within_background_record": endpoint_counts(covered)}


def diff(a, b, covered_ns):
    assert a.keys() == b.keys()
    by_kind = defaultdict(Counter)
    saved, displaced, moved = [], [], {}
    for i, old in a.items():
        if old["born_ns"] < 0:
            continue
        new = b[i]
        d = new["end_ns"] - old["end_ns"]
        group = by_kind[old["kind"]]
        group["earlier" if d < 0 else "later" if d > 0 else "unchanged"] += 1
        if d:
            moved[i] = d
            direction = "advance" if d < 0 else "delay"
            for label, choose in (("min", min), ("max", max)):
                stat = direction + "_" + label + "_ns"
                group[stat] = choose(group.get(stat, abs(d)), abs(d))
        if old["timely"] != new["timely"]:
            (saved if new["timely"] else displaced).append(i)
            group["saved" if new["timely"] else "displaced"] += 1
            if old["deadline_ns"] <= covered_ns:
                group["covered_saved" if new["timely"] else "covered_displaced"] += 1
    return {"by_kind": by_kind, "saved": saved, "displaced": displaced}, moved


def public_grants(box, background, policy):
    for grant in json_rows(box / "grants.jsonl.gz"):
        batch = grant["batch"]
        cut = batch * 5_000_000
        assert grant["cut_ns"] == cut
        assert grant["report_public_ns"] < cut
        assert max(grant["sr_sample_ns"], grant["bsr_sample_ns"]) < cut
        ext = [sum(b - a for a, b, _, _ in background.get((batch, p), ())) for p in (0, 1)]
        assert ext == grant["external_widths"]
        note = grant["decision"]
        assert grant["positive_candidates_mask"] & (1 << grant["gateway"])
        assert grant["positive_candidates_mask"] & (1 << note["wait_first"])
        if policy == "progress":
            lookback = min(batch, 20)
            available = sum(2 - sum(len(background.get((b, p), ())) for p in (0, 1))
                            for b in range(batch - lookback, batch))
            assert (note["history_available_DCI"], note["history_batches"]) == (
                (available, lookback) if lookback else (2, 1))
            assert note["old_mask"] & note["fresh_mask"] == 0
            assert (note["old_mask"] | note["fresh_mask"]) & ~grant["positive_candidates_mask"] == 0
        yield {k: v for k, v in grant.items() if k != "used_IP_B"}


def first_divergence(box, background):
    columns = ("batch", "order", "pos", "gateway", "first_prb", "width")
    streams = [public_grants(box / policy, background, policy) for policy in ARMS]
    first = None
    count = 0
    for fit, progress in zip_longest(*streams):
        if first is None:
            if fit and progress and all(fit[k] == progress[k] for k in columns):
                count += 1
            else:
                first = {"matched_physical_grants_before": count, "fit": fit, "progress": progress}
    return first


def receipt_grants(rows, slots):
    for m in rows.values():
        start = m["radio_grant_start_ns"]
        b, off = divmod(start, 5_000_000)
        p = (off - 4_000_000) // 500_000
        assert any(gw == m["gateway"] and used > 0 for _, _, gw, used in slots[b, p])


def foreground_sr_count(rows):
    # A UE sends a positive SR at U1 if any generated data remains after its packing.
    intervals = defaultdict(list)
    for m in rows.values():
        def first_sample_ge(t):
            return max(0, (t - 4_500_000 + 4_999_999) // 5_000_000)
        begin = first_sample_ge(m["born_ns"])
        end = first_sample_ge(m["radio_grant_start_ns"])
        if begin < end:
            intervals[m["gateway"]].append((begin, end))
    count = 0
    for sequence in intervals.values():
        consumed = 0
        for begin, end in sorted(sequence):
            count += max(0, end - max(consumed, begin))
            consumed = max(consumed, end)
    return count


def verify_background(summary, slots):
    offered = BASE / "workcell_residual_v1_20261115/inputs/nist_offered.csv.gz"
    assert hashlib.sha256(offered.read_bytes()).hexdigest() == summary["source_SHA256"]
    with gzip.open(offered, "rt", encoding="utf-8", newline="") as fp:
        offers = [(int(r["when"]), int(r["ip"])) for r in csv.DictReader(fp)]
    assert len(offers) == summary["input_rows"] and not summary["capture_is_looped"]
    assert offers[0][0] == summary["source_first_offer_ns"] and offers[-1][0] == summary["last_offered_ns"]
    read, queued, positives = 0, 0, 0
    for batch in range(121000):
        for pos, offset in enumerate((4_000_000, 4_500_000)):
            start = batch * 5_000_000 + offset
            while read < len(offers) and offers[read][0] <= start:
                queued += offers[read][1]
                read += 1
            for _, _, _, used in slots.get((batch, pos), ()):
                assert used <= queued
                queued -= used
        positives += queued > 0
    assert read == len(offers) and queued == 0
    return positives


def add_control(cost, reported, positive_sr, terminals):
    cost["positive_SR"] = positive_sr
    cost["PUCCH_SR_PRB_symbols_reserved"] = 121000 * terminals * 2
    for key, value in cost.items():
        assert reported[key] == value, (key, value, reported.get(key))


def run(root):
    source_meta = json.loads(NIST_META.read_text(encoding="utf-8"))
    covered_ns = source_meta["capture_duration_ns"]
    audit = {"capture_duration_ns": covered_ns, "source_end_ns": 600_000_000_000,
             "definition_of_covered": "Original foreground deadline <= capture duration",
             "profiles": {}}
    for profile, mcs in PROFILES.items():
        capacities = minimum_widths(mcs)
        bg_dir = root / "background" / profile
        bg_slots, bg_cost = intervals_and_cost(json_rows(bg_dir / "grants.jsonl.gz"), capacities)
        bg_summary = json.loads((bg_dir / "summary.json").read_text(encoding="utf-8"))
        assert covered_ns == bg_summary["last_offered_ns"] == bg_summary["capture_end_ns"]
        add_control(bg_cost, bg_summary["costs"], verify_background(bg_summary, bg_slots), 1)
        assert bg_cost["used_IP_B"] == source_meta["foreground_span_IP_B"]
        conditions = audit["profiles"][profile] = {"background": dict(bg_cost), "segments": {}}
        for segment in ("q1", "q3"):
            condition = conditions["segments"][segment] = {"arms": {}, "pairs": {}}
            source = source_records(segment)
            original_dir = ORIGINAL / profile / segment / "fit"
            tables = {"original_fit": verify_receipts(original_dir, source)}
            _, original_cost = intervals_and_cost(json_rows(original_dir / "grants.jsonl.gz"), capacities)
            original_summary = json.loads((original_dir / "summary.json").read_text(encoding="utf-8"))
            add_control(original_cost, original_summary["costs"], foreground_sr_count(tables["original_fit"]), 14)
            condition["original_fit_costs"] = original_cost
            for arm in ARMS:
                box = root / profile / segment / arm
                rows = tables[arm] = verify_receipts(box, source)
                fg_slots, fg_cost = intervals_and_cost(json_rows(box / "grants.jsonl.gz"), capacities)
                receipt_grants(rows, fg_slots)
                assert fg_cost["used_IP_B"] == sum(m["ip_B"] for m in rows.values())
                sharing = shared_budget(fg_slots, bg_slots)
                summary = json.loads((box / "summary.json").read_text(encoding="utf-8"))
                reported = summary.get("costs", summary.get("foreground_costs", {}))
                add_control(fg_cost, reported, foreground_sr_count(rows), 14)
                condition["arms"][arm] = {"delivery": summarize(rows, covered_ns),
                                          "foreground_costs": fg_cost, "combined_grant_costs": fg_cost + bg_cost,
                                          "foreground_cost_delta_vs_original_fit": {
                                              k: fg_cost[k] - original_cost[k] for k in original_cost},
                                          "late_message_ids": [i for i, m in rows.items()
                                                               if m["born_ns"] >= 0 and not m["timely"]],
                                          "gate_open_flip_ids": [i for i, m in rows.items()
                                                                 if m["born_ns"] >= 0 and m["timely"] != m["open_timely"]],
                                          "cooccupied": sharing}
            for before, after in (("fit", "progress"), ("original_fit", "fit"), ("original_fit", "progress")):
                key = before + "_to_" + after
                counts, changed = diff(tables[before], tables[after], covered_ns)
                condition["pairs"][key] = counts
                path = root / profile / segment / (key + "_changed_end_ns.json.gz")
                with gzip.open(path, "wt", encoding="utf-8") as f:
                    json.dump(changed, f, separators=(",", ":"))
            condition["first_divergence"] = first_divergence(root / profile / segment, bg_slots)
    (root / "audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    run(parser.parse_args().root)
