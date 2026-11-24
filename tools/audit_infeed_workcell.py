"""Reconcile the infeed extension with immutable source IDs and the archived wide-cell fit."""
from __future__ import annotations

import argparse
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import json
from pathlib import Path

from tools import audit_nist_peer_width as nist
from tools import prepare_infeed_workcell as infeed
from tools.audit_vehicle_workcell_peer import BASE, CYCLE, json_rows, source_records, verify_receipts
from r20_6g_tsn.research.standard_nr_kj1_bearer_v1 import bsr_index


ROOT = BASE / "vehicle_workcell_infeed_v1"
PROFILE = "wide"


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def overlap_census(times, waves, spans):
    """Strictly positive time together in both contracts, independent of radio service."""
    result = {}
    for name, (begin, end) in spans.items():
        schedule = [w for w in waves if begin <= w < end]
        active_waves = set()
        counts = Counter(messages=0, pairs=0, messages_overlapping=0, pairs_either_overlapping=0,
                         pairs_both_overlapping=0)
        for receivers in times.values():
            routes = [sorted(t for t in route if begin <= t < end) for route in receivers.values()]
            assert len(routes) == 2 and len(routes[0]) == len(routes[1])
            # The source has exactly one cross-destination partner inside each 50 ms window.
            for pair in zip(*routes):
                intersections = []
                for i, t in enumerate(pair):
                    other = routes[1-i]
                    assert bisect_left(other, t+50_000_000) - bisect_right(other, t-50_000_000) == 1
                    assert abs(t-pair[1-i]) < 50_000_000
                    first = bisect_right(schedule, t-500_000_000)
                    after = bisect_left(schedule, t+50_000_000)
                    hits = set(schedule[first:after])
                    intersections.append(hits)
                    active_waves.update(hits)
                    counts["messages_overlapping"] += bool(hits)
                counts["messages"] += 2
                counts["pairs"] += 1
                counts["pairs_either_overlapping"] += bool(intersections[0] | intersections[1])
                counts["pairs_both_overlapping"] += bool(intersections[0] & intersections[1])
        result[name] = dict(counts, waves=len(schedule), waves_overlapping=len(active_waves))
    return result


def extra_sources(root, meta):
    path = root / "inputs/all_feed_requests.csv.gz"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == meta["full_records_SHA256"]
    tables = {s: {} for s in meta["segments"]}
    complete = Counter()
    times = defaultdict(lambda: defaultdict(list))
    with gzip.open(path, "rt", encoding="utf-8", newline="") as fp:
        for r in csv.DictReader(fp):
            gw, kind = infeed.SENDERS[r["Transmitter"]], r["Message Type"]
            assert float(r["Data Size"]) == 40
            assert kind == "FeedRequest" and float(r["Latency"]) == 50
            complete[r["Transmitter"], r["Receiver"]] += 1
            when = infeed.frozen.ns(r["Timestamp"])
            times[r["Transmitter"]][r["Receiver"]].append(when)
            for s, segment in meta["segments"].items():
                born = when - segment["original_start_s"] * 1_000_000_000
                if 0 <= born < segment["duration_s"] * 1_000_000_000:
                    key = int(r["Iteration"])
                    assert key not in tables[s]
                    tables[s][key] = (gw, kind, born, born + 50_000_000, 40, r["Transmitter"], r["Receiver"])
    census = load(infeed.frozen.FROZEN / "flows.json")
    assert complete == {(r["tx"], r["rx"]): r["count"] for r in census if r["tx"] in infeed.SENDERS}
    for s, records in tables.items():
        adapter = infeed.load_extra(root, s)
        assert len(adapter) == len(records)
        for m in adapter:
            assert (m.gateway, m.kind, m.born, m.due, m.size, m.origin, m.destination) == records[m.seq]
    press = [r for r in load(infeed.frozen.FROZEN / "statistics_batches.json")
             if r["types"].get("PressStatistics") == 9]
    assert all(r["deadlines_ms"] == [500.0] for r in press)
    waves = sorted(infeed.frozen.ns(str(r["timestamp_seconds"])) for r in press)
    spans = {"full_source": (0, float("inf"))}
    for name, segment in meta["segments"].items():
        start = segment["original_start_s"] * 1_000_000_000
        spans[name] = (start, start + segment["duration_s"] * 1_000_000_000)
    return tables, overlap_census(times, waves, spans)


def paired_requests(rows, covered_ns):
    """Two recorded destinations with mutually unique overlapping 50-ms windows."""
    groups = defaultdict(lambda: defaultdict(list))
    for m in rows.values():
        if m["kind"] == "FeedRequest":
            groups[m["src"]][m["dst"]].append(m)
    output = {}
    for sender, routes in groups.items():
        assert len(routes) == 2
        a, b = [sorted(routes[k], key=lambda m: (m["born_ns"], m["id"])) for k in sorted(routes)]
        ta, tb = [[m["born_ns"] for m in route] for route in (a, b)]
        pairs, matched = [], set()
        for i, m in enumerate(a):
            lo, hi = bisect_right(tb, ta[i]-50_000_000), bisect_left(tb, m["deadline_ns"])
            if hi-lo != 1:
                continue
            other = b[lo]
            if (bisect_right(ta, tb[lo]-50_000_000), bisect_left(ta, other["deadline_ns"])) != (i, i+1):
                continue
            ids = [m["id"], other["id"]]
            matched.update(ids)
            pairs.append(dict(ids=ids, source_skew_ns=abs(ta[i]-tb[lo]),
                              same_birth_batch=ta[i]//CYCLE == tb[lo]//CYCLE,
                              same_grant=m["radio_grant_start_ns"] == other["radio_grant_start_ns"],
                              both_within_record=max(m["deadline_ns"], other["deadline_ns"]) <= covered_ns,
                              both_timely=m["timely"] and other["timely"],
                              first_birth_to_both_egress_ns=max(m["end_ns"], other["end_ns"])-min(ta[i], tb[lo]),
                              first_birth_to_first_grant_ns=min(m["radio_grant_start_ns"], other["radio_grant_start_ns"])-min(ta[i], tb[lo]),
                              end_skew_ns=abs(m["end_ns"]-other["end_ns"])))
        output[sender] = dict(pairs=pairs, paired=len(pairs), both_timely=sum(x["both_timely"] for x in pairs),
                              same_grant=sum(x["same_grant"] for x in pairs),
                              same_birth_batch=sum(x["same_birth_batch"] for x in pairs),
                              max_first_birth_to_both_egress_ns=max((x["first_birth_to_both_egress_ns"] for x in pairs), default=None),
                              unmatched_ids=[m["id"] for m in a+b if m["id"] not in matched])
    return output


def observed_backlogs(rows, foreground):
    # Reconstruct queue after packing at each sample from arrivals and actual bytes.
    changes = defaultdict(Counter)
    for m in rows.values():
        changes[m["gateway"]][m["born_ns"]] += m["ip_B"]
    for (batch, pos), grants in foreground.items():
        start = batch * CYCLE + 4_000_000 + pos * 500_000
        for _, _, gateway, used in grants:
            changes[gateway][start] -= used
    balances = {}
    for gateway, events in changes.items():
        times = sorted(events)
        values = [0]
        for t in times:
            remaining = values[-1] + events[t]
            assert remaining >= 0
            values.append(remaining)
        assert values[-1] == 0
        balances[gateway] = times, values
    return balances


def check_public(box, bg, arm, capacities, balances):
    new_counts = Counter()
    competition = Counter(grants=0, also_eligible_original_gateway=0, batch_with_background_DCI=0)
    previous_serial = Counter()
    for g in nist.public_grants(box, bg, arm):
        gw = g["gateway"]
        assert 0 <= gw < 17 and g["positive_candidates_mask"] < 1 << 17
        assert g["issued_before"] == previous_serial[gw] and g["serial"] == 1 + previous_serial[gw]
        previous_serial[gw] += 1
        sample = g["sr_sample_ns"] if g["kind"] == "sr" else g["bsr_sample_ns"]
        sample_to_public = 500_000 if g["kind"] == "sr" else 1_000_000
        assert g["report_public_ns"] == sample + sample_to_public
        times, values = balances[gw]
        if g["sr_sample_ns"] >= 0:
            assert values[bisect_right(times, g["sr_sample_ns"])] > 0
        if g["bsr_sample_ns"] >= 0:
            sampled = values[bisect_right(times, g["bsr_sample_ns"])]
            assert bsr_index(sampled, 5) == g["bsr_bin"]
        assert g["width"] == min(106, bisect_left(capacities, g["target_IP_B"], lo=1))
        if arm == "fit":
            assert gw == g["decision"]["wait_first"]
        if gw >= 14:
            competition["grants"] += 1
            competition["also_eligible_original_gateway"] += bool(g["positive_candidates_mask"] & ((1 << 14) - 1))
            competition["batch_with_background_DCI"] += any(g["external_widths"])
            assert g["periodic_floor_IP_B"] == 0
            if g["kind"] == "sr":
                assert g["target_IP_B"] == 136
            else:
                assert g["kind"] == "bsr" and g["target_IP_B"] == g["estimate_IP_B"]
            new_counts["grants"] += 1
            new_counts["PUSCH_PRB_symbols_granted"] += g["width"] * 12
            new_counts[g["kind"] + "_origin_grants"] += 1
    return new_counts, competition


def compare(old, new, covered_ns):
    summary, changes = nist.diff(old, new, covered_ns)
    summary["endpoint_delta_ns_by_changed_id"] = changes
    return summary


def run(root):
    src_meta = load(root / "inputs/source_meta.json")
    extras, overlap = extra_sources(root, src_meta)
    capacities = nist.minimum_widths(nist.PROFILES[PROFILE])
    bg_dir = nist.ROOT / "background" / PROFILE
    bg = load(bg_dir / "summary.json")
    bg_slots, bg_cost = nist.intervals_and_cost(json_rows(bg_dir / "grants.jsonl.gz"), capacities)
    nist.add_control(bg_cost, bg["costs"], nist.verify_background(bg, bg_slots), 1)
    covered = bg["capture_end_ns"]
    assert covered == load(nist.NIST_META)["capture_duration_ns"] == bg["last_offered_ns"]
    results = dict(source_end_ns=600_000_000_000, drain_end_ns=605_000_000_000,
                   background_capture_end_ns=covered, background_costs=bg_cost,
                   background_source_SHA256=bg["source_SHA256"],
                   original_source_SHA256=src_meta["archive_SHA256"],
                   source_feed_windows_vs_nine_press_waves=overlap,
                   background_coverage_definition="Complete original message deadline window lies within capture.",
                   segments={})
    status = load(root / "stage.json")
    progress = [(root / s / "progress/summary.json").is_file() for s in extras]
    assert all(progress) or not any(progress)
    assert status["progress_executed"] == all(progress) and status["ppo_episodes"] == 0
    baseline_late_events = 0
    for s, extra in extras.items():
        legacy = source_records(s)
        assert not legacy.keys() & extra.keys()
        source = legacy | extra
        original = nist.ROOT / PROFILE / s / "fit"
        old_rows = verify_receipts(original, legacy)
        old_cost = load(original / "summary.json")["costs"]
        segment = results["segments"][s] = dict(original_start_s=src_meta["segments"][s]["original_start_s"], arms={})
        tables = {}
        for arm in ("fit", "progress") if all(progress) else ("fit",):
            box = root / s / arm
            rows = tables[arm] = verify_receipts(box, source)
            assert all(m["ip_B"] == m["payload_B"] + 28*((m["payload_B"]+1471)//1472) for m in rows.values())
            fg, cost = nist.intervals_and_cost(json_rows(box / "grants.jsonl.gz"), capacities)
            nist.receipt_grants(rows, fg)
            assert cost["used_IP_B"] == sum(m["ip_B"] for m in rows.values())
            concurrent = nist.shared_budget(fg, bg_slots)
            summary = load(box / "summary.json")
            nist.add_control(cost, summary["costs"], nist.foreground_sr_count(rows), 17)
            infeed_costs, competition = check_public(box, bg_slots, arm, capacities, observed_backlogs(rows, fg))
            used = [x[3] for intervals in fg.values() for x in intervals if x[2] >= 14]
            assert sum(used) == 68 * len(extra) and len(used) == infeed_costs["grants"]
            infeed_costs.update(used_IP_B=sum(used), nonempty_grants=sum(v>0 for v in used),
                                empty_grants=sum(v==0 for v in used), CCE_charged=4*len(used),
                                BSR_B_in_TB=2*sum(v>0 for v in used),
                                positive_SR=nist.foreground_sr_count({i: rows[i] for i in extra}),
                                PUCCH_SR_PRB_symbols_reserved=121000*3*2)
            delivery = nist.summarize(rows, covered)
            by_kind = delivery["full"]["by_kind"]
            assert {k: {n: v[n] for n in ("generated", "timely")} for k, v in by_kind.items()} == summary["outcomes"]
            assert set(summary["carried_ids"]) == {i for i, m in rows.items() if m["born_ns"] < 0}
            if arm == "fit":
                baseline_late_events += sum(by_kind[k]["generated"] - by_kind[k]["timely"]
                                            for k in ("FeedRequest", "PressState", "TransportCompleted"))
            segment["arms"][arm] = dict(delivery=delivery, foreground_costs=cost, carried_ids=summary["carried_ids"],
                combined_costs=bg_cost+cost, infeed_costs=infeed_costs, infeed_grant_competition=competition,
                foreground_cost_delta_vs_old_fit={k: v-old_cost[k] for k,v in cost.items()},
                original_ids_vs_old_fit=compare(old_rows, {i:rows[i] for i in legacy}, covered),
                dual_destination=paired_requests(rows, covered), cooccupied=concurrent,
                late_ids=[i for i,m in rows.items() if m["born_ns"]>=0 and not m["timely"]],
                gate_flip_ids=[i for i,m in rows.items() if m["born_ns"]>=0 and m["open_timely"]!=m["timely"]])
        if all(progress):
            segment["fit_to_progress"] = compare(tables["fit"], tables["progress"], covered)
            segment["first_divergence"] = nist.first_divergence(root/s, bg_slots)
    assert baseline_late_events == status["baseline_late_events"]
    assert bool(baseline_late_events) == all(progress)
    results["baseline_late_events"] = baseline_late_events
    results["policies_run"] = ["fit", "progress"] if all(progress) else ["fit"]
    (root / "audit.json").write_text(json.dumps(results, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    run(parser.parse_args().root)
