"""Reconcile paired peer-grant trajectories with the original application and air clocks."""
from __future__ import annotations

import argparse
import csv
import gzip
import json
from bisect import bisect_left
from collections import Counter, defaultdict
from pathlib import Path


BASE = Path(__file__).resolve().parents[1] / "r20_6g_tsn/artifacts"
MS = 1_000_000
CYCLE = 5 * MS
SLOT = MS // 2
PERIODIC = ("AGVStatusReport", "PressStatistics")
EVENTS = ("TransportCompleted", "PressState")
ARMS = ("old", "new", "wait")
CAPACITY = {"wide": 9721, "matched": 5747}


def json_rows(path):
    with gzip.open(path, "rt", encoding="utf-8") as fp:
        for line in fp:
            yield json.loads(line)


def source_records(segment):
    """Check the two immutable extracts without relying on the peer-source adapter."""
    rows = {}
    with (BASE / "workcell_gateways_v1_20261115" / f"source_{segment}.csv").open(
            newline="", encoding="utf-8-sig") as fp:
        for r in csv.DictReader(fp):
            kind = "PressState" if r["flow"] == "async" else "PressStatistics"
            rows[int(r["id"])] = (int(r["gateway"]), kind, int(r["born_ns"]),
                                  int(r["deadline_ns"]), int(r["payload_B"]), r["src"], r["dst"])
    frozen = BASE / "uwicore_source_readonly_v1_20261106"
    flows = json.loads((frozen / "flows.json").read_text(encoding="utf-8"))
    contracts = json.loads((frozen / "contracts.json").read_text(encoding="utf-8"))
    vehicle = {(f["tx"], f["message_type"]): (f["rx"], contracts[f["contracts"][0]])
               for f in flows if f["tx"].startswith("AGV #")}
    path = BASE / "workcell_residual_v1_20261115" / "inputs" / f"agv_{segment}_offered.csv.gz"
    with gzip.open(path, "rt", newline="", encoding="utf-8") as fp:
        for r in csv.DictReader(fp):
            born = int(r["when"])
            if not -SLOT < born < 600_000 * MS:
                continue
            car, kind, i = int(r["gw"]), r["kind"], int(r["number"])
            src = f"AGV #{car + 1}"
            dst, c = vehicle[src, kind]
            assert i not in rows and int(r["ip"]) == c["size_raw"] + 28
            rows[i] = (9 + car, kind, born, born + int(c["deadline_ms"] * MS), c["size_raw"], src, dst)
    return rows


def verify_receipts(directory, source):
    rows = {}
    for m in json_rows(directory / "messages.jsonl.gz"):
        i = m["id"]
        assert i not in rows
        assert tuple(m[k] for k in ("gateway", "kind", "born_ns", "deadline_ns", "payload_B",
                                    "src", "dst")) == source[i]
        start = m["radio_grant_start_ns"]
        assert start % CYCLE in (4 * MS, 4 * MS + SLOT)
        assert m["born_ns"] <= start and start + SLOT == m["radio_end_ns"]
        assert start + 2 * SLOT == m["last_packet_port_ns"] == m["result_public_ns"]
        last_payload = (m["payload_B"] - 1) % 1472 + 1
        wire_bytes = max(84, last_payload + 70)
        for end_key, timely_key in (("end_ns", "timely"), ("open_end_ns", "open_timely")):
            # Final application-visible bit precedes the end of the inter-frame gap by 96 ns.
            end = m[end_key]
            wire_start = end - (wire_bytes - 12) * 8
            assert wire_start >= m["last_packet_port_ns"] and m[timely_key] == (end <= m["deadline_ns"])
            if end_key == "end_ns" and m["kind"] in PERIODIC:
                age_in_window = (wire_start - 510_000) % CYCLE
                assert age_in_window + wire_bytes * 8 <= CYCLE - 10_000
        rows[i] = m
    assert set(rows) == set(source)
    return rows


def final_slot(m):
    batch, offset = divmod(m["radio_grant_start_ns"], CYCLE)
    return 2 * batch + (offset - 4 * MS) // SLOT


def grant_counts(directory, table, capacity):
    totals = Counter()
    expected = defaultdict(list)
    for m in table.values():
        expected[final_slot(m)].append(m)
    seen = set()
    for r in json_rows(directory / "grants.jsonl.gz"):
        for pos, (gw, used) in enumerate(zip(r["assigned"], r["used_IP_B"], strict=True)):
            assert 0 <= used <= capacity and (gw is not None or used == 0)
            slot = 2 * r["batch"] + pos
            assert slot not in seen
            seen.add(slot)
            msgs = expected.pop(slot, [])
            assert not msgs or (used > 0 and all(m["gateway"] == gw for m in msgs))
            totals["used_IP_B"] += used
            totals["grants"] += gw is not None
            totals["nonempty"] += used > 0
            totals["empty"] += gw is not None and not used
    assert not expected
    assert totals["used_IP_B"] == sum(m["payload_B"] + 28 * ((m["payload_B"] + 1471) // 1472)
                                      for m in table.values())
    totals["granted_PRB_symbols"] = 106 * 12 * totals["grants"]
    totals["CCE"] = 4 * totals["grants"]
    totals["in_band_BSR_B"] = 2 * totals["nonempty"]
    return totals


def endpoint_counts(table):
    flows = defaultdict(Counter)
    kinds = defaultdict(Counter)
    for m in table.values():
        if m["born_ns"] < 0:
            continue
        for group in (kinds[m["kind"]], flows[" / ".join((m["src"], m["dst"], m["kind"]))]):
            group["generated"] += 1
            group["timely"] += m["timely"]
            group["open_terminal_timely"] += m["open_timely"]
            group["changed_by_gate"] += m["open_timely"] != m["timely"]
            group["max_delay_ns"] = max(group["max_delay_ns"], m["end_ns"] - m["born_ns"])
    return {"by_kind": kinds, "by_route": flows}


def source_overlaps(table, trace_file):
    """Evaluate truth at birth. A grant selected at that same epoch was already frozen."""
    states = sorted((m for m in table.values() if m["kind"] in PERIODIC),
                    key=lambda m: (m["born_ns"], m["id"]))
    stamps = [m["born_ns"] for m in states]
    lookback = max(max(m["deadline_ns"], m["result_public_ns"]) - m["born_ns"] for m in states)
    census = defaultdict(Counter)
    with gzip.open(trace_file, "wt", encoding="utf-8", newline="\n") as fp:
        for event in table.values():
            if event["born_ns"] < 0 or event["kind"] not in EVENTS:
                continue
            t = event["born_ns"]
            ids = []
            seen = defaultdict(set)
            for s in states[bisect_left(stamps, t - lookback):bisect_left(stamps, t)]:
                if max(s["result_public_ns"], s["deadline_ns"]) < t:
                    continue
                pair = (s["kind"], "same_UE" if s["gateway"] == event["gateway"] else "other_UE")
                seen[pair].add("overlap")
                state_freeze = (final_slot(s) // 2) * CYCLE
                if state_freeze > t:
                    stage = "still_needs_a_future_grant_decision"
                elif s["radio_grant_start_ns"] > t:
                    stage = "last_grant_already_committed"
                elif s["radio_end_ns"] > t:
                    stage = "transmitting_last_slot"
                elif s["result_public_ns"] >= t:
                    stage = "finished_result_not_strictly_before_t"
                else:
                    stage = "last_slot_result_already_public"
                seen[pair].add(stage)
                if s["radio_end_ns"] > t:
                    seen[pair].add("not_finished_at_radio")
                earlier = t < s["deadline_ns"] < event["deadline_ns"]
                if earlier:
                    seen[pair].add("earlier_live_deadline")
                    if state_freeze > t:
                        seen[pair].add("earlier_deadline_needs_future_grant")
                if s["deadline_ns"] <= t and state_freeze > t:
                    seen[pair].add("already_expired_needs_future_grant")
                if stage != "last_slot_result_already_public" or earlier:
                    ids.append([s["id"], stage, earlier])
            for kind in ("any_periodic", *PERIODIC):
                for relation in ("same_UE", "other_UE"):
                    group = census[" / ".join((event["kind"], kind, relation))]
                    group["events"] += 1
                    flags = seen[kind, relation] if kind != "any_periodic" else set().union(
                        *(seen[category, relation] for category in PERIODIC))
                    group.update(flags)
            fp.write(json.dumps({"id": event["id"], "kind": event["kind"], "gw": event["gateway"],
                                 "born_ns": t, "older_ids_stage_due_first": ids}, separators=(",", ":")) + "\n")
    return census


def paired_ids(tables):
    pairs = {}
    for a, b in (("old", "new"), ("old", "wait"), ("wait", "new")):
        counts = defaultdict(lambda: {"saved": [], "displaced": [], "earlier": 0, "same": 0, "later": 0})
        for i, x in tables[a].items():
            if x["born_ns"] < 0:
                continue
            y = tables[b][i]
            group = counts[x["kind"]]
            if x["timely"] != y["timely"]:
                group["saved" if y["timely"] else "displaced"].append(i)
            group["earlier" if y["end_ns"] < x["end_ns"] else
                  "later" if y["end_ns"] > x["end_ns"] else "same"] += 1
        pairs[a + "_to_" + b] = counts
    return pairs


class MessageIndex:
    """Find messages that had arrived and whose last required position is still ahead."""

    def __init__(self, table):
        self.rows = defaultdict(list)
        for row in table.values():
            self.rows[row["gateway"]].append(row)
        self.times = {}
        self.back = {}
        for gw, items in self.rows.items():
            items.sort(key=lambda m: m["born_ns"])
            self.times[gw] = [m["born_ns"] for m in items]
            self.back[gw] = max(m["radio_end_ns"] - m["born_ns"] for m in items)

    def active(self, gw, cut, slot):
        times = self.times[gw]
        left, right = bisect_left(times, cut - self.back[gw]), bisect_left(times, cut)
        return [m for m in self.rows[gw][left:right] if final_slot(m) >= slot]


def public_choices(directory, table, arm):
    obs = {}
    slots_by_gw = defaultdict(list)
    index = MessageIndex(table)
    disagreements = Counter()
    example = None
    with gzip.open(directory / "menu.csv.gz", "rt", encoding="utf-8", newline="") as fp:
        for row in csv.DictReader(fp):
            r = {k: int(v) for k, v in row.items()}
            b, pos, cut = r["batch"], r["pos"], r["cut_ns"]
            slot = 2 * b + pos
            assert cut == b * CYCLE and pos in (0, 1) and slot not in obs
            cand, old, new = (r[k] for k in ("candidates_mask", "old_mask", "new_mask"))
            assert old & ~cand == new & ~cand == 0 and cand & (1 << r["selected"])
            assert r["selected"] == r[{"old": "old_choice", "new": "new_choice", "wait": "wait_choice"}[arm]]
            obs[slot] = r
            for gw in range(14):
                if cand & (1 << gw):
                    slots_by_gw[gw].append(slot)
            if r["old_choice"] == r["new_choice"]:
                continue
            assert old and new and r["old_choice"] != r["new_choice"]
            old_live = [m for m in index.active(r["old_choice"], cut, slot)
                        if m["kind"] in PERIODIC and cut < m["deadline_ns"]]
            new_live = index.active(r["new_choice"], cut, slot)
            target_live = [m for m in new_live if m["kind"] in EVENTS and cut < m["deadline_ns"]]
            disagreements["decisions"] += 1
            disagreements["old_choice_with_true_live_periodic"] += bool(old_live)
            disagreements["new_choice_with_true_live_work_event"] += bool(target_live)
            disagreements["new_choice_with_pending_source_ACK"] += any(m["kind"] == "ACK" for m in new_live)
            disagreements["both_types_present_on_opposite_choices"] += bool(old_live and target_live)
            if not example:
                example = {"slot": slot, "cut_ns": cut, "old_gateway": r["old_choice"],
                           "new_gateway": r["new_choice"], "old_periodic_ids": [m["id"] for m in old_live],
                           "new_pending_ids": [[m["id"], m["kind"]] for m in new_live]}
    at_eligibility = defaultdict(Counter)
    for m in table.values():
        if m["kind"] not in EVENTS or m["born_ns"] < 0:
            continue
        group = at_eligibility[m["kind"]]
        group["events"] += 1
        gw, born = m["gateway"], m["born_ns"]
        choices = slots_by_gw[gw]
        i = bisect_left(choices, 2 * (born // CYCLE + 1))
        if i == len(choices) or choices[i] > final_slot(m):
            assert (final_slot(m) // 2) * CYCLE <= born
            group["sent_under_already_frozen_grant"] += 1
            continue
        slot = choices[i]
        r = obs[slot]
        group["public_UE_candidate_before_final_service"] += 1
        fresh = bool(r["new_mask"] & (1 << gw))
        group["public_new_request_proxy_on_event_UE"] += fresh
        other_old = [g for g in range(14) if g != gw and r["old_mask"] & (1 << g)]
        group["public_old_competitor_and_new_proxy"] += bool(other_old and fresh)
        if fresh and other_old:
            group["both_public_and_opposite_old_still_needs_service"] += any(
                s["kind"] in PERIODIC and s["deadline_ns"] > r["cut_ns"]
                for g in other_old for s in index.active(g, r["cut_ns"], slot))
    return ({"disagreements_on_own_prefix": disagreements, "first": example,
             "first_eligible_cut_after_event_birth": at_eligibility},
            {slot: r["selected"] for slot, r in obs.items()})


def verify_public_history(directory, arm):
    """Check the public origin of both candidate categories on every disagreement."""
    first = None
    count = 0
    for row in json_rows(directory / "decisions.jsonl.gz"):
        cut = row["cut_ns"]
        assert cut == row["batch"] * CYCLE
        for gw, data in row["public"].items():
            assert max(data["sr_public_ns"], data["bsr_public_ns"]) < cut
            if int(gw) in row["old"]:
                assert data["release_ns"] <= cut < data["due_ns"] and data["periodic_remaining_lower_IP_B"] > 0
            if int(gw) in row["fresh_nonperiodic"]:
                assert data["source"] == "sr"
                assert data["release_ns"] is None or (
                    data["release_ns"] <= data["last_zero_bsr_sample_ns"] < data["sr_sample_ns"])
        count += 1
        if first is None:
            first = {"batch": row["batch"], "pos": row["pos"], "prefix": row["public_prefix_sha256"],
                     "old": row["old_choice"], "new": row["new_choice"]}
    return count, first


def audit_condition(root, profile, segment):
    source = source_records(segment)
    tables, selections, arms = {}, {}, {}
    for arm in ARMS:
        directory = root / profile / segment / arm
        table = tables[arm] = verify_receipts(directory, source)
        costs = grant_counts(directory, table, CAPACITY[profile])
        choices, selections[arm] = public_choices(directory, table, arm)
        count, first = verify_public_history(directory, arm)
        metadata = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
        assert count == metadata["conflicts"] == choices["disagreements_on_own_prefix"]["decisions"]
        choices["first_witness"] = first
        recorded = metadata["costs"]
        assert metadata["net_IP_B"] == CAPACITY[profile]
        assert (recorded["used_IP_B"], recorded["grants"], recorded["empty_grants"],
                recorded["PUSCH_PRB_symbols_granted"], recorded["CCE_charged"], recorded["BSR_B_in_TB"]) == (
                    costs["used_IP_B"], costs["grants"], costs["empty"], costs["granted_PRB_symbols"],
                    costs["CCE"], costs["in_band_BSR_B"])
        costs.update({"reserved_SR_PRB_symbols": recorded["PUCCH_SR_PRB_symbols_reserved"],
                      "positive_SR": recorded["positive_SR"]})
        arms[arm] = {"endpoint": endpoint_counts(table), "cost": costs, "public": choices,
                     "at_birth": source_overlaps(table, directory / "event_old_state_audit.jsonl.gz")}
    pair = paired_ids(tables)
    for a, b in (("old", "new"), ("old", "wait"), ("wait", "new")):
        first = next((i for i in sorted(set(selections[a]) | set(selections[b]))
                      if selections[a].get(i) != selections[b].get(i)), None)
        if first is not None:
            assert first in selections[a] and first in selections[b]
        pair[a + "_to_" + b]["first_actual_action_difference"] = (
            None if first is None else {"slot": first, a: selections[a][first], b: selections[b][first]})
    assert arms["old"]["public"]["first_witness"] == arms["new"]["public"]["first_witness"]
    return {"by_arm": arms, "pairs": pair}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=BASE / "vehicle_workcell_peer_v1")
    args = parser.parse_args()
    audit = {p: {s: audit_condition(args.root, p, s) for s in ("q1", "q3")} for p in CAPACITY}
    (args.root / "independent_audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print("Reconciled source identities, committed grants, bytes, clocks, endpoint scores and paired ID changes.")


if __name__ == "__main__":
    main()
