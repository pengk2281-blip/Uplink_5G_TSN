"""Join the 149 source pairs to full-prefix radio and gated-port receipts."""
from __future__ import annotations

import argparse
from bisect import bisect_left, bisect_right
from collections import Counter
import csv
import json
from pathlib import Path

from tools.replay_infeed_workcell import ROOT as PREVIOUS
from tools.replay_peer_width import minimum_widths, peer, radio
from tools import replay_infeed_overlap as runner

ROOT = PREVIOUS.parent / "vehicle_workcell_infeed_overlap_v1"
PERIOD = 5_000_000


def control_bound(root):
    """Relax all competition; count how many of nine distinct senders could have finished."""
    pairs = json.loads((root / "inputs/overlap_pairs.json").read_text(encoding="utf-8-sig"))
    peak = minimum_widths(peer.PROFILES["wide"][0])[-1]
    grants_per_press = (peer.PRESS_BYTES + peak - 1) // peak
    earliest_radio_end = min(radio.POSITION_OFFSETS) + radio.SLOT
    bins = Counter()
    outstanding_examples = []
    for p in pairs:
        assert p["wave_ns"] % PERIOD == 0
        delta = min(p["born_ns"]) - p["wave_ns"]
        if delta < 0:
            bins["before_release"] += 1
            continue
        # Optimistically let *both* DCIs finish by the earlier of the two positions.
        # No allocation before the wave can take its bytes: the preceding U1 starts
        # before release, and the model forms each block at the slot start.
        finished_batches = max(0, 1 + (delta - earliest_radio_end) // PERIOD)
        min_unfinished = max(0, 9 - (2 * finished_batches) // grants_per_press)
        bins[str(min_unfinished)] += 1
        if min_unfinished:
            outstanding_examples.append(dict(ids=p["ids"], wave_ns=p["wave_ns"], birth_ns=min(p["born_ns"]),
                                             lower_bound_unfinished=min_unfinished))
    result = dict(max_IP_B_per_grant=peak, single_report_IP_B=peer.PRESS_BYTES,
                  minimum_grants_per_press=grants_per_press, histogram=bins,
                  guaranteed_some_unfinished=len(outstanding_examples), pairs_with_positive_bound=outstanding_examples)
    (root / "radio_bound.json").write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
    return result


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            yield {key: int(value) if value.lstrip("-").isdigit() else value for key, value in row.items()}


def press_state(press, now, before_cut=False):
    state = dict(not_born=[], needs_later_decision=[], final_grant_committed=[],
                 radio_done_egress_pending=[], delivered=[])
    for r in press:
        if r["born_ns"] > now:
            label = "not_born"
        elif r["radio_end_ns"] <= now:
            label = "delivered" if r["end_ns"] <= now else "radio_done_egress_pending"
        elif r["final_cut_ns"] > now or (before_cut and r["final_cut_ns"] == now):
            label = "needs_later_decision"
        else:
            label = "final_grant_committed"
        state[label].append(r["id"])
    return state


def public_state(feed, press, grants, cuts, flow_gw):
    # A positive request belongs to the UE. Only the evaluator links it to an individual message.
    # For each offer inspect the actual menu; an SR can be superseded by a later commitment.
    usable = feed["first_sr_usable_cut_ns"]
    grant_cut = feed["first_cut_ns"]
    begin = min(feed["born_ns"], grant_cut)
    candidates = grants[bisect_left(cuts, begin):bisect_right(cuts, grant_cut)]
    gw_bit = 1 << feed["gateway"]
    visible = next((g for g in candidates if g["candidates_mask"] & gw_bit), None)
    if visible is None:
        raise ValueError(f"No public offer for final target {feed['id']}")
    cut = visible["cut_ns"]
    assert cut <= grant_cut and 0 <= visible["order"] <= 1
    actually_chosen = [g for g in grants[bisect_left(cuts, grant_cut):bisect_right(cuts, grant_cut)]
                       if g["gateway"] == feed["gateway"]]
    assert actually_chosen and all(g["report_public_ns"] < grant_cut for g in actually_chosen)
    press_at_cut = press_state(press, cut, before_cut=True)
    # The model can see a requester and the booking history. Private message IDs below
    # only check whether a publicly eligible press actually had this wave left to serve.
    open_press = [i for i in press_at_cut["needs_later_decision"]
                  if visible["candidates_mask"] & (1 << flow_gw[i])]
    same_batch = grants[bisect_left(cuts, cut):bisect_right(cuts, cut)]
    return dict(first_candidate_cut_ns=cut, order=visible["order"], candidates_mask=visible["candidates_mask"],
                first_positive_sr_usable_cut_ns=usable, entry_report_public_at_grant_ns=actually_chosen[0]["report_public_ns"],
                first_grant_cut_ns=grant_cut, eligible_unfinished_press_ids=open_press,
                press_at_first_candidate=press_at_cut, chosen_gateways_this_batch=[g["gateway"] for g in same_batch],
                entry_served_in_first_candidate_batch=cut == grant_cut)


def run(root, folder):
    pairs = json.loads((root / "inputs/overlap_pairs.json").read_text(encoding="utf-8-sig"))
    receipts = {r["id"]: r for r in rows(folder / "receipts.csv")}
    all_grants = sorted(rows(folder / "grants.csv"), key=lambda g: (g["cut_ns"], g["order"]))
    cuts = [g["cut_ns"] for g in all_grants]
    actual_gw = {i: r["gateway"] for i, r in receipts.items()}
    expected = {i for p in pairs for i in p["ids"] + p["press_ids"]}
    lower_bounds = {tuple(x["ids"]): x["lower_bound_unfinished"] for x in
                    control_bound(root)["pairs_with_positive_bound"]}
    assert len(pairs) == 149 and len(set(p["wave_ns"] for p in pairs)) == 143
    assert expected <= receipts.keys() and len(expected) == 149*2 + 143*9
    summary = Counter()
    histogram = Counter()
    delays = []
    late = []
    with (folder / "pairs.jsonl").open("w", encoding="utf-8", newline="\n") as out:
        for pair in pairs:
            press = [receipts[i] for i in pair["press_ids"]]
            assert [r["gateway"] for r in press] == list(range(9))
            feeds = [receipts[i] for i in pair["ids"]]
            for j, f in enumerate(feeds):
                assert f["born_ns"] == pair["born_ns"][j] and f["deadline_ns"] == pair["deadline_ns"][j]
                assert f["gateway"] == pair["gateway"]
            for r in press + feeds:
                assert r["first_cut_ns"] <= r["final_cut_ns"] < r["radio_start_ns"] < r["radio_end_ns"]
                assert r["radio_end_ns"] < r["port_ready_ns"] <= r["end_ns"]
            assert all(r["born_ns"] == pair["wave_ns"] for r in press)
            birth = [press_state(press, f["born_ns"]) for f in feeds]
            public = [public_state(f, press, all_grants, cuts, actual_gw) for f in feeds]
            count = len(birth[0]["needs_later_decision"]) + len(birth[0]["final_grant_committed"])
            assert count >= lower_bounds.get(tuple(pair["ids"]), 0)
            histogram[count] += 1
            both = all(f["end_ns"] <= f["deadline_ns"] for f in feeds)
            latest = max(f["end_ns"] for f in feeds)
            latency = latest - min(pair["born_ns"])
            delays.append(latency)
            if not both:
                late.extend(f["id"] for f in feeds if f["end_ns"] > f["deadline_ns"])
            summary["pairs"] += 1
            summary["both_timely"] += both
            summary["pair_births_differ_in_press_classification"] += birth[0] != birth[1]
            summary["birth_before_wave"] += bool(birth[0]["not_born"])
            summary["all_radio_done_at_birth"] += count == 0 and not birth[0]["not_born"]
            summary["radio_unfinished_at_birth"] += count > 0
            summary["needs_new_press_decision_at_birth"] += bool(birth[0]["needs_later_decision"])
            summary["pending_press_at_first_entry_candidate"] += bool(public[0]["press_at_first_candidate"]["needs_later_decision"])
            summary["also_publicly_eligible_pending_press"] += bool(public[0]["eligible_unfinished_press_ids"])
            summary["entry_waited_past_first_candidate_batch"] += not public[0]["entry_served_in_first_candidate_batch"]
            summary["both_members_same_first_grant"] += feeds[0]["first_cut_ns"] == feeds[1]["first_cut_ns"] and feeds[0]["radio_start_ns"] == feeds[1]["radio_start_ns"]
            summary["press_completion_changes_between_request_and_grant"] += (
                len(public[0]["press_at_first_candidate"]["needs_later_decision"]) !=
                len(press_state(press, feeds[0]["first_cut_ns"], before_cut=True)["needs_later_decision"]))
            summary["press_public_and_entry_waited"] += bool(public[0]["eligible_unfinished_press_ids"]) and not public[0]["entry_served_in_first_candidate_batch"]
            note = dict(pair=pair, press_when_each_feed_born=birth, first_public_decisions=public,
                        feed_end_ns=[f["end_ns"] for f in feeds], both_timely=both,
                        first_birth_to_both_end_ns=latency)
            out.write(json.dumps(note, separators=(",", ":"))+"\n")
    feed_ids = {i for p in pairs for i in p["ids"]}
    deadline_slack = [receipts[i]["deadline_ns"] - receipts[i]["end_ns"] for i in feed_ids]
    result = dict(counts=summary, unfinished_press_histogram_at_first_receiver_birth=dict(sorted(histogram.items())),
                  max_pair_latency_ns=max(delays), minimum_individual_slack_ns=min(deadline_slack), late_target_ids=late,
                  target_press_late_ids=sorted({i for p in pairs for i in p["press_ids"]
                                                if receipts[i]["end_ns"] > receipts[i]["deadline_ns"]}))
    (folder / "pair_summary.json").write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
    return result


def compare_rules(root):
    meta, _, _ = runner.certified_inputs(root)
    boxes = {name: root/name for name in ("full", "startup_fork", "progress")}
    tables = {name: {r["id"]: r for r in rows(box/"receipts.csv")} for name,box in boxes.items()}
    totals = {name: json.loads((box/"summary.json").read_text()) for name,box in boxes.items()}
    costs = {name: t["foreground_costs"] for name,t in totals.items()}
    late = {name: {i for i,r in table.items() if r["deadline_ns"] < r["end_ns"]} for name,table in tables.items()}
    for name, t in totals.items():
        assert t["scored_source_messages"] == meta["selected_rows"]
        assert len(late[name]) == meta["selected_rows"] - t["scored_source_timely"]
        for f in rows(boxes[name]/"flows.csv"):
            src = meta["flows"][f["flow"]]
            assert f["generated"] == src["source_count"]
            if src["kind"] in runner.PERIODIC:
                assert f["timely"] == f["generated"]
    targets = sorted(set.union(*late.values()))
    evidence = {name: [] for name in boxes}
    for name in boxes:
        for i in targets:
            r = tables[name].get(i)
            if r is not None:
                src = meta["flows"][r["flow"]]
                evidence[name].append(dict(id=i,kind=src["kind"],gateway=r["gateway"],born_ns=r["born_ns"],
                    first_cut_ns=r["first_cut_ns"],final_cut_ns=r["final_cut_ns"],end_ns=r["end_ns"],
                    deadline_ns=r["deadline_ns"],open_end_ns=r["open_end_ns"]))
    result = dict(outcomes=evidence, relative_to_fit={name: dict(saved_ids=sorted(late["full"]-late[name]),
        displaced_ids=sorted(late[name]-late["full"]), cost_delta={k:n-costs["full"][k] for k,n in costs[name].items()
            if k!="batches_evaluated"}) for name in ("progress","startup_fork")})
    press_ids = json.loads((root/"inputs/overlap_pairs.json").read_text())[0]["press_ids"]
    cut = 110_000_000
    grants = {}
    for name in boxes:
        selected = [g for g in rows(boxes[name]/"grants.csv") if g["cut_ns"] <= cut]
        grants[name] = sorted(selected,key=lambda g:(g["cut_ns"],g["order"]))
    assert [g for g in grants["full"] if g["cut_ns"]<cut] == [g for g in grants["startup_fork"] if g["cut_ns"]<cut]
    result["startup_fork"] = dict(cut_ns=cut, before=[g for g in grants["full"] if g["cut_ns"]==cut],
        after=[g for g in grants["startup_fork"] if g["cut_ns"]==cut], compared_press_egress_ns={
        i: {name: t[i]["end_ns"] for name,t in tables.items()} for i in press_ids})
    (root/"rule_comparison.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    return result


def review_transport(root):
    """Look up the six regular-operation AGV losses on the same continuous histories."""
    meta, _, _ = runner.certified_inputs(root)
    base = {r["id"]: r for r in rows(root/"full/receipts.csv")}
    targets = {i for i,r in base.items() if r["born_ns"]>0 and r["end_ns"]>r["deadline_ns"]
               and meta["flows"][r["flow"]]["kind"]=="TransportCompleted"}
    waves = sorted({base[i]["born_ns"]//(60*radio.SECOND)*(60*radio.SECOND) for i in targets})
    windows = [(w-55_000_000,w+555_000_000) for w in waves]
    assert len(targets)==len(waves)==6
    end = meta["final_original_time_ns"]+1
    horizon = (end+PERIOD-1)//PERIOD*PERIOD + 5*radio.SECOND
    result = {}
    for name,policy in (("full","fit"),("progress","progress")):
        with runner.scratch(root) as folder:
            summary = runner.run_case(root/"inputs/source.bin", meta["flows"],end,horizon,0,0,targets,windows,
                                      {},folder,policy=policy)
            old = json.loads((root/name/"summary.json").read_text())
            assert summary["foreground_costs"]==old["foreground_costs"] and summary["late_by_endpoint"]==old["late_by_endpoint"]
            grants = sorted(rows(folder/"grants.csv"),key=lambda g:(g["cut_ns"],g["order"]))
            received = {r["id"]:r for r in rows(folder/"receipts.csv")}
            result[name]={}
            for i in sorted(targets):
                r=received[i]
                wave = r["born_ns"]//(60*radio.SECOND)*(60*radio.SECOND)
                # Include earlier service on the same UE: a grant just before birth may
                # carry the first bytes. The per-UE radio report provides no message type.
                relevant = [g for g in grants if wave <= g["cut_ns"]<=r["final_cut_ns"]
                            and g["gateway"]==r["gateway"]]
                result[name][i] = dict(receipt=r, public_grants_for_vehicle=relevant)
    (root/"transport_review.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--bound-only", action="store_true")
    parser.add_argument("--review-transport", action="store_true")
    args = parser.parse_args()
    bound = control_bound(args.root)
    print(json.dumps({k: v for k, v in bound.items() if k != "pairs_with_positive_bound"}, indent=2))
    if not args.bound_only:
        print(json.dumps(run(args.root, args.root / "full"), indent=2))
        if (args.root/"progress/summary.json").is_file() and (args.root/"startup_fork/summary.json").is_file():
            compare_rules(args.root)
        if args.review_transport:
            review_transport(args.root)
