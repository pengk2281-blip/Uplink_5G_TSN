"""Verify the cumulative-count diagnostic using message and decision records."""
from __future__ import annotations

import argparse
from bisect import bisect_left
from collections import Counter, defaultdict
from functools import lru_cache
from hashlib import sha256
from math import comb, fsum
from pathlib import Path
import json

from r20_6g_tsn.research import jf_industrial_mixed_access_v1 as air
from r20_6g_tsn.research.jf_crossframe_budget_v1 import BudgetPlanner
from r20_6g_tsn.research.jf_crossframe_evaluation_v1 import _coverage_margin
from r20_6g_tsn.research.jf_crossframe_signal_v1 import COST_SCALE, make_clock_profile
from r20_6g_tsn.research.jf_industrial_mixed_flow_v1 import (
    Message, cqf_settle, periodic_calendar,
)
from tools.replay_jf_industrial_mixed import canonical
from tools.verify_jf_ctu_allocation import check, grouped_rows


ROOT = Path(__file__).resolve().parents[1]
HORIZON = 1003
DIRECTORY = ROOT / "r20_6g_tsn/artifacts/jf_generated_count_v1"
OLD = DIRECTORY.parent / "jf_crossframe_budget_v1"
MAIN = ("clock", "remaining", "carry", "both")
PAIRS = {68491101+i: ("beta", 78491101+i) for i in range(8)}
PAIRS.update({68491201+i: ("poisson", 78491201+i) for i in range(4)})
CONTRASTS = (("clock", "remaining"), ("clock", "carry"), ("clock", "both"),
             ("carry", "both"), ("remaining", "both"))


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify_file(path, expected):
    check(sha256(path.read_bytes()).hexdigest() == expected, f"File hash {path}")


def check_frame_grants(grants, jobs, assigned, frame, label):
    """Validate decisions at this group's actual physical time and track coverage."""
    slots = Counter()
    used_tiles = set()
    for tile, mid in grants:
        check(mid in jobs and mid not in assigned, f"Duplicated or invalid update {label}/{mid}")
        check(type(tile) == int and 0 <= tile < 16 and tile not in used_tiles,
              f"Invalid or shared tile {label}/{tile}")
        slot = tile // air.RBS
        start = frame * air.FRAME_NS + slot * air.SLOT_NS
        check(jobs[mid].ready_ns <= start, f"Early periodic transmission {label}/{mid}")
        assigned[mid] = frame, tile
        used_tiles.add(tile)
        slots[slot] += 1
    check(all(v <= 3 for v in slots.values()), f"Too many updates in protected group {label}")
    return set(slots)


def prefix_source_totals(messages):
    generated = sorted(m.generated_ns for m in messages if m.kind == "event")
    return [bisect_left(generated, (f - 1) * air.FRAME_NS + air.FREEZE_OFFSET_NS)
            for f in range(HORIZON)]


def decode_events(messages, radio):
    """All-open per-group radio is invariant to closing a different group."""
    per_frame = defaultdict(list)
    for message in messages.values():
        if message.kind == "event":
            frame, _ = air.access_frame_slot(message.ready_ns)
            per_frame[frame].append(message)
    attempts = {}
    for frame, entrants in per_frame.items():
        for a in air.run_frame(frame, entrants, (), radio).attempts:
            attempts[a.mid] = (frame, a)
    return attempts


def verify_arm(seed, radio, arm, info, messages, endpoints, frames, radio_events, jobs):
    """Calculate radio, CQF, PLC and resource results directly from the grants."""
    label = f"{seed}/{arm}"
    protected, assigned = [], {}
    for f, row in enumerate(frames):
        protected.append(check_frame_grants(row["arms"][arm], jobs, assigned, f, label))
    check(assigned.keys() == jobs.keys(), f"Full periodic source {label}")
    groups = sum(map(len, protected))
    check(groups == info["protected_groups"] == 616, f"Protected group budget {label}")
    decoded, good, lost = [], set(), {}
    occupied = set()
    blocked = 0
    for mid, (frame, a) in radio_events.items():
        if a.slot in protected[frame]:
            blocked += 1
            lost[mid] = "pool_closed"
        else:
            occupied.add((frame, a.slot, a.rb))
            if a.success:
                decoded.append((messages[mid], a.ready_ns))
            else:
                lost[mid] = a.reason
    for mid, (frame, tile) in assigned.items():
        job = jobs[mid]
        if _coverage_margin(radio, job.ue, frame, tile) >= 1:
            decoded.append((job, air.gateway_ingress_ns(frame, tile)))
        else:
            lost[mid] = "sinr"
    receipts = cqf_settle(decoded)
    flow_counts = Counter()
    timely_counts = Counter()
    max_delays = {}
    event_reasons = Counter()
    for mid, msg in messages.items():
        if mid in lost:
            completion, reason = None, lost[mid]
        else:
            receipt = receipts[mid]
            completion, reason = receipt.completion_ns, receipt.reason
        check(endpoints[mid][arm] == [completion, reason], f"Service endpoint {label}/{mid}")
        check((reason == "on_time") == (completion is not None and completion <= msg.deadline_ns),
              f"Timeliness {label}/{mid}")
        if msg.kind == "periodic":
            flow_counts[msg.ue] += 1
            timely_counts[msg.ue] += int(reason == "on_time")
            if completion is not None:
                max_delays[msg.ue] = max(max_delays.get(msg.ue, 0), completion-msg.generated_ns)
        else:
            event_reasons[reason] += 1
            if reason == "on_time":
                good.add(mid)
    check(len(good) == info["event_timely"], f"Timely events {label}")
    check(dict(event_reasons) == info["event_reasons"], f"Event cause summary {label}")
    check(set(info["flows"]) == {str(ue) for ue in flow_counts} and len(flow_counts) == 10,
          f"Complete flow summary {label}")
    for ue, n in flow_counts.items():
        v = info["flows"][str(ue)]
        check((v["generated"], v["timely"], v["max_delay_ns"]) ==
              (n, timely_counts[ue], max_delays.get(ue)), f"Flow ledger {label}/{ue}")
    fixed = dict(protected_groups=groups, data_rb_slots=16*HORIZON, periodic_first=len(assigned),
                 periodic_retries=0, muted_rb_slots=4*groups-len(assigned),
                 gf_open_rb_slots=16*HORIZON-4*groups, gf_attempts=len(radio_events)-blocked,
                 gf_blocked=blocked, gf_occupied_rb_slots=len(occupied),
                 occupied_rb_slots=len(occupied)+len(assigned), directed_grants=len(assigned),
                 directed_result_entries=len(assigned), signaling_slots=3*HORIZON,
                 frame_configurations=HORIZON, group_summary_reports=HORIZON, guard_slots=HORIZON)
    for name, value in fixed.items():
        if name != "protected_groups" or name in info["costs"]:
            check(info["costs"][name] == value, f"{name} {label}")
    return good, sum(flow_counts.values()) - sum(timely_counts.values())


def make_flex_checker(jobs):
    planner = BudgetPlanner(jobs.values(), HORIZON, [(0, 0, 0, 0)]*HORIZON)
    @lru_cache(maxsize=None)
    def flex(frame, before):
        start = 4*frame
        possible = {(before, 0)}
        for group in range(start, start+4):
            advancing = set()
            for served, uses in possible:
                for take in range(4):
                    if take and (served+take > len(planner.jobs) or
                                 planner._left[served+take-1] > group):
                        continue
                    value = planner._suffix[group+1].get(served+take)
                    budget = planner._suffix[group][served].groups
                    if value is not None and value.groups + (take > 0) == budget:
                        advancing.add((served+take, uses + (take > 0)))
            possible = advancing
        check(bool(possible), f"Infeasible frame prefix {frame}/{before}")
        return len({uses for _, uses in possible}) > 1
    return flex


def reference_policies(jobs, model, family):
    """Carry-alone differs from clock only at group 0 in the current frame."""
    clock = make_clock_profile(model, family, HORIZON)
    planner = BudgetPlanner(jobs.values(), HORIZON, clock.costs)
    bins = model["offered_bins"]
    filled = [n for n, item in enumerate(bins) if item["groups"]]
    curve = []
    for n in range(len(bins)):
        sample = bins[min(filled, key=lambda j: (abs(n-j), j))]
        curve.append(sample["timely"]/sample["groups"])

    @lru_cache(maxsize=None)
    def carry_price(arrivals):
        expectation = fsum(comb(arrivals, n) * (0.25 ** n) * (0.75 ** (arrivals-n))
                           * curve[min(n, len(curve)-1)] for n in range(arrivals+1))
        return round(expectation * COST_SCALE)

    def choose(arm, f, served, arrivals):
        prices = list(clock.costs[f])
        if arm == "carry" and 0 < f <= 1000:
            prices[0] = carry_price(arrivals)
        choice, _ = planner.choose_frame(f, served, prices)
        return sorted([int(t), mid] for t, mid in choice.items())
    return choose


def read_source(pair, data, old_data, jobs):
    seed = pair["source_seed"]
    messages, endpoints = {}, {}
    fingerprint = sha256()
    for row, previous in zip(data, old_data, strict=True):
        mid = row["mid"]
        check(mid not in messages and row["seed"] == seed and row["outcomes"]["clock"] ==
              previous["outcomes"]["clock"], f"Source identity or old clock endpoint {seed}/{mid}")
        check(all(row[k] == previous[k] for k in ("seed", "mid", "kind", "ue", "generated_ns", "deadline_ns")),
              f"Changed archived source {seed}/{mid}")
        if row["kind"] == "periodic":
            m = jobs[mid]
            check(m.deadline_ns == m.generated_ns + 4_000_000, f"Periodic endpoint contract {mid}")
        else:
            check(row["kind"] == "event" and row["deadline_ns"] == row["generated_ns"]+2_000_000, mid)
            m = Message(mid, "event", row["ue"], row["generated_ns"], row["generated_ns"],
                        row["deadline_ns"], 40)
        messages[mid] = m
        endpoints[mid] = row["outcomes"]
        check(set(row["outcomes"]) == set(pair["arms"]), f"Incomplete arm outcomes {seed}/{mid}")
        fingerprint.update((canonical(vars(m))+"\n").encode())
    check(fingerprint.hexdigest() == pair["source_sha256"], f"Source fingerprint {seed}")
    check({mid for mid, m in messages.items() if m.kind == "periodic"} == set(jobs) and len(jobs) == 1757,
          f"Periodic source {seed}")
    check(len(messages)-len(jobs) == pair["event_total"] and
          (pair["family"] != "beta" or pair["event_total"] == 10000), f"Event denominator {seed}")
    return messages, endpoints


def check_decisions(pair, frames, totals, flex, reference):
    seed = pair["source_seed"]
    starts = Counter()
    material = {target: [] for target in ("remaining", "both")}
    variation = {target: Counter() for target in material}
    by_target = {fork["target"]: fork for fork in pair["forks"]}
    check(len(by_target) == len(pair["forks"]), f"Duplicate fork {seed}")
    arms = set(MAIN)
    for target, fork in by_target.items():
        check(target in material and fork["ref"] == ("clock" if target == "remaining" else "carry"),
              f"Wrong fork reference {seed}")
        arms.update([fork["left"], fork["right"]])
        check(fork["left"] != fork["right"], f"Duplicate fork name {seed}/{target}")
    check(set(pair["arms"]) == arms and len(arms) == 4+2*len(by_target), f"Fork arms {seed}")
    for f, row in enumerate(frames):
        grants = row["arms"]
        count = totals[f]
        delta = count - (totals[f-1] if f else 0)
        check(row["frame"] == f and row["freeze_ns"] == (f-1)*air.FRAME_NS + air.FREEZE_OFFSET_NS
              and row["count"] == count and row["previous_epoch_count"] == delta,
              f"Count, carryover, or freeze {seed}/{f}")
        check(set(grants) == arms, f"Frame arm roster {seed}/{f}")
        for arm in ("clock", "carry"):
            check(grants[arm] == reference(arm, f, starts[arm], delta), f"Reference schedule {seed}/{arm}/{f}")
        if pair["family"] == "poisson":
            check(grants["remaining"] == grants["clock"] and grants["both"] == grants["carry"],
                  f"Future-independent Poisson control {seed}/{f}")
        for target, ref in (("remaining", "clock"), ("both", "carry")):
            prefix = row["prefix"][target]
            expected = reference(ref, f, starts[target], delta)
            check(prefix["served"] == starts[target] and prefix["alternative"] == expected and
                  prefix["flex_count"] == flex(f, starts[target]), f"Own prefix action {seed}/{target}/{f}")
            alt_mask = {t//4 for t, _ in expected}
            actual_mask = {t//4 for t, _ in grants[target]}
            variation[target].update(frames=1, flexible=int(prefix["flex_count"]),
                                     different_groups=int(len(alt_mask) != len(actual_mask)),
                                     different_mask=int(alt_mask != actual_mask),
                                     different_grants=int(expected != grants[target]))
            if alt_mask != actual_mask:
                material[target].append((f, len(alt_mask) != len(actual_mask)))
            if target not in by_target:
                continue
            fork = by_target[target]
            left, right = fork["left"], fork["right"]
            if f < fork["frame"]:
                check(grants[target] == grants[left] == grants[right], f"Shared prefix {seed}/{target}/{f}")
            elif f == fork["frame"]:
                check(starts[left] == starts[right] == starts[target] == fork["served"] and
                      grants[left] == expected and grants[right] == grants[target],
                      f"Single fork choice {seed}/{target}/{f}")
            else:
                for arm in (left, right):
                    check(grants[arm] == reference(ref, f, starts[arm], delta),
                          f"Matched continuation {seed}/{arm}/{f}")
        for arm in arms:
            starts[arm] += len(grants[arm])
    for target, candidates in material.items():
        ref = "carry" if target == "both" else "clock"
        check(dict(variation[target]) == pair["own_prefix"][f"{target}_vs_{ref}"],
              f"Own-prefix summary {seed}/{target}")
        if candidates:
            first_change = next((f for f, changes_count in candidates if changes_count), None)
            expected = candidates[0][0] if first_change is None else first_change
            check(target in by_target and by_target[target]["frame"] == expected and
                  by_target[target]["selection"] == ("mask" if first_change is None else "group_count"),
                  f"Unregistered fork selection {seed}/{target}")
        else:
            check(target not in by_target, f"Spurious fork {seed}/{target}")


def verify(directory):
    protocol_dir = directory if (directory/"registration.json").exists() else DIRECTORY
    registration = read_json(protocol_dir/"registration.json")
    verify_file(protocol_dir/"PROTOCOL.md", registration["protocol_sha256"])
    run = read_json(directory/"run.json")
    check(registration["registered_utc"] <= run["started_utc"] <= run["finished_utc"],
          "Protocol registration must precede evaluation")
    for name, digest in run["inputs"].items():
        verify_file(ROOT/name, digest)
    for name, digest in run["results"].items():
        verify_file(directory/name, digest)
    old_run = read_json(OLD/"run.json")
    verify_file(OLD/"messages.jsonl.gz", old_run["outputs"]["messages.jsonl.gz"])
    verify_file(OLD/"calibration.json", old_run["calibration_sha256"])

    entries = read_json(directory/"pairs.json")
    pairs = {p["source_seed"]: p for p in entries}
    check(len(entries) == len(PAIRS) and set(pairs) == set(PAIRS), "Incomplete registered roster")
    jobs = {m.mid: m for m in periodic_calendar()}
    flex = make_flex_checker(jobs)
    model = read_json(OLD/"calibration.json")
    policies = {fam: reference_policies(jobs, model, fam) for fam in ("beta", "poisson")}
    seen = set()
    totals = Counter()
    for (seed, records), (previous, old_rows), (frame_seed, frame_rows) in zip(
            grouped_rows(directory, "messages.jsonl.gz"), grouped_rows(OLD, "messages.jsonl.gz"),
            grouped_rows(directory, "frames.jsonl.gz"), strict=True):
        check(seed == previous == frame_seed and seed not in seen and seed in PAIRS, "Unmatched seed traces")
        seen.add(seed)
        pair = pairs[seed]
        check(PAIRS[seed] == (pair["family"], pair["radio_seed"]), f"Unregistered radio/family {seed}")
        messages, endpoints = read_source(pair, records, old_rows, jobs)
        frames = list(frame_rows)
        check(len(frames) == HORIZON, f"Missing end of episode {seed}")
        check_decisions(pair, frames, prefix_source_totals(messages.values()), flex, policies[pair["family"]])
        radio = decode_events(messages, pair["radio_seed"])
        good = {}
        for arm, info in pair["arms"].items():
            good[arm], missed = verify_arm(seed, pair["radio_seed"], arm, info, messages, endpoints, frames,
                                          radio, jobs)
            totals["periodic_misses_including_forks"] += missed
        contrasts = list(CONTRASTS) + [(fork["left"], fork["right"]) for fork in pair["forks"]]
        for left, right in contrasts:
            delta = pair["contrasts"][f"{right}_vs_{left}"]
            for field, expected in (("rescued", good[right]-good[left]), ("displaced", good[left]-good[right])):
                check(len(delta[field]) == len(expected) and set(delta[field]) == expected,
                      f"Unmatched {field} {seed}/{left}/{right}")
            check(len(good[right])-len(good[left]) == delta["net"], f"Net {seed}/{left}/{right}")
        check(set(pair["contrasts"]) == {f"{b}_vs_{a}" for a, b in contrasts}, f"Incomplete contrasts {seed}")
        totals.update(seed_pairs=1, events=len(radio), protected_updates_per_pass=len(jobs),
                      main_arms=4, paired_forks=len(pair["forks"]), contrasts=len(contrasts))
    check(seen == set(PAIRS), "Missing seed traces")
    return dict(totals)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?", default=DIRECTORY)
    print(json.dumps(verify(parser.parse_args().directory)))
