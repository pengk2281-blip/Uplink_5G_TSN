"""Reconcile the registered public waiting-signal diagnostic against the saved clock baseline."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from r20_6g_tsn.research import jf_industrial_mixed_access_v1 as air
from r20_6g_tsn.research.jf_crossframe_budget_v1 import BudgetPlanner
from r20_6g_tsn.research.jf_crossframe_signal_v1 import make_clock_profile
from r20_6g_tsn.research.jf_industrial_mixed_flow_v1 import periodic_calendar
from r20_6g_tsn.research.jf_public_wait_v1 import PublicWaitModel
from tools.verify_jf_ctu_allocation import check, grouped_rows
from tools.verify_jf_generated_count import (
    HORIZON, OLD, PAIRS, ROOT, decode_events, read_json, read_source, verify_arm, verify_file,
)


DIRECTORY = OLD.parent / "jf_public_wait_v1"
ARMS = {"clock", "public"}


def observations_by_frame(radio_events, frames):
    """Reconstruct public feedback from actual attempts on the chosen open groups."""
    counts = defaultdict(Counter)
    decoded = Counter()
    for frame, attempt in radio_events.values():
        key = frame, attempt.slot
        counts[key][attempt.rb, attempt.signature] += 1
        decoded[key] += int(attempt.success)
    previous = [None] * air.DATA_SLOTS
    for frame, row in enumerate(frames):
        yield previous
        closed = {tile//air.RBS for tile, _ in row["arms"]["public"]}
        previous = []
        for slot in range(air.DATA_SLOTS):
            if slot in closed:
                previous.append(None)
                continue
            occupancy = counts[frame, slot]
            width = air.RBS * air.SIGNATURES_PER_TILE
            previous.append(dict(slot=slot, opened=width, idle=width-len(occupancy),
                                 singleton=sum(n == 1 for n in occupancy.values()),
                                 collision=sum(n > 1 for n in occupancy.values()),
                                 decoded=decoded[frame, slot],
                                 visible_ns=frame*air.FRAME_NS + air.OBSERVATION_OFFSET_NS))


def check_history(observed, expected, freeze, label):
    check(len(observed) == air.DATA_SLOTS, f"Missing radio feedback {label}")
    for slot, (reported, actual) in enumerate(zip(observed, expected, strict=True)):
        if actual is None:
            check(reported is None, f"Observed a protected or unavailable group {label}/{slot}")
            continue
        check(reported is not None and actual["visible_ns"] < freeze, f"Early or absent feedback {label}/{slot}")
        check(reported == actual,
              f"Incorrect anonymous group statistics {label}/{slot}")


def encoded_grants(planner, frame, served, costs=None):
    grants, _ = planner.choose_frame(frame, served, costs)
    return sorted([tile, mid] for tile, mid in grants.items())


def verify_frames(pair, frames, profiles, radio_events):
    seed = pair["source_seed"]
    profile, planner, predictor = profiles[pair["family"]]
    served_clock = served_public = 0
    different_counts = 0
    for frame, (row, expected) in enumerate(zip(frames, observations_by_frame(radio_events, frames), strict=True)):
        label = f"{seed}/{frame}"
        freeze = (frame-1)*air.FRAME_NS + air.FREEZE_OFFSET_NS
        check(row["frame"] == frame and row["freeze_ns"] == freeze and set(row["arms"]) == ARMS,
              f"Frame clock, seed or arms {label}")
        check_history(row["previous_observations"], expected, freeze, label)
        # Siblings of the waiting fourth generation phase are the other
        # three generation phases, which accessed positions 1..3 of frame-1.
        siblings = [obs for obs in expected[1:] if obs is not None]
        busy = sum(obs["opened"]-obs["idle"] for obs in siblings)
        check(row["open_siblings"] == len(siblings) and row["busy_ctus"] == busy,
              f"Public predictor input {label}")
        clock_costs = list(profile.costs[frame])
        check((row["clock_first"], row["public_first"]) == predictor.quote(frame, len(siblings), busy),
              f"Deterministic estimate from causal fields {label}")
        check(row["clock_first"] == clock_costs[0] and row["served_before"] == served_public,
              f"Clock value or own prefix {label}")
        check(row["arms"]["clock"] == encoded_grants(planner, frame, served_clock),
              f"Archived clock calendar {label}")
        check(row["same_prefix_clock"] == encoded_grants(planner, frame, served_public),
              f"Same-prefix clock calendar {label}")
        clock_mask = {tile//air.RBS for tile, _ in row["same_prefix_clock"]}
        public_mask = {tile//air.RBS for tile, _ in row["arms"]["public"]}
        different_counts += int(len(clock_mask) != len(public_mask))
        current = clock_costs.copy()
        current[0] = row["public_first"]
        check(row["arms"]["public"] == encoded_grants(planner, frame, served_public, current),
              f"Public action at recorded price {label}")
        if pair["family"] == "poisson":
            check(current == clock_costs and row["arms"]["public"] == row["arms"]["clock"],
                  f"Poisson negative control {label}")
        served_public += len(row["arms"]["public"])
        served_clock += len(row["arms"]["clock"])
    return different_counts


def verify(directory):
    regdir = directory if (directory/"registration.json").exists() else DIRECTORY
    reg = read_json(regdir/"registration.json")
    verify_file(regdir/"PROTOCOL.md", reg["protocol_sha256"])
    run = read_json(directory/"run.json")
    check(reg["registered_at_utc"] <= run["started_utc"] <= run["finished_utc"],
          "Protocol must precede evaluation")
    for name, digest in run["inputs"].items():
        verify_file(ROOT/name, digest)
    for name, digest in run["results"].items():
        verify_file(directory/name, digest)
    old_run = read_json(OLD/"run.json")
    verify_file(OLD/"messages.jsonl.gz", old_run["outputs"]["messages.jsonl.gz"])
    verify_file(OLD/"calibration.json", old_run["calibration_sha256"])
    jobs = {m.mid: m for m in periodic_calendar()}
    table = read_json(OLD/"calibration.json")
    profiles = {}
    for family in ("beta", "poisson"):
        profile = make_clock_profile(table, family, HORIZON)
        profiles[family] = profile, BudgetPlanner(jobs.values(), HORIZON, profile.costs), PublicWaitModel(table, family)
    entries = read_json(directory/"pairs.json")
    pairs = {p["source_seed"]: p for p in entries}
    check(len(entries) == len(PAIRS) and set(pairs) == set(PAIRS), "Seed roster")
    totals, seen = Counter(), set()
    for (seed, records), (old, reference), (frame_seed, frame_rows) in zip(
            grouped_rows(directory, "messages.jsonl.gz"), grouped_rows(OLD, "messages.jsonl.gz"),
            grouped_rows(directory, "frames.jsonl.gz"), strict=True):
        check(seed == old == frame_seed and seed not in seen, "Unpaired traces")
        seen.add(seed)
        pair = pairs[seed]
        check(PAIRS[seed] == (pair["family"], pair["radio_seed"]) and set(pair["arms"]) == ARMS,
              f"Unregistered workload {seed}")
        messages, outcomes = read_source(pair, records, reference, jobs)
        frames = list(frame_rows)
        check(len(frames) == HORIZON, f"Incomplete drain {seed}")
        radio_events = decode_events(messages, pair["radio_seed"])
        different_counts = verify_frames(pair, frames, profiles, radio_events)
        good = {}
        for arm, info in pair["arms"].items():
            good[arm], misses = verify_arm(seed, pair["radio_seed"], arm, info, messages, outcomes,
                                           frames, radio_events, jobs)
            totals["periodic_misses"] += misses
        contrast = pair["contrast"]
        for field, expected in (("rescued", good["public"]-good["clock"]),
                                ("displaced", good["clock"]-good["public"])):
            check(len(contrast[field]) == len(expected) and set(contrast[field]) == expected,
                  f"Per-event {field} ledger {seed}")
        check(contrast["net"] == len(good["public"])-len(good["clock"]), f"Overall net {seed}")
        if pair["family"] == "beta":
            totals.update(beta_net=contrast["net"], beta_positive_seeds=int(contrast["net"] > 0),
                          beta_seeds_changed_group_count=int(different_counts > 0),
                          beta_frames_changed_group_count=different_counts)
        totals.update(seed_pairs=1, compared_arms=2, events=len(radio_events),
                      frames=HORIZON, periodic_updates_per_policy=len(jobs))
    check(seen == set(PAIRS), "Missing seed pair")
    return dict(totals)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DIRECTORY)
    print(json.dumps(verify(parser.parse_args().output)))
