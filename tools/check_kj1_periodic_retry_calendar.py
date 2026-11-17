"""Audit the freeze_500 calendar against frozen rule traces, without issuing grants."""
from collections import Counter
import gzip
import json
from pathlib import Path

from r20_6g_tsn.research import kj1_industrial_mixed_v1 as air
from r20_6g_tsn.research.kj1_industrial_cross_batch_v1 import CLOCKS
from r20_6g_tsn.research.kj1_industrial_flow_profile_v1 import make_traffic


ARTIFACTS = Path(__file__).resolve().parents[1] / "r20_6g_tsn" / "artifacts"
CLOCK = next(clock for clock in CLOCKS if clock.name == "freeze_500")
PACKAGES = (
    ("kj1_industrial_autonomous_ppo_v1_20261114", range(4000, 4012)),
    ("kj1_industrial_aux_ppo_v1_20261114", range(5000, 5012)),
)


def audit(trace):
    states, events = make_traffic("control", trace["seed"])
    expected = {(m.ue, m.seq): m for m in states + events}
    seen = set()
    counts = Counter()
    for ue, seq, born, due, slot, decoded, finish, _, timely in trace["messages"]:
        key = (ue, seq)
        msg = expected[key]
        assert key not in seen and (born, due) == (msg.born, msg.due)
        seen.add(key)
        if not msg.periodic:
            counts["events"] += 1
            counts["timely_events"] += timely
            continue
        counts["states"] += 1
        counts["adjacent_pairs"] += seq > 0
        cycle = born * air.US // air.CYCLE
        offset = ue % 6 // 3
        assert slot == 2 * cycle + offset
        first = air.Grant(ue, slot, 0, 9, 0)
        assert decoded == first.interval[1] and timely and finish <= due * air.US

        # Counterfactual failure of this first attempt. Grant in the first
        # batch with its result strictly visible; ignore all resource rivals,
        # queueing, HARQ restrictions and expiry for this optimistic bound.
        ready = first.interval[1] + CLOCK.notify_us * air.US
        first_cutoff = air.CONTROL - CLOCK.freeze_us * air.US
        decision_cycle = (ready - first_cutoff) // air.CYCLE + 1
        retry = air.Grant(ue, 2 * decision_cycle, 0, 9, 0)
        start, end = retry.interval
        earliest_exit = air.wire_finish(end + air.SLOT, periodic=True)
        assert start > due * air.US
        counts["too_late"] += earliest_exit > due * air.US
        age = (earliest_exit - born * air.US) / 1_000_000
        counts[f"U{offset}_earliest_exit_age_{age:.5f}_ms"] += 1
    assert seen == set(expected)
    assert counts["timely_events"] == trace["metrics"]["timely"]
    assert counts["too_late"] == counts["states"]
    return counts


def main():
    for package, seeds in PACKAGES:
        totals = Counter()
        seen = set()
        with gzip.open(ARTIFACTS / package / "heldout_traces.jsonl.gz", "rt", encoding="utf8") as stream:
            for line in stream:
                trace = json.loads(line)
                if trace["arm"] != "rule":
                    continue
                seed = trace["seed"]
                assert seed in seeds and seed not in seen
                seen.add(seed)
                totals.update(audit(trace))
        assert seen == set(seeds)
        print(package, json.dumps(totals, sort_keys=True))


if __name__ == "__main__":
    main()
