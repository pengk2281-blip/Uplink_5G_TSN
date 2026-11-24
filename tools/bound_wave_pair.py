"""Necessary same-prefix grant counts for both synchronous vibration waveforms.

Uses archived eligibility masks, the original application source and the
registered MCS clock. A successful capacity check alone is not a schedule.
"""
import csv
import gzip
import json
from collections import defaultdict

import numpy as np

from tools import compare_vibration_service as local


ARTIFACTS = local.OUT.parent
GLOBAL = ARTIFACTS / "vibration_global_v1"
INPUT = ARTIFACTS / "vehicle_workcell_infeed_overlap_v1/inputs"
BATCH = 5_000_000
SLOT = 500_000
ENDPOINT_BUDGET = 100_000_000
EARLY_START = 4_000_000
PRESS_PREFIX = 101_904
WAVE_IP = 25_476
TARGETS = (0, 1, 9, 10, 11, 12, 13)


def _minimum_grants(work, capacity):
    return (work + capacity - 1) // capacity


def _eligibility(seed):
    decisions = defaultdict(list)
    path = GLOBAL / f"choices_{seed}_global_feedback.csv.gz"
    with gzip.open(path, "rt", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if int(row["order"]) == 0:
                decisions[int(row["release_ns"])].append((int(row["cut_ns"]), int(row["mask"])))
    return decisions


def pair_bounds():
    """Return one auditable, JSON-serializable necessary bound per (seed, second)."""
    meta = json.loads((INPUT/"source_meta.json").read_text(encoding="utf-8"))
    flow = meta["flows"]
    src = np.memmap(INPUT/"source.bin", mode="r", dtype=[("id","<i8"),("birth","<i8"),("flow","<u4")])
    births = src["birth"]
    capacities = {m: max(0, local.base.prior.previous.width.net_capacity(106,m)-5) for m in range(29)}
    mask_targets = sum(1 << gw for gw in TARGETS)
    archive = []
    for seed in (1811, 1812):
        grants = _eligibility(seed)
        mcs = np.memmap(local.RADIO/f"{seed}.bin", mode="r", dtype="u1").reshape(-1,17)
        for second in range(60, 1200, 60):
            born = second * local.SECOND
            due = born + ENDPOINT_BUDGET
            # Missing journal entries mean no grant to anyone; the legal
            # allocator dispatches whenever a positive request exists.
            masks = dict(grants[born])
            first = next(cut for cut,mask in grants[born] if mask & mask_targets)
            assert first == born+2*BATCH
            assert masks[first] & mask_targets == mask_targets
            assert all(not (masks.get(cut,0) & mask_targets) for cut in range(born,first,BATCH))
            # Each PDU needs positive egress serialization after port_ready,
            # even for an original message with an inclusive endpoint deadline.
            positions = [(cut,pos) for cut in range(first,due,BATCH) for pos in (0,1)
                         if cut + EARLY_START + pos*SLOT + 2*SLOT < due]
            assert len(positions)==34 and positions[-1][0]==born+90_000_000
            messages = src[np.searchsorted(births,born):np.searchsorted(births,due)]
            cars, presses = {}, {}
            for msg in messages:
                spec = flow[int(msg["flow"])]
                gw, kind = spec["gateway"], spec["kind"]
                # Validate exact production clocks, IDs and mandatory payloads;
                # these records contain no intervening new private short work.
                assert int(msg["birth"])==born
                if kind=="AGVStatusReport":
                    assert spec["deadline_ns"]==ENDPOINT_BUDGET and gw not in cars
                    cars[gw] = int(msg["id"])
                else:
                    assert kind=="PressStatistics" and spec["ip_B"]==PRESS_PREFIX and gw not in presses
                    presses[gw] = int(msg["id"])
            assert sorted(cars)==list(TARGETS[2:]) and sorted(presses)==list(range(9))

            work = PRESS_PREFIX+WAVE_IP
            frozen_caps = []
            for gw in (0,1):
                # Best full-width grant during the actual feasible window.
                rates = {capacities[int(mcs[cut//BATCH,gw])] for cut,pos in positions}
                assert len(rates)==1  # registered 100-ms hold with two-batch publication shift
                frozen_caps.append(rates.pop())
            needs = [_minimum_grants(work,cap) for cap in frozen_caps]
            # No target was eligible at +0/+5. All older transmissions have
            # published any BSR by +5. No transmission to a target during
            # those first two cuts can create another BSR, so +10 is bare SR.
            # Issuing cancels the bare SR; the next cut sees only older
            # serials, and neither its data BSR nor new SR is strictly earlier.
            # Thus +10/+15 together can supply at most one grant per monitor.
            raw_ceiling = len(positions)-2
            protected_ceiling = len(positions)-len(cars)
            both_cost = sum(needs)
            # Bounds from a fixed common prefix. +10 is also a causal signal:
            # these sampled public MCS values stay valid until every useful
            # cut under the specified holding law. +0 has the previous block.
            mcs_zero = [int(mcs[born//BATCH,gw]) for gw in (0,1)]
            mcs_first = [int(mcs[first//BATCH,gw]) for gw in (0,1)]
            assert [capacities[m] for m in mcs_first]==frozen_caps
            archive.append({
                "seed":seed, "second":second, "first_positive_cut_ms":(first-born)//1_000_000,
                "prefix_masks_release_and_5ms":[masks.get(born,0),masks.get(born+BATCH,0)],
                "mask_at_first_target_cut":masks[first], "latest_useful_cut_ms":90,
                "total_grants_target_window_optimistic":len(positions),
                "max_combined_monitor_grants_relax_others":raw_ceiling,
                "max_combined_monitor_grants_preserve_five_cars":min(raw_ceiling,protected_ceiling),
                "monitor_minimum_prefix_and_wave_IP_B_each":work, "mcs_at_release":mcs_zero,
                "public_mcs_at_first_cut":mcs_first, "full_width_net_IP_B":frozen_caps,
                "stale_rate_estimate_min_grants":[_minimum_grants(work,capacities[m]) for m in mcs_zero],
                "first_cut_and_hindsight_min_grants":needs,
                "paired_monitor_min_grants":both_cost, "mandatory_car_ids":cars,
                "synchronous_monitor_gateway_press_ids":{gw:presses[gw] for gw in (0,1)},
                "two_waves_physically_excluded":both_cost>raw_ceiling,
                "two_with_all_original_excluded":both_cost>min(raw_ceiling,protected_ceiling),
                "min_car_updates_lost_if_two":None if both_cost>raw_ceiling else
                                                max(0,both_cost+len(cars)-len(positions)),
            })
    return archive


if __name__=="__main__":
    print(json.dumps(pair_bounds(),indent=2))
