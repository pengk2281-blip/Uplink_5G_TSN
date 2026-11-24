"""Precomputed public periodic calendar minimizing the count of isolated CQF groups.

The fixed ten streams have equally long relative deadlines. Sorting by release
also sorts their last legal groups; different samples of one UE have disjoint
radio windows. Any feasible isolated schedule can therefore exchange out-of-
order samples and transmit in release order without changing its active groups.
The prefix DP below tries every batch of one, two, or three consecutive samples.
It uses no channel outcome or event observations.
"""

from bisect import bisect_left, bisect_right

from .jf_industrial_mixed_access_v1 import DATA_SLOTS, FRAME_NS, RBS, SLOT_NS, gateway_ingress_ns
from .jf_industrial_mixed_flow_v1 import FRAME_BYTES, WIRE_NS_PER_BIT, WIRE_OVERHEAD_BYTES, earliest_completion_ns


GROUP_CAPACITY = 3


def packed_calendar(workload, horizon):
    """Return frame-indexed {physical tile: message ID} for the registered workload.

    Every scheduled periodic frame must be timely even as the last frame on
    its CQF gate. The assignment can be broadcast before the workload starts.
    In the successor each slot maps to a different CQF output cycle.
    """
    if horizon < 0:
        raise ValueError("negative frame horizon")
    jobs = sorted((m for m in workload if m.kind == "periodic"),
                  key=lambda m: (m.ready_ns, m.deadline_ns, m.ue, m.mid))
    calendar = [{} for _ in range(horizon)]
    if not jobs:
        return calendar
    if any(m.payload_bytes != FRAME_BYTES for m in jobs):
        raise ValueError("requires the fixed equal-size periodic service")
    slots = [(sf, slot) for sf in range(horizon) for slot in range(DATA_SLOTS)]
    starts = [sf * FRAME_NS + slot * SLOT_NS for sf, slot in slots]
    wire_ns = (FRAME_BYTES + WIRE_OVERHEAD_BYTES) * 8 * WIRE_NS_PER_BIT
    first_tail = [earliest_completion_ns(jobs[0], gateway_ingress_ns(sf, slot * RBS))
                  for sf, slot in slots]
    last_tail = [t + (GROUP_CAPACITY - 1) * wire_ns for t in first_tail]
    # These two windows coincide for the frozen interval/phases. Check explicitly
    # before claiming that the worst-case three-frame bound is also exact here.
    windows = []
    last_by_ue = {}
    for m in jobs:
        left = bisect_left(starts, m.ready_ns)
        right = bisect_right(last_tail, m.deadline_ns) - 1
        if (right < left or right != bisect_right(first_tail, m.deadline_ns) - 1 or
                (windows and windows[-1][1] > right) or last_by_ue.get(m.ue, -1) >= left):
            raise ValueError("the fixed agreeable, disjoint-per-UE timing assumption fails")
        windows.append((left, right))
        last_by_ue[m.ue] = right

    # At prefix i, enumerate legal last groups. Each state records the minimum
    # group count, predecessor group index, and number of jobs served last.
    prefixes = [{-1: (0, -1, 0)}]
    for i, (left, right) in enumerate(windows, start=1):
        states = {}
        for group in range(left, right + 1):
            for k in range(1, min(GROUP_CAPACITY, i) + 1):
                j = i - k
                if group > windows[j][1]:
                    break
                for prev, (count, _, _) in prefixes[j].items():
                    if prev < group:
                        candidate = (count + 1, prev, k)
                        if group not in states or candidate < states[group]:
                            states[group] = candidate
        if not states:
            raise ValueError(f"no timely periodic assignment through sample {i}")
        prefixes.append(states)

    i = len(jobs)
    group = min(prefixes[i], key=lambda g: (prefixes[i][g][0], g))
    while i:
        _, prev, k = prefixes[i][group]
        sf, slot = slots[group]
        for rb, m in enumerate(jobs[i-k:i]):
            calendar[sf][slot * RBS + rb] = m.mid
        i -= k
        group = prev
    return calendar
