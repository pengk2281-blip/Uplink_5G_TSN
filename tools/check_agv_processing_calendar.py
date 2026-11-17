"""Deterministic preflight for the processing-cell uplink. All times are ns."""
from collections import Counter
import json
from dataclasses import dataclass

from r20_6g_tsn.artifacts.agv_status_harq_paired_v1_20261114 import service


OLD = service.PARENT
D0 = service.SLOT  # distance between two scheduling opportunities (5 physical slots)
PHYSICAL_SLOT = 125_000
PUSCH_OFFSET = 4 * PHYSICAL_SLOT
FORWARD = service.PUBLISH
FAST_PERIOD = 5_000_000
FAST_DUE = 2_500_000
ORD_PERIOD = OLD["PERIOD"]
ORD_BYTES = 42


@dataclass(frozen=True)
class Frame:
    ue: str
    flow: int  # zero is coordination; 1..10 are telemetry
    born: int
    payload: int

    @property
    def deadline(self):
        return self.born + (FAST_DUE if self.flow == 0 else ORD_PERIOD)


def pack(ue, born, fast_bytes, waiting):
    frames = [Frame(ue, 0, born, fast_bytes)]
    # Same framing as the original 42-byte sample: 50 B to MAC frame, 16 B to TB.
    remaining = OLD["TB"] - fast_bytes - 66
    count = min(len(waiting), remaining // (ORD_BYTES + 66))
    frames.extend(waiting[:count])
    del waiting[:count]
    return frames


def finish(ready, free, payload, gated):
    tx = (payload + 58) * 80  # including preamble, 100 Mbit/s
    start = max(ready, free)
    if gated:
        cycle = max(0, (start - OLD["OPEN"]) // OLD["GATE_CYCLE"])
        opening = OLD["OPEN"] + cycle * OLD["GATE_CYCLE"]
        start = max(start, opening)
        if start + tx + OLD["GAP"] > opening + OLD["WIDTH"]:
            start = opening + OLD["GATE_CYCLE"]
    end = start + tx
    if payload == ORD_BYTES:
        assert end == service.serve_frame(ready, free, gated)
    return end


def egress(successful, gated):
    """Queue every frame of every decoded TB, even if it ends up late."""
    free, ends = 0, {}
    for slot, frames in sorted(successful, key=lambda item: item[0]):
        ready = (slot + 1) * D0 + FORWARD
        for frame in frames:
            assert frame not in ends
            ends[frame] = finish(ready, free, frame.payload, gated)
            free = ends[frame] + OLD["GAP"]
    return ends


def pair_timings(k, payload, ordinary, gated, notification):
    # For fixed first usable D0 k, absolute arrival and egress times do not
    # depend on the exact release time. The deadline is compared separately.
    blocks = []
    for ue in ('A', 'B'):
        waiting = [Frame(ue, f, 0, ORD_BYTES) for f in range(1, ordinary + 1)]
        blocks.append(pack(ue, 0, payload, waiting))
    a, b = blocks
    both = egress([(k, a), (k + 1, b)], gated)
    # The original PDU can only be reissued at a D0 strictly after publication.
    a_retry = ((k + 1) * D0 + notification) // D0 + 1
    b_retry = ((k + 2) * D0 + notification) // D0 + 1
    retry_a = egress([(k + 1, b), (a_retry, a)], gated)
    retry_b = egress([(k, a), (b_retry, b)], gated)
    return (both[a[0]], both[b[0]], max(retry_a[a[0]], retry_a[b[0]]),
            max(retry_b[a[0]], retry_b[b[0]]))


def phase_counts(payload, ordinary, gated=True, notification=service.PUBLISH, grant_lead=0):
    """Count integer-ns common phases. Lead is advance notice for predictable releases."""
    assert 0 <= grant_lead <= PUSCH_OFFSET < D0
    classes = Counter()
    retry = [0, 0]
    for k in range(FAST_PERIOD // D0 + 1):
        # The first usable grant is the earliest D0 whose cutoff + lead >= release.
        lo = max(0, (k - 1) * D0 + grant_lead + 1)
        stop = min(FAST_PERIOD, k * D0 + grant_lead + 1)
        if lo >= stop:
            continue
        ends = pair_timings(k, payload, ordinary, gated, notification)
        thresholds = [t - FAST_DUE for t in ends]
        cuts = sorted({lo, stop, *(t for t in thresholds if lo < t < stop)})
        for left, right in zip(cuts, cuts[1:]):
            ok = [t <= left + FAST_DUE for t in ends]
            assert ok == [t <= right - 1 + FAST_DUE for t in ends]
            classes[sum(ok[:2])] += right - left
            for u in range(2):
                retry[u] += (right - left) * ok[2 + u]
    assert sum(classes.values()) == FAST_PERIOD
    return {
        'phase_ns_by_timely_cars': [classes[n] for n in range(3)],
        'phase_ns_both_timely_if_first_or_second_car_needs_retry': retry,
    }


def schedule(phase, first_cars, payload, gated, grant_lead=0):
    assert 0 <= grant_lead <= PUSCH_OFFSET < D0
    waiting = {u: [] for u in ('A', 'B')}
    successful, generated = [], []
    for i, first in enumerate(first_cars):
        born = phase + i * FAST_PERIOD
        slot = (born - grant_lead + D0 - 1) // D0
        for j, ue in enumerate((first, 'B' if first == 'A' else 'A')):
            if i * FAST_PERIOD % ORD_PERIOD == 0:
                fresh = [Frame(ue, f, born, ORD_BYTES) for f in range(1, 11)]
                waiting[ue].extend(fresh)
                generated.extend(fresh)
            block = pack(ue, born, payload, waiting[ue])
            generated.append(block[0])
            successful.append((slot + j, block))
    assert not any(waiting.values())
    ends = egress(successful, gated)
    assert len(ends) == len(generated) and set(ends) == set(generated)
    status, ordinary = {}, {}
    for ue in ('A', 'B'):
        fast = sorted((f for f in generated if f.ue == ue and f.flow == 0), key=lambda f: f.born)
        status[ue] = [int(ends[f] <= f.deadline) for f in fast]
        slow = [f for f in generated if f.ue == ue and f.flow != 0]
        ordinary[ue] = [sum(ends[f] <= f.deadline for f in slow), len(slow)]
        assert all(ends[f] <= f.deadline for f in slow)
    grants = len(successful)
    return {
        'fast': status,
        'ordinary': ordinary,
        'violations': sum(not any(seq[i:i + 3]) for seq in status.values() for i in range(len(seq) - 2)),
        'fast_end_first_cycle': {f.ue: end for f, end in ends.items() if f.flow == 0 and f.born == phase},
        'max_ordinary_delay_ns': max(end - f.born for f, end in ends.items() if f.flow),
        'grants': grants,
        'dci_cce': 4 * grants,
        'pusch_prb_symbols': 720 * grants,
        'srs_prb_symbols': 120 * len(first_cars) * (FAST_PERIOD // D0),
    }


def main():
    assert D0 == 5 * PHYSICAL_SLOT
    assert FAST_PERIOD % D0 == FAST_PERIOD % OLD["GATE_CYCLE"] == 0
    assert ORD_PERIOD == 4 * FAST_PERIOD and OLD['UNIT'] == ORD_BYTES + 66
    assert finish(0, 0, ORD_BYTES, False) == OLD['FRAME']
    counts = {}
    for size in (40, 42, 250):
        counts[size] = {
            'fast_only': phase_counts(size, 0),
            'co_release': phase_counts(size, 10),
            'co_release_open': phase_counts(size, 10, gated=False),
            'co_release_preissued': phase_counts(size, 10, grant_lead=PUSCH_OFFSET),
            'notice_at_next_cutoff': phase_counts(size, 10, notification=D0),
        }
    examples = {}
    orders = ('AAAAAA', 'AABAAA', 'ABABAB')
    for phase in (0, PHYSICAL_SLOT):
        for order in orders:
            examples[f'{phase}/{order}'] = {
                'gated': schedule(phase, order, ORD_BYTES, True),
                'open': schedule(phase, order, ORD_BYTES, False),
            }
        examples[f'{phase}/preissued'] = schedule(phase, 'AAAAAA', ORD_BYTES, True, PUSCH_OFFSET)
    assert examples['125000/preissued']['fast_end_first_cycle'] == {'A': 1_188_050, 'B': 2_188_050}
    assert pair_timings(0, 42, 10, True, service.PUBLISH)[:3] == (1_188_050, 2_188_050, 3_188_050)
    assert pair_timings(0, 42, 10, False, service.PUBLISH)[2] == 2_383_000
    assert [examples[f'125000/{order}']['gated']['violations'] for order in orders] == [4, 1, 0]
    assert all(row['notice_at_next_cutoff']['phase_ns_both_timely_if_first_or_second_car_needs_retry'] == [0, 0]
               for row in counts.values())
    return dict(phase_counts=counts, examples=examples)


if __name__ == '__main__':
    print(json.dumps(main(), indent=2))
