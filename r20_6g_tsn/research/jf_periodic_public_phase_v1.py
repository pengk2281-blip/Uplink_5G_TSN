"""Rephase the public periodic batches without changing each frame's reservations.

In the complete-group isolation arm, an open group has precisely the same
event senders, PHY decoding results and CQF cycle as in the event-only arm.
A closed one has no event sends. This identity permits reconstructing observed
public counts on open groups as well as evaluating the exact (private) upper
bound on event delivery for this restricted per-frame action.
"""

from collections import Counter
from itertools import permutations

from .jf_industrial_mixed_access_v1 import (
    DATA_SLOTS, FRAME_NS, FREEZE_OFFSET_NS, OBSERVATION_OFFSET_NS, RBS, SLOT_NS, gateway_ingress_ns,
)
from .jf_industrial_mixed_flow_v1 import (
    FRAME_BYTES, WIRE_NS_PER_BIT, WIRE_OVERHEAD_BYTES, earliest_completion_ns,
)


def _legal_masks(frame, base, jobs):
    """Return one valid arrangement for each distinct set of protected groups."""
    batches = {}
    for tile, mid in sorted(base.items()):
        batches.setdefault(tile // RBS, []).append((tile % RBS, jobs[mid]))
    original = tuple(batches)
    plans = {original: dict(base)}
    available = []
    wire_ns = (FRAME_BYTES + WIRE_OVERHEAD_BYTES) * 8 * WIRE_NS_PER_BIT
    for batch in batches.values():
        last_extra = (len(batch) - 1) * wire_ns
        available.append({
            slot for slot in range(DATA_SLOTS)
            if all(m.ready_ns <= frame * FRAME_NS + slot * SLOT_NS
                   and earliest_completion_ns(m, gateway_ingress_ns(frame, slot * RBS))
                   + last_extra <= m.deadline_ns for _, m in batch)
        })
    if any(slot not in allowed for slot, allowed in zip(original, available)):
        raise ValueError("base calendar contains a phase outside the public timely window")
    for offsets in permutations(range(DATA_SLOTS), len(batches)):
        mask = tuple(sorted(offsets))
        if mask in plans or any(s not in allowed for s, allowed in zip(offsets, available)):
            continue
        plans[mask] = {s * RBS + rb: m.mid for s, batch in zip(offsets, batches.values())
                       for rb, m in batch}
    return original, plans


def _best_mask(plans, original, signal):
    return min(plans, key=lambda mask: (
        sum(signal[s] for s in mask), mask != original, mask))


def _history_choice(plans, original, last_decodes):
    """Only this function chooses the deployable alternative (no true outcomes)."""
    if any(n is None for n in last_decodes):
        return original
    return _best_mask(plans, original, last_decodes)


def phase_calendars(workload, base_calendar, event_only_outcomes):
    jobs = {m.mid: m for m in workload if m.kind == "periodic"}
    length = len(base_calendar)
    decodes = [[0] * DATA_SLOTS for _ in range(length)]
    punctual = [[0] * DATA_SLOTS for _ in range(length)]
    for row in event_only_outcomes.values():
        if row["kind"] != "event":
            continue
        f, tile = row["tx_frame"], row["tx_tile"]
        if f is None or tile is None:
            raise ValueError("an event-only reference must leave every group open")
        decodes[f][tile // RBS] += row["gateway_ns"] is not None
        punctual[f][tile // RBS] += row["timely"]

    history, oracle, trace = [], [], []
    counts = Counter(dict.fromkeys((
        "flexible_frames", "observed_flexible_frames", "changed_history_frames",
        "changed_oracle_frames", "oracle_gain_frames", "history_gain_frames",
        "history_loss_frames", "static_loss", "history_loss", "oracle_loss"), 0))
    latest = [None] * DATA_SLOTS
    stamps = [None] * DATA_SLOTS
    last_protected = ()
    if OBSERVATION_OFFSET_NS >= FREEZE_OFFSET_NS:
        raise ValueError("frozen public group results must arrive before next configuration")
    for f, base in enumerate(base_calendar):
        if f:
            # Previous observations mature in its frame, before the next decision.
            for slot in range(DATA_SLOTS):
                if slot not in last_protected:
                    latest[slot] = decodes[f-1][slot]
                    stamps[slot] = f-1
        original, plans = _legal_masks(f, base, jobs)
        chosen = _history_choice(plans, original, latest)
        history.append(plans[chosen])
        last_protected = chosen

        # CURRENT true timely counts are private and restricted to this comparator.
        best = _best_mask(plans, original, punctual[f])
        oracle.append(plans[best])
        static_loss, history_loss, oracle_loss = (
            sum(punctual[f][s] for s in mask) for mask in (original, chosen, best))
        counts.update(flexible_frames=len(plans) > 1,
                      observed_flexible_frames=len(plans) > 1 and None not in latest,
                      changed_history_frames=chosen != original, changed_oracle_frames=best != original,
                      oracle_gain_frames=oracle_loss < static_loss,
                      history_gain_frames=history_loss < static_loss,
                      history_loss_frames=history_loss > static_loss,
                      static_loss=static_loss, history_loss=history_loss, oracle_loss=oracle_loss)
        trace.append(dict(frame=f, legal_mask_count=len(plans), static_mask=original,
                          history_mask=chosen, oracle_mask=best, previous_open_decodes=latest.copy(),
                          observation_frame=stamps.copy(), predicted_change=chosen != original,
                          oracle_gain=static_loss-oracle_loss, static_loss=static_loss,
                          history_loss=history_loss, oracle_loss=oracle_loss))
    return history, oracle, {"frames": trace, "counts": dict(counts)}
