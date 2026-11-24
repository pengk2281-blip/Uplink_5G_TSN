"""Paired cost of serving the frozen ten periodic flows on the JointFlow catalogue.

This successor uses the fixed, source-calendar-only first-grant trace. For the
conditional reliable-link arms only, every first periodic transmission is
treated as decoded. Costs are in the project's 40 B packet-service units.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass

from .jf_industrial_mixed_access_v1 import (
    DATA_SLOTS, FRAME_NS, FREEZE_OFFSET_NS, RBS, SLOT_NS,
    Attempt, DirectedGrant, access_frame_slot, gateway_ingress_ns, run_frame,
)
from .jf_industrial_mixed_flow_v1 import (
    FRAME_BYTES, WIRE_NS_PER_BIT, WIRE_OVERHEAD_BYTES, cqf_settle, earliest_completion_ns,
)

MODES = ("event_only", "fixed_old", "one_retry", "reliable_shared",
         "reliable_isolated", "isolated_old")
WIRE_NS = (FRAME_BYTES + WIRE_OVERHEAD_BYTES) * 8 * WIRE_NS_PER_BIT
SLOT_PACKET_LIMIT = 3


@dataclass
class CostResult:
    outcomes: dict
    costs: dict
    frames: list


def _assign_retries(messages, primary, pending, frame, freeze):
    """Admit only confirmed failures, keeping earlier first grants and CQF capacity."""
    occupied = {grant.tile for grant in primary}
    per_slot = defaultdict(list)
    for grant in primary:
        per_slot[grant.tile // RBS].append(messages[grant.mid])
    retries = []
    eligible = sorted((messages[mid] for mid, available in pending.items() if available < freeze),
                      key=lambda m: (m.deadline_ns, m.generated_ns, m.ue, m.mid))
    for msg in eligible:
        for tile in range(DATA_SLOTS * RBS):
            slot = tile // RBS
            previous = per_slot[slot]
            if tile in occupied or len(previous) == SLOT_PACKET_LIMIT:
                continue
            ingress = gateway_ingress_ns(frame, tile)
            last_extra = len(previous) * WIRE_NS
            if any(earliest_completion_ns(packet, ingress) + last_extra > packet.deadline_ns
                   for packet in [*previous, msg]):
                continue
            occupied.add(tile)
            previous.append(msg)
            retries.append(DirectedGrant(msg.mid, msg.ue, tile))
            break
    return retries


def simulate_cost(workload, radio_seed, calendar, mode):
    """Replay one registered source and return private outcome IDs plus causal cost traces.

    'calendar' is the original public fixed arm's contiguous frame trace, including drain.
    'event_only' keeps unserved periodic rows for paired ID accounting.
    """
    if mode not in MODES:
        raise ValueError(f"Unknown periodic protection policy {mode}")
    event_only = mode == "event_only"
    isolated = mode in ("isolated_old", "reliable_isolated")
    reliable = mode in ("reliable_shared", "reliable_isolated")
    messages = {msg.mid: msg for msg in workload}
    if len(messages) != len(workload):
        raise ValueError("Duplicate source IDs")
    at_frame = defaultdict(list)
    for msg in workload:
        if msg.kind == "event":
            frame, slot = access_frame_slot(msg.ready_ns)
            at_frame[frame].append((slot, msg))

    pending = {}
    history = defaultdict(list)
    packet_ingress = {}
    counts = Counter()
    frame_log = []
    for frame, entry in enumerate(calendar):
        if entry["frame"] != frame:
            raise ValueError("Incomplete or unordered fixed grant calendar")
        primary = []
        for tile, mid in entry["directed"]:
            msg = messages[mid]
            if msg.kind != "periodic" or msg.ready_ns > frame * FRAME_NS + tile // RBS * SLOT_NS:
                raise ValueError("Expected an eligible dedicated first transmission")
            if not event_only:
                if mid in history:
                    raise ValueError("Duplicated first grant in fixed calendar")
                primary.append(DirectedGrant(mid, msg.ue, tile))
        freeze = (frame - 1) * FRAME_NS + FREEZE_OFFSET_NS
        pending = {mid: visible for mid, visible in pending.items()
                   if messages[mid].deadline_ns >= earliest_completion_ns(messages[mid], gateway_ingress_ns(frame, 0))}
        retries = _assign_retries(messages, primary, pending, frame, freeze) if mode == "one_retry" else []
        retry_ids = {g.mid for g in retries}
        grants = primary + retries
        # In the isolated arms a group with a first grant is deliberately silent
        # on its unused RBs. Passing only the remaining groups to run_frame is
        # equivalent to masking these slots: SIC never spans two radio slots.
        protected_slots = {g.tile // RBS for g in grants} if isolated else set()
        muted = len(protected_slots) * RBS - len(grants) if isolated else 0
        senders = []
        blocked = []
        for slot, msg in at_frame.get(frame, ()):
            if slot in protected_slots:
                blocked.append(Attempt(msg.mid, msg.ue, "event", slot, None, None,
                                       False, "pool_closed", None, None))
            else:
                senders.append(msg)
        actual = run_frame(frame, senders, grants, radio_seed)
        for a in (*actual.attempts, *blocked):
            tile = a.slot * RBS + a.rb if a.rb is not None else None
            forced = reliable and a.kind == "periodic"
            ok = a.success or forced
            reason = "decoded" if ok else a.reason
            msg = messages[a.mid]
            data = (frame, tile, reason, a.feedback_ns)
            if a.mid in retry_ids:
                if len(history[a.mid]) != 1 or pending.pop(a.mid) >= freeze:
                    raise RuntimeError("Duplicate retry or unavailable feedback")
            elif a.mid in history:
                raise RuntimeError("Repeated first attempt")
            history[a.mid].append(data)
            if ok:
                if a.mid in packet_ingress:
                    raise RuntimeError("Duplicate delivery to CQF")
                packet_ingress[a.mid] = gateway_ingress_ns(frame, tile) if forced else a.ready_ns
            elif mode == "one_retry" and msg.kind == "periodic" and a.mid not in retry_ids:
                pending[a.mid] = a.feedback_ns

        frame_costs = dict(
            data_rb_slots=DATA_SLOTS * RBS, periodic_first=len(primary), periodic_retries=len(retries),
            muted_rb_slots=muted, gf_open_rb_slots=actual.costs["open_gf_rb_slots"] - muted,
            gf_attempts=actual.costs["gf_attempts"], gf_blocked=len(blocked) + actual.costs["closed_pool_events"],
            gf_occupied_rb_slots=actual.costs["gf_occupied_rb_slots"],
            occupied_rb_slots=actual.costs["occupied_rb_slots"],
            directed_result_entries=len(grants), directed_grants=len(grants),
            signaling_slots=actual.costs["signaling_slots"], guard_slots=actual.costs["guard_slots"],
            frame_configurations=1, group_summary_reports=1,
        )
        if sum(frame_costs[k] for k in ("periodic_first", "periodic_retries", "muted_rb_slots",
                                         "gf_open_rb_slots")) != frame_costs["data_rb_slots"]:
            raise RuntimeError("Nonconserving resource map")
        counts.update(frame_costs)
        frame_log.append({"frame": frame, "freeze_ns": freeze, "costs": frame_costs,
                          "retry_grants": [(g.tile, g.mid, history[g.mid][0][3]) for g in retries],
                          "muted_slots": sorted(protected_slots)})

    receipts = cqf_settle((messages[mid], tick) for mid, tick in packet_ingress.items())
    outcomes = {}
    for msg in workload:
        attempts = history.get(msg.mid, ())
        last = attempts[-1] if attempts else (None, None, "unserved", None)
        if msg.kind == "event" and not attempts:
            raise ValueError("Event source extends beyond archived drain")
        if msg.kind == "periodic" and not event_only and not attempts:
            raise ValueError("Fixed calendar omitted a periodic packet")
        receipt = receipts.get(msg.mid)
        outcomes[msg.mid] = dict(kind=msg.kind, ue=msg.ue, generated_ns=msg.generated_ns,
                                 deadline_ns=msg.deadline_ns,
                                 timely=bool(receipt and receipt.on_time),
                                 reason=receipt.reason if receipt else last[2],
                                 first_radio=attempts[0][2] if attempts else "unserved",
                                 retry_radio=attempts[1][2] if len(attempts) > 1 else None,
                                 attempt_count=sum(a[1] is not None for a in attempts),
                                 gateway_ns=packet_ingress.get(msg.mid),
                                 completion_ns=receipt.completion_ns if receipt else None,
                                 tx_frame=last[0], tx_tile=last[1])
    return CostResult(outcomes, dict(counts), frame_log)
