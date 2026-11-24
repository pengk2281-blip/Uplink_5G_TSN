"""Private settlement for an adjacent-slot blind repetition on the existing radio."""
from collections import defaultdict

from r20_6g_tsn.research import jf_industrial_mixed_access_v1 as air
from r20_6g_tsn.research.jf_ctu_radio_v1 import _settle_rb, run_event_groups
from r20_6g_tsn.research.jf_industrial_mixed_flow_v1 import cqf_settle


def frame_options(frame, events, radio):
    """Compute fresh attempts by slot and whole-group copies by destination slot.

    These private alternatives never constitute scheduler observations. The caller
    executes a copy only when both adjacent slots are open and the first is fresh.
    """
    slots = range(air.DATA_SLOTS)
    attempts, _, _ = run_event_groups(frame, events, slots, None, radio)
    fresh = {slot: [] for slot in slots}
    for attempt in attempts:
        fresh[attempt.slot].append(attempt)

    copies = {}
    for destination in range(1, air.DATA_SLOTS):
        by_rb = defaultdict(lambda: defaultdict(list))
        # Include decoded and collided first attempts; neither sender group
        # receives feedback before this adjacent physical slot.
        for first in fresh[destination - 1]:
            code = first.signature + air.SIGNATURES_PER_TILE
            by_rb[first.rb][code].append(first)
        copies[destination] = []
        for rb, choices in sorted(by_rb.items()):
            received, _, _, _ = _settle_rb(frame, destination, rb, choices, radio)
            copies[destination].extend(received)
    return fresh, copies


def settle(source, arrivals):
    """Settle one first decoded ingress per message, including periodic updates."""
    messages = {msg.mid: msg for msg in source}
    return cqf_settle((messages[mid], ingress) for mid, ingress in arrivals.items())
