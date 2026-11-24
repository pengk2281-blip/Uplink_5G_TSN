"""One-shot event access with a conserved per-RB signature catalogue.

Slot assignment, RB choice, received power and SIC use the existing industrial
model. A transfer moves one label on each RB from one open slot to another.
"""
from collections import defaultdict
from operator import index

from . import jf_industrial_mixed_access_v1 as air


def signature_layout(open_slots, transfer):
    """Return the usable signature IDs per RB for each physical slot."""
    slots = {index(s) for s in open_slots}
    if not slots.issubset(range(air.DATA_SLOTS)):
        raise ValueError("Open group outside the physical frame")
    width = air.SIGNATURES_PER_TILE
    labels = [list(range(s * width, (s + 1) * width)) if s in slots else []
              for s in range(air.DATA_SLOTS)]
    if transfer is not None:
        donor, receiver = transfer
        if donor == receiver or donor not in slots or receiver not in slots:
            raise ValueError("A transfer needs two distinct open groups")
        labels[receiver].append(labels[donor].pop())
    return tuple(tuple(row) for row in labels)


def _choose(event, seed, frame, slot, labels):
    # The old access draw fixes the RB and the original four-way code choice.
    rb, code = air._contention_choice(event, seed, frame, slot, range(air.RBS))
    width = len(labels)
    baseline = air.SIGNATURES_PER_TILE
    key = f"ctu-share/{seed}/{event.ue}/{event.mid}/{frame}/{slot}/{rb}"
    if width < baseline and code not in labels:
        # Each retained code receives its original 1/4 plus 1/(4*3).
        code = labels[int(air._uniform(key + "/redraw") * width)]
    elif width > baseline and air._uniform(key + "/expand") < 1.0 / width:
        # With probability 4/5 keep the old uniform draw; otherwise take
        # the extra label. The random number doesn't depend on donor choice.
        code = labels[-1]
    return rb, code


def _settle_rb(frame, slot, rb, choices, radio_seed):
    singles, collisions, participants = [], [], []
    for code, group in sorted(choices.items()):
        powers = [(m.mid, air._received_power(radio_seed, m.ue, frame, slot, rb)) for m in group]
        collided = len(group) > 1
        if collided:
            collisions.append(dict(ctu_id=code, device_powers=powers))
        else:
            singles.append(dict(ctu_id=code, device_id=group[0].mid, received_power=powers[0][1]))
        participants.extend((m, code, collided) for m in group)

    decoded_ids, _ = air._SIC.decode_rb_level(rb, singles, collisions)
    decoded = set(decoded_ids)
    visible = frame * air.FRAME_NS + air.OBSERVATION_OFFSET_NS
    ingress = air.gateway_ingress_ns(frame, slot * air.RBS + rb)
    attempts = []
    for m, code, collided in participants:
        ok = m.mid in decoded
        reason = "decoded" if ok else "collision" if collided else "sinr"
        attempts.append(air.Attempt(m.mid, m.ue, "event", slot, rb, code, ok,
                                    reason, ingress if ok else None, visible))
    return attempts, len(singles), len(collisions), len(decoded)


def run_event_groups(frame, events, open_slots, transfer, radio_seed):
    """Evaluate event attempts after the common calendar and transfer are frozen.

    Private attempts go to endpoint accounting only. The other return values
    are four anonymous observations (None for protected slots) and the number
    of occupied *event* RB-times. Periodic transmissions are settled separately.
    """
    if frame < 0:
        raise ValueError("Negative frame")
    labels = signature_layout(open_slots, transfer)
    choices = [defaultdict(lambda: defaultdict(list)) for _ in labels]
    blocked = [[] for _ in labels]
    for event in events:
        f, slot = air.access_frame_slot(event.ready_ns)
        if f != frame or event.payload_bytes != 40:
            raise ValueError("Event outside its access frame or fixed-size service")
        if not labels[slot]:
            blocked[slot].append(air.Attempt(event.mid, event.ue, "event", slot,
                                             None, None, False, "pool_closed", None, None))
            continue
        rb, code = _choose(event, radio_seed, frame, slot, labels[slot])
        choices[slot][rb][code].append(event)

    visible = frame * air.FRAME_NS + air.OBSERVATION_OFFSET_NS
    attempts = []
    observations = []
    occupied = 0
    for slot, codes in enumerate(labels):
        if not codes:
            attempts.extend(blocked[slot])
            observations.append(None)
            continue
        singles = collisions = decoded = 0
        for rb, groups in sorted(choices[slot].items()):
            received, n_single, n_collision, n_decoded = _settle_rb(frame, slot, rb, groups, radio_seed)
            attempts.extend(received)
            singles += n_single
            collisions += n_collision
            decoded += n_decoded
            occupied += 1
        opened = len(codes) * air.RBS
        observations.append(air.GroupObservation(slot, opened, opened - singles - collisions,
                                                 singles, collisions, decoded, visible))
    return attempts, tuple(observations), occupied
