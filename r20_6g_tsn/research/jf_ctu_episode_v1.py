"""Paired continuous scheduling of protected periodic jobs and anonymous access groups."""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import asdict
from math import log10

from . import jf_industrial_mixed_access_v1 as air
from .jf_crossframe_evaluation_v1 import _coverage_margin
from .jf_ctu_radio_v1 import run_event_groups
from .jf_industrial_mixed_flow_v1 import cqf_settle
from .jf_periodic_public_packing_v1 import GROUP_CAPACITY


def _record(msg, frame, slot, rb, signature, reason, ingress, feedback, margin_db=None):
    return dict(kind=msg.kind, ue=msg.ue, generated_ns=msg.generated_ns, deadline_ns=msg.deadline_ns,
                tx_frame=frame, slot=slot, rb=rb, signature=signature, radio_reason=reason,
                gateway_ns=ingress, feedback_ns=feedback, coverage_margin_db=margin_db,
                completion_ns=None, timely=False, reason=reason)


def _serialize(observations):
    return [asdict(o) if o is not None else None for o in observations]


def run_arm(source, radio, planner, profile, policy, arm, fixed_calendar):
    """Return per-message outcomes, resource costs and the chronological public trace.

    The physical simulation reads the source for the current committed frame only.
    Policy inputs contain the public periodic schedule and the previous causal
    anonymous observations. Closed positions are always missing observations.
    """
    if arm not in ('fixed', 'debt', 'clock_ctu', 'joint'):
        raise ValueError('unknown registered control arm')
    messages = {m.mid: m for m in source}
    if len(messages) != len(source):
        raise ValueError('duplicate source identity')
    events = defaultdict(list)
    for m in source:
        if m.kind == 'event':
            f, _ = air.access_frame_slot(m.ready_ns)
            events[f].append(m)
        elif m.kind != 'periodic':
            raise ValueError('unknown source class')

    costs, outcomes, frames = Counter(), {}, []
    served = 0
    previous = (None,) * air.DATA_SLOTS
    for frame, fixed in enumerate(fixed_calendar):
        freeze = (frame - 1) * air.FRAME_NS + air.FREEZE_OFFSET_NS
        if any(o.visible_ns >= freeze for o in previous if o is not None):
            raise ValueError('consumed feedback before release')
        # Old clock/debt signal expects observations collected with 4 signatures
        # per physical RB. Other widths remain available to the CTU estimator.
        public_decodes = {o.slot: o.decoded for o in previous if o is not None and
                          o.opened == air.RBS * air.SIGNATURES_PER_TILE}
        before = served
        if arm == 'fixed':
            grants = fixed
            served += len(grants)
        else:
            prices = profile.current_costs(frame, public_decodes)
            grants, served = planner.choose_frame(frame, served, prices)
        if served != before + len(grants):
            raise ValueError('periodic commitment count mismatch')
        closed = Counter(t // air.RBS for t in grants)
        if any(t not in range(air.DATA_SLOTS * air.RBS) for t in grants) or any(
                n > GROUP_CAPACITY for n in closed.values()):
            raise ValueError('invalid protected group')
        opened = tuple(s for s in range(air.DATA_SLOTS) if s not in closed)
        transfer, audit = None, {}
        if arm in ('clock_ctu', 'joint'):
            ctu_history = previous if arm == 'joint' else (None,) * air.DATA_SLOTS
            transfer, audit = policy.choose_transfer(frame, opened, ctu_history)
        if transfer is not None:
            donor, receiver = transfer
            if donor == receiver or donor not in opened or receiver not in opened:
                raise ValueError('signature transfer uses a protected or invalid group')
        attempts, observed, occupied = run_event_groups(frame, events.pop(frame, ()), opened, transfer, radio)
        visible = frame * air.FRAME_NS + air.OBSERVATION_OFFSET_NS
        for s, obs in enumerate(observed):
            width = air.SIGNATURES_PER_TILE
            if transfer is not None:
                width += int(s == receiver) - int(s == donor)
            if s not in opened:
                if obs is not None:
                    raise ValueError('protected group exposed')
            elif (obs is None or obs.slot != s or obs.visible_ns != visible or
                  obs.opened != air.RBS * width or obs.idle + obs.singleton + obs.collision != obs.opened):
                raise ValueError('invalid aggregate observation')
        if len(observed) != air.DATA_SLOTS:
            raise ValueError('incorrect number of observed groups')
        for a in attempts:
            if a.mid in outcomes:
                raise ValueError('repeated event attempt')
            outcomes[a.mid] = _record(messages[a.mid], frame, a.slot, a.rb, a.signature, a.reason,
                                      a.ready_ns, a.feedback_ns)
        for tile, mid in grants.items():
            msg = messages[mid]
            slot, rb = divmod(tile, air.RBS)
            if mid in outcomes or msg.kind != 'periodic' or msg.ready_ns > frame * air.FRAME_NS + slot * air.SLOT_NS:
                raise ValueError('premature, duplicated or invalid periodic service')
            margin = _coverage_margin(radio, msg.ue, frame, tile)
            success = margin >= 1.0
            ingress = air.gateway_ingress_ns(frame, tile) if success else None
            outcomes[mid] = _record(msg, frame, slot, rb, None, 'decoded' if success else 'sinr',
                                    ingress, visible, 10 * log10(margin))

        gf_ctus = sum(o.opened for o in observed if o is not None)
        if gf_ctus != len(opened) * air.RBS * air.SIGNATURES_PER_TILE:
            raise ValueError('frame CTU budget changed')
        blocked = sum(a.reason == 'pool_closed' for a in attempts)
        costs.update(dict(data_rb_slots=air.DATA_SLOTS * air.RBS, periodic_first=len(grants),
                          periodic_retries=0, directed_grants=len(grants), directed_result_entries=len(grants),
                          muted_rb_slots=len(closed) * air.RBS - len(grants), protected_groups=len(closed),
                          gf_open_rb_slots=len(opened) * air.RBS, gf_ctus=gf_ctus, extra_replicas=0,
                          gf_attempts=len(attempts) - blocked, gf_blocked=blocked,
                          gf_occupied_rb_slots=occupied, occupied_rb_slots=occupied + len(grants),
                          signaling_slots=3, guard_slots=1, group_summary_reports=1, frame_configurations=1,
                          control_menu_bits=4, transfer_frames=int(transfer is not None)))
        frames.append(dict(frame=frame, freeze_ns=freeze, served_before=before,
                           grants=sorted(grants.items()), open_slots=opened, transfer=transfer,
                           previous_open_decodes=public_decodes, previous_observations=_serialize(previous),
                           observations=_serialize(observed), policy_audit=audit))
        previous = tuple(observed)
    if events or outcomes.keys() != messages.keys():
        raise ValueError('source not fully settled by the end of the registered horizon')
    receipts = cqf_settle((messages[mid], row['gateway_ns']) for mid, row in outcomes.items()
                          if row['gateway_ns'] is not None)
    for mid, receipt in receipts.items():
        outcomes[mid].update(completion_ns=receipt.completion_ns, timely=receipt.on_time, reason=receipt.reason)
    return outcomes, dict(costs), frames
