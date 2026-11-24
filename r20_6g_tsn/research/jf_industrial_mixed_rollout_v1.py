"""Causal, packet-level replay of the JointFlow mixed industrial successor.

The controller receives calendar entries, its own past commitments and dated
receiver feedback. The hidden event source and the actual CQF completions never
enter its policy. One configuration is announced in the last signalling tick
of the preceding subframe. Frame zero uses the same lookahead during setup.
"""

from collections import Counter, defaultdict
from dataclasses import dataclass

from .jf_industrial_mixed_access_v1 import (
    DirectedGrant,
    RecoveryNotice,
    access_frame_slot,
    gateway_ingress_ns,
    run_frame,
)
from .jf_industrial_mixed_flow_v1 import Message, cqf_settle, earliest_completion_ns


FRAME_NS = 1_000_000
SLOT_NS = 125_000
RB_COUNT = 4
PERIODIC_PER_SLOT = 3  # The project's one-hop CQF batch limit.
FREEZE_LEAD_NS = 250_000
# All source packets are 40 B, charged b + 64 B on the project's 100 Mbps link.
SERIALIZATION_NS = (40 + 64) * 8 * 10
# Only kind and public fixed packet size enter the empty-port service bound.
EVENT_SERVICE = Message('', 'event', -1, 0, 0, 0, 40)


@dataclass
class EpisodeResult:
    outcomes: dict
    decisions: list
    summary: dict


def _reserve(jobs, first_frame, last_frame, limits, opportunities):
    """EDF over public releases and the finite no-exogenous-queue envelope."""
    remaining = list(jobs)
    assignments = {}
    for frame in range(first_frame, last_frame + 1):
        for slot in range(4):
            capacity = limits[slot] if frame == first_frame else PERIODIC_PER_SLOT
            start = frame * FRAME_NS + slot * SLOT_NS
            eligible = []
            for msg in remaining:
                if len(eligible) == capacity:
                    break
                if msg.ready_ns > start:
                    continue
                earliest = opportunities[(msg.mid, frame, slot)]
                if earliest + len(eligible) * SERIALIZATION_NS <= msg.deadline_ns:
                    eligible.append(msg)
            for rb, msg in enumerate(eligible):
                assignments[msg.mid] = (frame, slot * RB_COUNT + rb)
                remaining.remove(msg)
        if not remaining:
            break
    return assignments


def _frame_map(assignments, frame):
    return dict(sorted((tile, mid) for mid, (sf, tile) in assignments.items()
                       if sf == frame))


def _choose(jobs, frame, group_pressure, decide_lookahead):
    """Return the current same-prefix EDF and pressure-based alternatives."""
    if not jobs:
        return {}, {}, False, False
    last_frame = max(msg.deadline_ns for msg in jobs) // FRAME_NS
    if last_frame < frame:
        return {}, {}, False, False
    opportunities = {
        (msg.mid, sf, slot): earliest_completion_ns(
            msg, gateway_ingress_ns(sf, slot * RB_COUNT))
        for msg in jobs for sf in range(frame, last_frame + 1) for slot in range(4)
    }
    limits = [PERIODIC_PER_SLOT] * 4
    base = _reserve(jobs, frame, last_frame, limits, opportunities)
    current = _frame_map(base, frame)
    if not current:
        return current, current, False, False
    proposed = base
    any_shift = False
    next_frame_possible = False
    # First consider the most congested public group. A neutral trial also
    # counts shiftable positions in frames without an observed collision.
    for slot in sorted(range(4), key=lambda s: (-group_pressure[s], s)):
        while True:
            used = sum(sf == frame and tile // RB_COUNT == slot
                       for sf, tile in proposed.values())
            if not used:
                break
            trial_limits = limits.copy()
            trial_limits[slot] = used - 1
            trial = _reserve(jobs, frame, last_frame, trial_limits, opportunities)
            if not proposed.keys() <= trial.keys():
                break
            before = {mid for mid, (sf, _) in proposed.items() if sf == frame}
            after = {mid for mid, (sf, _) in trial.items() if sf == frame}
            any_shift = True
            next_frame_possible |= bool(before - after)
            if group_pressure[slot] <= 0 or not decide_lookahead:
                break
            proposed, limits = trial, trial_limits
    return current, _frame_map(proposed, frame), any_shift, next_frame_possible


def _public_status(msg, commit, freeze):
    if commit is None:
        return ('known_release' if msg.generated_ns >= freeze else 'waiting', None)
    if commit['feedback_ns'] >= freeze:
        return 'in_flight', None
    if commit['decoded']:
        return 'decoded_receiver_time_estimated', commit['estimated_ns']
    return 'failed_no_periodic_repeat', None


def _book_recoveries(frame, periodic_map, periodic_msgs, pending):
    """Keep all periodic positions. Give earliest expiring public notices the
    earliest free position that preserves the known same-cycle service bound.
    All remaining RBs stay available for anonymous event access.
    """
    grants = []
    used = set(periodic_map)
    cycle_deadlines = defaultdict(list)
    for tile, mid in periodic_map.items():
        msg = periodic_msgs[mid]
        slack = msg.deadline_ns - earliest_completion_ns(msg, gateway_ingress_ns(frame, tile))
        cycle_deadlines[tile // RB_COUNT].append(slack)
    for n in sorted(pending, key=lambda n: (n.deadline_upper_ns, n.visible_ns, n.mid)):
        for tile in range(16):
            margins = cycle_deadlines[tile // RB_COUNT]
            if tile in used or len(margins) >= PERIODIC_PER_SLOT:
                continue
            slack = n.deadline_upper_ns - earliest_completion_ns(
                EVENT_SERVICE, gateway_ingress_ns(frame, tile))
            if min([slack, *margins]) < len(margins) * SERIALIZATION_NS:
                continue
            used.add(tile)
            margins.append(slack)
            grants.append(DirectedGrant(n.mid, n.ue, tile, 'recovery'))
            break
    return grants


def run_episode(workload, radio_seed, policy, *, frames=1000, override_frame=None,
                recovery_notices=()):
    """Roll out one public policy. `override_frame` forces the same-prefix
    earliest reservation in exactly one frame of the lookahead policy.
    Optional synthetic, externally authenticated reports occupy at most one
    entry per subframe in its second signalling tick ([625, 750] us).
    The registered business sources supply none. For a fixture the evaluator
    validates each supplied report against that UE's previous on-air attempt
    before releasing it to the public scheduler; it never manufactures reports.
    """
    if policy not in ('fixed', 'lookahead'):
        raise ValueError('policy must be fixed or lookahead')
    if frames <= 0 or override_frame is not None and policy != 'lookahead':
        raise ValueError('invalid source length or forced action')
    messages = {msg.mid: msg for msg in workload}
    if len(messages) != len(workload):
        raise ValueError('message IDs must be unique')
    by_frame = defaultdict(list)
    calendar = defaultdict(list)
    for msg in workload:
        if msg.payload_bytes != 40 or not 0 <= msg.generated_ns < frames * FRAME_NS:
            raise ValueError('source packet outside the registered workload')
        if msg.kind == 'event':
            sf, _ = access_frame_slot(msg.ready_ns)
            by_frame[sf].append(msg)
        elif msg.kind == 'periodic':
            calendar[msg.generated_ns // FRAME_NS].append(msg)
        else:
            raise ValueError(f'unknown source kind {msg.kind}')

    attempts = {}
    commitments = {}
    rows = []
    delivered = []
    snapshots = []
    cost_sum = Counter()
    active = {}
    notices = sorted(recovery_notices, key=lambda n: n.visible_ns)
    notice_frames = set()
    for n in notices:
        sf, offset = divmod(n.visible_ns, FRAME_NS)
        if (not isinstance(n, RecoveryNotice) or sf < 0 or not 625_000 <= offset <= 750_000
                or sf in notice_frames):
            raise ValueError('fixture supports one named report per second signalling tick')
        notice_frames.add(sf)
    cursor = 0
    public_notices = {}
    retries = {}
    billed_attempts = defaultdict(list)
    delivered_ids = set()
    horizon = max((msg.deadline_ns for msg in workload), default=frames * FRAME_NS)
    if notices:
        # Include one post-service decision at which the terminal feedback is
        # visible. Late external reports are still counted and expire normally.
        last_report = notices[-1].visible_ns + FREEZE_LEAD_NS + 1
        horizon = max(horizon, last_report + FRAME_NS) + FRAME_NS
    for frame in range(max(frames, (horizon + FRAME_NS - 1) // FRAME_NS)):
        freeze = frame * FRAME_NS - FREEZE_LEAD_NS
        boundary = frame * FRAME_NS
        for msg in calendar.get(frame, ()):
            active[msg.mid] = msg
        active = {mid: msg for mid, msg in active.items() if msg.deadline_ns > boundary}
        # Only a registered periodic calendar is consulted beyond the decision.
        # This window covers every public release preceding the last deadline
        # of any currently schedulable job.
        unsettled = [m for m in active.values() if m.mid not in commitments]
        jobs = unsettled.copy()
        if unsettled:
            latest = max(m.deadline_ns for m in unsettled)
            for sf in range(frame + 1, (latest - 1) // FRAME_NS + 1):
                jobs.extend(calendar.get(sf, ()))
        jobs.sort(key=lambda m: (m.deadline_ns, m.generated_ns, m.ue, m.mid))

        latest_groups = next(
            (gs for gs in reversed(snapshots) if gs[0].visible_ns < freeze), ())
        pressure = ([g.collision / max(1, g.opened) for g in latest_groups]
                    if latest_groups else [0.0] * 4)
        earliest, preferred, can_shift, next_possible = _choose(
            jobs, frame, pressure, policy == 'lookahead')
        action = earliest if override_frame == frame else preferred
        chosen = [DirectedGrant(mid, active[mid].ue, tile, 'periodic')
                  for tile, mid in action.items()]
        pending = []
        changes = []
        if notices:
            # The fixture transport authenticates an explicitly named report.
            # The policy receives only the accepted public notice, never a
            # receiver-side catalogue of hidden failure IDs or true deadlines.
            while cursor < len(notices) and notices[cursor].visible_ns < freeze:
                n = notices[cursor]
                cursor += 1
                cost_sum['external_identity_report_entries'] += 1
                record = attempts.get(n.mid)
                prior = record[1] if record else None
                if n.mid in public_notices:
                    disposition = 'already_reported'
                elif (prior is None or prior.ue != n.ue or prior.kind != 'event'
                        or prior.feedback_ns is None or prior.feedback_ns > n.visible_ns):
                    disposition = 'unsubstantiated_first_attempt'
                elif prior.success:
                    disposition = 'already_decoded'
                else:
                    public_notices[n.mid] = n
                    disposition = 'accepted'
                changes.append((n.mid, disposition))
            floor = earliest_completion_ns(EVENT_SERVICE, gateway_ingress_ns(frame, 0))
            pending = [n for mid, n in public_notices.items()
                       if mid not in retries and n.deadline_upper_ns >= floor]
            base_grants = _book_recoveries(frame, earliest, active, pending)
            recovery_grants = _book_recoveries(frame, action, active, pending)
            chosen.extend(recovery_grants)
            earliest = dict(sorted((*earliest.items(), *((g.tile, g.mid) for g in base_grants))))
            action = dict(sorted((*action.items(), *((g.tile, g.mid) for g in recovery_grants))))
        public_periodic = [
            (m.mid, m.deadline_ns, *_public_status(m, commitments.get(m.mid), freeze))
            for m in sorted(active.values(), key=lambda m: (m.ue, m.generated_ns))
        ]
        public_groups = [(g.visible_ns, g.opened, g.idle, g.singleton, g.collision, g.decoded)
                         for g in latest_groups]
        rows.append(dict(
            frame=frame, freeze_ns=freeze, public_groups=public_groups,
            public_periodic=public_periodic, known_recoveries=len(pending),
            pressure_groups=[i for i, p in enumerate(pressure) if p > 0],
            static=list(earliest.items()), directed=list(action.items()),
            has_deferral=can_shift, has_next_frame_alternative=next_possible,
            observable_override=action != earliest,
        ))
        if notices:
            ledger = []
            for mid, n in public_notices.items():
                if mid in retries:
                    sent, grant_tile, ack = retries[mid]
                    status = ('in_flight' if ack.feedback_ns >= freeze else
                              'decoded' if ack.success else 'failed_no_more_retries')
                    reservation = (sent, grant_tile)
                else:
                    status = 'pending' if n.deadline_upper_ns >= floor else 'expired'
                    reservation = None
                ledger.append((mid, n.ue, n.visible_ns, n.deadline_upper_ns, status, reservation))
            rows[-1].update(recovery_ledger=ledger, notice_receipts=changes,
                            recovery_grants=[(g.tile, g.mid) for g in recovery_grants])

        # Hidden sources are given to the receiver only after the action freezes.
        arrivals = by_frame.get(frame, ())
        if notices:
            transmitters = {(g.ue, g.tile // RB_COUNT) for g in recovery_grants}
            if any((m.ue, access_frame_slot(m.ready_ns)[1]) in transmitters for m in arrivals):
                raise ValueError('fixture requires no simultaneous GF and named transmission by one UE')
        result = run_frame(frame, arrivals, chosen, radio_seed, pending)
        snapshots.append(result.stats)
        cost_sum.update(result.costs)
        for attempt in result.attempts:
            msg = messages[attempt.mid]
            if attempt.kind == 'recovery':
                if msg.mid not in attempts or msg.mid in retries:
                    raise ValueError('a recovery needs exactly one previous first transmission')
                retries[msg.mid] = (frame, attempt.slot * RB_COUNT + attempt.rb, attempt)
            elif msg.mid in attempts:
                raise ValueError(f'duplicate primary transmission record {msg.mid}')
            attempts[msg.mid] = (frame, attempt)
            if notices and msg.kind == 'event':
                billed_attempts[msg.mid].append((frame, attempt.kind, attempt.slot, attempt.rb,
                                                 attempt.reason, attempt.feedback_ns))
            if attempt.success and msg.mid not in delivered_ids:
                delivered.append((msg, attempt.ready_ns))
                delivered_ids.add(msg.mid)
            if attempt.kind == 'periodic':
                commitments[msg.mid] = dict(
                    feedback_ns=attempt.feedback_ns, decoded=attempt.success,
                    estimated_ns=(earliest_completion_ns(msg, attempt.ready_ns)
                                  if attempt.success else None),
                )

    receipts = cqf_settle(delivered)
    outcomes = {}
    by_flow = defaultdict(Counter)
    totals, timely, open_timely = Counter(), Counter(), Counter()
    for msg in workload:
        attempt_record = attempts.get(msg.mid)
        sf, attempt = attempt_record if attempt_record else (None, None)
        receipt = receipts.get(msg.mid)
        ok = bool(receipt and receipt.on_time)
        open_ok = bool(receipt and receipt.open_on_time)
        air = attempt.reason if attempt is not None else 'no_transmission'
        outcomes[msg.mid] = dict(
            kind=msg.kind, ue=msg.ue, generated_ns=msg.generated_ns,
            deadline_ns=msg.deadline_ns, wireless_status=air, tx_frame=sf,
            tx_tile=(attempt.slot * RB_COUNT + attempt.rb
                     if attempt is not None and attempt.rb is not None
                     and attempt.rb >= 0 else None),
            gateway_ns=attempt.ready_ns if attempt is not None else None,
            completion_ns=receipt.completion_ns if receipt else None, timely=ok,
            open_completion_ns=receipt.open_completion_ns if receipt else None,
            open_timely=open_ok, reason=receipt.reason if receipt else air,
        )
        if msg.mid in retries:
            outcomes[msg.mid]['attempt_history'] = billed_attempts[msg.mid]
        totals[msg.kind] += 1
        timely[msg.kind] += ok
        open_timely[msg.kind] += open_ok
        if msg.kind == 'periodic':
            by_flow[msg.ue].update(generated=1, timely=int(ok), open_timely=int(open_ok))
    summary = dict(
        totals=dict(totals), timely=dict(timely), open_timely=dict(open_timely),
        costs=dict(cost_sum), per_flow={k: dict(v) for k, v in sorted(by_flow.items())},
        frames=len(rows), deferrable_frames=sum(r['has_deferral'] for r in rows),
        future_deferrable_frames=sum(r['has_next_frame_alternative'] for r in rows),
        changed_frames=sum(r['observable_override'] for r in rows),
        known_recovery_candidates=sum(r['known_recoveries'] for r in rows),
    )
    return EpisodeResult(outcomes, rows, summary)
