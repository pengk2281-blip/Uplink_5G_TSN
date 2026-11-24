"""Causal grant evidence and offline deadline bounds for the frozen matched profile."""
from __future__ import annotations

from tools import replay_workcell_gateways as core


def public_position(controller, cut, pos, candidates, states, chosen):
    """Inspect only information available before this position is booked."""
    batch = cut // core.PERIOD
    gateways = {}
    for gw, state in enumerate(states):
        demand = state.snapshot()
        book = controller.books[gw].snapshot(cut)
        since = demand['pending_since_ns']
        wait = None if since is None else max(0, cut - state.priority_time())
        committed = controller.committed.get(gw, 0)
        score = 0
        if (book.deadline_ns is not None and cut < book.deadline_ns
                and book.remaining_lower and book.remaining_upper):
            last_ready = cut + core.POSITION_OFFSETS[-1] + core.SLOT + core.FEEDBACK
            whole_batches = max(0, (book.deadline_ns - 1 - last_ready) // core.PERIOD)
            fair_slots = (2 * whole_batches + len(states) - 1) // len(states)
            score = book.capacity_shortfall(fair_slots * controller.peak + committed)[0]
        gateways[gw] = {
            **demand, 'wait_ns': wait, 'priority_time_ns': None if since is None else state.priority_time(),
            'pending_grant_count': book.pending_count, 'pending_capacity_B': book.pending_capacity,
            'periodic_release_ns': book.release_ns, 'periodic_deadline_ns': book.deadline_ns,
            'remaining_lower_B': book.remaining_lower, 'remaining_upper_B': book.remaining_upper,
            'shortfall_score_B': score, 'same_batch_committed_B': committed,
            'capacity_score_B': min(controller.capacity(gw, batch), demand['planned_uncovered_IP_B']),
        }
    by_wait = sorted(candidates, key=lambda gw: gateways[gw]['priority_time_ns'])
    first_wait = by_wait[0] if by_wait else None
    first_cap = max(by_wait, key=lambda gw: gateways[gw]['capacity_score_B'], default=None)
    cap_tie = ([gw for gw in by_wait if gateways[gw]['capacity_score_B'] ==
                gateways[first_cap]['capacity_score_B']] if by_wait else [])
    # The two fixed matching-profile positions are both available in this diagnostic.
    first_debt = first_cap
    if pos == 1 and len(by_wait) >= 2:
        first_debt = max(by_wait, key=lambda gw: (gateways[gw]['shortfall_score_B'],
                                                  gateways[gw]['capacity_score_B']))
    if controller.policy == 'debt' and chosen != first_debt:
        raise AssertionError('public features did not reconstruct the unmodified debt choice')
    return {
        'rr_choice': next(iter(candidates), None), 'history_choice': first_wait,
        'capacity_choice': first_cap, 'debt_override': first_cap != first_debt,
        'debt_choice': first_debt, 'capacity_top_tie': cap_tie, 'public_gateways': gateways,
    }


def _clock(row, slot):
    batch, pos = slot
    start = batch * core.PERIOD + core.POSITION_OFFSETS[pos]
    # Each audited short status is exactly one IP packet in the always-open
    # async class. An empty output port is the most optimistic physical case.
    if row['flow'] != 'async' or not 0 < row['payload_B'] <= core.mira.MTU_PAYLOAD:
        raise ValueError('the short-status clock bound requires a single-packet async message')
    message = core.mira.Message(core.mira.HEAT, row['id'], row['born_ns'], row['payload_B'])
    packet = core.mira.Packet(message, 0, message.size, 0)
    ready = start + core.SLOT + core.FEEDBACK
    end = ready + core.GATE.duration(packet.wire_bytes - 12)
    return start, ready, end


def latest_slots(row):
    """Eligible on clock alone, ordered latest first; no knowledge granted to policy."""
    first_batch = row['born_ns'] // core.PERIOD
    last_batch = row['deadline_ns'] // core.PERIOD
    slots = []
    for batch in range(last_batch, first_batch - 1, -1):
        for pos in (1, 0):
            slot = (batch, pos)
            start, _, end = _clock(row, slot)
            if row['born_ns'] <= start and end <= row['deadline_ns']:
                slots.append(slot)
    return slots


def _at_slot(row, slots, grants, slot):
    if slot is None or slot not in slots:
        return None
    choice = slots[slot]
    gw = row['gateway']
    cut = choice['cut_ns']
    start, ready, optimistic_end = _clock(row, slot)
    previous = [g for g in grants[gw] if (g['batch'], g['position']) < slot]
    pending = [g for g in previous if g['ready_ns'] >= cut]
    own = choice['public_gateways'][gw]
    if len(pending) != own['pending_grant_count']:
        raise AssertionError('grant journal and publicly unresolved commitments disagree')
    return {
        **choice,
        'target_eligible': gw in choice['candidates'],
        'target_public': own,
        'previous_target_grant_start_ns': previous[-1]['start_ns'] if previous else None,
        'target_pending_grants': pending,
        'offline_target_age_at_cut_ns': cut - row['born_ns'],
        'offline_start_ns': start, 'offline_ready_ns': ready,
        'offline_earliest_empty_port_end_ns': optimistic_end,
        'offline_target_fits_booked_slot_clock': [
            [g['batch'], g['position']] for g in pending
            if g['start_ns'] >= row['born_ns'] and g['ready_ns'] +
            (optimistic_end - ready) <= row['deadline_ns']],
    }


def _endpoint(row):
    start = row['last_packet_port_ns'] - core.SLOT - core.FEEDBACK
    batch, offset = divmod(start, core.PERIOD)
    return {
        'served_slot': [batch, core.POSITION_OFFSETS.index(offset)],
        'radio_start_ns': start, 'last_packet_port_ns': row['last_packet_port_ns'],
        'end_ns': row['end_ns'], 'open_end_ns': row['open_end_ns'],
        'delay_ns': row['end_ns'] - row['born_ns'], 'timely': row['timely'],
    }


def describe_misses(rows_by_policy, choices, grants):
    """Relate original full-path endpoints to public witnesses on the debt path only."""
    result = []
    for row in rows_by_policy['debt'].values():
        if row['flow'] != 'async' or row['timely']:
            continue
        key, gw = row['id'], row['gateway']
        clocks = latest_slots(row)
        legal = [s for s in clocks if s in choices and gw in choices[s]['candidates']]
        alternatives = [s for s in legal if choices[s]['chosen'] != gw]
        limit = next(iter(clocks), None)
        alt = next(iter(alternatives), None)
        timeline = []
        for s in reversed(clocks):
            c = choices.get(s)
            if c is None:
                timeline.append({'slot': list(s), 'skipped_proven_idle': True})
                continue
            own = c['public_gateways'][gw]
            timeline.append({'slot': list(s), 'chosen': c['chosen'],
                             'eligible': gw in c['candidates'], 'source': own['source'],
                             'wait_ns': own['wait_ns'], 'pending_count': own['pending_grant_count'],
                             'history_choice': c['history_choice'], 'debt_override': c['debt_override']})
        following = None
        if limit is not None:
            following = (limit[0], 1) if limit[1] == 0 else (limit[0] + 1, 0)
        result.append({
            'id': key, 'gateway': gw, 'src': row['src'], 'dst': row['dst'],
            'born_ns': row['born_ns'], 'deadline_ns': row['deadline_ns'],
            'last_clock_slot': list(limit) if limit is not None else None,
            'last_eligible_slot': list(legal[0]) if legal else None,
            'last_alternative_slot': list(alt) if alt is not None else None,
            'offline_next_slot_empty_port_end_ns': _clock(row, following)[2] if following else None,
            'public_at_clock_limit': _at_slot(row, choices, grants, limit),
            'public_at_alternative': _at_slot(row, choices, grants, alt),
            'timeline_through_limit': timeline,
            'endpoints_by_policy': {p: _endpoint(entries[key]) for p, entries in rows_by_policy.items()},
        })
    return sorted(result, key=lambda r: (r['born_ns'], r['id']))
