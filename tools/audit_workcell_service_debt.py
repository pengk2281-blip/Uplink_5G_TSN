"""Shadow a frozen gateway history policy with a public-only service debt ledger.

Gateway packet queues live exclusively on the replay/evaluation side. The observer
gets the registered periodic contract, grant size/start and published aggregate BSR.
Neither a counterfactual policy nor a learned predictor supplies the archived actions.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import heapq
import json
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from r20_6g_tsn.research.workcell_service_debt import PeriodicServiceDebt
from tools import replay_workcell_gateways as sim


ROOT = Path(__file__).resolve().parents[1] / 'r20_6g_tsn/artifacts'
BASE = ROOT / 'workcell_gateways_v1_20261115'
RESIDUAL = ROOT / 'workcell_residual_v1_20261115'
OUT = ROOT / 'workcell_service_debt_v1/audit.json'
FIRST = sim.SECOND
REPEAT = 60 * sim.SECOND
LIMIT = 500 * sim.MS
REPORT_BYTES = 101_904


def archived(path, policy='history'):
    with gzip.open(path, 'rt', encoding='utf-8') as stream:
        for line in stream:
            row = json.loads(line)
            if row['policy'] == policy:
                yield row


def record_example(examples, tag, cut, gw, snap, old, actual, **context):
    if tag not in examples:
        examples[tag] = {'batch_cut_ns': cut, 'gateway': gw, 'snapshot': asdict(snap),
                         'old_aggregate_estimate_B': old, 'oracle_current_periodic_B': actual,
                         **context}


def check_contract(records):
    periodic = [m for m in records if m.traffic_class == 'periodic']
    expected = {(g, t) for g in range(sim.GATEWAYS)
                for t in range(FIRST, sim.SOURCE_END, REPEAT)}
    assert {(m.gateway, m.born) for m in periodic} == expected and len(periodic) == len(expected)
    assert all(m.due - m.born == LIMIT and m.radio_bytes == REPORT_BYTES for m in periodic)


def check_radio_truth(data, gw, snap, cut):
    latest = older = 0
    for upload in data.queues[gw][1]:
        unserved = upload.msg.radio_bytes - upload.sent
        if upload.msg.born == snap.release_ns:
            latest += unserved
        else:
            assert snap.release_ns is not None and upload.msg.born < snap.release_ns
            older += unserved
    assert latest + older == data.bytes[gw][1]
    assert snap.remaining_lower <= latest <= snap.remaining_upper, (cut, gw, latest, snap)
    assert snap.older_lower <= older <= snap.older_upper, (cut, gw, older, snap)
    return latest


def compare_order(cut, position, candidates, snapshots, actions, debt, old, truth, counts, examples,
                  capacity, blocked):
    if len(candidates) < 2 or not (FIRST <= cut < sim.SOURCE_END and (cut-FIRST) % REPEAT < LIMIT):
        return
    chosen = actions[position]
    if chosen is None:
        return
    # U1 can see the reservation just issued at U0 at the *same* freeze time.
    after_u0 = actions[0] if position == 1 else None
    states = {gw: (debt[gw].snapshot(cut) if gw == after_u0 else snapshots[gw])
              for gw in candidates}
    counts['live_contested_positions'] += 1
    if any(s.pending_capacity for s in states.values()):
        counts['live_contested_with_pending'] += 1
    if any(a.remaining_lower > b.remaining_upper for a in states.values() for b in states.values()):
        counts['live_contested_with_provably_ordered_pair'] += 1
    # Only the *current* occupancy mask is public. Relax every subsequent
    # position as free for this gateway, without queue or output contention.
    # The already assigned U0 may still transmit; it is not physical progress.
    lag = sim.SLOT + sim.FEEDBACK
    deadline = states[chosen].deadline_ns
    later_slots = sum(max(0, (deadline - cut - offset - lag) // sim.PERIOD)
                      for offset in sim.POSITION_OFFSETS)
    current_slots = [not (blocked & (1 << j)) and cut + offset + lag <= deadline
                     for j, offset in enumerate(sim.POSITION_OFFSETS)]
    necessary, infeasible = [], []
    for gw, state in states.items():
        slots_without = (later_slots + sum(current_slots[position+1:])
                         + sum(current_slots[j] and actions[j] == gw for j in range(position)))
        after_skip = state.capacity_shortfall(slots_without * capacity)[0]
        with_current = state.capacity_shortfall((slots_without + int(current_slots[position])) * capacity)[0]
        if with_current:
            infeasible.append(gw)
        elif after_skip:
            necessary.append(gw)
    counts['live_contested_with_certain_individual_byte_shortfall_even_if_served'] += bool(infeasible)
    counts['live_contested_with_individually_necessary_slot_by_lower_bound'] += bool(necessary)
    others = [gw for gw in candidates if states[gw].remaining_lower > states[chosen].remaining_upper]
    if others:
        counts['live_contested_with_definitely_more_periodic_work_than_history_choice'] += 1
        gw = others[0]
        record_example(examples, 'disjoint_work_intervals', cut, gw, states[gw], old[gw].estimate()[0],
                       truth[gw], history_chose=chosen, chosen_periodic_interval_B=[
                           states[chosen].remaining_lower, states[chosen].remaining_upper])


def inspect_segment(label, profile, background=None):
    source = BASE / f'source_{label}.csv'
    directory = RESIDUAL / background / label if background else BASE / label / profile
    summary = json.loads((directory / 'summary.json').read_text(encoding='utf-8'))
    fingerprint = hashlib.sha256(source.read_bytes()).hexdigest()
    assert fingerprint == summary['source_sha256' if background else 'input_sha256']
    reference = summary['policies']['history']
    capacity = reference['IP_B_per_position']
    maskfile = ('nist.bin' if background == 'nist' else f'agv_{label}.bin')
    occupancy = (RESIDUAL / 'inputs' / maskfile).read_bytes() if background else None
    if occupancy is not None:
        assert hashlib.sha256(occupancy).hexdigest() == summary['mask_sha256']
    records = sim.read_source(source)
    check_contract(records)
    data = sim.DataPlane(records, sim.GATEWAYS)
    debt = [PeriodicServiceDebt(FIRST, REPEAT, LIMIT, REPORT_BYTES, sim.SOURCE_END)
            for _ in range(sim.GATEWAYS)]
    old = [sim.Demand(capacity) for _ in range(sim.GATEWAYS)]
    deliveries = {row['id']: row for row in archived(directory / 'messages.jsonl.gz')}
    batches = {row['batch']: row for row in archived(directory / 'batches.jsonl.gz')}
    nominations = {row['nomination']['slot']: row['nomination']
                   for row in json.loads((directory / 'forks.json').read_text(encoding='utf-8'))}
    prefix = hashlib.sha256(b'KJ1-gateway-requests-and-issued-grants-v1\n')
    pending, examples = [], {}
    service_at_last_bsr = [0] * sim.GATEWAYS
    sent_periodic = [0] * sim.GATEWAYS
    sample_truth = {}
    counts, widths = Counter(), Counter()
    all_zero = True
    for batch in range(sim.DRAIN_END // sim.PERIOD):
        cut = batch * sim.PERIOD
        blocked = occupancy[batch] if occupancy is not None else 0
        had_bsr = set()
        while pending and pending[0][0] < cut:
            pub, sample, gw, kind, serial, value = heapq.heappop(pending)
            old[gw].observe(pub, sample, kind, serial, value)
            if kind == 'bsr':
                debt[gw].observe_bsr(pub, sample, serial, value)
                had_bsr.add(gw)
                service_at_last_bsr[gw] = sample_truth.pop((gw, serial))
            prefix.update(f'R/{pub}/{sample}/{gw}/{kind}/{serial}/{value}\n'.encode())
        if occupancy is not None:
            prefix.update(bytes((blocked,)))
        data.release(cut)
        row = batches.get(batch)
        actions = row['assigned'] if row else [None, None]
        live_or_due = FIRST <= cut < sim.SOURCE_END and (cut-FIRST) % REPEAT <= LIMIT
        # In an unlogged, quiescent batch the archived history policy sends nothing.
        # A proved-zero periodic upper bound stays zero until the next known wave.
        if (row is None and not pending and not had_bsr and all_zero and not live_or_due
                and (not data.future or data.future[0].born >= cut + sim.PERIOD)
                and not any(any(pair) for pair in data.bytes)):
            counts['proved_zero_quiescent_gateway_cuts'] += sim.GATEWAYS
            continue
        first = sim.eligible(old, 2*batch, 'history')
        actual = sim.mask(g for g, pair in enumerate(data.bytes) if any(pair))
        if row:
            assert (sim.mask(first), actual) == (row['public_gateway_mask'], row['actual_gateway_mask'])
            assert blocked == row.get('blocked_mask', 0)
        else:
            assert not first and not actual
        snapshots = [item.snapshot(cut) for item in debt]
        old_at_freeze = [item.estimate()[0] for item in old]
        truth = []
        all_zero = True
        for gw, s in enumerate(snapshots):
            actual_periodic = check_radio_truth(data, gw, s, cut)
            truth.append(actual_periodic)
            all_zero &= not (s.remaining_upper or s.older_upper or s.pending_count)
            counts['explicit_gateway_cuts'] += 1
            if s.release_ns is None:
                continue
            earlier_contract_bytes = ((s.release_ns - FIRST) // REPEAT) * REPORT_BYTES
            confirmed = max(0, service_at_last_bsr[gw] - earlier_contract_bytes)
            assert s.confirmed_lower <= confirmed <= s.confirmed_upper, (cut, gw, confirmed, s)
            old_est = old[gw].estimate()[0]
            if cut < s.deadline_ns:
                width = s.remaining_upper - s.remaining_lower
                widths[width] += 1
                counts['live_gateway_cuts'] += 1
                if width == 0:
                    counts['live_gateway_cuts_exact'] += 1
                if s.pending_count:
                    counts['live_gateway_cuts_pending'] += 1
                    record_example(examples, 'pending_at_freeze', cut, gw, s, old_est, actual_periodic)
                if gw in had_bsr and old[gw].bsr_sample >= s.release_ns:
                    record_example(examples, 'published_feedback', cut, gw, s, old_est, actual_periodic)
            elif cut == s.deadline_ns:
                counts['deadline_unfinished_radio_reports'] += int(bool(actual_periodic))
                record_example(examples, 'deadline', cut, gw, s, old_est, actual_periodic)
        serials = []
        for pos, (gw, start_offset) in enumerate(zip(actions, sim.POSITION_OFFSETS)):
            slot = 2*batch + pos
            candidates = [] if blocked & (1 << pos) else sim.eligible(old, slot, 'history')
            assert gw == next(iter(candidates), None), (batch, pos, gw, candidates)
            compare_order(cut, pos, candidates, snapshots, actions, debt, old, truth, counts, examples,
                          capacity, blocked)
            if slot in nominations:
                assert nominations[slot]['public_prefix_sha256'] == prefix.hexdigest()
                counts['verified_public_prefixes'] += 1
            if gw is None:
                serials.append(None)
                continue
            start = cut + start_offset
            old[gw].commit(start)
            serial = old[gw].issued
            serials.append(serial)
            debt[gw].issue(serial, start, capacity, start + sim.SLOT + sim.FEEDBACK)
            all_zero = False
            prefix.update(f'G/{batch}/{pos}/{gw}\n'.encode())
            counts['grants'] += 1
            if 'issued' not in examples and truth[gw]:
                record_example(examples, 'issued', cut, gw, debt[gw].snapshot(cut), old[gw].estimate()[0],
                               truth[gw], serial=serial, grant_start_ns=start)
        for pos, gw in enumerate(actions):
            start = cut + sim.POSITION_OFFSETS[pos]
            data.release(start)
            if gw is None:
                assert row is None or row['used_IP_B'][pos] == 0
                continue
            before = list(data.bytes[gw])
            ready = start + sim.SLOT + sim.FEEDBACK
            used = data.serve(gw, capacity, ready)
            assert used == row['used_IP_B'][pos]
            counts['used_IP_B'] += used
            sent_periodic[gw] += before[1] - data.bytes[gw][1]
            if before[0] and before[1] and 'async_first' not in examples:
                record_example(examples, 'async_first', cut, gw, snapshots[gw],
                               old_at_freeze[gw], truth[gw],
                               oracle_at_radio_start_async_periodic_B=before,
                               oracle_served_async_periodic_B=[x-y for x,y in zip(before, data.bytes[gw])])
            if used:
                counts['nonempty_grants'] += 1
                idx = sim.bsr_index(sum(data.bytes[gw]), 5)
                sample_truth[gw, serials[pos]] = sent_periodic[gw]
                heapq.heappush(pending, (ready, start, gw, 'bsr', serials[pos], idx))
        for gw, pair in enumerate(data.bytes):
            if any(pair):
                heapq.heappush(pending, (cut + sim.PERIOD, cut + sim.POSITION_OFFSETS[1],
                                         gw, 'sr', old[gw].issued, 1))
                counts['positive_SR'] += 1
    assert counts['verified_public_prefixes'] == len(nominations)
    for key in ('used_IP_B', 'nonempty_grants', 'grants', 'positive_SR'):
        assert counts[key] == reference['costs'][key], (key, counts[key], reference['costs'][key])
    results = sim.endpoints(records, data.packets)
    assert set(results) == set(deliveries)
    assert all(all(deliveries[k][field] == value for field, value in result.items())
               for k, result in results.items())
    assert not data.future and not any(any(pair) for pair in data.bytes) and not sample_truth
    assert (counts['explicit_gateway_cuts'] + counts['proved_zero_quiescent_gateway_cuts']
            == sim.DRAIN_END // sim.PERIOD * sim.GATEWAYS)
    assert counts['live_gateway_cuts'] == 10 * sim.GATEWAYS * LIMIT // sim.PERIOD
    for category in ('issued', 'published_feedback', 'pending_at_freeze', 'async_first', 'deadline'):
        assert category in examples, category
    def width_quantile(q):
        total = 0
        for width, n in sorted(widths.items()):
            total += n
            if total >= sum(widths.values()) * q:
                return width
    return {'policy': 'history', 'source': label, 'profile': profile, 'background': background,
            'source_sha256': fingerprint, 'reconciled_ids': len(deliveries),
            'port_outcomes': reference['by_flow'], 'counts': dict(counts),
            'live_periodic_width_B': {'p50': width_quantile(.5), 'p90': width_quantile(.9),
                                      'max': max(widths)}, 'examples': examples}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ledger-output', type=Path, default=OUT)
    args = parser.parse_args()
    conditions = [(label, profile, None) for label in ('q1', 'q3') for profile in ('native', 'wide')]
    conditions += [(label, 'wide', bg) for label in ('q1', 'q3') for bg in ('agv', 'nist')]
    summaries = []
    for label, profile, bg in conditions:
        summary = inspect_segment(label, profile, bg)
        summaries.append(summary)
        print(label, profile, bg, summary['counts']['verified_public_prefixes'], flush=True)
    result = {'contract': {'first_ns': FIRST, 'period_ns': REPEAT, 'deadline_ns': LIMIT,
                           'report_IP_B': REPORT_BYTES}, 'conditions': summaries}
    serialized = json.dumps(result, indent=2, ensure_ascii=False) + '\n'
    args.ledger_output.parent.mkdir(parents=True, exist_ok=True)
    if args.ledger_output.exists():
        if args.ledger_output.read_text(encoding='utf-8') != serialized:
            raise ValueError('Existing audit differs; use --ledger-output for a separate comparison.')
    else:
        with args.ledger_output.open('x', encoding='utf-8') as stream:
            stream.write(serialized)


if __name__ == '__main__':
    main()
