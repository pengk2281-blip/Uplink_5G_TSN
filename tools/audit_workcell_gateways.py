"""Independently reconcile the press source, physical bounds and all policy outcomes."""
from __future__ import annotations

import csv
import gzip
import json
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import groupby
from pathlib import Path

from tools.prepare_workcell_gateways import FROZEN, OUT, SPAN, STARTS


POLICIES = ('fixed', 'round_robin', 'history')
PROFILES = {'native': 848, 'wide': 9721}
BATCH_NS = 5_000_000
CONDITIONS = (('fixed', 'round_robin'), ('round_robin', 'history'), ('fixed', 'history'))


def jsonl(path):
    with gzip.open(path, 'rt', encoding='utf-8') as data:
        for line in data:
            yield json.loads(line)


def transport_bytes(payload):
    return payload + 28 * ((payload + 1471) // 1472)


def source_data(label, census):
    path = OUT / f'source_{label}.csv'
    assert sha256(path.read_bytes()).hexdigest() == census['inputs'][label]['sha256']
    with path.open(newline='', encoding='utf-8') as file:
        source = {int(r['id']): r for r in csv.DictReader(file)}
    assert len(source) == sum(census['inputs'][label]['messages'].values())
    return source


def longest_late(rows, timely_key):
    return max((sum(1 for _ in group) for success, group in groupby(rows, lambda r: r[timely_key])
                if not success), default=0)


def endpoints(directory, source):
    methods = {p: {} for p in POLICIES}
    for r in jsonl(directory / 'messages.jsonl.gz'):
        table = methods[r['policy']]
        i = int(r['id'])
        assert i not in table and i in source
        src = source[i]
        assert r['flow'] == src['flow']
        for key in ('gateway', 'born_ns', 'deadline_ns', 'payload_B'):
            assert int(r[key]) == int(src[key])
        for end, timely in (('end_ns', 'timely'), ('open_end_ns', 'open_timely')):
            assert r[end] >= r['last_packet_port_ns'] >= r['born_ns']
            assert r[timely] == (r[end] <= int(src['deadline_ns']))
        table[i] = r
    assert all(set(table) == set(source) for table in methods.values())
    contracts = defaultdict(list)
    for i, row in source.items():
        contracts[row['src'], row['dst'], row['flow']].append(i)
    rules = {}
    for name, table in methods.items():
        gate = {'saved': [], 'lost': []}
        for i, row in table.items():
            if row['open_timely'] != row['timely']:
                gate['saved' if row['timely'] else 'lost'].append(i)
        by_flow = {}
        for flow in ('async', 'periodic'):
            subset = [r for r in table.values() if r['flow'] == flow]
            by_flow[flow] = {'generated': len(subset), 'timely': sum(r['timely'] for r in subset),
                             'open_timely': sum(r['open_timely'] for r in subset),
                             'max_latency_ns': max(r['end_ns'] - r['born_ns'] for r in subset)}
        per_route = []
        for (src, dst, flow), ids in sorted(contracts.items()):
            ordered = [table[i] for i in sorted(ids, key=lambda i: (int(source[i]['born_ns']), i))]
            per_route.append({'src': src, 'dst': dst, 'flow': flow, 'n': len(ids),
                              'timely': sum(r['timely'] for r in ordered),
                              'max_consecutive_late': longest_late(ordered, 'timely')})
        rules[name] = {'flows': by_flow, 'by_original_route': per_route, 'egress_gate_vs_open': gate}
    pairs = {}
    for before, after in CONDITIONS:
        changes = {}
        for flow in ('async', 'periodic'):
            saved, displaced = [], []
            for i, ref in methods[before].items():
                alt = methods[after][i]
                if ref['flow'] == flow and ref['timely'] != alt['timely']:
                    (saved if alt['timely'] else displaced).append(i)
            changes[flow] = {'saved': sorted(saved), 'displaced': sorted(displaced)}
        pairs[before + '_to_' + after] = changes
    return rules, pairs, methods['history']


def check_batches(directory, capacity, expected_bytes):
    masks = {name: Counter() for name in POLICIES}
    last = {name: -1 for name in POLICIES}
    run = {name: 0 for name in POLICIES}
    for r in jsonl(directory / 'batches.jsonl.gz'):
        p, b = r['policy'], r['batch']
        counts = masks[p]
        assert b > last[p]
        for gw, used in zip(r['assigned'], r['used_IP_B']):
            assert 0 <= used <= capacity
            if used:
                assert gw is not None and 0 <= gw < 9
            counts['ip_B_in_transmissions'] += used
            counts['nonempty_grants'] += int(used > 0)
        if b < SPAN * 1_000_000_000 // BATCH_NS:
            public = r['public_gateway_mask'].bit_count()
            private = r['actual_gateway_mask'].bit_count()
            counts['any_public'] += public > 0
            counts['any_private'] += private > 0
            counts['multiple_public'] += public >= 2
            counts['multiple_private'] += private >= 2
            counts['more_gateways_than_slots_public'] += public > 2
            counts['more_gateways_than_slots_private'] += private > 2
            counts['multiple_public_and_slot_demand_above_two'] += public >= 2 and r['public_requested_positions'] > 2
            counts['multiple_private_and_slot_demand_above_two'] += private >= 2 and r['actual_required_positions'] > 2
            counts['public_and_private_both_above_two'] += public > 2 and private > 2
            if public > 2:
                if b != last[p] + 1 or not run[p]:
                    counts['episodes_above_two'] += 1
                    run[p] = 0
                run[p] += 1
                counts['longest_run_above_two'] = max(counts['longest_run_above_two'], run[p])
            else:
                run[p] = 0
        last[p] = b
    assert all(c['ip_B_in_transmissions'] == expected_bytes for c in masks.values())
    return masks


def physical_bounds(census):
    waves = census['synchronous_statistics_waves']
    spread_ns = census['max_spread_of_nine_statistics_ns']
    whole = census['full_outbound_flows']
    duration_s = census['last_source_time_ns'] / 1e9
    app_bytes = sum(f['application_bytes'] for f in whole)
    complete_bins = census['nonoverlapping_complete_600s_source_bins']
    rates = [(b['periodic'] * 100_000 + b['async'] * 1_000) * 8 / (SPAN * 1e6) for b in complete_bins]
    capacity = {}
    for name, net in PROFILES.items():
        slots = (transport_bytes(100_000) + net - 1) // net
        # Relax slot phasing, processing and port service; count both endpoint boundary batches.
        possible_slots = 2 * ((500_000_000 + spread_ns) // BATCH_NS + 1)
        capacity[name] = {'net_IP_B_per_slot': net, 'min_slots_per_periodic': slots,
                          'min_slots_all_nine': slots * 9, 'optimistic_slots_500ms_and_spread': possible_slots,
                          'upper_bound_number_of_nine_timely': min(9, possible_slots // slots)}
    # These envelopes use the full frozen source, without scheduling the remaining hours.
    source_flows = json.loads((FROZEN / 'flows.json').read_text(encoding='utf-8'))
    event_flows = [f for f in source_flows if f['message_type'] == 'PressState']
    periodic_flows = [f for f in source_flows if f['message_type'] == 'PressStatistics']
    assert Counter(f['tx'] for f in event_flows) == {f['tx']: 2 for f in periodic_flows}
    assert all(f['zero_gaps'] == 0 and f['min_gap'] > 0.520 for f in event_flows)
    assert all(f['zero_gaps'] == 0 and f['min_gap'] > 59 for f in periodic_flows)
    # Two same-gateway gaps, alternating 20.5/24.5 ms, add to 45 ms.
    longest_fixed_gap_ns = 24_500_000
    latest_slot22_ns = 11 * 45_000_000
    ip_periodic = transport_bytes(100_000)
    ip_async = transport_bytes(1000)
    min_sufficient_capacity = (ip_periodic + 2 * ip_async + 21) // 22
    # Each of two class FIFOs can have one previously fragmented datagram.
    max_frames = 2 + PROFILES['wide'] // ip_async
    max_frame_ns = 1542 * 8
    burst_drain_ns = max_frames * max_frame_ns + 10_000 + max_frame_ns
    assert burst_drain_ns < 500_000
    fixed_bound = {
        'min_same_directed_event_stream_gap_s': min(f['min_gap'] for f in event_flows),
        'fixed_longest_gap_ns': longest_fixed_gap_ns, 'latest_slot22_after_birth_ns': latest_slot22_ns,
        'upper_IP_B_of_async_in_this_service_window': 2 * ip_async,
        'necessary_IP_B_per_slot_for_all_nine_periodic': (ip_periodic + 21) // 22,
        'sufficient_IP_B_per_slot_fixed': min_sufficient_capacity,
        'range_proved_up_to_IP_B': PROFILES['wide'], 'max_port_burst_drain_ns': burst_drain_ns,
        'async_latency_upper_ns': longest_fixed_gap_ns + 1_000_000 + burst_drain_ns,
        'periodic_latency_upper_ns': latest_slot22_ns + 1_000_000 + burst_drain_ns,
    }
    return {'total_records': sum(f['records'] for f in whole), 'payload_bytes': app_bytes,
            'aggregate_mean_payload_Mbps': app_bytes * 8 / duration_s / 1e6,
            'rate_range_complete_600s_Mbps': [min(rates), max(rates)],
            'n_complete_600s': len(rates), 'nine_press_waves': waves, 'max_wave_spread_ns': spread_ns,
            'net_IP_B_per_wave': 9 * ip_periodic, 'wire_profiles': capacity, 'fixed_policy_bound': fixed_bound}


def audit_forks(directory, history):
    trials = json.loads((directory / 'forks.json').read_text(encoding='utf-8'))
    counts, seen = Counter(), set()
    counts_by_label = defaultdict(Counter)
    for trial in trials:
        n = trial['nomination']
        cut = n['cut_ns']
        initial = n['initial_public']
        assert len(initial) >= 3 and len(n['actual_gws_at_cut']) >= 3
        assert all(max(obs['bsr_public_ns'], obs['sr_public_ns']) < cut for obs in initial.values())
        assert n['alternative_gw'] in n['U1_candidates_in_priority_order']
        assert n['alternative_gw'] not in (n['U0_gw'], n['baseline_gw'])
        trajectory = trial['next_batches']
        assert [step['batch'] for step in trajectory] == list(range(n['batch'], n['batch'] + 5))
        first = trajectory[0]
        assert first['baseline']['at_cut'] == first['alternative']['at_cut']
        assert first['baseline']['scheduled_gws_U0_U1'] == [n['U0_gw'], n['baseline_gw']]
        assert first['alternative']['scheduled_gws_U0_U1'] == [n['U0_gw'], n['alternative_gw']]
        for i, step in enumerate(trajectory):
            counts[f'per_gateway_post_U1_bytes_differ_step_{i}'] += (
                step['baseline']['after_U1']['remaining_IP_B_async_periodic']
                != step['alternative']['after_U1']['remaining_IP_B_async_periodic'])
        recomputed = defaultdict(list)
        changed = trial['changed_messages']
        assert len({row['id'] for row in changed}) == len(changed)
        for row in changed:
            i = row['id']
            assert history[i]['end_ns'] == row['base_end_ns'] and history[i]['open_end_ns'] == row['base_open_end_ns']
            assert row['deadline_ns'] == history[i]['deadline_ns']
            for gate, field in (('gate', 'end_ns'), ('open', 'open_end_ns')):
                timely = row['branch_' + field] <= row['deadline_ns']
                if timely != (row['base_' + field] <= row['deadline_ns']):
                    recomputed[gate, row['flow'], 'gained' if timely else 'lost'].append(i)
                    if gate == 'gate':
                        seen.add(i)
                        counts['flips_generated_after_cut' if row['born_ns'] > cut else 'flips_generated_by_cut'] += 1
        for gate, flows in trial['timely_flips'].items():
            for flow, directions in flows.items():
                for direction, ids in directions.items():
                    assert sorted(recomputed[gate, flow, direction]) == sorted(ids)
        g = len(recomputed['gate', 'async', 'gained'])
        lost = len(recomputed['gate', 'async', 'lost'])
        assert not (recomputed['gate', 'periodic', 'gained'] or recomputed['gate', 'periodic', 'lost'])
        counts['windows'] += 1
        counts['at_least_one_endpoint_changed_time'] += bool(changed)
        counts['at_least_one_endpoint_changed_timeliness'] += bool(g or lost)
        direction = 'positive' if g > lost else ('negative' if g < lost else 'tie')
        counts[direction] += 1
        for label in n['labels']:
            counts_by_label[label][direction] += 1
        counts['paid_grants_changed'] += trial['cost_delta']['grants'] != 0
    return {'all': dict(counts), 'unique_ids_with_timeliness_flip': len(seen),
            'by_nomination': counts_by_label}


def main():
    census = json.loads((OUT / 'source_summary.json').read_text(encoding='utf-8'))
    result = {'source_and_bounds': physical_bounds(census), 'conditions': {}}
    for label in STARTS:
        source = source_data(label, census)
        expected_bytes = sum(transport_bytes(int(s['payload_B'])) for s in source.values())
        for profile, capacity in PROFILES.items():
            directory = OUT / label / profile
            rules, pairs, history = endpoints(directory, source)
            masks = check_batches(directory, capacity, expected_bytes)
            costs = json.loads((directory / 'summary.json').read_text(encoding='utf-8'))['policies']
            for p, count in masks.items():
                c = costs[p]['costs']
                assert (count['nonempty_grants'], count['ip_B_in_transmissions']) == (c['nonempty_grants'], c['used_IP_B'])
                assert c['grants'] == c['empty_grants'] + c['nonempty_grants']
                assert c['CCE_charged'] == 4 * c['grants']
                assert count['more_gateways_than_slots_public'] == costs[p]['contention']['public_three_or_more_batches']
            result['conditions'][f'{label}/{profile}'] = {
                'source_batches': SPAN * 1_000_000_000 // BATCH_NS,
                'policy_endpoints': rules, 'paired_ids': pairs, 'contention_from_masks': masks,
                'single_grant_replays': audit_forks(directory, history)}
    (OUT / 'audit.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print('Verified raw source IDs, gated/open arrivals, per-route loss runs, contention masks and IP bytes.')


if __name__ == '__main__':
    main()
