"""Check delivery by message identity and the outcome at each first public conflict."""
from __future__ import annotations

import gzip
import json
from collections import Counter, defaultdict
from itertools import groupby
from pathlib import Path

from tools.check_mira_uplink_service import FEEDBACK, GROUP, SLOT, TB_HEAD, U0, U1, Condition, physical_service


DIRECTORY = Path(__file__).resolve().parents[1] / 'r20_6g_tsn' / 'artifacts' / 'mira_uplink_service_v1_20261115'
POLICIES = ('fixed', 'heat', 'finish', 'fork')
GATES = ('open', 'exclusive_0', 'exclusive_2500000', 'work_conserving_0', 'work_conserving_2500000')


def read_rows(filename):
    with gzip.open(DIRECTORY / filename, 'rt', encoding='utf-8') as source:
        for line in source:
            yield json.loads(line)


def run():
    paths = {(row['condition'], row['policy']): row for row in read_rows('replay_paths.jsonl.gz')}
    totals = defaultdict(Counter)
    forks = []
    paired_cases = set()
    closed_window_losses = 0
    for condition, group in groupby(read_rows('replay_messages.jsonl.gz'), key=lambda r: r['condition']):
        assert condition not in paired_cases, 'each source must form one contiguous group'
        paired_cases.add(condition)
        policies = defaultdict(dict)
        for row in group:
            messages = policies[row['policy']]
            assert row['id'] not in messages
            messages[row['id']] = row
        reference = paths[condition, 'heat']
        first = reference['decision']['first']
        shape, mcs, carriers = reference['shape'], reference['mcs'], reference['carriers']
        demand = {'low': 1028, 'high': 50952, 'alternating': (50952 + 1028) // 2}[shape]
        capacity = 16 * carriers * {11: 1585, 18: 2930}[mcs]
        stratum = 'within_radio_mean' if demand <= capacity else 'above_radio_mean'
        assert set(policies) == set(POLICIES)
        assert set(policies['heat']) == {'monitor-0'} | {f'heat-{i}' for i in range(50)}
        for name in POLICIES:
            messages = policies[name]
            assert messages.keys() == policies['heat'].keys()
            for key, value in messages.items():
                assert all(value[k] == policies['heat'][key][k] for k in ('id', 'application_B', 'born_ns', 'due_ns'))
                for gate in GATES:
                    end = value['end_ns'][gate]
                    assert end is not None and end >= value['last_packet_at_port_ns']
                    assert value['timely'][gate] == (end < value['due_ns'])
            for gate in GATES:
                counts = totals[stratum, name, gate]
                counts['conditions'] += 1
                counts['monitor_timely'] += messages['monitor-0']['timely'][gate]
                for key, value in messages.items():
                    flow = value['flow']
                    timely = value['timely'][gate]
                    counts['heat_timely'] += (flow == 'heat' and timely)
                    counts[flow + '_lost_to_gate'] += (value['timely']['open'] and not timely)
                    counts[flow + '_rescued_by_gate'] += (not value['timely']['open'] and timely)
        base = policies['heat']
        if stratum == 'within_radio_mean':
            for msg in base.values():
                if msg['timely']['open'] and not msg['timely']['exclusive_0']:
                    assert (shape, mcs, carriers, msg['flow'], msg['application_B']) == (
                        'alternating', 18, 1, 'heat', 50_000)
                    closed_window_losses += 1
        alt = policies['fork']
        if first is None:
            assert all(alt[key]['end_ns'] == base[key]['end_ns'] for key in base)
            assert all(policies['finish'][key]['end_ns'] == base[key]['end_ns'] for key in base)
            continue
        assert first['cut_ns'] < first['start_ns']
        assert 0 < first['monitor']['current_bounds_B'][1] <= {11: 1585, 18: 2930}[mcs]
        for flow in ('heat', 'monitor'):
            stamp = first[flow]['sample_public_ns']
            assert stamp is None or stamp < first['cut_ns']
        effects = {}
        for gate in GATES:
            saved = [key for key in base if alt[key]['timely'][gate] and not base[key]['timely'][gate]]
            displaced = [key for key in base if base[key]['timely'][gate] and not alt[key]['timely'][gate]]
            effects[gate] = {
                'saved': saved, 'displaced': displaced,
                'monitor_arrival_change_ns': alt['monitor-0']['end_ns'][gate] - base['monitor-0']['end_ns'][gate],
                'slower_heat': sum(alt[key]['end_ns'][gate] > base[key]['end_ns'][gate]
                                   for key in base if key.startswith('heat-')),
            }
        forks.append({'condition': condition, 'stratum': stratum, 'first': first, 'effects': effects,
                      'grant_delta': paths[condition, 'fork']['cost']['grants'] - reference['cost']['grants']})
    assert len(paired_cases) == 384 and len(paths) == 4 * len(paired_cases)
    example_condition = Condition('alternating', 1000, 0, 18, 1)
    example = {'condition': example_condition.key}
    for name, expected_flow in (('fixed', 'heat'), ('heat', 'monitor')):
        rows, cost, decision = physical_service(example_condition, name, inspect_grant=(111_625_000, 0))
        recorded_path = paths[example_condition.key, name]
        assert cost == recorded_path['cost']
        assert decision['grant_trace_sha256'] == recorded_path['decision']['grant_trace_sha256']
        grant = decision['inspected']
        assert grant['flow'] == expected_flow and grant['fixed_position']
        assert grant['heat']['current_bounds_B'] == [0, 0]
        assert grant['monitor']['current_bounds_B'][0] > 0
        assert all(grant[flow]['sample_public_ns'] < grant['cut_ns'] for flow in ('heat', 'monitor'))
        example[name] = {'grant': grant, 'monitor': next(row for row in rows if row['flow'] == 'monitor')}
    large_update = example_condition.sources()[1]
    ip_bytes_per_slot = example_condition.tbs - TB_HEAD
    slots_needed = (large_update.radio_bytes + ip_bytes_per_slot - 1) // ip_bytes_per_slot
    batch, slot = divmod(slots_needed - 1, 2)
    earliest_ready = batch * GROUP + (U0, U1)[slot] + SLOT + FEEDBACK
    # At phase zero, the following window starts at the strict 10 ms deadline.
    last_close = 5_000_000 + 419_040
    assert slots_needed == 18 and earliest_ready > last_close and closed_window_losses == 800
    result = {
        'stratum_definition': 'Long-run IP bytes of periodic heat alone vs full physical IP capacity. No guarantee of timely delivery.',
        'paired_conditions': len(paired_cases),
        'totals': [{'stratum': s, 'policy': name, 'gate': gate, **dict(counts)}
                   for (s, name, gate), counts in sorted(totals.items())],
        'first_conflicts': forks,
        'released_reservation_example': example,
        'within_radio_mean_exclusive_phase_zero_bound': {
            'affected_messages': closed_window_losses, 'application_B': large_update.size,
            'IP_B': large_update.radio_bytes, 'whole_slots_needed': slots_needed,
            'earliest_last_packet_ready_after_generation_ns': earliest_ready,
            'last_heat_window_close_before_deadline_ns': last_close,
        },
    }
    (DIRECTORY / 'history.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(f'{len(paired_cases)} input conditions, {len(forks)} first conflicts')


if __name__ == '__main__':
    run()
