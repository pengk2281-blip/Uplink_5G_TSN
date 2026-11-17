"""Reconcile the background radio calendar and foreground IDs, deadlines and counterfactuals."""
from __future__ import annotations

import csv
import gzip
import json
from bisect import bisect_left
from collections import Counter
from hashlib import sha256

from tools.prepare_workcell_gateways import OUT as OLD

OUT = OLD.parent / 'workcell_residual_v1_20261115'
P = 5_000_000
OBS = 120_000
RULES = ('round_robin', 'history')


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def lines(path):
    with gzip.open(path, 'rt', encoding='utf-8') as stream:
        for line in stream:
            yield json.loads(line)


def verify_background(label):
    root = OUT / 'inputs'
    mask = (root / f'{label}.bin').read_bytes()
    meta = read_json(root / f'{label}.json')
    reconstructed = bytearray(121_000)
    total = grants = 0
    size_in_source = []
    with gzip.open(root / f'{label}_grants.csv.gz', 'rt', newline='') as stream:
        for r in csv.DictReader(stream):
            k, pos = int(r['batch']), int(r['position'])
            assert int(r['report_sample_ns']) <= int(r['report_public_ns']) < k * P
            assert pos in (0, 1) and not reconstructed[k] & (1 << pos)
            reconstructed[k] |= 1 << pos
            used = int(r['ip_B_sent'])
            assert 0 <= used <= 9721
            grants += 1
            total += used
            if k < OBS:
                size_in_source.append(used)
    assert bytes(reconstructed) == mask and sha256(mask).hexdigest() == meta['masks_SHA256']
    ledger = meta['costs_including_drain']
    assert (total, grants, 4*grants) == (ledger['ip_B_sent'], ledger['grants'], ledger['CCE'])
    assert total + ledger['final_unsent_ip_B'] == ledger['initial_unsent_ip_B'] + ledger['offered_ip_B']
    totals = {'source_grants': len(size_in_source), 'source_ip_B': sum(size_in_source),
              'max_IP_B_in_one_grant': max(size_in_source), 'source_masks': meta['source_600s'],
              'external_costs_including_drain': ledger}
    if label.startswith('agv_'):
        # Descriptive follow-up. The source's 100 ms report period fixes the lag independently.
        # At cut k-1 the previous cycle's commitment at k-20 is already public.
        prev, actual = mask[:OBS-20], mask[20:OBS]
        totals['previous_100ms_mask_as_one_batch_ahead_forecast'] = {
            'compared_batches': len(actual), 'actual_nonzero': sum(x != 0 for x in actual),
            'exact_masks': sum(a == b for a,b in zip(actual, prev)),
            'exact_on_actual_nonzero': sum(a != 0 and a == b for a,b in zip(actual, prev)),
            'always_free_exact_masks': actual.count(0)}
    return mask, meta, totals


def audit_cases(scenario, segment, mask, meta):
    path = OUT / scenario / segment
    result = read_json(path / 'summary.json')
    original = OLD / f'source_{segment}.csv'
    assert result['mask_sha256'] == sha256(mask).hexdigest()
    assert result['source_sha256'] == sha256(original.read_bytes()).hexdigest()
    with original.open(newline='', encoding='utf-8') as src:
        source = {int(r['id']): r for r in csv.DictReader(src)}
    finish = {rule: {} for rule in RULES}
    for row in lines(path / 'messages.jsonl.gz'):
        rule, key = row['policy'], row['id']
        assert key not in finish[rule]
        r = source[key]
        assert all(row[c] == int(r[c]) for c in ('born_ns','deadline_ns','gateway','payload_B'))
        assert all(row[c] == r[c] for c in ('flow','src','dst'))
        for end, flag in (('end_ns','timely'),('open_end_ns','open_timely')):
            assert row[flag] == (row[end] <= row['deadline_ns'])
            assert row[end] >= row['last_packet_port_ns'] >= row['born_ns']
        finish[rule][key] = row
    assert all(set(finish[p]) == set(source) for p in RULES)
    starts = [k*P + t for k, bits in enumerate(mask) for pos,t in enumerate((4_000_000,4_500_000))
              if not bits & (1 << pos)]
    # A grant cannot help a newly born message if its data slot has already begun.
    # Allow only slots whose data are ready strictly before the deadline. This is a
    # shared supply count before access, allocation and serialization, not service guaranteed to one UE.
    opportunities = {}
    for typ in ('async','periodic'):
        values = [bisect_left(starts, int(r['deadline_ns']) - 1_000_000) -
                  bisect_left(starts, int(r['born_ns'])) for r in source.values() if r['flow'] == typ]
        opportunities[typ] = {'min': min(values), 'max': max(values)}
    journal = {p: Counter() for p in RULES}
    for r in lines(path / 'batches.jsonl.gz'):
        k, p = r['batch'], r['policy']
        assert mask[k] == r['blocked_mask']
        free = 2 - mask[k].bit_count()
        for pos, (gw, used) in enumerate(zip(r['assigned'], r['used_IP_B'])):
            if gw is not None:
                assert not mask[k] & (1 << pos)
                journal[p]['grants'] += 1
            assert 0 <= used <= 9721 and (gw is not None or not used)
            journal[p]['IP_B'] += used
        if k < OBS:
            visible = r['public_gateway_mask'].bit_count()
            journal[p]['positive_choice_contention'] += 0 < free < visible
            journal[p]['zero_free_with_public_demand'] += free == 0 and visible > 0
            journal[p]['policy_rankings_differ_in_this_batch'] += r['assigned'] != r['other_policy_first_same_prefix']
    policy_out = {}
    for p, table in finish.items():
        costs = result['policies'][p]['costs']
        background = meta['costs_including_drain']
        assert costs['grants'] == journal[p]['grants'] and costs['used_IP_B'] == journal[p]['IP_B']
        assert costs['CCE_charged'] + background['CCE'] <= 968000
        assert costs['CCE_available'] == 968000 - background['CCE']
        assert costs['available_positions'] == len(mask)*2 - background['grants']
        assert costs['CCE_charged'] == 4*costs['grants']
        stats = {'batch_totals': dict(journal[p]), 'positive_SR': costs['positive_SR'],
                 'CCE_charged': costs['CCE_charged'], 'gate_flips_vs_open': sum(
                     r['open_timely'] != r['timely'] for r in table.values())}
        for flow in ('periodic','async'):
            rows = [r for r in table.values() if r['flow']==flow]
            tight = min(rows, key=lambda r: r['deadline_ns']-r['end_ns'])
            stats[flow] = {'total': len(rows), 'timely': sum(r['timely'] for r in rows),
                           'min_slack_ns': tight['deadline_ns'] - tight['end_ns'], 'tightest_ID': tight['id']}
        for gw, ref in result['policies'][p]['by_gateway'].items():
            periodic = [r for r in table.values() if r['gateway']==int(gw) and r['flow']=='periodic']
            assert len(periodic)==10 and sum(r['timely'] for r in periodic)==ref['periodic']['timely']
        capture = meta.get('capture_duration_ns')
        if capture is not None:
            stats['deadline_within_capture'] = sum(r['deadline_ns'] <= capture for r in table.values())
            stats['completed_timely_within_capture'] = sum(r['end_ns'] <= capture and r['timely'] for r in table.values())
            stats['outside_capture_deadline_ids'] = sorted(r['id'] for r in table.values() if r['deadline_ns'] > capture)
        policy_out[p] = stats
    delta = {}
    for flow in ('async','periodic'):
        gain, loss = [], []
        for key, left in finish['round_robin'].items():
            right = finish['history'][key]
            if left['flow']==flow and left['timely'] != right['timely']:
                (gain if right['timely'] else loss).append(key)
        ref = result['history_vs_round_robin']['gate'][flow]
        assert (sorted(gain), sorted(loss)) == (sorted(ref['gained']),sorted(ref['lost']))
        delta[flow] = dict(gained=gain,lost=loss)
    forks = read_json(path/'forks.json')
    fork_count, after, before, actions = Counter(), Counter(), Counter(), Counter()
    for f in forks:
        n = f['nomination']
        k, pos = n['batch'],n['decision_position']
        assert n['blocked_mask']==mask[k] and not mask[k] & (1 << pos)
        assert n['alternative_gw'] != n['baseline_gw']
        assert n['alternative_gw'] in n['remaining_candidates']
        assert all(max(v['sr_public_ns'],v['bsr_public_ns']) < n['cut_ns'] for v in n['initial_public'].values())
        for i, step in enumerate(f['next_batches']):
            assert step['batch']==k+i
            for arm in ('baseline','alternative'):
                s=step[arm]
                assert s['blocked_mask']==mask[k+i]
                assert all(g is None for j,g in enumerate(s['scheduled_gws_U0_U1']) if mask[k+i] & (1<<j))
            if i==0:
                assert step['baseline']['at_cut']==step['alternative']['at_cut']
            actions[i] += step['baseline']['scheduled_gws_U0_U1']!=step['alternative']['scheduled_gws_U0_U1']
        any_flip = False
        for row in f['changed_messages']:
            key=row['id']
            assert finish['history'][key]['end_ns']==row['base_end_ns']
            assert row['deadline_ns']==int(source[key]['deadline_ns'])
            changes_status=(row['base_end_ns']<=row['deadline_ns'])!=(row['branch_end_ns']<=row['deadline_ns'])
            any_flip |= changes_status
            destination=after if row['branch_end_ns']>row['base_end_ns'] else before
            if row['branch_end_ns']!=row['base_end_ns']:
                destination[row['flow']]+=1
            expected=f['timely_flips']['gate'][row['flow']]
            assert (key in (expected['gained']+expected['lost'])) == changes_status
        fork_count['trials']+=1
        fork_count['with_gate_flip']+=any_flip
        fork_count['with_async_delivery_time_change']+=any(r['flow']=='async' and r['base_end_ns']!=r['branch_end_ns']
                                                          for r in f['changed_messages'])
    return {'endpoints': policy_out, 'gains_or_losses': delta, 'positions_by_message_window': opportunities,
            'forks': dict(fork_count), 'fork_message_completions_earlier_counting_repeats': dict(before),
            'fork_message_completions_later_counting_repeats': dict(after),
            'forks_with_different_assignments_at_offsets_0_to_4': dict(actions)}


def main():
    records, cases = {}, {}
    for name in ('agv_q1','agv_q3','nist'):
        mask, meta, records[name] = verify_background(name)
        segments = ['q1','q3'] if name=='nist' else [name[-2:]]
        for q in segments:
            case = 'nist' if name=='nist' else 'agv'
            cases[f'{case}/{q}'] = audit_cases(case,q,mask,meta)
    (OUT/'audit.json').write_text(json.dumps({'external': records,'paired': cases},ensure_ascii=False,indent=2)+'\n',
                                 encoding='utf-8')
    print('Verified background timestamps/budgets, original message IDs and endpoints, and complete branch results.')


if __name__=='__main__':
    main()
