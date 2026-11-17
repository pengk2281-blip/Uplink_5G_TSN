"""Gateway scheduling using only the current batch's two-bit external PUSCH occupancy.

A raw mask file has one byte per 5 ms batch, including the common drain.
Bit 0 removes U0, bit 1 removes U1. An unset bit is an available full slot.
The mask reserves data positions; it neither reports external packets to the
gateway policy nor places invented external traffic in the evaluated TSN port.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
from bisect import bisect_left
from collections import Counter
from contextlib import ExitStack
from itertools import groupby
from pathlib import Path
from tempfile import TemporaryDirectory

from tools import check_mira_uplink_service as mira
from tools import replay_workcell_gateways as core


POLICIES = ('round_robin', 'history')


def mask_counts(occupied):
    hist = {str(key): occupied.count(key) for key in range(4)}
    removed = hist['1'] + hist['2'] + 2 * hist['3']
    runs = {str(free): {'batches': 0, 'runs': 0, 'longest_run': 0} for free in range(3)}
    for free, group in groupby(occupied, key=lambda bits: 2 - bits.bit_count()):
        length = sum(1 for _ in group)
        row = runs[str(free)]
        row['batches'] += length
        row['runs'] += 1
        row['longest_run'] = max(row['longest_run'], length)
    return {'batches': len(occupied), 'batch_counts_by_mask': hist,
            'runs_by_residual_slots': runs,
            'blocked_positions': removed, 'residual_positions': 2 * len(occupied) - removed}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def compressed_text(stack, path):
    raw = stack.enter_context(path.open('wb'))
    zipped = stack.enter_context(gzip.GzipFile(filename='', fileobj=raw, mode='wb', compresslevel=3, mtime=0))
    return stack.enter_context(io.TextIOWrapper(zipped, encoding='utf-8', newline='\n'))


def paired_endpoints(reference, compared):
    assert reference.keys() == compared.keys()
    result = {}
    for outlet, flag in (('gate', 'timely'), ('open', 'open_timely')):
        by_class = {}
        for flow in core.CLASSES:
            gained, lost = [], []
            for identity, left in reference.items():
                if left['flow'] != flow:
                    continue
                right = compared[identity]
                if left[flag] != right[flag]:
                    (gained if right[flag] else lost).append(identity)
            by_class[flow] = {'gained': gained, 'lost': lost, 'net': len(gained) - len(lost)}
        result[outlet] = by_class
    return result


def periodic_contract(rows, overrides=None):
    overrides = overrides or {}
    grouped = {}
    for identity, row in rows.items():
        if row['flow'] != 'periodic':
            continue
        status = overrides.get(identity, row['timely'])
        grouped.setdefault(row['gateway'], []).append((row['born_ns'], identity, status))
    result = {}
    for gateway, items in grouped.items():
        streak = longest = timely = 0
        for _, _, ok in sorted(items):
            timely += int(ok)
            streak = 0 if ok else streak + 1
            longest = max(longest, streak)
        result[str(gateway)] = {'generated': len(items), 'timely': timely, 'max_consecutive_misses': longest}
    return result


def meets(reference, witness):
    return all(witness[g]['timely'] >= value['timely'] and
               witness[g]['max_consecutive_misses'] <= value['max_consecutive_misses']
               for g, value in reference.items())


def available_starts(occupied):
    return [batch * core.PERIOD + offset for batch, bits in enumerate(occupied)
            for position, offset in enumerate(core.POSITION_OFFSETS) if not bits & (1 << position)]


def earliest_if_alone(msg, starts, capacity):
    """Relax access, other gateways and FIFO; retain legal slot times, packetization, GCL."""
    start_index = bisect_left(starts, msg.born)
    needed = (msg.radio_bytes + capacity - 1) // capacity
    opportunities = starts[start_index:start_index + needed]
    deadline_cut = bisect_left(starts, msg.due, lo=start_index)
    result = {'required_full_positions': needed, 'residual_position_starts_before_deadline':
              deadline_cut - start_index, 'first_possible_start_ns': opportunities[0] if opportunities else None,
              'earliest_radio_last_packet_ready_ns': None, 'earliest_gate_end_ns': None, 'earliest_open_end_ns': None}
    if len(opportunities) < needed:
        return result
    upload, packets = mira.Upload(msg), []
    for at in opportunities:
        upload.send(capacity, at + core.SLOT + core.FEEDBACK, packets)
    assert upload.sent == msg.radio_bytes
    endpoints = core.endpoints([msg], packets)[msg.key]
    result.update({'earliest_radio_last_packet_ready_ns': endpoints['last_packet_port_ns'],
                   'earliest_gate_end_ns': endpoints['end_ns'], 'earliest_open_end_ns': endpoints['open_end_ns']})
    return result


def late_audit(records, occupied, capacity, arms, branches):
    by_id = {msg.key: msg for msg in records}
    late = sorted({identity for rows in arms.values() for identity, row in rows.items()
                   if not row['timely'] or not row['open_timely']})
    starts = available_starts(occupied) if late else []
    contracts = {name: periodic_contract(arms[name]) for name in POLICIES}
    witness_policies = {name: [] for name in POLICIES}
    for index, item in enumerate(branches):
        gains = item['timely_flips']['gate']['periodic']['gained']
        lost = item['timely_flips']['gate']['periodic']['lost']
        overrides = dict.fromkeys(gains, True)
        overrides.update(dict.fromkeys(lost, False))
        contract = periodic_contract(arms['history'], overrides)
        item['periodic_contract_by_gateway'] = contract
        for name in POLICIES:
            witness_policies[name].append(meets(contracts[name], contract))
    statuses = ('physically_too_late', 'legal_timely_witness', 'possible_by_lower_bound_no_legal_witness')
    labels = {policy: {outlet: Counter(dict.fromkeys(statuses, 0)) for outlet in ('gate', 'open')}
              for policy in POLICIES}
    rows = []
    for identity in late:
        msg = by_id[identity]
        bound = earliest_if_alone(msg, starts, capacity)
        entry = {'id': identity, 'gateway': msg.gateway, 'flow': msg.traffic_class,
                 'born_ns': msg.born, 'deadline_ns': msg.due, 'oracle_lower_bound': bound, 'policies': {}}
        for name in POLICIES:
            r = arms[name][identity]
            entry['policies'][name] = {'end_ns': r['end_ns'], 'open_end_ns': r['open_end_ns']}
            for outlet, flag in (('gate', 'timely'), ('open', 'open_timely')):
                if r[flag]:
                    continue
                physical = bound['earliest_' + outlet + '_end_ns']
                witnesses = []
                for other in POLICIES:
                    if arms[other][identity][flag]:
                        witnesses.append({'run': other, 'periodic_gate_protection_vs_policy':
                                          meets(contracts[name], contracts[other])})
                for i, case in enumerate(branches):
                    original = arms['history'][identity][flag]
                    flips = case['timely_flips'][outlet][r['flow']]
                    timely_in_branch = (original and identity not in flips['lost']) or identity in flips['gained']
                    # When the nominal history path already delivers the ID, that
                    # continuous path is the simpler witness. Retain branch witnesses
                    # as well when they change protection relative to this policy.
                    if timely_in_branch and (not original or not meets(contracts[name], contracts['history'])):
                        witnesses.append({'run': f'fork-{i}', 'batch': case['nomination']['batch'],
                                          'position': case['nomination']['decision_position'],
                                          'periodic_gate_protection_vs_policy': witness_policies[name][i]})
                if ((physical is None and msg.due <= len(occupied) * core.PERIOD)
                        or (physical is not None and physical > msg.due)):
                    assert not witnesses, 'a legal timely path contradicts the relaxed physical lower bound'
                    label = 'physically_too_late'
                elif witnesses:
                    label = 'legal_timely_witness'
                else:
                    label = 'possible_by_lower_bound_no_legal_witness'
                labels[name][outlet][label] += 1
                entry['policies'][name][outlet] = {'classification': label, 'witnesses': witnesses}
        rows.append(entry)
    return {'n_unique_late_ids': len(late), 'counts_by_late_policy': labels, 'records': rows}


def execute(records, occupied, profile, destination, source_sha, mask_sha):
    expected = core.DRAIN_END // core.PERIOD
    if len(occupied) != expected or any(bits > 3 for bits in occupied):
        raise ValueError(f'expected {expected} raw two-bit occupancy bytes including the common drain')
    source_batches = core.SOURCE_END // core.PERIOD
    old_directory = Path(core.__file__).resolve().parents[1] / 'r20_6g_tsn/artifacts/workcell_gateways_v1_20261115'
    if destination.resolve().is_relative_to(old_directory):
        raise ValueError('choose a distinct output directory for the new residual-service replay')
    destination.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination) as temp:
        path = Path(temp)
        summary = {'source_sha256': source_sha, 'mask_sha256': mask_sha, 'profile': profile,
                   'source_end_ns': core.SOURCE_END, 'drain_end_ns': core.DRAIN_END,
                   'mask_in_source': mask_counts(occupied[:source_batches]),
                   'mask_in_drain': mask_counts(occupied[source_batches:]), 'policies': {}}
        arms = {}
        with ExitStack() as stack:
            journal = compressed_text(stack, path / 'batches.jsonl.gz')
            messages = compressed_text(stack, path / 'messages.jsonl.gz')
            for name in POLICIES:
                rows, info = core.run(records, profile, name, journal=journal, occupied=occupied)
                arms[name] = rows
                summary['policies'][name] = core.describe(rows, info)
                for msg in rows.values():
                    core.write_line(messages, dict(profile=profile, policy=name, **msg))
        summary['history_vs_round_robin'] = paired_endpoints(arms['round_robin'], arms['history'])
        assert name == 'history'
        branches = []
        for prefix in info['nominations']:
            revised, new = core.run(records, profile, 'history', force=prefix, occupied=occupied)
            branches.append(core.compare_branch(prefix, arms['history'], info, revised, new))
        audit = late_audit(records, occupied, info['IP_B_per_position'], arms, branches)
        summary['n_forks'] = len(branches)
        summary['late_counts_by_policy'] = audit['counts_by_late_policy']
        core.json_file(path / 'summary.json', summary)
        core.json_file(path / 'forks.json', branches)
        core.json_file(path / 'late_audit.json', audit)
        for item in path.iterdir():
            item.replace(destination / item.name)
    print(f"{profile}: {len(records)} messages, {len(branches)} independent public-prefix branches, "
          f"{audit['n_unique_late_ids']} unique late IDs", flush=True)


def self_test():
    # Toy traffic verifies strict publication at cuts 0, 5 and 10 ms, and one-
    # and zero-position batches without using any research source or its masks.
    records = [core.Record(mira.HEAT, 11 + g, 0, 1000, g, 16 * core.MS) for g in range(2)]
    config = dict(source_end=50 * core.MS, drain_end=100 * core.MS, gateways=2)
    zero = bytes(20)
    for policy in core.MODES:
        legacy, old = core.run(records, 'wide', policy, **config)
        full, new = core.run(records, 'wide', policy, occupied=zero, **config)
        assert full == legacy
        for field in old['costs']:
            assert old['costs'][field] == new['costs'][field]
    for single_mask, position in ((2, 0), (1, 1)):
        # Only one of the two contenders can finish by 16 ms. Keep the
        # other position blocked through the deadline, then drain both.
        bits = bytes([3, 3, single_mask, 3, 3] + [0] * 15)
        arms = {}
        for name in POLICIES:
            stream = io.StringIO()
            arms[name], detail = core.run(records, 'wide', name, journal=stream, occupied=bits, **config)
            observed = [json.loads(line) for line in stream.getvalue().splitlines()]
            for row in observed:
                assert row['blocked_mask'] == bits[row['batch']]
                for pos, chosen in enumerate(row['assigned']):
                    if row['blocked_mask'] & (1 << pos):
                        assert chosen is None and row['used_IP_B'][pos] == 0
            assert not any(gw is not None for row in observed if row['batch'] < 2 for gw in row['assigned'])
            assert detail['costs']['available_positions'] == mask_counts(bits)['residual_positions']
        prefix = detail['nominations'][0]
        assert prefix['batch'] == 2 and prefix['decision_position'] == position
        new, new_info = core.run(records, 'wide', 'history', force=prefix, occupied=bits, **config)
        changed = core.compare_branch(prefix, arms['history'], detail, new, new_info)
        assert len(changed['timely_flips']['gate']['async']['gained']) == 1
        assert len(changed['timely_flips']['gate']['async']['lost']) == 1
        assert len(prefix['public_prefix_sha256']) == 64
        assert changed['next_batches'][0]['baseline']['at_cut'] == changed['next_batches'][0]['alternative']['at_cut']
        report = late_audit(records, bits, detail['IP_B_per_position'], arms, [changed])
        assert report['counts_by_late_policy']['history']['gate']['legal_timely_witness'] == 1
        old_prefix = prefix['public_prefix_sha256']
        future = bits[:7] + bytes([1, 2, 3, 0]) + bits[11:]
        _, next_info = core.run(records, 'wide', 'history', occupied=future, **config)
        assert next_info['nominations'][0]['public_prefix_sha256'] == old_prefix
        dense, dense_info = core.run(records, 'wide', 'history', skip_idle=False, occupied=bits, **config)
        assert dense == arms['history'] and dense_info['costs'] == detail['costs']
        assert dense_info['nominations'] == detail['nominations']
    short = core.Record(mira.HEAT, 77, 0, 100, 0, 3 * core.MS)
    earliest = earliest_if_alone(short, available_starts(bits), detail['IP_B_per_position'])
    assert earliest['earliest_gate_end_ns'] > short.due
    # The two rankings differ after grants rotate in a continuous backlog.
    long = [core.Record(mira.MONITOR, g, 0, 50_000, g, 110 * core.MS) for g in range(3)]
    config.update(gateways=3, drain_end=200 * core.MS)
    _, mixed = core.run(long, 'wide', 'history', occupied=bytes([0, 0, 0, 0, 2] + [0] * 35), **config)
    assert any('last_free_disagreement' in p['labels'] and
               p['alternative_gw'] == p['other_policy_order'][0] for p in mixed['nominations'])
    print('Residual tests passed: all-free regression, both one-slot cases, zero slots, '
          'causal prefixes, contention, disagreement, gated earliest bound and legal witness.', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path)
    parser.add_argument('--mask', type=Path)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--profile', choices=core.PROFILES, default='wide')
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    if args.source is None or args.mask is None or args.out is None:
        parser.error('--source, --mask and --out are required')
    records = core.read_source(args.source)
    occupied = args.mask.read_bytes()
    execute(records, occupied, args.profile, args.out, digest(args.source.read_bytes()), digest(occupied))


if __name__ == '__main__':
    main()
