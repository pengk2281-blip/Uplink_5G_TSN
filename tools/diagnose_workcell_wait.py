"""Run the registered matched-capacity eight-message diagnostic, with segment-end settlement."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from tools import audit_workcell_wait_forks as paired
from tools import replay_workcell_service_debt as replay
from tools import workcell_wait_evidence as evidence


DEST = replay.ARTIFACTS / 'workcell_wait_forks_v1'
POLICIES = ('debt', 'round_robin', 'history')
core = replay.core


def completing_grant(run, row):
    grants = run.grants[row['gateway']]
    grant, = (g for g in grants if g['ready_ns'] == row['last_packet_port_ns'])
    return grant


def live_report_ids(rows, cut):
    return [r['id'] for r in rows if r['flow'] == 'periodic' and r['born_ns'] <= cut < r['deadline_ns']]


def timely_controls(run, case, slot):
    baseline = run.choices[slot]
    target = baseline['public_gateways'][case['gateway']]
    matches = []
    for row in run.rows.values():
        if row['flow'] != 'async' or not row['timely']:
            continue
        tx = row['last_packet_port_ns'] - core.SLOT - core.FEEDBACK
        for batch in range(row['born_ns'] // core.PERIOD, tx // core.PERIOD + 1):
            cut = batch * core.PERIOD
            if (cut < row['born_ns'] or cut < core.SECOND or
                    (cut - core.SECOND) % (60 * core.SECOND) >= 500 * core.MS):
                continue
            for pos, offset in enumerate(core.POSITION_OFFSETS):
                if cut + offset >= tx:
                    continue
                choice = run.choices.get((batch, pos))
                gw = row['gateway']
                if not choice or gw == choice['chosen'] or gw not in choice['candidates']:
                    continue
                gw_state = choice['public_gateways'][gw]
                if (gw_state['source'] != target['source'] or
                        bool(gw_state['pending_grant_count']) != bool(target['pending_grant_count'])):
                    continue
                diff = abs(gw_state['wait_ns'] - target['wait_ns'])
                matches.append(((diff, batch, pos, gw, row['id']), choice, gw_state, row))
    if not matches:
        return None
    key, choice, state, row = min(matches, key=lambda entry: entry[0])
    return dict(id=row['id'], gateway=row['gateway'], batch=choice['batch'], position=choice['position'],
                matched_message_ids=len({entry[3]['id'] for entry in matches}),
                matched_message_positions=len(matches), wait_difference_ns=key[0], public_gateway=state,
                cut_ns=choice['cut_ns'], chosen=choice['chosen'], history_choice=choice['history_choice'],
                endpoint=row)


def segment_result(segment):
    runs = {p: paired.trace(segment, p) for p in POLICIES}
    base = runs['debt']
    cases = evidence.describe_misses({p: run.rows for p, run in runs.items()}, base.choices, base.grants)
    miss_ids = [case['id'] for case in cases]
    if len(miss_ids) != {'q1': 6, 'q3': 2}[segment] or len(set(miss_ids)) != len(miss_ids):
        raise AssertionError('unexpected number of debt misses')
    branches = {}

    def branch_at(slot, gateway):
        batch, pos = slot
        key = f'{batch}/U{pos}/G{gateway}'
        if key not in branches:
            periodic_ids = live_report_ids(base.rows.values(), batch * core.PERIOD)
            branches[key] = paired.fork(segment, base, batch, pos, gateway, miss_ids + periodic_ids)
        return key, branches[key]

    for case in cases:
        identity, gw = case['id'], case['gateway']
        row = base.rows[identity]
        case['completing_grant_by_policy'] = {p: completing_grant(run, run.rows[identity])
                                              for p, run in runs.items()}
        case['attempts'] = []
        for slot in evidence.latest_slots(row):
            slot = tuple(slot)
            choice = base.choices.get(slot)
            if not choice or gw not in choice['candidates'] or gw == choice['chosen']:
                continue
            key, branch = branch_at(slot, gw)
            attempt = dict(target_branch=key, public_choice=choice)
            history = choice['history_choice']
            if history == gw:
                attempt['history_branch'] = key
            elif history == choice['chosen']:
                attempt['history_branch'] = 'same_as_debt'
            else:
                attempt['history_branch'], _ = branch_at(slot, history)
            attempt['target_timely_after'] = branch['endpoints'][str(identity)]['after']['timely']
            case['attempts'].append(attempt)
            if attempt['target_timely_after']:
                case['last_verified_slot'] = list(slot)
                break
        first = case['last_alternative_slot']
        case['timely_control'] = timely_controls(base, case, tuple(first)) if first else None
    summaries = {p: replay.describe(run.rows, run.costs) for p, run in runs.items()}
    return dict(segment=segment, source_sha256=base.source_sha256, policies=summaries,
                missed_ids=miss_ids, messages=cases, branches=branches)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=DEST)
    args = parser.parse_args()
    for segment in ('q1', 'q3'):
        result = segment_result(segment)
        args.output_dir.mkdir(parents=True, exist_ok=True)
        path = args.output_dir / f'{segment}.json'
        receipt = json.dumps(result, ensure_ascii=False, allow_nan=False, separators=(',', ':')) + '\n'
        if path.exists():
            if path.read_text(encoding='utf8') != receipt:
                raise ValueError(f'archived result differs: {path}')
        else:
            with path.open('x', encoding='utf8', newline='\n') as stream:
                stream.write(receipt)
        print(segment, 'missed', result['missed_ids'], 'distinct forks', len(result['branches']), flush=True)


if __name__ == '__main__':
    main()
