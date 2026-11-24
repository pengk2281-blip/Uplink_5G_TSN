"""Registered cross-frame comparison with fixed per-episode protected service."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
from datetime import datetime, timezone
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from r20_6g_tsn.research.jf_crossframe_budget_v1 import BudgetPlanner
from r20_6g_tsn.research.jf_crossframe_evaluation_v1 import (
    PublicHistory, evaluate_arm, verify_public_history,
)
from r20_6g_tsn.research.jf_crossframe_signal_v1 import calibrate_public_signal, make_clock_profile
from r20_6g_tsn.research.jf_industrial_mixed_access_v1 import FRAME_NS, FREEZE_OFFSET_NS, RBS
from r20_6g_tsn.research.jf_industrial_mixed_flow_v1 import build_workload, periodic_calendar
from r20_6g_tsn.research.jf_periodic_public_packing_v1 import packed_calendar
from tools.replay_jf_industrial_mixed import ROOT, canonical, file_hash, write_row, zipped_rows


DEST = ROOT / 'r20_6g_tsn/artifacts/jf_crossframe_budget_v1'
HORIZON = 1003
DESIGN = [('beta', 68491101 + k, 78491101 + k) for k in range(8)]
DESIGN += [('poisson', 68491201 + k, 78491201 + k) for k in range(4)]
ARMS = ('packed', 'clock', 'online')
FIXED_COSTS = dict(data_rb_slots=16 * HORIZON, periodic_first=1757, periodic_retries=0,
                   muted_rb_slots=707, gf_open_rb_slots=16 * HORIZON - 2464,
                   directed_grants=1757, directed_result_entries=1757, signaling_slots=3 * HORIZON)


def dump(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def versions():
    research = ROOT / 'r20_6g_tsn/research'
    inputs = [Path(__file__).resolve(), DEST / 'PROTOCOL.md', DEST / 'registration.json',
              research.parent / 'model/cqf_service.py', ROOT / 'reproduction/core/system_model_v3.py',
              ROOT / 'tools/replay_jf_industrial_mixed.py',
              research / 'jf_r20_vq_su_endpoint_timing_diagnostic_v1.py']
    for pattern in ('jf_crossframe_*_v1.py', 'jf_industrial_mixed_*_v1.py',
                    'jf_periodic_public_packing_v1.py', 'jf_periodic_protection_cost_v1.py'):
        inputs.extend(sorted(research.glob(pattern)))
    return {p.relative_to(ROOT).as_posix(): file_hash(p) for p in inputs}


def fixed_layout(planner):
    served = 0
    layout = []
    for f in range(HORIZON):
        grants, served = planner.choose_frame(f, served)
        layout.append(grants)
    if served != len(planner.jobs):
        raise AssertionError('Clock plan omitted periodic updates')
    return layout


def run_pair(family, seed, radio, packed, clock, planner, profile, streams):
    messages, changes, frames = streams
    source = build_workload(family, seed)
    fingerprint = sha256()
    for msg in source:
        fingerprint.update((canonical(asdict(msg)) + '\n').encode())
    observer = PublicHistory(source, radio)
    layout, observations = [], []
    prior = {}
    served = 0
    variation = Counter()
    for f in range(HORIZON):
        costs = profile.current_costs(f, prior)
        prefix_clock, _ = planner.choose_frame(f, served)
        grants, next_served = planner.choose_frame(f, served, costs)
        before = served
        served = next_served
        obs = observer.after_frame(f, grants, f * FRAME_NS + FREEZE_OFFSET_NS)
        mask = {t // RBS for t in grants}
        other = {t // RBS for t in clock[f]}
        variation['frames'] += 1
        variation['own_prefix_history_changes'] += grants != prefix_clock
        variation['different_grants'] += grants != clock[f]
        variation['different_periodic_ids'] += set(grants.values()) != set(clock[f].values())
        variation['different_periodic_count'] += len(grants) != len(clock[f])
        variation['different_group_count'] += len(mask) != len(other)
        variation['different_mask'] += mask != other
        variation['different_mask_same_group_count'] += mask != other and len(mask) == len(other)
        variation['adjusted_cost_frames'] += costs != profile.costs[f]
        write_row(frames, dict(seed=seed, frame=f, served_before=before, previous_open_decodes=prior,
                               clock_costs=profile.costs[f], online_costs=costs,
                               observed_decodes=[x.decoded if x is not None else None for x in obs],
                               grants={name: sorted(row.items()) for name, row in
                                       zip(ARMS, (packed[f], clock[f], grants))},
                               own_prefix_clock=sorted(prefix_clock.items())))
        layout.append(grants)
        observations.append(obs)
        prior = {s: x.decoded for s, x in enumerate(obs) if x is not None}
    if served != len(planner.jobs):
        raise AssertionError('Online plan omitted periodic updates')

    outputs = {}
    arms = {}
    for name, calendar in zip(ARMS, (packed, clock, layout)):
        result = evaluate_arm(source, radio, calendar)
        if name == 'online':
            verify_public_history(result, observations)
        groups = sum(len(set(tile // RBS for tile in g)) for g in calendar)
        if groups != 616 or any(result.costs[k] != v for k, v in FIXED_COSTS.items()):
            raise AssertionError('Mismatched per-arm resources')
        if set(result.outcomes) != {m.mid for m in source}:
            raise AssertionError('Incomplete per-message outcome set')
        flows = {}
        for row in result.outcomes.values():
            if row['kind'] != 'periodic':
                continue
            flow = flows.setdefault(str(row['ue']), dict(generated=0, timely=0, max_delay_ns=None))
            flow['generated'] += 1
            flow['timely'] += row['timely']
            if row['completion_ns'] is not None:
                delay = row['completion_ns'] - row['generated_ns']
                flow['max_delay_ns'] = max(flow['max_delay_ns'] or 0, delay)
            if row['timely'] != (row['completion_ns'] is not None and
                                 row['completion_ns'] <= row['deadline_ns']):
                raise AssertionError('Periodic completion and endpoint judgement differ')
        event_timely = sum(o['timely'] for o in result.outcomes.values() if o['kind'] == 'event')
        arms[name] = dict(event_timely=event_timely, protected_groups=groups, flows=flows,
                          costs=result.costs, coverage=result.coverage)
        outputs[name] = result.outcomes
    for m in source:
        write_row(messages, dict(seed=seed, mid=m.mid, kind=m.kind, ue=m.ue, generated_ns=m.generated_ns,
                                 deadline_ns=m.deadline_ns, outcomes={n: [outputs[n][m.mid]['completion_ns'],
                                 outputs[n][m.mid]['reason']] for n in ARMS}))
    good = {n: {mid for mid,o in outputs[n].items() if o['kind'] == 'event' and o['timely']} for n in ARMS}
    contrasts = {}
    for a, b in combinations(ARMS, 2):
        rescued, displaced = sorted(good[b] - good[a]), sorted(good[a] - good[b])
        write_row(changes, dict(seed=seed, reference=a, target=b, rescued=rescued, displaced=displaced))
        contrasts[b + '_vs_' + a] = dict(rescued=len(rescued), displaced=len(displaced),
                                         net=len(rescued) - len(displaced))
    return dict(family=family, source_seed=seed, radio_seed=radio, source_sha256=fingerprint.hexdigest(),
                event_total=sum(m.kind == 'event' for m in source), arms=arms, contrasts=contrasts,
                online_vs_clock_frames=dict(variation))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--calibrate-only', action='store_true')
    args = parser.parse_args()
    registration = json.loads((DEST / 'registration.json').read_text(encoding='utf-8'))
    if file_hash(DEST / 'PROTOCOL.md') != registration['protocol_sha256']:
        raise ValueError('Registration differs from the frozen protocol')
    hashes = versions()
    cal_path = DEST / 'calibration.json'
    if cal_path.exists():
        model = json.loads(cal_path.read_text(encoding='utf-8'))
        for path, h in model['source_versions'].items():
            if file_hash(ROOT / path) != h:
                raise ValueError('Calibration dependency changed: ' + path)
    else:
        model = calibrate_public_signal()
        # Calibration is independent of the choice of policy and evaluation runner.
        model['source_versions'] = {k:v for k,v in hashes.items() if any(
            t in k for t in ('crossframe_signal', 'mixed_access', 'mixed_flow', 'periodic_protection_cost',
                             'system_model_v3', 'cqf_service', 'PROTOCOL.md'))}
        dump(cal_path, model)
        print('Old-source calibration verified and saved', flush=True)
    if args.calibrate_only:
        return
    children = ('pairs.json', 'messages.jsonl.gz', 'frames.jsonl.gz', 'changed_ids.jsonl.gz')
    if any((DEST / name).exists() for name in (*children, 'run.json')):
        raise FileExistsError('Registered evaluation artifacts already exist')
    jobs = periodic_calendar()
    packed = packed_calendar(jobs, HORIZON)
    started = datetime.now(timezone.utc).isoformat()
    with TemporaryDirectory(dir=DEST) as folder:
        stage = Path(folder)
        pairs = []
        with zipped_rows(stage / children[1]) as mt, zipped_rows(stage / children[2]) as ft, \
                zipped_rows(stage / children[3]) as ct:
            for family in ('beta', 'poisson'):
                profile = make_clock_profile(model, family, HORIZON)
                planner = BudgetPlanner(jobs, HORIZON, profile.costs)
                if planner.minimum_groups != 616:
                    raise AssertionError('Independent planner does not recover the registered minimum')
                clock = fixed_layout(planner)
                for fam, seed, radio in DESIGN:
                    if fam == family:
                        pairs.append(run_pair(fam, seed, radio, packed, clock, planner, profile, (mt, ct, ft)))
                        print(f'{fam} {seed} complete', flush=True)
        dump(stage / 'pairs.json', pairs)
        if hashes != versions():
            raise ValueError('Registered implementation changed during evaluation')
        dump(stage / 'run.json', dict(started_utc=started, finished_utc=datetime.now(timezone.utc).isoformat(),
                                     protocol_sha256=registration['protocol_sha256'], inputs=hashes,
                                     outputs={p:file_hash(stage / p) for p in children},
                                     calibration_sha256=file_hash(cal_path)))
        for name in (*children, 'run.json'):
            (stage / name).replace(DEST / name)


if __name__ == '__main__':
    main()
