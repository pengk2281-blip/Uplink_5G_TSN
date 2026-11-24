"""Paired replay of the existing anonymous occupancy cue at the next frame freeze."""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import ExitStack
from dataclasses import asdict
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from r20_6g_tsn.research.jf_crossframe_budget_v1 import BudgetPlanner
from r20_6g_tsn.research.jf_crossframe_evaluation_v1 import (
    PublicHistory, evaluate_arm, verify_public_history,
)
from r20_6g_tsn.research.jf_crossframe_signal_v1 import make_clock_profile
from r20_6g_tsn.research.jf_industrial_mixed_access_v1 import FRAME_NS, FREEZE_OFFSET_NS
from r20_6g_tsn.research.jf_industrial_mixed_flow_v1 import build_workload, periodic_calendar
from r20_6g_tsn.research.jf_public_wait_v1 import PublicWaitModel
from tools.replay_jf_crossframe import DESIGN, HORIZON, dump, fixed_layout
from tools.replay_jf_generated_count import ARCHIVE, closed, freeze, read_json, summarize
from tools.replay_jf_industrial_mixed import ROOT, canonical, file_hash, write_row, zipped_rows


STUDY = ARCHIVE.parent / 'jf_public_wait_v1'
COUNTS = ARCHIVE.parent / 'jf_generated_count_v1'


def input_hashes():
    archive_run = read_json(ARCHIVE / 'run.json')
    hashes = {name: file_hash(ROOT / name) for name in archive_run['inputs']}
    if hashes != archive_run['inputs']:
        raise ValueError('A frozen clock dependency changed')
    for path in (ARCHIVE / 'run.json', ARCHIVE / 'calibration.json', ARCHIVE / 'pairs.json',
                 COUNTS / 'run.json', STUDY / 'PROTOCOL.md', STUDY / 'registration.json',
                 ROOT / 'tools/replay_jf_generated_count.py', Path(__file__).resolve(),
                 ROOT / 'r20_6g_tsn/research/jf_public_wait_v1.py',
                 ROOT / 'r20_6g_tsn/research/jf_generated_count_signal_v1.py'):
        hashes[path.relative_to(ROOT).as_posix()] = file_hash(path)
    if (file_hash(ARCHIVE / 'calibration.json') != archive_run['calibration_sha256']
            or file_hash(ARCHIVE / 'pairs.json') != archive_run['outputs']['pairs.json']
            or file_hash(STUDY / 'PROTOCOL.md') != read_json(STUDY / 'registration.json')['protocol_sha256']):
        raise ValueError('Calibration, clock reference or registration changed')
    return hashes


def replay(family, seed, radio, planner, quote_model, clock, archive, frames, messages):
    workload = build_workload(family, seed)
    fingerprint = sha256()
    for msg in workload:
        fingerprint.update((canonical(asdict(msg)) + '\n').encode('utf8'))
    if fingerprint.hexdigest() != archive['source_sha256'] or radio != archive['radio_seed']:
        raise ValueError('Source differs from paired clock reference')
    observer = PublicHistory(workload, radio)
    calendar, feedback = [], []
    previous = (None,) * 4
    served = 0
    variation = Counter()
    for frame in range(HORIZON):
        visible = [stat for stat in previous[1:] if stat is not None]
        if any(stat.visible_ns >= freeze(frame) for stat in visible):
            raise AssertionError('Premature observation')
        busy = sum(stat.opened - stat.idle for stat in visible)
        clock_first, public_first = quote_model.quote(frame, len(visible), busy)
        clock_cost = planner.clock_costs[frame]
        if clock_first != clock_cost[0]:
            raise AssertionError('Expected source clock cost mismatch')
        alternative, _ = planner.choose_frame(frame, served)
        chosen, next_served = planner.choose_frame(frame, served, (public_first, *clock_cost[1:]))
        variation['cost_changed'] += int(public_first != clock_first)
        variation['same_prefix_grants_changed'] += int(alternative != chosen)
        variation['same_prefix_group_count_changed'] += int(len(closed(alternative)) != len(closed(chosen)))
        variation['clock_calendar_changed'] += int(chosen != clock[frame])
        write_row(frames, dict(seed=seed, frame=frame, freeze_ns=freeze(frame), served_before=served,
                               previous_observations=[asdict(s) if s is not None else None for s in previous],
                               open_siblings=len(visible), busy_ctus=busy,
                               clock_first=clock_first, public_first=public_first,
                               arms=dict(clock=sorted(clock[frame].items()), public=sorted(chosen.items())),
                               same_prefix_clock=sorted(alternative.items())))
        calendar.append(chosen)
        previous = observer.after_frame(frame, chosen, frame * FRAME_NS + FREEZE_OFFSET_NS)
        feedback.append(previous)
        served = next_served
    if family == 'poisson' and calendar != clock:
        raise AssertionError('Poisson negative control changed schedule')
    event_ids = [msg.mid for msg in workload if msg.kind == 'event']
    clock_result = evaluate_arm(workload, radio, clock)
    public_result = evaluate_arm(workload, radio, calendar) if calendar != clock else clock_result
    verify_public_history(public_result, feedback)
    arms = {name: summarize(result, layout, len(event_ids))
            for name, result, layout in [('clock', clock_result, clock), ('public', public_result, calendar)]}
    for key in ('event_timely', 'flows', 'costs', 'protected_groups'):
        if arms['clock'][key] != archive['arms']['clock'][key]:
            raise ValueError('Clock reference mismatch')
    good = {}
    for name, result in [('clock', clock_result), ('public', public_result)]:
        good[name] = {mid for mid in event_ids if result.outcomes[mid]['timely']}
    for msg in workload:
        outcomes = {}
        for name, result in [('clock', clock_result), ('public', public_result)]:
            entry = result.outcomes[msg.mid]
            outcomes[name] = [entry['completion_ns'], entry['reason']]
        write_row(messages, dict(seed=seed, mid=msg.mid, kind=msg.kind, ue=msg.ue,
                                 generated_ns=msg.generated_ns, deadline_ns=msg.deadline_ns, outcomes=outcomes))
    contrast = dict(rescued=sorted(good['public'] - good['clock']), displaced=sorted(good['clock'] - good['public']),
                    net=len(good['public']) - len(good['clock']))
    return dict(family=family, source_seed=seed, radio_seed=radio, source_sha256=fingerprint.hexdigest(),
                event_total=len(event_ids), arms=arms, contrast=contrast, variation=dict(variation))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=STUDY)
    output = parser.parse_args().output.resolve()
    output.mkdir(exist_ok=True, parents=True)
    names = ('frames.jsonl.gz', 'messages.jsonl.gz', 'pairs.json', 'count_bounds.json', 'run.json')
    if any((output / name).exists() for name in names):
        raise FileExistsError('Use an empty directory to reproduce the comparison')
    inputs = input_hashes()
    started = datetime.now(timezone.utc).isoformat()
    calibration = read_json(ARCHIVE / 'calibration.json')
    archive = {p['source_seed']: p for p in read_json(ARCHIVE / 'pairs.json')}
    with TemporaryDirectory(dir=output) as tmp:
        stage = Path(tmp)
        pairs, bounds = [], {}
        with ExitStack() as stack:
            frames, messages = [stack.enter_context(zipped_rows(stage / name)) for name in names[:2]]
            for family in ('beta', 'poisson'):
                model = PublicWaitModel(calibration, family)
                bounds[family] = model.count_bound()
                clock_costs = make_clock_profile(calibration, family, HORIZON).costs
                planner = BudgetPlanner(periodic_calendar(), HORIZON, clock_costs)
                clock = fixed_layout(planner)
                for fam, seed, radio in DESIGN:
                    if fam == family:
                        pairs.append(replay(family, seed, radio, planner, model, clock, archive[seed],
                                            frames, messages))
                        print(f'{family} {seed} complete', flush=True)
        dump(stage / 'pairs.json', pairs)
        dump(stage / 'count_bounds.json', bounds)
        if inputs != input_hashes():
            raise ValueError('Frozen input changed during replay')
        dump(stage / 'run.json', dict(started_utc=started, finished_utc=datetime.now(timezone.utc).isoformat(),
                                      inputs=inputs, results={name: file_hash(stage / name) for name in names[:-1]}))
        for name in names:
            (stage / name).replace(output / name)


if __name__ == '__main__':
    main()
