"""Registered experiment on conserved CTU shares with periodic endpoint protection."""
import argparse
from collections import Counter
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from r20_6g_tsn.research.jf_crossframe_budget_v1 import BudgetPlanner
from r20_6g_tsn.research.jf_crossframe_signal_v1 import make_clock_profile
from r20_6g_tsn.research.jf_ctu_episode_v1 import run_arm
from r20_6g_tsn.research.jf_ctu_policy_v1 import Policy, calibrate
from r20_6g_tsn.research.jf_industrial_mixed_flow_v1 import build_workload, periodic_calendar
from tools.replay_jf_crossframe import fixed_layout
from tools.replay_jf_industrial_mixed import ROOT, canonical, file_hash, write_row, zipped_rows


DEST = ROOT / 'r20_6g_tsn/artifacts/jf_ctu_allocation_v1'
OLD = DEST.parent / 'jf_crossframe_budget_v1'
HORIZON = 1003
ARMS = ('fixed', 'debt', 'clock_ctu', 'joint', 'shadow')
CONTRASTS = (('fixed', 'joint'), ('debt', 'joint'), ('clock_ctu', 'joint'), ('shadow', 'joint'),
             ('fixed', 'debt'), ('debt', 'clock_ctu'))
DESIGN = [('beta', 69531101 + k, 79531101 + k) for k in range(8)]
DESIGN += [('poisson', 69531201 + k, 79531201 + k) for k in range(4)]
OUTCOME_FIELDS = ('tx_frame', 'slot', 'rb', 'signature', 'radio_reason', 'gateway_ns', 'completion_ns', 'reason')
BUDGET = dict(protected_groups=616, periodic_first=1757, periodic_retries=0, directed_grants=1757,
              muted_rb_slots=707, data_rb_slots=16 * HORIZON, gf_open_rb_slots=16 * HORIZON - 2464,
              gf_ctus=(16 * HORIZON - 2464) * 4, signaling_slots=3 * HORIZON,
              frame_configurations=HORIZON, control_menu_bits=4 * HORIZON, extra_replicas=0)


def now():
    return datetime.now(timezone.utc).isoformat()


def dump(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf8')


def inputs():
    research = ROOT / 'r20_6g_tsn/research'
    files = [Path(__file__).resolve(), OLD / 'calibration.json', OLD / 'run.json',
             OLD.parent / 'jf_periodic_protection_cost_v1/comparison.json',
             ROOT / 'tools/replay_jf_crossframe.py', ROOT / 'tools/replay_jf_industrial_mixed.py',
             research / 'jf_periodic_public_packing_v1.py', research / 'jf_periodic_protection_cost_v1.py',
             research / 'jf_r20_vq_su_endpoint_timing_diagnostic_v1.py',
             research.parent / 'model/cqf_service.py', ROOT / 'reproduction/core/system_model_v3.py',
             DEST / 'registration.json', DEST / 'PROTOCOL.md']
    for pattern in ('jf_ctu_*_v1.py', 'jf_crossframe_*_v1.py', 'jf_industrial_mixed_*_v1.py'):
        files.extend(sorted(research.glob(pattern)))
    return {p.relative_to(ROOT).as_posix(): file_hash(p) for p in files}


def summarize(outcomes, costs, event_total):
    if any(costs[k] != v for k,v in BUDGET.items()) or costs['gf_attempts'] + costs['gf_blocked'] != event_total:
        raise ValueError('Incomplete or unequal budget')
    event_reasons, flow_table, misses = Counter(), {}, {}
    for mid,row in outcomes.items():
        end = row['completion_ns']
        if row['timely'] != (end is not None and end <= row['deadline_ns']):
            raise ValueError('Inconsistent endpoint')
        if row['kind'] == 'event':
            event_reasons[row['reason']] += 1
        else:
            flow = flow_table.setdefault(str(row['ue']), dict(generated=0, timely=0, max_delay_ns=None))
            flow['generated'] += 1
            flow['timely'] += row['timely']
            if end is not None:
                flow['max_delay_ns'] = max(flow['max_delay_ns'] or 0, end - row['generated_ns'])
            if not row['timely']:
                misses[mid] = row
    if sum(event_reasons.values()) != event_total or len(flow_table) != 10:
        raise ValueError('Incomplete message/flow census')
    return dict(costs=costs, event_timely=event_reasons['on_time'], event_reasons=dict(event_reasons),
                flows=flow_table, periodic_misses=misses)


def run_pair(family, seed, radio, planner, profile, policy, fixed, streams):
    mf, ff, cf = streams
    source = build_workload(family, seed)
    fingerprint = sha256()
    for m in source:
        fingerprint.update((canonical(vars(m)) + '\n').encode())
    event_total = sum(m.kind == 'event' for m in source)
    arms, by_arm, traces = {}, {}, {}
    for arm in ARMS:
        calendar = [dict(row['grants']) for row in traces['joint']] if arm == 'shadow' else fixed
        outcomes, costs, frames = run_arm(source, radio, planner, profile, policy,
                                          'fixed' if arm == 'shadow' else arm, calendar)
        arms[arm] = summarize(outcomes, costs, event_total)
        by_arm[arm] = outcomes
        traces[arm] = frames
    for f in range(HORIZON):
        write_row(ff, dict(seed=seed, frame=f, arms={name:traces[name][f] for name in ARMS}))
    for m in source:
        write_row(mf, dict(seed=seed, mid=m.mid, ue=m.ue, kind=m.kind, generated_ns=m.generated_ns,
                           deadline_ns=m.deadline_ns, outcomes={
                               a:[by_arm[a][m.mid][k] for k in OUTCOME_FIELDS] for a in ARMS}))
    contrasts = {}
    for base, target in CONTRASTS:
        matrix, rescued, displaced = Counter(), [], []
        for m in source:
            if m.kind != 'event':
                continue
            a, b = by_arm[base][m.mid], by_arm[target][m.mid]
            matrix[a['reason'] + ' -> ' + b['reason']] += 1
            if a['timely'] != b['timely']:
                (rescued if b['timely'] else displaced).append(m.mid)
        if len(rescued) - len(displaced) != arms[target]['event_timely'] - arms[base]['event_timely']:
            raise ValueError('Net count and complete-message ledger disagree')
        write_row(cf, dict(seed=seed, reference=base, target=target, rescued=rescued, displaced=displaced))
        contrasts[target + '_vs_' + base] = dict(net=len(rescued)-len(displaced), rescued=len(rescued),
                                                  displaced=len(displaced), transitions=dict(matrix))
    return dict(family=family, source_seed=seed, radio_seed=radio, source_sha256=fingerprint.hexdigest(),
                event_total=event_total, arms=arms, contrasts=contrasts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=DEST,
                        help='Separate writable output directory for independent reproduction')
    parser.add_argument('--calibrate-only', action='store_true')
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    reg = json.loads((DEST / 'registration.json').read_text(encoding='utf8'))
    if reg['protocol_sha256'] != file_hash(DEST / 'PROTOCOL.md'):
        raise ValueError('Registration and protocol differ')
    hashes = inputs()
    if json.loads((OLD / 'run.json').read_text(encoding='utf8'))['calibration_sha256'] != file_hash(OLD / 'calibration.json'):
        raise ValueError('Old period-cost model was modified')
    names = ('pairs.json', 'messages.jsonl.gz', 'frames.jsonl.gz', 'changed_ids.jsonl.gz')
    model_path = out / 'calibration.json'
    if any((out / name).exists() for name in (*names, 'run.json')):
        raise FileExistsError('Use an empty output directory for an independent reproduction')
    if model_path.is_file():
        calibration = json.loads(model_path.read_text(encoding='utf8'))
        if calibration['source_versions'] != hashes:
            raise ValueError('Implementation differs from saved calibration')
    else:
        start = now()
        calibration = calibrate()
        calibration.update(started_utc=start, finished_utc=now(), source_versions=hashes)
        if hashes != inputs():
            raise ValueError('Inputs changed during calibration')
        with TemporaryDirectory(dir=out) as tmp:
            tmp_path = Path(tmp) / 'calibration.json'
            dump(tmp_path, calibration)
            tmp_path.replace(model_path)
        print('Old-source calibration verified', flush=True)
    if args.calibrate_only:
        return
    period_model = json.loads((OLD / 'calibration.json').read_text(encoding='utf8'))
    start = now()
    with TemporaryDirectory(dir=out) as tmp:
        stage = Path(tmp)
        pairs = []
        with zipped_rows(stage / names[1]) as mf, zipped_rows(stage / names[2]) as ff, \
                zipped_rows(stage / names[3]) as cf:
            for family in ('beta','poisson'):
                profile = make_clock_profile(period_model, family, HORIZON)
                planner = BudgetPlanner(periodic_calendar(), HORIZON, profile.costs)
                if planner.minimum_groups != 616:
                    raise ValueError('Unexpected periodic budget')
                policy = Policy(calibration, family, HORIZON)
                fixed = fixed_layout(planner)
                for fam, seed, radio in DESIGN:
                    if fam == family:
                        pairs.append(run_pair(family, seed, radio, planner, profile, policy, fixed, (mf, ff, cf)))
                        print(f'{family} {seed} paired', flush=True)
        if hashes != inputs():
            raise ValueError('Implementation changed during evaluation')
        dump(stage / names[0], pairs)
        dump(stage / 'run.json', dict(started_utc=start, finished_utc=now(), inputs=hashes,
                                     outcome_fields=OUTCOME_FIELDS, calibration_sha256=file_hash(model_path),
                                     results={k:file_hash(stage / k) for k in names}))
        for name in (*names, 'run.json'):
            (stage / name).replace(out / name)


if __name__ == '__main__':
    main()
