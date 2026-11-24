"""Fit an old-data-only correction, freeze public calendars, and run paired scheduling."""
import argparse
import gzip
import json
from collections import Counter
from datetime import datetime, timezone
from itertools import groupby
from pathlib import Path
from tempfile import TemporaryDirectory

from r20_6g_tsn.research import jf_industrial_mixed_access_v1 as air
from r20_6g_tsn.research.jf_crossframe_budget_v1 import BudgetPlanner
from r20_6g_tsn.research.jf_crossframe_signal_v1 import make_clock_profile
from r20_6g_tsn.research.jf_deferred_spill_model_v1 import MAX_GAP, SpillModel
from r20_6g_tsn.research.jf_deferred_spill_planner_v1 import SpillPlanner
from r20_6g_tsn.research.jf_industrial_mixed_flow_v1 import build_workload, periodic_calendar
from tools.account_jf_deferred_first import ART, roll
from tools.replay_jf_crossframe import fixed_layout
from tools.replay_jf_ctu_allocation import HORIZON, OUTCOME_FIELDS
from tools.replay_jf_industrial_mixed import ROOT, canonical, file_hash, write_row, zipped_rows

DEST = ART / 'jf_deferred_spill_v1'
PAST = ART / 'jf_deferred_first_access_v1'
OLD_CURVE = ART / 'jf_crossframe_budget_v1/calibration.json'
ARMS = ('wait_clock', 'wait_history', 'wait_old_clock')


def utc():
    return datetime.now(timezone.utc).isoformat()


def dump(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n', encoding='utf8')


def open_forecasts(model, frame, gap, grants):
    closed = {tile // air.RBS for tile in grants}
    predictions, open_gaps = {}, {}
    for slot in range(air.DATA_SLOTS):
        if slot in closed:
            gap = min(MAX_GAP, gap + 1)
        else:
            open_gaps[slot] = gap
            predictions[slot] = model.expected_decoded(air.DATA_SLOTS * frame + slot, gap)
            gap = 0
    return gap, predictions, open_gaps


def residual(decodes, expected):
    if decodes.keys() != expected.keys():
        raise ValueError('open mask differs from preceding broadcast')
    return (sum(decodes.values()) - sum(expected.values())) / (1 + sum(expected.values()))


class PublicInput:
    @staticmethod
    def current_costs(frame, previous_decodes):
        # This is the entire feedback channel of the frozen roll() interface.
        return previous_decodes


class CommittedCalendar:
    def __init__(self, layout):
        self.layout = layout

    def choose_frame(self, frame, served, unused):
        if unused is not None:
            raise ValueError('static policy was given feedback')
        grants = self.layout[frame]
        return grants, served + len(grants)


class HistoryCalendar:
    def __init__(self, planner, slope):
        self.planner = planner
        self.slope = slope
        self.gap = 0
        self.previous_expected = {}
        self.decisions = []

    def choose_frame(self, frame, served, decoded):
        if frame != len(self.decisions):
            raise ValueError('out-of-order policy call')
        x = residual(decoded, self.previous_expected)
        scale = min(2.0, max(0.5, 1 + self.slope * x))
        clock, _, _ = self.planner.choose(frame, served, self.gap)
        grants, done, gap = self.planner.choose(frame, served, self.gap, scale)
        recounted, expectation, open_gaps = open_forecasts(self.planner.model, frame, self.gap, grants)
        if gap != recounted:
            raise ValueError('closure history mismatch')
        self.decisions.append(dict(served_before=served, gap_before=self.gap, scale=scale, residual=x,
                                   previous_expected_decodes=self.previous_expected,
                                   same_prefix_clock_grants=sorted(clock.items()), actual_open_gaps=open_gaps))
        self.gap, self.previous_expected = gap, expectation
        return grants, done


def old_seed_stream(path):
    with gzip.open(path, 'rt', encoding='utf8') as stream:
        for seed, rows in groupby(map(json.loads, stream), key=lambda r:r['seed']):
            yield seed, rows


def fit_history(models, old_runs):
    sums = {family:Counter() for family in models}
    seen = set()
    frames = old_seed_stream(PAST / 'frames.jsonl.gz')
    messages = old_seed_stream(PAST / 'messages.jsonl.gz')
    for (seed, frows), (other, mrows) in zip(frames, messages, strict=True):
        if seed != other or seed not in old_runs or seed in seen:
            raise ValueError('calibration cannot mix source IDs')
        seen.add(seed)
        family = old_runs[seed]['family']
        model, s = models[family], sums[family]
        nominal = Counter(air.access_frame_slot(m['generated_ns'])[0] for m in mrows if m['kind']=='event')
        expected, gap = {}, 0
        for f, row in enumerate(frows):
            old = row['arms']['wait_clock']
            if f != row['frame'] or old['freeze_ns'] != f*air.FRAME_NS - 250000:
                raise ValueError('old-source decision time mismatch')
            x = residual({int(k):v for k,v in old['prior'].items()}, expected)
            mu = sum(model.mean_eligible(4*f+j, 0) for j in range(4))
            if mu > 0:
                s['frames'] += 1
                s['numerator'] += x * (nominal[f] - mu)
                s['denominator'] += mu * x*x
            gap, expected, _ = open_forecasts(model, f, gap, dict(old['grants']))
    if seen != old_runs.keys():
        raise ValueError('incomplete calibration sources')
    return {family:dict(v, b=v['numerator']/v['denominator'] if v['denominator'] else 0.0)
            for family,v in sums.items()}


def calendars(planners, old_planners):
    layouts, public_rows = {}, {}
    for family,p in planners.items():
        served, gap, previous_expected = 0, 0, {}
        clock, rows = [], []
        for frame in range(HORIZON):
            grants, done, after = p.choose(frame, served, gap)
            recounted, expected, open_gaps = open_forecasts(p.model, frame, gap, grants)
            if after != recounted:
                raise ValueError('static closure history mismatch')
            clock.append(grants)
            rows.append(dict(served_before=served, gap_before=gap, scale=1.0, residual=0.0,
                             previous_expected_decodes=previous_expected,
                             same_prefix_clock_grants=sorted(grants.items()), actual_open_gaps=open_gaps))
            served, gap, previous_expected = done, after, expected
        old = fixed_layout(old_planners[family])
        if served != len(p.jobs) or p.minimum_groups != 616:
            raise ValueError('incomplete static calendar')
        layouts[family] = dict(wait_clock=clock, wait_old_clock=old)
        public_rows[family] = rows
    return layouts, public_rows


def inputs():
    past = json.loads((PAST / 'results.json').read_bytes())
    for rel,digest in past['inputs'].items():
        if file_hash(ROOT / rel) != digest:
            raise ValueError('prior execution dependency changed: ' + rel)
    for name,digest in past['trace_hashes'].items():
        if file_hash(PAST / name) != digest:
            raise ValueError('prior calibration trace changed: ' + name)
    files = [Path(__file__).resolve(), DEST/'registration.json', OLD_CURVE, PAST/'results.json',
             ROOT/'r20_6g_tsn/research/jf_deferred_spill_model_v1.py',
             ROOT/'r20_6g_tsn/research/jf_deferred_spill_planner_v1.py']
    # Prior manifest also anchors the frozen simulator, planner and receiver.
    earlier = json.loads((ART/'jf_ctu_allocation_v1/run.json').read_bytes())
    for rel,digest in earlier['inputs'].items():
        if rel.endswith('.py') and file_hash(ROOT / rel) != digest:
            raise ValueError('prior radio/endpoint dependency changed: ' + rel)
    return {p.relative_to(ROOT).as_posix():file_hash(p) for p in files}


def run_pair(pair, p, layout, static_rows, slope, msg_stream, frame_stream):
    family, seed, radio = pair['family'], pair['seed'], pair['radio']
    source = build_workload(family, seed)
    live = HistoryCalendar(p, slope)
    all_out, all_frames, stats = {}, {}, {}
    for arm in ARMS:
        policy = live if arm == 'wait_history' else CommittedCalendar(layout[arm])
        all_out[arm], all_frames[arm], stats[arm] = roll(source, radio, PublicInput(), policy, arm)
    for f in range(HORIZON):
        all_frames['wait_history'][f].update(live.decisions[f])
        all_frames['wait_clock'][f].update(static_rows[f])
        write_row(frame_stream, dict(seed=seed, frame=f, arms={k:all_frames[k][f] for k in ARMS}))
    comparison = Counter()
    for m in source:
        rows = {k:all_out[k][m.mid] for k in ARMS}
        write_row(msg_stream, dict(seed=seed, mid=m.mid, kind=m.kind, ue=m.ue, generated_ns=m.generated_ns,
                                   deadline_ns=m.deadline_ns, arms=rows))
        if m.kind == 'event':
            comparison[rows['wait_clock'][7] + ' -> ' + rows['wait_history'][7]] += 1
    return dict(family=family, seed=seed, radio=radio, arms=stats, comparison=comparison)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=DEST)
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    registration = json.loads((DEST/'registration.json').read_bytes())
    hashes = inputs()
    past = json.loads((PAST/'results.json').read_bytes())['results']
    old_runs = {r['seed']:r for r in past}
    pairs = registration['pairs']
    old_keys = {r[k] for r in past for k in ('seed','radio')}
    new_keys = [r[k] for r in pairs for k in ('seed','radio')]
    if old_keys.intersection(new_keys) or len(set(new_keys)) != len(new_keys):
        raise ValueError('non-independent pairing')
    curve = json.loads(OLD_CURVE.read_bytes())
    models, planners, old_planners = {}, {}, {}
    for family in ('beta','poisson'):
        m = models[family] = SpillModel(family, HORIZON, curve)
        planners[family] = SpillPlanner(periodic_calendar(), HORIZON, m)
        old_profile = make_clock_profile(curve, family, HORIZON)
        old_planners[family] = BudgetPlanner(periodic_calendar(), HORIZON, old_profile.costs)
    layouts, static_rows = calendars(planners, old_planners)
    serialize = {family:{arm:[sorted(g.items()) for g in layout] for arm,layout in arms.items()}
                 for family,arms in layouts.items()}
    freeze = out/'static_calendars.json'
    calibration = out/'calibration.json'
    if not calibration.exists():
        with TemporaryDirectory(dir=out) as td:
            stage = Path(td)
            dump(stage/freeze.name, serialize)
            history = fit_history(models, old_runs)
            dump(stage/calibration.name, dict(inputs=hashes, frozen_utc=utc(),
                 history=history, old_source_ids=sorted(old_runs), calendars_sha256=file_hash(stage/freeze.name)))
            (stage/freeze.name).replace(freeze)
            (stage/calibration.name).replace(calibration)
    frozen = json.loads(calibration.read_bytes())
    if (frozen['inputs'] != hashes or file_hash(freeze) != frozen['calendars_sha256'] or
        canonical(json.loads(freeze.read_bytes())) != canonical(serialize)):
        raise ValueError('calibration or pre-committed calendars changed')
    if args.prepare_only:
        print('Registered schedules and old-only calibration frozen', flush=True)
        return
    names = ['messages.jsonl.gz', 'frames.jsonl.gz', 'results.json']
    if any((out/n).exists() for n in names):
        raise FileExistsError('Use a separate directory for reproduction')
    started = utc()
    with TemporaryDirectory(dir=out) as tmp:
        stage = Path(tmp)
        runs = []
        with zipped_rows(stage/names[0]) as ms, zipped_rows(stage/names[1]) as fs:
            for pair in pairs:
                fam = pair['family']
                runs.append(run_pair(pair, planners[fam], layouts[fam], static_rows[fam],
                                     frozen['history'][fam]['b'], ms, fs))
                print(f"{pair['seed']} settled", flush=True)
        if inputs() != hashes:
            raise ValueError('execution dependencies changed during evaluation')
        dump(stage/names[2], dict(started_utc=started, completed_utc=utc(), inputs=hashes,
                                  calibration_sha256=file_hash(calibration), outcome_fields=OUTCOME_FIELDS,
                                  trace_hashes={n:file_hash(stage/n) for n in names[:2]}, runs=runs))
        for n in names:
            (stage/n).replace(out/n)


if __name__ == '__main__':
    main()
