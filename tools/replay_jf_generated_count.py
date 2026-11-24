"""Old-source, paired diagnostic of the exact count observed at each freeze."""
from __future__ import annotations

import argparse
from bisect import bisect_left
from collections import Counter
from contextlib import ExitStack
from dataclasses import asdict
from datetime import datetime, timezone
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from r20_6g_tsn.research.jf_crossframe_budget_v1 import BudgetPlanner
from r20_6g_tsn.research.jf_crossframe_evaluation_v1 import evaluate_arm
from r20_6g_tsn.research.jf_crossframe_signal_v1 import make_clock_profile
from r20_6g_tsn.research.jf_generated_count_planner_v1 import CountPlanner
from r20_6g_tsn.research.jf_generated_count_signal_v1 import CountCostModel
from r20_6g_tsn.research.jf_industrial_mixed_access_v1 import FRAME_NS, FREEZE_OFFSET_NS, RBS
from r20_6g_tsn.research.jf_industrial_mixed_flow_v1 import build_workload, periodic_calendar
from tools.replay_jf_crossframe import DESIGN, FIXED_COSTS, HORIZON, dump
from tools.replay_jf_industrial_mixed import ROOT, canonical, file_hash, write_row, zipped_rows


STUDY = ROOT / 'r20_6g_tsn/artifacts/jf_generated_count_v1'
ARCHIVE = STUDY.parent / 'jf_crossframe_budget_v1'
MAIN = ('clock', 'remaining', 'carry', 'both')
CONTRASTS = [('clock', 'remaining'), ('clock', 'carry'), ('clock', 'both'),
             ('carry', 'both'), ('remaining', 'both')]
MATCHED = [('clock', 'remaining'), ('carry', 'both')]


def read_json(path):
    return json.loads(path.read_text(encoding='utf8'))


def freeze(frame):
    return (frame - 1) * FRAME_NS + FREEZE_OFFSET_NS


def closed(grants):
    return frozenset(tile // RBS for tile in grants)


def versions():
    old = read_json(ARCHIVE / 'run.json')
    files = {ROOT / f for f in old['inputs']}
    files.update([Path(__file__).resolve(), ROOT / 'tools/replay_jf_industrial_mixed.py',
                  STUDY / 'registration.json', STUDY / 'PROTOCOL.md',
                  ARCHIVE / 'run.json', ARCHIVE / 'pairs.json', ARCHIVE / 'calibration.json'])
    files.update((ROOT / 'r20_6g_tsn/research').glob('jf_generated_count_*_v1.py'))
    hashes = {p.relative_to(ROOT).as_posix(): file_hash(p) for p in sorted(files)}
    if any(hashes[k] != v for k, v in old['inputs'].items()):
        raise ValueError('Frozen cross-frame dependency differs')
    if (file_hash(ARCHIVE / 'calibration.json') != old['calibration_sha256'] or
            file_hash(ARCHIVE / 'pairs.json') != old['outputs']['pairs.json']):
        raise ValueError('Archived cost calibration or clock results differ')
    return hashes


class PairedCalendars:
    def __init__(self, planner, prices, generated):
        self.planner = planner
        self.prices = prices
        self.count = [bisect_left(generated, freeze(f)) for f in range(HORIZON)]
        self.last = [a-b for a,b in zip(self.count, [0]+self.count[:-1])]
        # The counter inputs are exogenous. Once a branch reaches the same
        # served count at a later frame, its reference continuation is identical.
        self.action = lru_cache(maxsize=None)(self._action)

    def _action(self, mode, f, served):
        if mode == 'clock':
            return self.planner.clock.choose_frame(f, served)[0]
        end = self.planner.end_frame(f, served)
        rows = self.prices.window_costs(f, self.count[f], end,
                                       previous_epoch_count=self.last[f], mode=mode)
        return self.planner.choose_frame(f, served, rows)[0]

    def finish(self, policy, prefix=()):
        result = list(prefix)
        served = sum(map(len, result))
        for f in range(len(result), HORIZON):
            grants = self.action(policy, f, served)
            result.append(grants)
            served += len(grants)
        return result

    def trace(self, seed):
        calendars = {n:self.finish(n) for n in MAIN}
        prefixes = [{} for _ in range(HORIZON)]
        forks, variations = [], {}
        for ref, target in MATCHED:
            served, first_cross, first_mask = 0, None, None
            counters = Counter()
            for f, chosen in enumerate(calendars[target]):
                alternative = self.action(ref, f, served)
                alt_mask, selected_mask = closed(alternative), closed(chosen)
                flex = self.planner.can_change_group_count(f, served)
                diff_count = len(alt_mask) != len(selected_mask)
                if diff_count and not flex:
                    raise AssertionError('Cross-frame alternative marked inflexible')
                if diff_count and first_cross is None:
                    first_cross = f
                if alt_mask != selected_mask and first_mask is None:
                    first_mask = f
                counters.update(frames=1, flexible=int(flex), different_groups=int(diff_count),
                                different_mask=int(alt_mask != selected_mask),
                                different_grants=int(chosen != alternative))
                prefixes[f][target] = dict(served=served, boundary=self.planner.end_frame(f,served),
                                           alternative=sorted(alternative.items()), flex_count=flex)
                served += len(chosen)
            variations[target+'_vs_'+ref] = dict(counters)
            f = first_cross if first_cross is not None else first_mask
            if f is not None:
                prefix = calendars[target][:f]
                served = sum(map(len, prefix))
                left, right = target+'_fork_ref', target+'_fork_alt'
                calendars[left] = self.finish(ref, prefix + [self.action(ref, f, served)])
                calendars[right] = self.finish(ref, prefix + [calendars[target][f]])
                forks.append(dict(ref=ref, target=target, frame=f, served=served, left=left, right=right,
                                  selection='group_count' if first_cross is not None else 'mask'))
        for f, prefix in enumerate(prefixes):
            yield dict(seed=seed, frame=f, freeze_ns=freeze(f), count=self.count[f],
                       previous_epoch_count=self.last[f], prefix=prefix,
                       arms={k:sorted(schedule[f].items()) for k,schedule in calendars.items()})
        yield calendars, forks, variations


def summarize(result, calendar, event_total):
    groups = sum(len(closed(grants)) for grants in calendar)
    if groups != 616 or any(result.costs[k] != v for k,v in FIXED_COSTS.items()):
        raise AssertionError('Physical budgets differ')
    flows, reasons = {}, Counter()
    for o in result.outcomes.values():
        receipt = o['completion_ns']
        if o['timely'] != (receipt is not None and receipt <= o['deadline_ns']):
            raise AssertionError('Invalid endpoint')
        if o['kind'] == 'event':
            reasons[o['reason']] += 1
        else:
            flow = flows.setdefault(str(o['ue']),dict(generated=0, timely=0, max_delay_ns=None))
            flow['generated'] += 1
            flow['timely'] += int(o['timely'])
            if receipt is not None:
                flow['max_delay_ns'] = max(flow['max_delay_ns'] or 0, receipt-o['generated_ns'])
    if sum(reasons.values()) != event_total or len(flows) != 10:
        raise AssertionError('Incomplete source accounting')
    return dict(event_timely=reasons['on_time'], event_reasons=dict(reasons), flows=flows,
                protected_groups=groups, costs=result.costs)


def run_pair(family, seed, radio, planner, prices, original, frame_stream, msg_stream):
    source = build_workload(family, seed)
    fingerprint = sha256()
    for m in source:
        fingerprint.update((canonical(asdict(m))+'\n').encode('utf8'))
    ids = [m.mid for m in source if m.kind == 'event']
    generated = sorted(m.generated_ns for m in source if m.kind == 'event')
    if original['source_sha256'] != fingerprint.hexdigest() or len(ids) != original['event_total']:
        raise ValueError('Old development source differs')
    runner = PairedCalendars(planner, prices, generated)
    rows = runner.trace(seed)
    for f in range(HORIZON):
        write_row(frame_stream, next(rows))
    calendars, forks, variations = next(rows)
    runner.action.cache_clear()

    # Group by exact schedule; identical schedules have identical exogenous
    # channel draws and complete receipts. Only simulate distinct calendars.
    receipts, summaries, seen = {}, {}, {}
    for name, calendar in calendars.items():
        key = tuple(tuple(sorted(grants.items())) for grants in calendar)
        if key in seen:
            base = seen[key]
            receipts[name], summaries[name] = receipts[base], summaries[base]
        else:
            result = evaluate_arm(source, radio, calendar)
            summaries[name] = summarize(result, calendar, len(ids))
            receipts[name] = {mid:(o['completion_ns'],o['reason']) for mid,o in result.outcomes.items()}
            seen[key] = name
    old_clock = original['arms']['clock']
    if any(summaries['clock'][k] != old_clock[k] for k in ('event_timely','flows','costs','protected_groups')):
        raise ValueError('Clock baseline failed to reproduce')
    if family == 'poisson' and (calendars['remaining'] != calendars['clock'] or calendars['both'] != calendars['carry']):
        raise AssertionError('Independent future Poisson counts altered schedule')
    contrasts = {}
    for a,b in CONTRASTS + [(q['left'],q['right']) for q in forks]:
        good_a = {mid for mid in ids if receipts[a][mid][1] == 'on_time'}
        good_b = {mid for mid in ids if receipts[b][mid][1] == 'on_time'}
        contrasts[b+'_vs_'+a] = dict(rescued=sorted(good_b-good_a), displaced=sorted(good_a-good_b),
                                     net=len(good_b)-len(good_a))
    for m in source:
        write_row(msg_stream, dict(seed=seed, mid=m.mid, kind=m.kind, ue=m.ue, generated_ns=m.generated_ns,
                                   deadline_ns=m.deadline_ns, outcomes={k:v[m.mid] for k,v in receipts.items()}))
    return dict(family=family,source_seed=seed,radio_seed=radio,source_sha256=fingerprint.hexdigest(),
                event_total=len(ids),arms=summaries,contrasts=contrasts,forks=forks,
                own_prefix=variations,distinct_full_calendars=len(seen))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=STUDY)
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(exist_ok=True, parents=True)
    names = ('frames.jsonl.gz','messages.jsonl.gz','pairs.json','run.json')
    if any((output/n).exists() for n in names):
        raise FileExistsError('Use an empty output directory for reproduction')
    if read_json(STUDY/'registration.json')['protocol_sha256'] != file_hash(STUDY/'PROTOCOL.md'):
        raise ValueError('Registration mismatch')
    hashes = versions()
    calibration = read_json(ARCHIVE/'calibration.json')
    archived = {p['source_seed']:p for p in read_json(ARCHIVE/'pairs.json')}
    started = datetime.now(timezone.utc).isoformat()
    with TemporaryDirectory(dir=output) as tmp:
        stage = Path(tmp)
        pairs = []
        with ExitStack() as stack:
            ff, mf = [stack.enter_context(zipped_rows(stage/n)) for n in names[:2]]
            for family in ('beta','poisson'):
                profile = make_clock_profile(calibration, family, HORIZON)
                planner = CountPlanner(BudgetPlanner(periodic_calendar(), HORIZON, profile.costs))
                prices = CountCostModel(calibration, family, HORIZON)
                for fam,seed,radio in DESIGN:
                    if fam == family:
                        pairs.append(run_pair(family,seed,radio,planner,prices,archived[seed],ff,mf))
                        print(f'{family} {seed} complete',flush=True)
        dump(stage/'pairs.json',pairs)
        if versions() != hashes:
            raise RuntimeError('Scientific inputs changed during evaluation')
        dump(stage/'run.json',dict(started_utc=started,finished_utc=datetime.now(timezone.utc).isoformat(),
                                   inputs=hashes,results={n:file_hash(stage/n) for n in names[:-1]}))
        for n in names:
            (stage/n).replace(output/n)


if __name__ == '__main__':
    main()
