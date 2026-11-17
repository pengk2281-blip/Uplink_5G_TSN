"""Read the frozen two-AGV pairs and audit the public decision at each PID fork."""
import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import partial
import gzip
import hashlib
import json
from pathlib import Path
from statistics import fmean, median


DEST = Path(__file__).resolve().parents[1] / 'r20_6g_tsn/artifacts/agv_processing_control_pairs_v1_20261115'
PERIOD_NS = 5_000_000
RULES = ('A', 'B', 'generation', 'current', 'phase', 'history')


@dataclass(frozen=True)
class Case:
    label: str
    phase: int
    offset: int
    gen: int
    current: tuple
    previous: tuple
    delta: float | None
    rmse: tuple


def load_cases(path):
    cases = []
    with gzip.open(path, 'rt', encoding='utf8') as f:
        for row in map(json.loads,f):
            g, cutoff = row['gen'], row['cutoff_ns']
            current = tuple(row['public_features_ns'])
            age_a, age_b = current[:2]
            phase = cutoff - age_a - g * PERIOD_NS
            offset = age_a - age_b
            assert (phase, offset) == (row['phase_ns'], row['offset_ns'])
            # In A-first and B-first order, A misses the uplink deadline in
            # either position. Only B in the early position is timely.
            assert tuple(delay <= 2_500_000 for delay in current[2:]) == (False, False, False, True)
            prev = []
            for j in (0,1):
                ends = []
                for order in row['plans']:
                    _, start, base, changes = order[j]
                    # Only use records of generations preceding the fork. Both
                    # policies had the same completed service up to that point.
                    prior = {i:lag for i,lag in changes if i < g}
                    history = []
                    for i in range(g):
                        born = start + i*PERIOD_NS
                        lag = prior.get(i,base[i % 4])
                        assert born+lag < cutoff and lag <= 2_500_000
                        history.append(lag)
                    ends.append(history)
                assert ends[0] == ends[1]
                if ends[0]:
                    prev.append(ends[0][-1])
            pid = row['physical']['pid']
            arms = tuple(t.get('rmse_mm') for t in pid['arms'])
            delta = pid['delta_rmse_mm']
            if delta is None:
                assert arms == (None,None,None) and pid['winner'] == 'both_tip'
            else:
                assert all(v is not None for v in arms)
                assert abs(delta-(arms[1]-arms[0])) < 1e-9 and abs(delta) > .00001
            a,b = row['network']
            assert b['timely_only_in_B'] == a['timely_only_in_B'] == [f'B/{g}/0']
            assert not a['timely_only_in_A'] and not b['timely_only_in_A']
            assert (a['fast'],b['fast']) == (23990,23991)
            assert a['ordinary'] == b['ordinary'] == 59980 and a['grants'] == b['grants'] == 23993
            cases.append(Case(row['case'], phase, offset, g, current, tuple(prev), delta, arms))
    assert len(cases) == len({c.label for c in cases}) == 408
    return cases


def features(c, kind):
    if kind == 'phase':
        return (c.phase,c.offset)
    if kind == 'history':
        return c.current + c.previous
    return c.current


def vote(group):
    return 'A' if fmean(c.delta for c in group) > 0 else 'B'


def distances(c,other,kind):
    x,y = features(c,kind),features(other,kind)
    assert len(x) == len(y)
    return sum(abs(a-b) for a,b in zip(x,y)),other.phase,other.offset


def predict(cases, split):
    decisions = {}
    for c in cases:
        def held_out(other):
            return c.phase == other.phase and (split == 'absolute_phase' or c.offset == other.offset)
        donors = [d for d in cases if not held_out(d) and d.gen == c.gen and d.delta is not None]
        assert len(donors) >= 5
        choices = dict(A='A', B='B', generation=vote(donors))
        neighbors = {}
        for rule in ('current','phase','history'):
            five = sorted(donors,key=partial(distances,c,kind=rule))[:5]
            choices[rule] = vote(five)
            neighbors[rule] = [d.label for d in five]
        decisions[c.label] = dict(choices=choices,neighbors=neighbors)
    return decisions


def stats(cases, decisions, rule):
    total_regret, gains, losses = [], [], []
    right = switched = strict_gain = strict_loss = 0
    for c in cases:
        choice = decisions[c.label]['choices'][rule]
        # Positive delta means A reduces whole-episode RMSE.
        right += choice == ('A' if c.delta > 0 else 'B')
        regret = max(0., -c.delta if choice == 'A' else c.delta)
        total_regret.append(regret)
        switched += choice == 'B'
        gain_vs_A = -c.delta if choice == 'B' else 0.
        gains.append(max(0.,gain_vs_A))
        losses.append(max(0.,-gain_vs_A))
        strict_gain += gain_vs_A > 0
        strict_loss += gain_vs_A < 0
    return dict(n=len(cases),right=right,B_choices=switched,mean_regret_mm=fmean(total_regret),
                improved_vs_A=strict_gain,worsened_vs_A=strict_loss,
                sum_improvement_mm=sum(gains),sum_deterioration_mm=sum(losses),
                mean_gain_vs_A_mm=fmean(gains)-fmean(losses))


def repeated_public_values(valid, key):
    groups = defaultdict(list)
    for c in valid:
        groups[key(c)].append(c)
    mixed = [g for g in groups.values() if min(c.delta for c in g) < 0 < max(c.delta for c in g)]
    return dict(distinct=len(groups),mixed_groups=len(mixed),cases_in_mixed_groups=sum(map(len,mixed)))


def report(cases, folds):
    valid = [c for c in cases if c.delta is not None]
    assert len(valid) == 318 and len({(c.phase,c.offset) for c in valid}) == 53
    scores = {split:{rule:stats(valid,dec,rule) for rule in RULES} for split,dec in folds.items()}
    extreme = sorted(valid,key=lambda c:c.delta)
    scale = {}
    for lo in (1,5,10):
        large = [c for c in valid if abs(c.delta)>=lo]
        scale[lo] = dict(n=len(large),A=sum(c.delta>0 for c in large),B=sum(c.delta<0 for c in large),
                         phase_pairs=len({(c.phase,c.offset) for c in large}))
    by_gen = {g:dict(A=sum(c.gen==g and c.delta>0 for c in valid),B=sum(c.gen==g and c.delta<0 for c in valid))
              for g in range(6)}
    examples = {c.label:dict(delta_mm=c.delta,rmse_mm=c.rmse,
                             choices={k:v[c.label]['choices'] for k,v in folds.items()})
                for c in (extreme[0],extreme[-1])}
    disagreement = {k:sum(v[c.label]['choices']['current']!=v[c.label]['choices']['history'] for c in valid)
                    for k,v in folds.items()}
    phases = {(c.phase,c.offset) for c in valid}
    by_phase = {}
    for split,dec in folds.items():
        group_scores = [stats([c for c in valid if (c.phase,c.offset)==p],dec,'current')['mean_gain_vs_A_mm']
                        for p in phases]
        by_phase[split] = dict(positive=sum(v>1e-12 for v in group_scores),
                               negative=sum(v< -1e-12 for v in group_scores),
                               flat=sum(abs(v)<=1e-12 for v in group_scores))
    return dict(n_total=len(cases),n_valid=len(valid),phase_pairs_valid=len(phases),
                primary_return_tapes=1,by_generation=by_gen,scale_abs_delta_mm=scale,
                median_abs_delta_mm=median(abs(c.delta) for c in valid),
                oracle_gain_vs_A_mm=fmean(max(0.,-c.delta) for c in valid),
                min_arm_rmse_mm=min(min(c.rmse[:2]) for c in valid),
                max_arm_rmse_mm=max(max(c.rmse[:2]) for c in valid),
                public_timing_alias=repeated_public_values(valid,lambda c:c.current),
                with_gen=repeated_public_values(valid,lambda c:(c.gen,c.current)),
                history_changes_choices=disagreement,current_by_phase_pair=by_phase,scores=scores,examples=examples)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--save',action='store_true')
    args = parser.parse_args()
    path = DEST / 'pairs.jsonl.gz'
    cases = load_cases(path)
    folds = {split:predict(cases,split) for split in ('phase_pair','absolute_phase')}
    summary = report(cases,folds)
    summary['input_sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
    print(json.dumps(summary,indent=2,allow_nan=False))
    if args.save:
        rows = [dict(case=c.label,previous_ul_ns=c.previous,delta_mm=c.delta,rmse_mm=c.rmse,
                     predictions={k:v[c.label] for k,v in folds.items()}) for c in cases]
        with gzip.open(DEST/'pid_public_review.json.gz','wt',encoding='utf8') as f:
            json.dump(dict(summary=summary,cases=rows),f,separators=(',',':'),allow_nan=False)


if __name__ == '__main__':
    main()
