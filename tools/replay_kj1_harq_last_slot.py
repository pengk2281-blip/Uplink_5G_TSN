"""Exhaust last-slot new/regrant alternatives on the archived full-VQ evaluation prefixes."""
import argparse
from collections import Counter
from contextlib import ExitStack
import csv
from fractions import Fraction
import gzip
from itertools import product
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools import review_kj1_harq_deferrals as previous
from tools import run_kj1_event_harq_ppo as run

SOURCE = run.OUT
OUT = SOURCE.parent / 'kj1_harq_last_slot_v1_20261114'


def grant_ue(action):
    return action // 4 + 12


def is_retry(action):
    return action % 4 >= 2


def mixed_menu(view):
    menu = view['menu']
    return ({int(is_retry(a)) for a in menu} == {0, 1} and len({a % 2 for a in menu}) == 1)


def enumerate_matches(remaining, windows):
    """All positive assignments to next U0/U1, at most one service per UE."""
    choices = [[None] + [a for a in remaining if windows[a][j] > 0] for j in (2, 3)]
    return [(a, b) for a, b in product(*choices)
            if a is None or b is None or grant_ue(a) != grant_ue(b)]


def scenario(pick, menu, windows):
    pos = pick % 2
    others = [a for a in menu if grant_ue(a) != grant_ue(pick)]
    last = [a for a in others if windows[a][pos] > 0 and max(windows[a][2:]) == 0]
    next_ues = {grant_ue(a) for a in others if max(windows[a][2:]) > 0}
    options = enumerate_matches(others, windows)
    served = [{grant_ue(a) for a in assignment if a is not None} for assignment in options]
    capacity = max(map(len, served))
    largest = [s for s in served if len(s) == capacity]
    min_unserved = len(next_ues) - capacity
    deficit = [next_ues - s for s in largest]
    match_values = [sum(windows[a][j] for j, a in enumerate(plan, 2) if a is not None)
                    for plan in options]
    optimum = max(match_values)
    best = [plan for plan, score in zip(options, match_values) if score == optimum]
    total = windows[pick][pos] + optimum
    marginal = windows[pick][pos] - windows[pick][2]
    return dict(last=last, last_ues=sorted({grant_ue(a) for a in last}),
                already_late=[a for a in menu if max(windows[a][pos], *windows[a][2:]) == 0],
                same_ue_options_removed=[a for a in menu if a != pick and grant_ue(a) == grant_ue(pick)],
                next_eligible_ues=sorted(next_ues), next_capacity=capacity,
                next_unavoidable_count=min_unserved,
                next_always_unserved=sorted(set.intersection(*deficit)),
                next_sometimes_unserved=sorted(set.union(*deficit)),
                best_assignments=best, next_score=float(optimum),
                individual=float(marginal), matched=float(total))


def all_states():
    cells = {}
    for stamps, choices, views in previous.records(SOURCE / 'vq_decisions.jsonl.gz'):
        lookup = {(b, k): view for b, k, view in views}
        states = []
        for ix, (batch, micro, full, all_off, debt_off, digest) in enumerate(choices):
            v = lookup.get((batch, micro))
            if v is None or micro != 1 or not mixed_menu(v):
                continue
            menu = v['menu']
            assert full in menu and choices[ix-1][:2] == [batch, 0]
            first = choices[ix-1][2]
            assert first != run.p.STOP and first % 2 != menu[0] % 2
            ends = [previous.finish(2*batch+j) for j in range(4)]
            windows = {}
            legal_windows = {}
            for a in menu:
                ue = str(grant_ue(a))
                _, lo, hi = (v['unresolved'] if is_retry(a) else v['fresh'])[ue]
                legal_windows[a] = previous.shares(lo, hi, ends)
                raw = v['ledger'][ue][5] if is_retry(a) else legal_windows[a]
                windows[a] = list(map(lambda value: Fraction(str(round(value, 14))), raw))
            scenarios = {a: scenario(a, menu, windows) for a in menu}
            scores = dict(zip(menu, v['scores'][0]))
            def rank(a):
                return scores[a], -a
            assert max(menu, key=rank) == full
            def best(feature):
                # Fractions from equivalent window decompositions can differ by
                # floating roundoff. Use a fixed precision far below one birth tick.
                return max(menu, key=lambda a: (round(scenarios[a][feature], 12), *rank(a)))
            states.append(dict(batch=batch, micro=micro, index=ix, history=digest, first=first,
                               menu=menu, full=full, masked=all_off, debt_off=debt_off,
                               actor_scores=scores, individual=best('individual'), matched=best('matched'),
                               windows={a:list(map(float, w)) for a,w in windows.items()},
                               legal_windows=legal_windows, requests=v['fresh'], unresolved=v['unresolved'],
                               ledger=v['ledger'], commitments=v['commitments'], actions=scenarios))
        cells[tuple(stamps)] = choices, states
    assert len(cells) == 64
    return cells


def original_arms(record):
    metrics, rows, journal = record
    attempts = {}
    for r in rows:
        if r[6] is not None:
            attempts.setdefault((r[1],r[6]), []).append(r)
    outcomes = {(u,n):(born,due,gate,ok,og,attempts.get((u,n), []))
                for u,n,born,due,gate,ok,og in journal}
    return metrics, outcomes, rows, {}


def action_code(row):
    return 4 * (row[1] - 12) + 2 * int(row[2]) + row[0] % 2


def ranges_to_events(state, arm):
    """Post-hoc identity audit. Only the per-action public table enters rankings."""
    _, journal, attempts, _ = arm
    past = {r[0]:r for r in attempts}
    resolved = {}
    for a in state['menu']:
        ue = grant_ue(a)
        if is_retry(a):
            orig = state['ledger'][str(ue)][0]
            tx = past[orig]
            assert tx[1] == ue and not tx[2] and not tx[7] and tx[5] in (0,1)
            resolved[a] = [] if tx[6] is None else [tx[6]]
        else:
            first, lo, hi = state['requests'][str(ue)]
            resolved[a] = [n for (u,n),data in journal.items() if u==ue and lo<=data[0]<=hi]
    return resolved


def simulate(folder):
    start = time.monotonic()
    receipt = json.loads((SOURCE/'run.json').read_text('utf-8'))
    assert receipt['status'] == 'complete'
    for rep in run.REPS:
        name = f'vq_{rep}.pt'
        assert run.digest(SOURCE/name) == receipt['frozen_before_evaluation'][name]
    for path in [Path(run.__file__), Path(run.p.__file__), Path(run.p.ppo.__file__),
                 Path(run.p.harq.__file__), Path(run.rules.__file__), run.rules.OUT/'source_counts.json']:
        assert run.digest(path) == receipt['code'][path.name]
    models = run.frozen(SOURCE)
    cells = all_states()
    wanted = set()
    for st, (_,states) in cells.items():
        wanted.add((st,'vq'))
        for state in states:
            wanted.update((st,f"one_{state['batch']}_1_{a}") for a in state['menu'] if a != state['full'])
    archived = {}
    for st,name,m,rows,journal in previous.records(SOURCE/'episodes.jsonl.gz'):
        key = tuple(st), name
        if key in wanted:
            archived[key] = original_arms((m,rows,journal))
    totals = Counter()
    conditions = Counter()
    max_sr = 0
    with ExitStack() as stack:
        def gz(name):
            return stack.enter_context(gzip.open(folder/name, 'wt', encoding='utf-8'))
        logs, raw = gz('cases.jsonl.gz'), gz('branches.jsonl.gz')
        csvout = csv.writer(stack.enter_context((folder/'events.csv').open('w',newline='',encoding='utf-8')))
        csvout.writerow('condition lag_us seed rep batch fresh retry ue seq born_us due_us effect retry_exit_ns new_exit_ns retry_attempts new_attempts'.split())
        for st, (choices,states) in cells.items():
            tag,lag,seed,rep = st
            env = run.source(seed,(tag,lag))
            baseline = archived[st,'vq']
            for s in states:
                b = s['batch']
                baseline_rows = baseline[2]
                full_slot = 2*b + s['full']%2
                first_slot = 2*b + s['first']%2
                assert action_code(next(r for r in baseline_rows if r[0]==full_slot)) == s['full']
                s['posthoc_head_sequences'] = ranges_to_events(s,baseline)
                arms = {}
                branch_modes = {}
                for a in s['menu']:
                    name = 'vq' if a == s['full'] else f'one_{b}_1_{a}'
                    branch = archived.get((st,name))
                    if branch is None:
                        if time.monotonic()-start > 1200:
                            raise TimeoutError('20-minute replay budget')
                        branch, steps, _, _ = run.learn_trace(env,models[rep,'vq'],'vq',override=(b,1,a))
                        ix = s['index']
                        if (steps[ix][:3]!=[b,1,a] or steps[ix][-1]!=s['history'] or
                                any(u[:3]!=v[:3] or u[-1]!=v[-1] for u,v in zip(steps[:ix],choices[:ix]))):
                            raise ValueError('different public prefix')
                        mode = 'forced'
                    else:
                        mode = 'original' if name=='vq' else 'archived_single'
                    pred = lambda r: r[0]//2<b or r[0]==first_slot
                    rows = branch[2]
                    if ([list(r) for r in rows if pred(r)] != [list(r) for r in baseline_rows if pred(r)] or
                            action_code(next(r for r in rows if r[0]==full_slot))!=a):
                        raise ValueError('different physical prefix or unrealized focal action')
                    if branch[1].keys()!=baseline[1].keys() or any(
                            v[:2]!=baseline[1][key][:2] or (key[0]<12 and v[:5]!=baseline[1][key][:5])
                            for key,v in branch[1].items()):
                        raise ValueError('different source or periodic settlement')
                    if mode=='forced':
                        run.rules.record(raw, [*st,b], str(a), branch)
                    arms[a]=branch
                    totals[mode]+=1
                    max_sr=max(max_sr,branch[0]['max_sr'])
                    branch_modes[a]=mode
                s['branch_mode']=branch_modes
                s['metrics']={a:arm[0] for a,arm in arms.items()}
                s['attempts_here']={a:next(r for r in arm[2] if r[0]==full_slot) for a,arm in arms.items()}
                s['pairs']=[]
                for f,r in product([a for a in arms if not is_retry(a)], [a for a in arms if is_retry(a)]):
                    diff=run.rules.compare(arms[r],arms[f],csvout,[*st,b,f,r])
                    assert diff['changed_status']==0
                    s['pairs'].append(dict(fresh=f,retry=r,**diff))
                    totals['pairs']+=1
                run.line(logs,[st,s])
                totals['positions']+=1
                conditions[tag,lag]+=1
            if lag==500 and tag=='low' and rep==run.REPS[-1]:
                print('Complete through',seed,dict(totals),flush=True)
    assert totals['positions']==302 and totals['pairs']==725
    assert sum(totals[k] for k in ('original','forced','archived_single'))==993
    run.write(folder/'run.json',dict(status='complete',counts=totals,max_sr=max_sr,
              seconds=time.monotonic()-start,conditions={'/'.join(map(str,k)):v for k,v in conditions.items()},
              protocol=run.digest(OUT/'PROTOCOL.md'),script=run.digest(Path(__file__)),
              sources={k:run.digest(SOURCE/k) for k in ('vq_decisions.jsonl.gz','episodes.jsonl.gz',
                       'run.json','interventions.json','vq_73.pt','vq_137.pt')}))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=OUT)
    opts=parser.parse_args()
    opts.out.mkdir(parents=True,exist_ok=True)
    if any((opts.out/f).exists() for f in ('run.json','cases.jsonl.gz','branches.jsonl.gz','events.csv')):
        raise ValueError('use a fresh directory to reproduce the run')
    run.torch.set_num_threads(1)
    run.torch.set_num_interop_threads(1)
    run.torch.use_deterministic_algorithms(True)
    simulate(opts.out)
