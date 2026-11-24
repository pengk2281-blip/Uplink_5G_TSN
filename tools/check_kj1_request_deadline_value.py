"""Freeze time-only nominations first, then read and independently verify paired endpoints."""
import argparse
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
from statistics import mean
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools import check_kj1_regrant_payload as prior
from tools.audit_kj1_regrant_payload import action_name, diff
from r20_6g_tsn.research.kj1_industrial_flow_profile_v1 import make_traffic

slot, run, air = prior.slot, prior.run, prior.AIR
ARCHIVE = prior.ARCHIVE
OUT = ARCHIVE.parent / 'kj1_request_deadline_value_v1'
PROTOCOL = 'e619b6279c78a576e85209ee5450eb8a4a23eec39c0214079defbfbb3052d643'
SEEDS = (*prior.FIT, *prior.TEST)
KEY = [*prior.SOURCE_COLS, 'batch']


def csv_read(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        yield from csv.DictReader(stream)


def csv_write(path, header, rows):
    temp = path.with_suffix('.part')
    with temp.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)
    temp.replace(path)


def read_key(row, original=False):
    return (row['condition'], int(row['lag_us']), int(row['seed' if original else 'source']),
            int(row['rep' if original else 'initialization']), int(row['batch']))


def timelines():
    per_source = {}
    for seed in SEEDS:
        _, events = make_traffic('control', seed)
        timeline = defaultdict(list)
        for m in events:
            assert m.seq == len(timeline[m.ue]) and m.due == m.born + 20000
            timeline[m.ue].append(m.born)
        per_source[seed] = timeline
    return per_source


def timestamp_history(series, cutoff):
    # A birth exactly at the freeze is unavailable to both micro-decisions.
    return series[:bisect_left(series, cutoff)]


def rank(menu, windows, tie_scores):
    scores = {a: slot.scenario(a, menu, windows)['matched'] for a in menu}
    return max(menu, key=lambda a: (round(scores[a], 12), tie_scores[a], -a)), scores


def nominate(public, dates):
    batch, menu = public['batch'], public['menu']
    cutoff = batch * air.CYCLE // air.US
    ends = [slot.previous.finish(2 * batch + j) for j in range(4)]
    exact, candidate_data = {}, {}
    for a in menu:
        ue = slot.grant_ue(a)
        history = dates[ue]
        assert history and history[-1] < cutoff
        if slot.is_retry(a):
            original_slot, req, feedback_ns, _, w, _, phase = public['ledger'][ue]
            at = prior.tx_us(original_slot)
            assert phase == 'waiting' and feedback_ns < cutoff * air.US and at < cutoff
            last = bisect_right(history, at) - 1
            assert last >= 0
            born = history[last]
            eligible = [x > 0 for x in public['limits'][a]]
        else:
            req, w, at = public['requests'][ue], 1., cutoff
            born = history[-1]
            eligible = [True] * 4
        assert req[0] < cutoff and 0 <= w <= 1
        due = born + 20000
        exact[a] = [w if allowed and end <= due * air.US else 0.
                    for allowed, end in zip(eligible, ends)]
        candidate_data[a] = [ue, 'retry' if slot.is_retry(a) else 'new', at, req[0],
                             req[1], req[2], born, due, due-cutoff, w, *public['windows'][a], *exact[a]]
    old, original_scores = rank(menu, public['windows'], public['scores'])
    new, exact_scores = rank(menu, exact, public['scores'])
    return old, new, {a: [*candidate_data[a], original_scores[a], exact_scores[a]] for a in menu}


def choose(out):
    births = timelines()
    choices, candidates = [], []
    seen = set()
    for stamps, case in prior.records(ARCHIVE/'cases.jsonl.gz'):
        tag, lag, seed, rep = stamps
        public = prior.archived_context(case)
        cutoff = case['batch'] * air.CYCLE // air.US
        ues = {slot.grant_ue(a) for a in public['menu']}
        past = {u: timestamp_history(births[seed][u], cutoff) for u in ues}
        old, new, data = nominate(public, past)
        assert old == case['matched']
        for a, values in data.items():
            assert abs(values[-2] - case['actions'][str(a)]['matched']) < 1e-11
            candidates.append([*stamps, case['batch'], a, *values])
        k = (*stamps, case['batch'])
        assert k not in seen and case['first'] % 2 != old % 2 == new % 2
        seen.add(k)
        choices.append([*k, cutoff, case['history'], case['first'], old, new, action_name(old), action_name(new)])
    assert len(seen) == 302 and len(candidates) == 993 and {k[2] for k in seen} == set(SEEDS)
    csv_write(out/'nominations.csv', KEY+['freeze_us','history','first','public','ideal','public_grant','ideal_grant'], choices)
    cols = ['action','ue','type','asof_us','sr_us','public_birth_lo_us','public_birth_hi_us',
            'oracle_birth_us','oracle_due_us','remaining_at_freeze_us','weight',
            'public_u0','public_u1','public_next_u0','public_next_u1','ideal_u0','ideal_u1',
            'ideal_next_u0','ideal_next_u1','public_score','ideal_score']
    csv_write(out/'candidate_times.csv', KEY+cols, candidates)
    inputs = [Path(__file__), Path(prior.__file__), Path(slot.__file__), Path(slot.previous.__file__),
              ROOT/'r20_6g_tsn/research/kj1_industrial_flow_profile_v1.py', ARCHIVE/'cases.jsonl.gz']
    receipt = dict(protocol=PROTOCOL, files={str(p.relative_to(ROOT)):run.digest(p) for p in inputs},
                   nominations=run.digest(out/'nominations.csv'), candidates=run.digest(out/'candidate_times.csv'),
                   sources=SEEDS, positions=len(choices), actions=len(candidates))
    run.write(out/'nominations.json', receipt)
    print('Frozen nominations:', len(choices), 'prefixes,', len(candidates), 'candidate actions.')


def from_saved_pairs(prior_events, key, menu, old, new):
    fresh = next(a for a in menu if not slot.is_retry(a))
    retry = next(a for a in menu if slot.is_retry(a))
    def relative_to_retry(a):
        if not slot.is_retry(a):
            return prior_events[key, a, retry]
        return diff(prior_events[key, fresh, retry], prior_events[key, fresh, a])
    return diff(relative_to_retry(new), relative_to_retry(old))


def collect(out, nominations, source):
    cases = {(*s,c['batch']):c for s,c in prior.records(ARCHIVE/'cases.jsonl.gz')}
    needed, keys = set(), {}
    for row in nominations:
        key = read_key(row)
        c = cases[key]
        assert c['history'] == row['history'] and c['first'] == int(row['first'])
        keys[key] = [prior.arm_key(key[:-1], c, int(row[col])) for col in ('public','ideal')]
        needed.update(keys[key])
    arms = prior.selected_arms(needed)
    # Validate dates against the journals only after the action lists are frozen.
    for (st, _), (_, _, events) in arms.items():
        assert all(source[st[2]][u][n] == v[0] for (u,n),v in events.items() if u >= 12)
    prior_events = defaultdict(dict)
    for e in csv_read(ARCHIVE/'events.csv'):
        prior_events[read_key(e, True), int(e['fresh']), int(e['retry'])][int(e['ue']),int(e['seq'])] = (
            1 if e['effect']=='saved' else -1)
    outcomes, event_rows, prefix_rows, switches = [], [], [], []
    for r in nominations:
        key = read_key(r)
        c, b = cases[key], key[-1]
        old, new = int(r['public']), int(r['ideal'])
        x, y = [arms[z] for z in keys[key]]
        saved, lost, changes = prior.inspect_arms(x, y, b, c['first'], old, new)
        expected = from_saved_pairs(prior_events, key, c['menu'], old, new)
        assert expected == {(u,n): 1 if effect == 'saved' else -1 for u,n,bo,du,effect,t0,t1 in changes}
        assert x[0]['events'] == y[0]['events'] == sum(map(len,source[key[2]].values()))
        costs = [v[0]['costs'] for v in (x,y)]
        event_rows.extend([*key,old,new,*v] for v in changes)
        prefix_rows.append([*key,old,new,x[0]['events'],x[0]['timely'],y[0]['timely'],saved,lost,
                            *(v.get(k,0) for v in costs for k in prior.COSTS)])
        if old != new:
            saved_ids = ' '.join(f'{u}/{n}' for u,n,_,_,s,_,_ in changes if s == 'saved')
            lost_ids = ' '.join(f'{u}/{n}' for u,n,_,_,s,_,_ in changes if s == 'lost')
            switches.append([*key,r['freeze_us'],r['public_grant'],r['ideal_grant'],saved_ids,lost_ids,saved-lost])
        outcomes.append(dict(st=key[:-1], net=saved-lost, changed=old!=new, saved=saved, lost=lost,
                             total=x[0]['events'], public=x[0]['timely'], ideal=y[0]['timely'],
                             costs=costs))
    csv_write(out/'events.csv', KEY+['public','ideal','ue','sequence','born_us','due_us','effect',
                                     'public_exit_ns','ideal_exit_ns'], event_rows)
    csv_write(out/'switches.csv', KEY+['freeze_us','public_grant','ideal_grant','saved_ue_seq','lost_ue_seq','net'], switches)
    cost_cols = [f'{arm}_{k}' for arm in ('public','ideal') for k in prior.COSTS]
    csv_write(out/'endpoints.csv', KEY+['public','ideal','all_events','public_timely','ideal_timely','saved','lost',*cost_cols], prefix_rows)
    return outcomes, len(arms)


def summarize(out, rows):
    source_rows, cell_rows, results = [], [], {}
    for tag in ('oai','low'):
        rt = [r for r in rows if r['st'][0] == tag]
        details = {}
        for seed in SEEDS:
            cur = [r for r in rt if r['st'][2] == seed]
            d = prior.balance(rows, tag, seed)
            source_rows.append([tag,seed,len(cur),sum(r['changed'] for r in cur),sum(r['saved'] for r in cur),
                                sum(r['lost'] for r in cur),d])
            details[seed] = d
            for lag in (0,500):
                for rep in prior.REPS:
                    sub = [r for r in cur if r['st'][1] == lag and r['st'][3] == rep]
                    cell_rows.append([tag,lag,seed,rep,len(sub),sum(r['changed'] for r in sub),
                                      sum(r['net'] for r in sub),mean(r['net'] for r in sub) if sub else 0.])
        totals = {field:sum(r[field] for r in rt) for field in ('total','public','ideal','saved','lost','changed')}
        costs = [{k:sum(r['costs'][i].get(k,0) for r in rt) for k in prior.COSTS} for i in (0,1)]
        lags = {lag: {k:sum(r[k] for r in rt if r['st'][1]==lag) for k in ('total','public','ideal','saved','lost','changed')}
                for lag in (0,500)}
        for lag, data in lags.items():
            data['positions'] = sum(r['st'][1] == lag for r in rt)
        results[tag] = dict(positions=len(rt), totals=totals, feedback=lags, source_deltas=details,
                            balanced_mean=mean(details.values()), early=mean(details[s] for s in prior.FIT),
                            late=mean(details[s] for s in prior.TEST), positive=sum(v>0 for v in details.values()),
                            negative=sum(v<0 for v in details.values()), costs_public=costs[0], costs_ideal=costs[1],
                            cost_rel={k:costs[1][k]/costs[0][k]-1 for k in prior.COSTS[:3]})
    csv_write(out/'cells.csv', prior.SOURCE_COLS+['positions','changed','net','mean_net_per_prefix'],cell_rows)
    csv_write(out/'sources.csv',['condition','source','positions','changed','saved','lost','balanced_net_per_prefix'],source_rows)
    csv_write(out/'periodic.csv',['ue','compared_prefixes','messages_per_branch','public_timely_per_branch',
                                 'ideal_timely_per_branch','different_frame_ends'],[[u,len(rows),100,100,100,0] for u in range(12)])
    return results


def settle(out):
    rec = json.loads((out/'nominations.json').read_text('utf-8'))
    assert rec['protocol'] == PROTOCOL and rec['nominations'] == run.digest(out/'nominations.csv')
    assert rec['candidates'] == run.digest(out/'candidate_times.csv')
    assert all(run.digest(ROOT/p) == h for p,h in rec['files'].items())
    nominations = list(csv_read(out/'nominations.csv'))
    assert len(nominations) == len({read_key(r) for r in nominations}) == 302
    source = timelines()
    rows, n_arms = collect(out,nominations,source)
    summary = summarize(out,rows)
    main = summary['oai']
    gate = dict(positive=main['balanced_mean']>0, both_halves_positive=min(main['early'],main['late'])>0,
                repeated=main['positive']>=2, more_positive=main['positive']>main['negative'],
                costs=max(main['cost_rel'].values())<=.01, periodic=True)
    data = dict(protocol=PROTOCOL, nominations=run.digest(out/'nominations.json'), summary=summary,
                criteria=gate, check_reporting=all(gate.values()), compared_arms=n_arms,
                unique_generated_events=sum(len(q) for src in source.values() for q in src.values()),
                verified_prefixes=len(rows), verified_switches=sum(r['changed'] for r in rows),
                inputs={str(p.relative_to(ROOT)):run.digest(p) for p in
                        (ARCHIVE/'events.csv',ARCHIVE/'branches.jsonl.gz',prior.PARENTS/'episodes.jsonl.gz')})
    run.write(out/'result.json',data)
    print(json.dumps(data,ensure_ascii=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('choose','settle'))
    parser.add_argument('--out',type=Path,default=OUT)
    args = parser.parse_args()
    assert run.digest(OUT/'PROTOCOL.md') == PROTOCOL
    args.out.mkdir(parents=True,exist_ok=True)
    receipt = 'nominations.json' if args.stage == 'choose' else 'result.json'
    if (args.out/receipt).exists():
        raise FileExistsError('Use a separate --out directory to reproduce a frozen stage.')
    if args.stage == 'choose':
        choose(args.out)
    else:
        settle(args.out)
