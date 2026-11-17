"""Independently reconcile continuous endpoints, public nominations and all switch effects."""
import argparse
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
from itertools import groupby, product
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'r20_6g_tsn/artifacts/kj1_harq_last_slot_continuous_v1_20261114'
METHODS = ('matched', 'individual', 'vq')
PAIRS = (('matched', 'individual'), ('matched', 'vq'), ('individual', 'vq'))
CASES = (('oai', 0), ('oai', 500), ('low', 0), ('low', 500))
REPS = (73, 137)
SEEDS = range(104000, 104024)
LIMIT_COSTS = ('dg_reserved_prb_symbols', 'dg_actual_prb_symbols', 'dci_cce')


def records(path):
    with gzip.open(path, 'rt', encoding='utf-8') as stream:
        for line in stream:
            yield json.loads(line)


class GroupReader:
    """Allow sparse streams, keeping at most one cell's raw journals in memory."""
    def __init__(self, path):
        self.groups = groupby(records(path), key=lambda row: tuple(row[0]))
        self.head = next(self.groups, None)

    def take(self, key):
        if self.head is None or self.head[0] != key:
            return []
        group = list(self.head[1])
        self.head = next(self.groups, None)
        return group


def hexdigest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def possible(lo, hi, ends):
    return [max(0, hi - max(lo, t-20000) + 1) / (hi-lo+1) for t in ends]


def public_scores(st, batch, v):
    """Rebuild conditional birth support, old-block uncertainty and feasible two-slot assignments."""
    menu = v['menu']
    slot = menu[0] % 2
    assert {a % 2 for a in menu} == {slot} and {a % 4 >= 2 for a in menu} == {False, True}
    assert v['first'] < 48 and v['first'] % 2 != slot
    ends = [5000*batch+t for t in (5003, 5513, 10003, 10513)]
    rate = 7382/82608 if st[0] == 'oai' else 0.01
    weights = {}
    for a in menu:
        u = str(12+a//4)
        if a%4 < 2:
            _, lo, hi = v['fresh'][u]
            raw = possible(lo, hi, ends)
        else:
            orig, (_, lo, hi), ready, live, prob, _, _ = v['ledger'][u]
            assert u in v['unresolved'] and ready < batch*5000000
            low = max(lo, orig//2*5000 + 4000 + orig%2*500 - 20000 + 1)
            portion = max(0, hi-low+1)/(hi-lo+1)
            w = portion*rate/(1-portion+portion*rate)
            assert abs(w-prob) < 1e-12 and abs(portion-live) < 1e-12
            raw = [0.]*4 if low > hi else [w*t for t in possible(low, hi, ends)]
        weights[a] = [round(x, 14) for x in raw]
        assert all(abs(x-y)<1e-12 for x,y in zip(raw, v['windows'][str(a)]))
    opt = {}
    for a in menu:
        others = [o for o in menu if o//4 != a//4]
        next_ues = {o//4 for o in others if any(weights[o][2:])}
        plans = [(0, 0.0)]
        for x, y in product([None,*others], repeat=2):
            if x is not None and y is not None and x//4 == y//4:
                continue
            values = [weights[c][2+j] for j, c in enumerate((x, y)) if c is not None]
            plans.append((sum(k > 0 for k in values), sum(values)))
        forecast = v['actions'][str(a)]
        assert forecast['next_unavoidable_count'] == len(next_ues)-max(n for n,_ in plans)
        assert forecast['next_eligible_ues'] == sorted(u+12 for u in next_ues)
        assert set(forecast['last']) == {o for o in others if weights[o][slot]>0 and not any(weights[o][2:])}
        scores = dict(matched=weights[a][slot]+max(s for _,s in plans), individual=weights[a][slot]-weights[a][2])
        assert all(abs(val-forecast[k])<1e-12 for k,val in scores.items())
        opt[a] = scores
    actor = max([*menu, 48], key=lambda a: (v['scores'][str(a)], -a))
    assert v['choices']['vq'] == actor
    for k in ('matched', 'individual'):
        pick = 48 if actor == 48 else max(menu,key=lambda a:(round(opt[a][k],12),v['scores'][str(a)],-a))
        assert v['choices'][k] == pick


def check_arm(st, name, m, rows, journal, sources, status):
    identities = [(u,n,bo,du) for u,n,bo,du,g,ok,og in journal]
    assert identities == sources.setdefault(st[2], identities)
    assert len(set((u,n) for u,n,bo,du in identities)) == len(journal)
    assert all(du == bo+(8000 if u<12 else 20000) and ok == (g is not None and g<=du*1000)
               for u,n,bo,du,g,ok,og in journal)
    periodic = [(u,n,g) for u,n,bo,du,g,ok,og in journal if u<12 and ok]
    assert len(periodic) == 1200 and periodic == status.setdefault(st[2],periodic)
    assert m['periodic'] == [[100,100,0]]*12
    ok_events = {(u,n) for u,n,bo,du,g,ok,og in journal if u>=12 and ok}
    assert m['timely'] == len(ok_events) and m['events'] == len(journal)-1200
    byslot = {r[0]: r for r in rows}
    assert len(byslot)==len(rows)==m['grants']
    re = [r for r in rows if r[2]]
    c = dict(dci_cce=4*len(rows), dg_reserved_prb_symbols=180*len(rows),
             dg_actual_prb_symbols=180*sum(bool(r[5]) for r in rows), empty_dg=sum(not r[5] for r in rows),
             regrant=len(re), tb_retry=sum(r[5]==2 for r in re), regrant_empty_buffer=sum(r[5]!=2 for r in re))
    assert all(m['costs'].get(k,0)==val for k,val in c.items())
    assert all(r[5]!=2 or r[2] for r in rows)
    actual = defaultdict(list)
    for r in rows:
        if r[6] is not None:
            actual[(r[1],r[6])].append(r)
    for u,n,bo,du,g,ok,og in journal:
        if u>=12:
            attempts = actual.get((u,n),[])
            assert [r[5] for r in attempts] == list(range(1,len(attempts)+1)) and len(attempts)<=2
            assert sum(r[7] for r in attempts)==int(g is not None)
    extra = dict(grants=len(rows), timely=m['timely'], events=m['events'], periodic=len(periodic),
                 gate_flips=m['gate_flips'], recovered=m['recovered'],
                 regrant_new_head=sum(r[5]==1 for r in re), regrant_dtx=sum(r[5]==0 for r in re))
    return dict(ok=ok_events, costs=m['costs'], stats={**m['costs'], **c, **extra}, air=byslot,
                by_event={(r[0],r[1]):r for r in journal if r[0]>=12}, attempts=actual, max_sr=m['max_sr'])


def delta(base, new):
    return {k:new.get(k,0)-base.get(k,0) for k in sorted(base.keys()|new.keys())}


def outcome(a, b, report, key, ev):
    # Direction here is new A minus base B.
    saved, lost = a['ok']-b['ok'], b['ok']-a['ok']
    assert (len(saved),len(lost),len(saved)-len(lost),0)==tuple(report[k] for k in ('saved','lost','net','changed_status'))
    assert report['cost_delta']==delta(b['costs'],a['costs'])
    wanted = {e: 'saved' for e in saved} | {e:'lost' for e in lost}
    lines = ev.pop(key,{})
    assert set(lines)==set(wanted)
    for e,line in lines.items():
        assert wanted[e]==line['effect']
        rb,ra = b['by_event'][e],a['by_event'][e]
        assert [int(line[k]) for k in ('born_us','due_us')]==ra[2:4]==rb[2:4]
        for col,raw,arm in [('baseline',rb,b),('new',ra,a)]:
            at = line[f'{col}_exit_ns']
            assert (int(at) if at else None)==raw[4]
            assert json.loads(line[f'{col}_attempts'])==arm['attempts'].get(e,[])
    return saved,lost


def wm(x):
    return int(x>0),int(x==0),int(x<0)


def row_effect(counts, report):
    counts.update({k:report[k] for k in ('saved','lost','net')})
    counts.update(dict(zip(('positive','tie','negative'),wm(report['net']))))


def collect(folder):
    receipt = json.loads((folder/'run.json').read_text('utf-8'))
    assert receipt['status']=='complete' and receipt['protocol']==hexdigest(OUT/'PROTOCOL.md')
    assert all(hexdigest(ROOT/p)==h for p,h in receipt['frozen_inputs'].items())
    ev = defaultdict(dict)
    with (folder/'events.csv').open(encoding='utf-8', newline='') as stream:
        for line in csv.DictReader(stream):
            st=(line['condition'], *(int(line[k]) for k in ('lag_us','seed','rep')))
            key=(*st,line['left'],line['right'],line['stage'],line['batch'])
            e=int(line['ue']),int(line['seq'])
            assert e not in ev[key]
            ev[key][e]=line
    readers = {n:GroupReader(folder/f'{n}.jsonl.gz') for n in
               ('continuous','decisions','comparisons','branches','attribution')}
    sources, status, tables, pairs, switches = {}, {}, {}, {}, []
    stats, switchstats, archives = defaultdict(Counter),defaultdict(Counter),Counter()
    menus, retained_stops = Counter(), 0
    for seed in SEEDS:
        for case in CASES:
            for rep in REPS:
                st = (*case,seed,rep)
                arms, choices, paths = {}, {}, {}
                for name in ('continuous','branches'):
                    rows = readers[name].take(st)
                    if name=='continuous':
                        assert [r[1] for r in rows]==list(METHODS)
                    for _, method, m, grants, end in rows:
                        assert method not in arms
                        arm=arms[method]=check_arm(st,method,m,grants,end,sources,status)
                        archives[name]+=1
                        if name=='continuous':
                            tables[st,method]=dict(max_sr=arm['max_sr'],**arm['stats'])
                            stats[(*case,rep,method)].update(arm['stats'])
                for _,method,steps,mixed in readers['decisions'].take(st):
                    ctx=choices[method]={int(k):v for k,v in mixed.items()}
                    path=paths[method]={(b,u):(a,h) for b,u,a,h in steps}
                    assert len(path)==len(steps) and {p[0] for p in path}==set(range(205))
                    grants = arms[method]['air']
                    assert len(grants)==sum(a!=48 for _,_,a,h in steps)
                    for b,u,a,h in steps:
                        if a!=48:
                            r=grants[2*b+a%2]
                            assert a==4*(r[1]-12)+2*int(r[2])+r[0]%2
                    for b,v in ctx.items():
                        public_scores(st,b,v)
                        assert path[b,0][0]==v['first'] and path[b,1][0]==v['choices'][method]
                        menus[(*case,rep,method)]+=1
                        retained_stops+=int(v['choices']['vq']==48)
                assert set(paths)==set(METHODS)
                cont={}
                for _,left,right,diff,grant_changes in readers['comparisons'].take(st):
                    a,b=arms[left],arms[right]
                    saved,lost=outcome(a,b,diff,(*st,left,right,'full',''),ev)
                    different={i//2 for i in a['air'].keys()|b['air'].keys()
                               if [(r[1],r[2]) for r in [a['air'].get(i)] if r] !=
                                  [(r[1],r[2]) for r in [b['air'].get(i)] if r]}
                    assert {row[0] for row in grant_changes}==different
                    cont[left,right]=saved,lost
                    pairs[st,left,right]=dict(saved=len(saved),lost=len(lost),net=diff['net'],diff_batches=len(different))
                manifest=readers['attribution'].take(st)
                assert len(cont)==3
                branch_names=set()
                for left,right in PAIRS:
                    rows=[r for r in manifest if r[1:3]==[left,right]]
                    expected=[b for b,v in choices[left].items() if v['choices'][left]!=v['choices'][right]]
                    assert [r[3] for r in rows]==sorted(expected)
                    signed, costs, previous = Counter(),Counter(),right
                    saved_sum=lost_sum=0
                    for _,_,_,b,base,new,digest,picks,diff in rows:
                        assert base==previous and new in arms
                        if new not in METHODS:
                            branch_names.add(new)
                        v=choices[left][b]
                        assert picks==v['choices'] and paths[left][b,1]==(picks[left],digest)
                        a,c=arms[new],arms[base]
                        saved,lost=outcome(a,c,diff,(*st,left,right,'switch',str(b)),ev)
                        signed.update(saved)
                        signed.subtract(lost)
                        saved_sum+=len(saved)
                        lost_sum+=len(lost)
                        costs.update(diff['cost_delta'])
                        focal=2*b+picks[left]%2
                        def prior(arm):
                            return {s:r for s,r in arm['air'].items() if s//2<=b and s!=focal}
                        assert prior(a)==prior(c)==prior(arms[left])
                        selected = [c['air'][focal],a['air'][focal]]
                        assert [4*(r[1]-12)+2*int(r[2])+r[0]%2 for r in selected]==[picks[right],picks[left]]
                        dc=[v['actions'][str(picks[k])]['next_unavoidable_count'] for k in (right,left)]
                        group=switchstats[(*case,rep,left,right)]
                        group['switches']+=1
                        row_effect(group,diff)
                        group['capacity_changed']+=dc[0]!=dc[1]
                        group['vq_agrees_left']+=picks['vq']==picks[left]
                        row=dict(condition=case[0],lag_us=case[1],seed=seed,radio_seed=seed+100000,rep=rep,
                                 batch=b,ms=5*b,left=left,right=right,base_path=base,new_path=new,
                                 public_history=digest,first=v['first'],base_action=picks[right],new_action=picks[left],
                                 frozen_choice=picks['vq'],base_deficit=dc[0],new_deficit=dc[1],
                                 base_target_attempt=selected[0],new_target_attempt=selected[1],
                                 saved=sorted(saved),lost=sorted(lost),net=diff['net'],cost_delta=diff['cost_delta'])
                        switches.append(row)
                        previous=new
                    assert previous==(left if rows else right)
                    s,l=cont[left,right]
                    assert {e:v for e,v in signed.items() if v}==({e:1 for e in s}|{e:-1 for e in l})
                    assert all(costs[k]==val for k,val in delta(arms[right]['costs'],arms[left]['costs']).items())
                    assert saved_sum-len(s)==lost_sum-len(l)
                    pairs[st,left,right].update(switches=len(rows),reversed_pairs=saved_sum-len(s))
                assert branch_names==arms.keys()-set(METHODS)
    assert not ev and all(r.head is None for r in readers.values())
    assert archives['continuous']==576 and archives['branches']==receipt['counts']['interior']
    assert len(switches)==receipt['counts']['switches']
    return dict(sources=sources,tables=tables,pairs=pairs,stats=stats,switches=switches,
                switchstats=switchstats,menus=menus,stop=retained_stops,archives=archives)


def summarize(folder,data):
    stats, pairs, switches = data['stats'],data['pairs'],data['switches']
    rng=np.random.default_rng(34608)
    samples=rng.integers(0,len(SEEDS),(10000,len(SEEDS)))
    report=dict(sources=len(SEEDS),source_events=sum(len(x)-1200 for x in data['sources'].values()),
                periodic_unique=1200*len(SEEDS),archives=data['archives'],public_menus=sum(data['menus'].values()),
                retained_stop=data['stop'],groups={},effects={},source_contrasts={},switch_counts={})
    costs_ok,noninferior=True,True
    for case in CASES:
        lab='/'.join(map(str,case))
        for rep in REPS:
            for k in METHODS:
                table=stats[(*case,rep,k)]
                report['groups'][f'{lab}/{rep}/{k}']=dict(table,mixed_last_slots=data['menus'][(*case,rep,k)],max_sr=max(
                    data['tables'][(*case,seed,rep),k]['max_sr'] for seed in SEEDS))
        for left,right in PAIRS:
            label=f'{lab}/{left}-{right}'
            per_seed=[]
            for seed in SEEDS:
                per_seed.append(np.mean([pairs[(*case,seed,r),left,right]['net'] for r in REPS]))
            arr=np.array(per_seed)
            report['source_contrasts'][label]=dict(
                mean=float(arr.mean()),ci95=np.quantile(arr[samples].mean(axis=1),[.025,.975]).tolist(),
                win=int((arr>0).sum()),tie=int((arr==0).sum()),loss=int((arr<0).sum()),values=arr.tolist())
            for rep in REPS:
                key=f'{label}/{rep}'
                summed=Counter()
                for s in SEEDS:
                    summed.update(pairs[(*case,s,rep),left,right])
                ratios={k:stats[(*case,rep,left)][k]/stats[(*case,rep,right)][k]-1 for k in LIMIT_COSTS}
                report['effects'][key]=dict(summed,cost_fractions=ratios)
                report['switch_counts'][key]=data['switchstats'][(*case,rep,left,right)]
                if left=='matched':
                    costs_ok &= all(r<=.01+1e-12 for r in ratios.values())
                    if case!=CASES[0] or right=='vq':
                        noninferior &= summed['net']>=-len(SEEDS)
    main=report['source_contrasts']['oai/0/matched-individual']
    mv=report['source_contrasts']['oai/0/matched-vq']
    selected=[s for s in switches if (s['condition'],s['lag_us'],s['left'],s['right'])==('oai',0,'matched','individual')]
    evidence=[s for s in selected if s['base_deficit']!=s['new_deficit'] and s['net']>0]
    report['mechanism']=dict(primary_direct=len(selected),matches_actor=sum(s['new_action']==s['frozen_choice'] for s in selected),
                             distinct_positive_sources=sorted({s['seed'] for s in evidence}),
                             differing_deficit=sum(s['base_deficit']!=s['new_deficit'] for s in selected),
                             positive_cases=[[s['seed'],s['rep'],s['batch'],s['net']] for s in evidence])
    for name, subset in [('actor_already_agrees',[s for s in selected if s['new_action']==s['frozen_choice']]),
                         ('different_from_actor',[s for s in selected if s['new_action']!=s['frozen_choice']]),
                         ('deficit_changes',[s for s in selected if s['base_deficit']!=s['new_deficit']])]:
        totals=Counter()
        for s in subset:
            row_effect(totals,dict(saved=len(s['saved']),lost=len(s['lost']),net=s['net']))
        report['mechanism'][name]=dict(totals,cases=len(subset),sources=len({s['seed'] for s in subset}))
    criteria=dict(both_positive=all(report['effects'][f'oai/0/matched-individual/{r}']['net']>0 for r in REPS),
                  mean_at_least_half=main['mean']>=.5,spread=main['win']>=3 and main['win']>main['loss'],
                  not_below_actor=mv['mean']>=0,other_delivery_floors=bool(noninferior),periodic_exact=True,
                  all_costs_within_one_percent=bool(costs_ok),mechanism_two_sources=len({s['seed'] for s in evidence})>=2)
    report['criteria']=criteria
    report['recommend_limited_vq_ablation']=all(criteria.values())
    with (folder/'switches.csv').open('w',encoding='utf-8',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(switches[0]))
        writer.writeheader()
        for s in switches:
            writer.writerow({k:json.dumps(v,separators=(',',':')) if isinstance(v,(dict,list)) else v for k,v in s.items()})
    with (folder/'source_results.csv').open('w',encoding='utf-8',newline='') as stream:
        writer=csv.writer(stream)
        writer.writerow('condition lag_us seed radio_seed rep left right events left_timely right_timely saved lost net different_batches switches reversed_pairs'.split())
        for (st,left,right),c in pairs.items():
            tag,lag,seed,rep=st
            a,b=data['tables'][st,left],data['tables'][st,right]
            writer.writerow([tag,lag,seed,seed+100000,rep,left,right,a['events'],a['timely'],b['timely'],
                             *[c[k] for k in ('saved','lost','net','diff_batches','switches','reversed_pairs')]])
    report['audit_sha256']=hexdigest(Path(__file__))
    (folder/'audit.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:report[k] for k in ('archives','public_menus','mechanism','criteria','recommend_limited_vq_ablation')}))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=OUT)
    folder=parser.parse_args().out
    summarize(folder,collect(folder))
