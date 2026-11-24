"""Read back physical events, recompute FIFO settlement and source-paired effects."""
from collections import Counter, defaultdict
import json

import numpy as np

from tools import review_kj1_srs_contention as s
from tools import audit_kj1_window_last_grant as legacy


def verify(ep):
    rows = ep['rows']
    flows = s.run.verify_contract(rows)
    assert flows == ep['flows']
    attempts = ep['attempts']
    assert ep['cost']['dg_actual_prb_symbols'] == 180*sum(r[5]>0 for r in attempts)+ep['cost']['dg_state_actual_prb_symbols']
    assert len(attempts)*180 + ep['cost'].get('dg_state_reserved_prb_symbols',0) == ep['cost']['dg_reserved_prb_symbols']
    paid_grants = len(attempts) + ep['cost'].get('dg_state_reserved_prb_symbols',0)//108
    assert ep['cost']['dci_cce'] == paid_grants*4
    assert ep['srs']==s.STEPS*96
    arrived = sorted(((slot//2+1)*5_000_000+(slot%2)*500_000,u,seq)
                     for slot,u,_,_,_,rnd,seq,ok in attempts if ok)
    lookup = {(r[0],r[1]):r for r in rows if r[0]>=12}
    assert len(set((u,n) for _,u,n in arrived))==len(arrived)
    # Simultaneous admission order follows the runtime's UE tie-breaker.
    next_free = 0
    for ready,u,seq in arrived:
        end = s.policy.air.wire_finish(max(ready,next_free), False)
        assert lookup[u,seq][4] == end
        next_free = end
    assert sum(r[4] is not None for r in lookup.values())==len(arrived)
    assert all(bool(r[5])==(r[4] is not None and r[4]<=r[3]*1000) for r in rows)
    return {k for k,r in lookup.items() if r[5]}


def delta(x,y,gx,gy):
    dx,dy=x['cost'],y['cost']
    return dict(save=len(gy-gx),lose=len(gx-gy),net=len(gy)-len(gx),
        flex=sum(y['flows'])-sum(x['flows']),
        grants=(dy['dci_cce']-dx['dci_cce'])//4,
        actual=dy['dg_actual_prb_symbols']-dx['dg_actual_prb_symbols'],
        reserved=dy['dg_reserved_prb_symbols']-dx['dg_reserved_prb_symbols'])


def effect(ds):
    arr = np.array([d['net'] for d in ds])
    result = dict(Counter())
    for k in ds[0]:
        result[k]=sum(d[k] for d in ds)
    result['n']=len(ds)
    result['sign']=[int(sum(arr>0)),int(sum(arr==0)),int(sum(arr<0))]
    rng = np.random.default_rng(20261117)
    result['source_ci']=np.quantile(rng.choice(arr,(12000,len(arr))).mean(axis=1),[.025,.975]).tolist()
    return result


def check_clock():
    bits = {(f,t) for symbol in (12,13) for off in range(6)
            for f in range(8*off,8*off+8) for t in [symbol]}
    assert len(bits)==96 and all(f<51 and t>=12 for f,t in bits)
    examples=np.tile(np.arange(s.STEPS),(12,1))
    obs=s.Soundings(examples)
    assert obs.at(0)[0]=={} and obs.at(4500)[0]=={}
    assert obs.at(4501)[0][12]==0 and obs.at(9500)[0][12]==0
    assert obs.at(10000)[0][12]==1
    return dict(srs_each_batch=len(bits),batches=s.STEPS,fee_per_episode=s.STEPS*96,
                grid_fraction=96/(51*14*2),cold_missing=1,
                age_tx_start_ms=[4.5,5.0],age_tx_end_ms=[5.,5.5])


def archive_comparison():
    """Retrospective estimator ablation on the old identical-rate branches."""
    seen=set()
    totals=defaultdict(Counter)
    for folder in (s.old.OUT,s.old.OUT/'event_capacity'):
        pos={(r['seed'],r['lag'],r['rep'],r['b'],r['m']):r
             for r in s.old.items(folder/'positions.jsonl.gz')}
        for key,cases in s.old.items(folder/'public_cases.jsonl.gz'):
            for c in cases:
                i=(*key,c['batch'],c['micro'])
                assert i not in seen
                seen.add(i)
                r=pos[i]
                f,j=c['nominations']
                def choice(case):
                    scores=legacy.visible_scores(case)
                    return legacy.choose(scores[f][6]-scores[j][6],r['orig_mode'])
                suppressed=[[u,slot,1,lo,hi] for u,slot,_,lo,hi in c['committed']]
                simple=choice(dict(c,committed=suppressed,next_required=0))
                protected=choice(dict(c,committed=suppressed))
                full=choice(c)
                assert full==r['predictions']['matched']
                if r['split']!='validation':
                    continue
                for tag,a,b in [('obligation',simple,protected),('inflight',protected,full),
                                ('both_vs_look',simple,full),('both_vs_deadline',r['predictions']['urgency'],full)]:
                    t=totals[tag]
                    t['n']+=1
                    t['distinct']+=s.old.ue_of(f)!=s.old.ue_of(j)
                    if a==b:
                        continue
                    t['switch']+=1
                    aa,bb=legacy.arm(r,a),legacy.arm(r,b)
                    t['save']+=r['saved_event'] if b=='fresh' else r['lost_event']
                    t['lose']+=r['lost_event'] if b=='fresh' else r['saved_event']
                    for metric in ('on','flex','actual','locked','grants'):
                        t[metric]+=bb[metric]-aa[metric]
    assert len(seen)==489
    return dict(total=len(seen),heldout=totals)


def main():
    grouped=defaultdict(list)
    pred=defaultdict(list)
    selected=[]
    sites=defaultdict(Counter)
    totals=defaultdict(Counter)
    checks=Counter()
    folder=s.OUT/'development'
    for seed in s.SEEDS:
        path=folder/f'{seed}.jsonl.gz'
        stream=iter(s.old.items(path))
        for row in next(stream):
            pred[row['slot']].append(row)
        records=list(stream)
        for ep in records:
            assert ep['seed']==seed
        for lag in s.run.CLOCKS:
            group=[ep for ep in records if ep['lag']==lag]
            arms={ep['arm']:ep for ep in group if ep['force'] is None}
            assert set(arms)==set(s.NAMES)
            goods={name:verify(ep) for name,ep in arms.items()}
            ref=arms['deadline']
            for name,ep in arms.items():
                assert all(a[:4]==b[:4] for a,b in zip(ep['rows'],ref['rows'],strict=True))
                assert ep['srs']==ref['srs']
                counts=totals[f'{lag}_{name}']
                counts['events']+=sum(r[0]>=12 for r in ep['rows'])
                counts['on']+=len(goods[name])
                counts['flex']+=sum(ep['flows'][u] for u in s.policy.FLEX)
                counts['required']+=sum(ep['flows'][u] for u in range(12) if u not in s.policy.FLEX)
                counts['diff_open']+=sum(r[0]>=12 and bool(r[5])!=(r[6] is not None and r[6]<=r[3]*1000) for r in ep['rows'])
                counts['actual']+=ep['cost']['dg_actual_prb_symbols']
                counts['reserved']+=ep['cost']['dg_reserved_prb_symbols']
                counts['grants']+=ep['cost']['dci_cce']//4
                counts['srs']+=ep['srs']
            for a,b in [('deadline','look'),('look','history'),('deadline','history')]:
                grouped[f'{lag}_{b}-{a}'].append(delta(arms[a],arms[b],goods[a],goods[b]))
            for r in ref['records']:
                for sub,cond in [('all',True),('close',r['close']),('close_different_ue',r['close'] and r['distinct'])]:
                    if cond:
                        z=sites[f'{lag}_{sub}']
                        z['n']+=1
                        z['different_ue']+=r['distinct']
                        z['debt_changes_look']+=r['choices'][1]!=r['debt_only']
                        z['inflight_changes_debt']+=r['choices'][2]!=r['debt_only']
                        z['history_changes_look']+=r['choices'][1]!=r['choices'][2]
                        z['history_changes_deadline']+=r['choices'][0]!=r['choices'][2]
                        z['debt_positive']+=r['next_required']>0
                        z['inflight']+=bool(r['inflight'])
            expect=next((r for r in ref['records'] if r['close']),None)
            branches=[e for e in group if e['force']]
            assert len(branches)==int(expect is not None)
            for branch in branches:
                assert branch['force']==expect
                ix=ref['records'].index(expect)
                assert ref['records'][:ix+1]==branch['records'][:ix+1]
                d=delta(ref,branch,goods['deadline'],verify(branch))
                selected.append(dict(seed=seed,lag=lag,site=expect,switched=d,
                    results_vs_deadline={name:int(p!=expect['choices'][0])*d['net']
                                         for name,p in zip(s.NAMES,expect['choices'])}))
                checks['branches']+=1
            checks['episodes']+=len(arms)
    channel_stats={}
    for slot,rows in pred.items():
        keys=('corr','rmse_db','brier','mean_brier','flat_brier')
        channel_stats[slot]={k:float(np.mean([r[k] for r in rows])) for k in keys}
        channel_stats[slot].update(n=sum(r['n'] for r in rows),fails=sum(r['fails'] for r in rows))
    result=dict(clock=check_clock(),curve=s.curve()[1],checks=checks,channel=channel_stats,sites=sites,legacy=archive_comparison(),
        totals=totals,paired={k:effect(v) for k,v in grouped.items()},by_source=grouped,branches=selected,
        files={p.name:s.run.checksum(p) for p in sorted(folder.glob('*.gz'))},
        inputs={str(p.relative_to(s.run.ROOT)):s.run.checksum(p) for p in
                (s.OUT/'PROTOCOL.md',s.old.OUT/'combined.json',s.C_SRC,s.run.ROOT/'tools/review_kj1_srs_contention.py',
                 s.run.ROOT/'tools/summarize_kj1_srs_contention.py')})
    # Source receipts are immutable. Rebuilding the derived summary must
    # reproduce every previously published scientific field and source digest.
    dest=s.OUT/'summary.json'
    if dest.exists():
        prior=json.loads(dest.read_text('utf8'))
        now=json.loads(json.dumps(result))
        assert all(now[k]==v for k,v in prior.items() if k!='inputs')
        assert all(now['inputs'][k]==v for k,v in prior['inputs'].items()
                   if s.Path(k).name!='summarize_kj1_srs_contention.py')
    with dest.with_suffix('.part').open('x',encoding='utf8') as f:
        json.dump(result,f,ensure_ascii=False,indent=1)
    dest.with_suffix('.part').replace(dest)
    print(json.dumps({k:result[k] for k in ('clock','curve','checks','channel','sites','totals','paired')}))
    print('paired positions',[(r['seed'],r['lag'],r['site']['distinct'],r['switched']['net'],r['results_vs_deadline']['history']) for r in selected])


if __name__ == '__main__':
    main()
