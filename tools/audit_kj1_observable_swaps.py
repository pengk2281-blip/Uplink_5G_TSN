"""Retrospective audit of the 192 frozen batch-return examples; no fitting."""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
import gzip
import hashlib
import json
from pathlib import Path
import random
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
from scipy.stats import rankdata
from tools.run_kj1_batch_return import ART,EVAL,Controller,physical,old,p
from tools.check_kj1_cross_batch import match_slots,sample_compatible_upper,WitnessSchedule
from r20_6g_tsn.research.kj1_industrial_flow_profile_v1 import Message


def signature(arr):
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


def suffix(messages,seed,b,draw):
    cutoff=5000*b
    retained=[m for m in messages if m.periodic or m.born<=cutoff]
    for ue in p.air.EVENT_UES:
        known=[m for m in retained if m.ue==ue]
        last=known[-1].born if known else None
        seq=len(known)
        rng=random.Random(f'observable-suffix/{seed}/{b}/{draw}/{ue}')
        lo=max(cutoff+1,last+20000 if known else 0)
        hi=last+50000 if known else 34999
        while lo<=hi:
            born=rng.randint(lo,hi)
            if born>=1000000:
                break
            retained.append(Message(ue,seq,born))
            seq+=1
            lo,hi=born+20000,born+50000
    return tuple(sorted(retained))


def run_pair(msgs,b,base,alt):
    ep,j,good,_=base
    branch,_,after,_=physical(msgs,Controller(force=(b,alt)))
    tick=b*p.air.CYCLE+p.air.CONTROL
    assert [g for g in ep.grant_log if g[0]<tick]==[g for g in branch.grant_log if g[0]<tick]
    assert tuple((g[1]-12)*2+int(g[3][0]%p.air.CYCLE==4500*p.air.US)
                 for g in branch.grant_log if g[0]==tick)==tuple(alt)
    return [len(after-good),len(good-after)]


def work(args):
    seed,records=args
    msgs=p.source(seed)
    ctrl=Controller(record=True)
    base=physical(msgs,ctrl)
    ev=[m for m in msgs if not m.periodic]
    own=match_slots(ev,2,False)
    _,_,witness,_=physical(msgs,WitnessSchedule(own))
    upper=min(sample_compatible_upper(ev,2),len(match_slots(ev,2,True)),(len(ev)+len(own))//2)
    assert len(witness)<=upper and len(base[2])<=upper
    for row in records:
        b=row['batch']
        orig,alt,x,q=ctrl.examples[b]
        assert list(orig)==row['original'] and list(alt)==row['alternative'] and np.array_equal(q,row['queue'])
        chosen=next(a for a in orig if a not in alt)
        replaced=next(a for a in alt if a not in orig)
        # Public matrix keeps UE identities, histories and plans; no outcome or seed.
        row['full_hash']=signature(x)
        row['vq_hash']=signature(q)
        row['slack_hash']=signature(np.concatenate([q,x[[chosen//2,replaced//2],50:54].ravel(),
                                                    [chosen%2]]))
        row['delta_gap']=float(q[17])
        row['delta_local_risk']=float((x[replaced//2,50+replaced%2]-x[replaced//2,52])-
                                      (x[chosen//2,50+chosen%2]-x[chosen//2,52]))
        ids={12+chosen//2,12+replaced//2}
        affected=row['saved']+row['lost']
        row['third_party']=sum(z[0] not in ids for z in affected)
        row['unborn']=sum(z[2]>b*5000 for z in affected)
        row['gate_flips']=sum((base[1][m][1] != (m in base[0].runtime.egress.always_open and
                                base[0].runtime.egress.always_open[m]<=m.due*1000)) for m in ev) if row is records[0] else 0
        if len(orig)==2:
            switch=tuple(sorted((a^1 for a in orig),key=lambda a:a%2))
            row['position_swap']=run_pair(msgs,b,base,switch)
        row['other_futures']=[]
        if row['net']>0 or row['accepted']:
            for d in (0,1):
                cf=suffix(msgs,seed,b,d)
                newctrl=Controller(record=True)
                newbase=physical(cf,newctrl)
                o,a,xx,qq=newctrl.examples[b]
                assert (o,a)==(orig,alt) and np.array_equal(xx,x) and np.array_equal(q,qq)
                cutoff=b*p.air.CYCLE
                assert sorted(m for m in cf if m.born*1000<=cutoff)==sorted(m for m in msgs if m.born*1000<=cutoff)
                row['other_futures'].append(run_pair(cf,b,newbase,alt))
    return records,dict(events=len(ev),rule=len(base[2]),witness=len(witness),upper=upper,
                        gate_flips=sum(r['gate_flips'] for r in records))


def main():
    preds=np.load(ART/'pair_predictions.npz')
    models=[k for k in preds.files if k not in ('seed','batch','target')]
    by_seed=defaultdict(list)
    with gzip.open(ART/'evaluation_pairs.jsonl.gz','rt') as f:
        for i,line in enumerate(f):
            row=json.loads(line)
            assert (row['seed'],row['batch'])==(preds['seed'][i],preds['batch'][i])
            row['net']=len(row['saved'])-len(row['lost'])
            row['scores']={}
            row['accepted']=[]
            for k in models:
                saved,lost=preds[k][i].sum((0,1))
                row['scores'][k]=float(saved-lost)
                if saved>lost:
                    row['accepted'].append(k)
            by_seed[row['seed']].append(row)
    rows=[]
    budgets={}
    with ProcessPoolExecutor(max_workers=3) as pool:
        for seed,(group,bound) in zip(EVAL,pool.map(work,[(s,by_seed[s]) for s in EVAL])):
            rows.extend(group)
            budgets[seed]=bound
            print('Reviewed',seed,flush=True)
    summary={}
    for k in models:
        hits=[r for r in rows if k in r['accepted']]
        scores=[r['scores'][k] for r in rows]
        positive=np.array([r['net']>0 for r in rows])
        n=positive.sum()
        summary[k]=dict(positive=sum(r['net']>0 for r in hits),zero=sum(r['net']==0 for r in hits),
                        negative=sum(r['net']<0 for r in hits),
                        auc=float((rankdata(scores)[positive].sum()-n*(n+1)/2)/(n*(len(rows)-n))))
    for key in ['full_hash','vq_hash','slack_hash']:
        groups=defaultdict(list)
        for r in rows:
            groups[r[key]].append(r)
        summary[key]=dict(distinct=len(groups),positive_with_nonpositive=sum(
            r['net']>0 and any(v['net']<=0 for v in groups[r[key]]) for r in rows))
    old.write_json(ART/'observable_swaps.json',dict(summary=summary,budgets=budgets,rows=rows))
    with (ART/'reviewed_swaps.csv').open('w',encoding='utf8',newline='') as f:
        w=csv.writer(f)
        w.writerow(['seed','batch','saved','lost','net','accepted','risk_change','gap_change','third_party',
                    'unborn','future_1_net','future_2_net','position_swap_net'])
        for r in rows:
            future=[s-l for s,l in r['other_futures']] or ['','']
            swap=r.get('position_swap')
            w.writerow([r['seed'],r['batch'],len(r['saved']),len(r['lost']),r['net'],' '.join(r['accepted']),
                        r['delta_local_risk'],r['delta_gap'],r['third_party'],r['unborn'],*future,
                        swap[0]-swap[1] if swap else ''])


if __name__=='__main__':
    main()
