"""Reconcile new-traffic delivery and the action-conditioned training diagnostic."""
from collections import Counter, defaultdict
import csv

import numpy as np

from tools import audit_kj1_credit_prefix as prior
from tools import audit_kj1_window_value_scale as cal
from tools import train_kj1_grant_aux as train

OUT, base, old = train.OUT, train.base, prior.old


def sign(x):
    return 'up' if x>1e-12 else 'down' if x < -1e-12 else 'tie'


def mechanism(chunks):
    assert len(chunks)==48
    groups=defaultdict(list)
    counts=Counter()
    position_rows=[]
    for seed,lag,rep,nlast,nearly,n,h,archive_hash in chunks:
        tag=f'{seed}_{lag}_{rep}'
        path=OUT/('positions_'+tag+'.json')
        assert base.checksum(path)==h and base.checksum(OUT/('branches_'+tag+'.jsonl.gz'))==archive_hash
        block=train.read(path)
        counts.update(last=nlast,earlier=nearly,executed=n,eligible_earlier_batches=block['eligible_batches'],
                      eligible_earlier_decisions=block['eligible_decisions'])
        assert len(block['rows'])==nlast+nearly
        for row in block['rows']:
            scope=row['scope']
            for nm,refnm in (('noAux','no16'),('vqAux','vq16')):
                arm=row['arms'][nm]
                realized={}
                for k in (nm,refnm,'bc'):
                    action=row['arms'][k]
                    fresh,retry=action['fresh'],action['retry']
                    x,y=prior.bits(fresh),prior.bits(retry)
                    fonly,ronly=int((x>y).sum()),int((y>x).sum())
                    gap=ronly-fonly
                    assert gap==retry['metrics']['on']-fresh['metrics']['on']
                    realized[k]=(fonly,ronly,gap)
                fonly,ronly,gap=realized[nm]
                direction=sign(gap)
                old_gap=realized[refnm][2]
                for ref in ('bc',refnm):
                    baseline=row['arms'][ref]
                    dpr=arm['pr']-baseline['pr']
                    dpair=arm['pair_r']-baseline['pair_r']
                    r=dict(seed=seed,lag=lag,rep=rep,scope=scope,b=row['b'],m=row['m'],
                           original=row['orig'],fresh_action=row['f'],retry_action=row['r'],
                           model=nm,reference=ref,fresh_only=fonly,retry_only=ronly,gap=gap,old_gap=old_gap,
                           pr=arm['pr'],base_pr=baseline['pr'],delta_pr=dpr,delta_pair=dpair,
                           weighted=dpair*gap,estimated=arm['estimated_gap'],
                           head_correct=int(gap*arm['estimated_gap']>0),old_weighted=dpair*old_gap)
                    position_rows.append(r)
                    groups[scope,nm,ref].append(r)
    assert counts['last']==198 and counts['earlier']<=192 and counts['executed']<=2712
    details={}
    for key,rows in groups.items():
        summary=dict(n=len(rows),weighted=prior.source_est(rows,'weighted'),old_weighted=prior.source_est(rows,'old_weighted'))
        nonzero=[r for r in rows if r['gap']]
        summary['head_correct']=sum(r['head_correct'] for r in nonzero)
        summary['nonzero']=len(nonzero)
        summary['head_by_sign']={k:sum(r['head_correct'] for r in rows if sign(r['gap'])==k)
                                 for k in ('up','down')}
        for field in ('gap','old_gap'):
            for label in ('up','down','tie'):
                s=[r for r in rows if sign(r[field])==label]
                summary[field+'_'+label]=dict(n=len(s),full=dict(Counter(sign(r['delta_pr']) for r in s)),
                    pair=dict(Counter(sign(r['delta_pair']) for r in s)),
                    delta_pr=prior.source_est(s,'delta_pr'),delta_pair=prior.source_est(s,'delta_pair'))
        details['/'.join(key)]=summary
    with (OUT/'grant_directions.csv').open('w',newline='',encoding='utf-8-sig') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(position_rows[0]))
        writer.writeheader()
        writer.writerows(position_rows)
    return dict(coverage=counts,groups=details)


def finish(record):
    assert record['status']=='complete' and len(record['business'])==24
    assert base.checksum(OUT/'mechanism.json')==record['mechanism_sha256']
    for path,h in record['code'].items():
        assert base.checksum(base.ROOT/path)==h
    # Rebuild each new branch and verify its endpoint bit vector against the frozen metric.
    branch_count=0
    chunks={tuple(c[:3]):c for c in record['mechanism']}
    for key,parent in old.items(old.OUT/'mothers.jsonl.gz'):
        if tuple(key) not in chunks:
            continue
        tag='_'.join(map(str,key))
        pos=train.read(OUT/('positions_'+tag+'.json'))
        lookup={(r['b'],r['m']):r for r in pos['rows']}
        seen=set()
        for ident,delta in old.items(OUT/('branches_'+tag+'.jsonl.gz')):
            b,m,arm,side=ident
            assert tuple(ident) not in seen
            seen.add(tuple(ident))
            data=old.expand_delta(parent,delta)
            rows=data['messages']
            outcome=lookup[b,m]['arms'][arm]['fresh' if side=='f' else 'retry']
            assert np.array_equal([r[5] for r in rows[1200:]],prior.bits(outcome))
            base.verify_contract(rows)
            assert data['cost']['dg_reserved_prb_symbols']==outcome['metrics']['locked']
            branch_count+=1
        assert len(seen)==chunks[tuple(key)][5]
    data={}
    unique=0
    for seed,n,h,archive_hash in record['business']:
        path=OUT/f'metrics_{seed}.json'
        archive=OUT/f'new_{seed}.jsonl.gz'
        assert base.checksum(path)==h and base.checksum(archive)==archive_hash
        assert n==22
        identities=None
        for (key,stats,flows,packed),(k,block) in zip(train.read(path),old.items(archive),strict=True):
            assert k==key and key[0]==seed
            msg=block['messages']
            ids=[r[:4] for r in msg]
            if identities is None:
                identities=ids
                unique+=len(ids)-1200
            assert identities==ids and base.verify_contract(msg)==flows and stats['fixed']==800
            assert sum(r[5] for r in msg[1200:])==stats['on']
            outcome=dict(metrics=stats,event_bits=packed)
            assert np.array_equal(prior.bits(outcome),[r[5] for r in msg[1200:]])
            data[tuple(key)]=outcome
    assert len(data)==528
    fields=cal.BUSINESS
    def coords(name):
        return [[[data[s,l,0 if name=='window' else r,name] for r in base.REPLICAS]
                 for l in base.CLOCKS] for s in train.NEW]
    def array(name,field):
        return np.array([[[r['metrics'][field] for r in clock] for clock in source] for source in coords(name)],float)
    names=('bc','no16','vq16','noAux','vqAux','window')
    den=array('bc','events').mean()
    means={}
    for name in names:
        means[name]={f:float(array(name,f).mean()) for f in fields}
        means[name]['rate']=100*means[name]['on']/den
    pairs={}
    for left,right in [('noAux','bc'),('noAux','no16'),('vqAux','bc'),('vqAux','vq16'),('vqAux','noAux'),
                       ('vqAux','window'),('no16','bc'),('vq16','bc'),('vq16','no16')]:
        stats={f:cal.summarize(array(left,f)-array(right,f)) for f in fields}
        saved=lost=0
        for s in train.NEW:
            for lag in base.CLOCKS:
                for rep in base.REPLICAS:
                    x=prior.bits(data[s,lag,rep,left])
                    y=prior.bits(data[s,lag,0 if right=='window' else rep,right])
                    saved+=int((x>y).sum())
                    lost+=int((x<y).sum())
        assert abs((saved-lost)/96-stats['on']['mean'])<1e-8
        pairs[left+'/'+right]=dict(stats,saved=saved,lost=lost)
    interaction=cal.summarize((array('vqAux','on')-array('vq16','on'))-(array('noAux','on')-array('no16','on')))
    sampling={}
    tr=train.read(OUT/'training.json')
    for rep,arm,_ in tr['arms']:
        j=train.read(train.basename(rep,arm).with_suffix('.json'))
        count=Counter()
        for step in j['records']:
            count.update(step['sampling'])
        assert count['earlier_retry']>0 and count['last_retry']>0
        sampling[f'{arm}/{rep}']=dict(count,units=j['aux_units'],seconds=j['seconds'])
    result=dict(unique_events=unique,episodes=len(data),checked_new_branches=branch_count,means=means,
                pairs=pairs,interaction=interaction,sampling=sampling,all_contracts=True)
    base.save(OUT/'audit.json',result)
    print('verified',len(data),'deployment episodes;',branch_count,'counterfactual continuations',flush=True)
