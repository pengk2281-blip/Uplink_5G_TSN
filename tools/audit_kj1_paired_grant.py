"""Reconcile the actual treatment labels, probability shifts and deployment cost."""
from collections import Counter,defaultdict
import csv
import gzip
import json

import numpy as np

from tools import audit_kj1_credit_prefix as pc
from tools import audit_kj1_window_value_scale as cal
from tools import train_kj1_paired_grant as trial

OUT,old,base=trial.OUT,trial.old,trial.base


def sign(x):
    return 'up' if x>1e-12 else 'down' if x < -1e-12 else 'tie'


def direction_summary(rows,field):
    return dict(n=len(rows),direction=dict(Counter(sign(r[field]) for r in rows)),
                estimate=pc.source_est(rows,field))


def mechanism(chunks):
    counts=Counter()
    groups=defaultdict(list)
    assert len(chunks)==48
    for seed,lag,rep,n,h,ah in chunks:
        tag=f'{seed}_{lag}_{rep}'
        path=OUT/f'positions_{tag}.json'
        assert base.checksum(path)==h and base.checksum(OUT/f'branches_{tag}.jsonl.gz')==ah
        block=trial.read(path)
        assert len(block['rows'])==n
        for r in block['rows']:
            counts[r['scope']]+=1
            for arm,orig in [('noPair','no16'),('vqPair','vq16')]:
                side=r['arms'][arm]
                original=r['arms'][orig]
                f,t=(pc.bits(side[k]) for k in ('fresh','retry'))
                saved,lost=int((t>f).sum()),int((t<f).sum())
                gap=saved-lost
                assert gap==side['retry']['metrics']['on']-side['fresh']['metrics']['on']
                old_gap=original['retry']['metrics']['on']-original['fresh']['metrics']['on']
                for ref in ('bc',orig):
                    prior=r['arms'][ref]
                    full=side['pr']-prior['pr']
                    pair=side['pair_r']-prior['pair_r']
                    row=dict(seed=seed,lag=lag,rep=rep,b=r['b'],m=r['m'],scope=r['scope'],arm=arm,ref=ref,
                             f=r['f'],r=r['r'],orig=r['orig'],gap=gap,old_gap=old_gap,saved=saved,lost=lost,
                             pr=side['pr'],prior_pr=prior['pr'],full=full,pair=pair,
                             weighted=gap*pair,old_weighted=old_gap*pair)
                    groups[r['scope'],arm,ref].append(row)
    assert counts=={'earlier':141,'last':198}
    details={}
    for key,rows in groups.items():
        result=dict(n=len(rows),weighted=pc.source_est(rows,'weighted'),
                    old_weighted=pc.source_est(rows,'old_weighted'))
        for label in ('gap','old_gap'):
            for group in ('up','down','tie'):
                chosen=[r for r in rows if sign(r[label])==group]
                result[label+'_'+group]={f:direction_summary(chosen,f) for f in ('full','pair')}
        details['/'.join(key)]=result
    with (OUT/'grant_directions.csv').open('w',newline='',encoding='utf-8-sig') as out:
        pts=[r for rows in groups.values() for r in rows]
        w=csv.DictWriter(out,fieldnames=list(pts[0]))
        w.writeheader()
        w.writerows(pts)
    return dict(coverage=counts,groups=details)


def check_training():
    reg=trial.read(OUT/'training.json')
    for file,h in reg['files'].items():
        assert base.checksum(OUT/file)==h
    table=[]
    stats=defaultdict(Counter)
    for rep in base.REPLICAS:
        aligned={}
        for arm in trial.ARMS:
            fp=OUT/f'train_{rep}_{arm}.jsonl.gz'
            batches=trial.read(OUT/f'train_{rep}_{arm}.json')
            assert [e[0] for b in batches for e in b['episodes']]==list(base.TRAIN)
            assert [(b['group'],len(b['positions'])) for b in batches]==[
                (g['group'],sum(g['quota'].values())) for g in reg['banked']]
            sequence=old.items(fp)
            keys=[]
            for b in batches:
                group=b['group']
                with gzip.open(OUT/f'bank_{rep}_{group}.json.gz','rt',encoding='utf8') as f:
                    stored=json.load(f)
                for pos,cached in zip(b['positions'],stored['cases'],strict=True):
                    c=cached['case']
                    key=(pos['seed'],pos['lag'],pos['b'],pos['m'],pos['history'],pos['f'],pos['r'])
                    keys.append(key)
                    assert key==(cached['seed'],cached['lag'],c['batch'],c['micro'],c['history'],*c['nominations'])
                    bits=[]
                    for a,side in zip(c['nominations'],pos['sides'],strict=True):
                        loc,diff=next(sequence)
                        assert loc==[group,*key[:4],a]
                        block=old.expand_delta(stored['parents'][str(pos['seed'])],diff)
                        rows=block['messages']
                        base.verify_contract(rows)
                        flags=np.array([r[5] for r in rows[1200:]],dtype=np.uint8)
                        assert old.target_receipt(block,c,a) and int(flags.sum())==side['on']
                        assert trial.prefix.encode_bits(flags.tobytes())==side['bits']
                        bits.append(flags)
                    gain=int((bits[1]>bits[0]).sum())
                    loss=int((bits[1]<bits[0]).sum())
                    assert pos['gap']==gain-loss
                    stats[arm+'/'+pos['scope']][sign(gain-loss)]+=1
                    table.append(dict(rep=rep,arm=arm,group=group,seed=key[0],lag=key[1],b=key[2],m=key[3],
                                      scope=pos['scope'],fresh=pos['f'],retry=pos['r'],saved=gain,lost=loss,gap=gain-loss))
            assert next(sequence,None) is None
            aligned[arm]=keys
        assert aligned['noPair']==aligned['vqPair']
    with (OUT/'training_pairs.csv').open('w',newline='',encoding='utf-8-sig') as out:
        w=csv.DictWriter(out,fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)
    return dict(n=len(table),labels=stats,quota=reg['quota'])


def finish(record):
    assert record['status']=='complete' and base.checksum(OUT/'mechanism.json')==record['mechanism_hash']
    for path,h in record['inputs'].items():
        assert base.checksum(base.ROOT/path)==h
    tr=check_training()
    chunks={tuple(r[:3]):r for r in record['mechanism']}
    checked=0
    for key,parent in old.items(old.OUT/'mothers.jsonl.gz'):
        if tuple(key) not in chunks:
            continue
        tag='_'.join(map(str,key))
        rows=trial.read(OUT/f'positions_{tag}.json')['rows']
        idx={(r['b'],r['m']):r for r in rows}
        seen=set()
        for loc,diff in old.items(OUT/f'branches_{tag}.jsonl.gz'):
            b,m,arm,side=loc
            assert tuple(loc) not in seen
            seen.add(tuple(loc))
            result=idx[b,m]['arms'][arm]['fresh' if side=='f' else 'retry']
            msgs=old.expand_delta(parent,diff)['messages']
            base.verify_contract(msgs)
            assert np.array_equal(pc.bits(result),[r[5] for r in msgs[1200:]])
        assert len(seen)==4*len(rows)
        checked+=len(seen)
    data={}
    unique=0
    for seed,n,h,ah in record['business']:
        file=OUT/f'metrics_{seed}.json'
        archive=OUT/f'new_{seed}.jsonl.gz'
        assert n==24 and base.checksum(file)==h and base.checksum(archive)==ah
        ids=None
        for (k,metrics,flows,encoded),(key,block) in zip(trial.read(file),old.items(archive),strict=True):
            assert k==key and seed==k[0]
            rows=block['messages']
            if ids is None:
                ids=[r[:4] for r in rows]
                unique+=len(ids)-1200
            assert ids==[r[:4] for r in rows] and base.verify_contract(rows)==flows and metrics['fixed']==800
            o=dict(metrics=metrics,event_bits=encoded)
            assert np.array_equal(pc.bits(o),[r[5] for r in rows[1200:]])
            data[tuple(k)]=o
    assert len(data)==576 and checked==1356
    def lookup(s,l,r,n):
        return data[s,l,0 if n in ('deadline','window') else r,n]
    def array(name,field):
        return np.array([[[lookup(s,l,r,name)['metrics'][field] for r in base.REPLICAS]
                          for l in base.CLOCKS] for s in trial.NEW],dtype=float)
    means={}
    for name in ('bc','no16','vq16','noPair','vqPair','deadline','window'):
        obj=means[name]={f:float(array(name,f).mean()) for f in cal.BUSINESS}
        obj['rate']=100*obj['on']/array(name,'events').mean()
    contrasts=[('noPair','bc'),('noPair','no16'),('noPair','deadline'),('vqPair','bc'),('vqPair','vq16'),
               ('vqPair','deadline'),('vqPair','noPair'),('deadline','window'),('vq16','no16')]
    pairs={}
    for a,b in contrasts:
        stats={f:cal.summarize(array(a,f)-array(b,f)) for f in cal.BUSINESS}
        saved=lost=0
        for seed in trial.NEW:
            for lag in base.CLOCKS:
                for rep in base.REPLICAS:
                    x,y=(pc.bits(lookup(seed,lag,rep,nm)) for nm in (a,b))
                    saved+=int((x>y).sum())
                    lost+=int((x<y).sum())
        assert abs((saved-lost)/96-stats['on']['mean'])<1e-8
        pairs[a+'/'+b]=dict(stats,saved=saved,lost=lost)
    interaction=cal.summarize(array('vqPair','on')-array('vq16','on')-array('noPair','on')+array('no16','on'))
    base.save(OUT/'audit.json',dict(unique=unique,deployments=len(data),verified_mechanism=checked,
              training=tr,means=means,pairs=pairs,interaction=interaction,all_contracts=True))
    print('verified training pairs',tr['n'],'mechanism branches',checked,'deployments',len(data),flush=True)
