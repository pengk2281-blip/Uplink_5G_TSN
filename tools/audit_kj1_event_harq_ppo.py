"""Reconcile the frozen diagnostic using only exported attempts, endpoints and decisions."""
import argparse
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'r20_6g_tsn/artifacts/kj1_industrial_event_harq_ppo_v1_20261114'
ARMS=('retry_first','lookahead','bc','no_vq','vq','masked','no_undecoded')
REPS=(73,137)
CASES=(('oai',0),('oai',500),('low',0),('low',500))


def read(path):
    return json.loads(path.read_text('utf-8'))


def lines(path):
    with gzip.open(path,'rt',encoding='utf-8') as f:
        for row in f:
            yield json.loads(row)


def split_arm(key,name):
    tag,lag,seed,*rep=key
    return (tag,lag,seed,rep[0] if rep else 0,name)


def group(key):
    return '/'.join(map(str,key))


def score_old_head(lo, hi, slot, batch, p):
    """Rebuild the public estimate from integer times, independently of the actor."""
    start_us = slot // 2 * 5000 + 4000 + slot % 2 * 500
    first_live = max(lo, start_us - 20000 + 1)
    count = max(0, hi - first_live + 1)
    live = count / (hi - lo + 1)
    w = p * live / (1 - live + p * live)
    # Ceil of the 1 Gb/s event frame finish in microseconds. U1 also
    # waits for the 10 us state gate at +500 us in the next cycle.
    completions = [(batch + 1 + i // 2) * 5000 + (3, 513)[i % 2] for i in range(4)]
    timely = [w * max(0, hi - max(first_live, end - 20000) + 1) / count if count else 0.
              for end in completions]
    return live, w, timely


def run(folder):
    receipt=read(folder/'run.json')
    if receipt['status']!='complete':
        raise ValueError('incomplete experiment')
    for name,value in receipt['frozen_before_evaluation'].items():
        assert hashlib.sha256((folder/name).read_bytes()).hexdigest()==value
    results=read(folder/'results.json')
    local=read(folder/'interventions.json')
    assert len(results)==32
    ids=defaultdict(set)
    with (folder/'event_differences.csv').open(encoding='utf-8') as f:
        for row in csv.DictReader(f):
            key=(row['condition'],int(row['lag_us']),int(row['seed']),int(row['replica']),row['baseline'],
                 row['batch'],row['micro'],row['alternative'])
            value=(int(row['ue']),int(row['seq']),row['effect'])
            assert value not in ids[key]
            ids[key].add(value)
    eval_pairs={}
    obs={}
    aggregate=defaultdict(Counter)
    periods={}
    event_source={}
    attempts={}
    unique=set()
    covered=set()
    branches={}
    for stamps,arm,m,rows,journal in lines(folder/'episodes.jsonl.gz'):
        key=split_arm(stamps,arm)
        tag,lag,seed,rep,_=key
        assert key not in unique
        unique.add(key)
        state=[(u,seq,born,due,gate,ok) for u,seq,born,due,gate,ok,op in journal if u<12]
        assert periods.setdefault(seed,state)==state
        assert len(state)==1200 and all(rec[-1] for rec in state)
        assert all(a==[100,100,0] for a in m['periodic'])
        ev=[(u,n,bo,du) for u,n,bo,du,_,_,_ in journal if u>=12]
        assert len(ev)==len(set(ev))==m['events'] and event_source.setdefault(seed,ev)==ev
        assert all(ok==(gate is not None and gate<=due*1000) for _,_,_,due,gate,ok,_ in journal)
        good={(u,n) for u,n,_,_,_,ok,_ in journal if u>=12 and ok}
        assert len(good)==m['timely']
        cost=m['costs']
        assert len(rows)==m['grants'] and 4*len(rows)==cost['dci_cce']
        assert len(rows)*180==cost['dg_reserved_prb_symbols']
        assert sum(r[5]!=0 for r in rows)*180==cost['dg_actual_prb_symbols']
        assert sum(r[5]==0 for r in rows)==cost.get('empty_dg',0)
        if arm.startswith('one_'):
            _,b,k,a=arm.split('_')
            origin=(tag,lag,seed,rep,'vq')
            assert [r for r in rows if r[0]//2<int(b)]==[r for r in attempts[origin] if r[0]//2<int(b)]
            diffkey=(tag,lag,seed,rep,'one_action',b,k,a)
            want=eval_pairs[origin]
            got={(u,n,'saved') for u,n in want-good}|{(u,n,'lost') for u,n in good-want}
            assert ids.get(diffkey,set())==got
            branches[tag,lag,seed,rep,int(b),int(k),int(a)]=(len(want-good),len(good-want))
            covered.add(diffkey)
        else:
            eval_pairs[key]=good
            if arm=='vq':
                attempts[key]=rows
            acc=aggregate[tag,lag,rep,arm]
            acc.update({k:m[k] for k in ('events','timely','grants','recovered','gate_flips','mix')})
            acc.update(cost)
            acc['empty_buffer_new']+=sum(r[2] and r[5]==1 for r in rows)
            acc['empty_buffer_dtx']+=sum(r[2] and r[5]==0 for r in rows)
    for cell in results:
        tag,lag=cell['case']
        seed=cell['seed']
        for rr,metrics in cell['replicas'].items():
            rep=int(rr)
            want=eval_pairs[tag,lag,seed,rep,'vq']
            for other,pair in metrics['pairs'].items():
                ref=eval_pairs[tag,lag,seed,rep if other not in ARMS[:2] else 0,other]
                diffkey=(tag,lag,seed,rep,other,'','','')
                got={(u,n,'saved') for u,n in want-ref}|{(u,n,'lost') for u,n in ref-want}
                assert ids.get(diffkey,set())==got and len(want-ref)==pair['saved'] and len(ref-want)==pair['lost']
                covered.add(diffkey)
                obs.setdefault((tag,lag,rep,other),Counter()).update({k:pair[k] for k in ('saved','lost','net')})
    assert set(ids)<=covered
    trial={(x['case'][0],x['case'][1],x['seed'],x['rep'],x['batch'],x['micro'],x['alt']):x for x in local}
    found=set()
    positions=0
    mechanisms=defaultdict(Counter)
    opportunities=defaultdict(Counter)
    action_classes=Counter()
    debt_classes=Counter()
    for stamps,choices,views in lines(folder/'vq_decisions.jsonl.gz'):
        tag,lag,seed,rep=stamps
        view={(b,k):data for b,k,data in views}
        for b,k,c,off,undec,hist in choices:
            v=view.get((b,k))
            if v:
                cutoff=b*5_000_000
                for u,entry in v['ledger'].items():
                    slot,(_,lo,hi),ready,live,weight,timely,status=entry
                    assert ready<cutoff and status in ('waiting','inflight')
                    p=7382/82608 if tag=='oai' else .01
                    wanted_live,wanted_weight,wanted_timely=score_old_head(lo,hi,slot,b,p)
                    assert live==wanted_live and weight==wanted_weight
                    assert np.allclose(timely,wanted_timely,rtol=0,atol=1e-14)
                    retry_codes=[action for action in v['menu'] if action//4+12==int(u) and action%4>=2]
                    if retry_codes:
                        cc=opportunities[tag,lag,rep]
                        cc['public_retry_choices']+=1
                        cc['positive_current']+=any(timely[action%2]>0 for action in retry_codes)
                        cc['positive_next']+=any(x>0 for x in timely[2:])
            if c==off and c==undec:
                continue
            positions+=1
            for d in {off,undec}-{c}:
                key=tag,lag,seed,rep,b,k,d
                test=trial[key]
                assert branches[key]==(test['pair']['saved'],test['pair']['lost'])
                assert test['pair']['net']==test['pair']['saved']-test['pair']['lost']
                found.add(key)
                assert test['vq']==c and (c==48 or c in v['menu']) and (d==48 or d in v['menu'])
                for origin,alt in (('all',off),('undecoded',undec)):
                    if alt!=d:
                        continue
                    assert origin in test['origins']
                    cc=mechanisms[tag,lag,rep,origin]
                    net=test['pair']['net']
                    cc['tested']+=1
                    cc['positive' if net>0 else 'negative' if net<0 else 'zero']+=1
                    if origin=='undecoded':
                        assert v['ledger']
                        def kind(action):
                            return 'stop' if action==48 else 'retry' if action%4>=2 else 'new'
                        action_classes[kind(c)+'/'+kind(d)]+=1
                        for action in (c,d):
                            if kind(action)=='retry':
                                entry=v['ledger'][str(action//4+12)]
                                value=(entry[4],*entry[5])
                                debt_classes['/'.join(map(str,value))]+=1
    assert found==set(trial) and len(local)==len(trial) and len(unique)==384+len(trial)
    bins=defaultdict(Counter)
    for stamps,entries,count in lines(folder/'ledger.jsonl.gz'):
        tag,lag,seed,rep=stamps
        truth={a[0]:a for a in attempts[tag,lag,seed,rep,'vq']}
        starts={r[4]:r for r in entries if r[2]=='undecoded'}
        assert set(starts)=={a[0] for a in truth.values() if not a[2] and not a[-1]}
        pr=7382/82608 if tag=='oai' else .01
        for slot,x in starts.items():
            at,obs_tick,_,u,_,(_,lo,hi),ready,_=x
            _,weight,_=score_old_head(lo,hi,slot,slot//2,pr)
            name='0' if weight==0 else '1' if weight==1 else 'fractional'
            tr=truth[slot]
            assert tr[1]==u and at==ready and obs_tick>=at
            cc=bins[tag,lag,rep,name]; cc['n']+=1;cc['sum_weight']+=weight;cc['actual_tb']+=tr[5]==1
    primary=[]
    for seed in range(93000,93008):
        src=[r for r in results if r['seed']==seed and r['case'][0]=='oai']
        primary.append(np.mean([m['pairs']['no_vq']['net'] for r in src for m in r['replicas'].values()]))
    draws=np.random.default_rng(34607).integers(0,8,(10000,8))
    estimates=np.array(primary)[draws].mean(1)
    criteria={}
    for rep in REPS:
        def mean_gain(tag,arm):
            return sum(obs[tag,lag,rep,arm]['net'] for lag in (0,500))/16
        resource={}
        for name in ('no_vq','lookahead'):
            rr=rep if name=='no_vq' else 0
            for k in ('dg_reserved_prb_symbols','dg_actual_prb_symbols','dci_cce'):
                a=sum(aggregate['oai',lag,rep,'vq'][k] for lag in (0,500))
                b=sum(aggregate['oai',lag,rr,name][k] for lag in (0,500))
                resource[f'{name}/{k}']=(a-b)/b
        criteria[str(rep)]=dict(primary_vs_plain=mean_gain('oai','no_vq'),
                                primary_vs_lookahead=mean_gain('oai','lookahead'),
                                low_vs_plain=mean_gain('low','no_vq'),resource_excess=resource)
    uncertain_net=sum(obs['oai',lag,rep,'no_undecoded']['net'] for lag in (0,500) for rep in REPS)
    unique_gains=sorted({x['seed'] for x in local if x['case'][0]=='oai' and
                         'undecoded' in x['origins'] and x['pair']['net']>0})
    checks=dict(primary_directions=all(v['primary_vs_plain']>0 for v in criteria.values()),
                primary_magnitude=bool(np.mean(primary)>=.5),
                lookahead_tolerance=all(v['primary_vs_lookahead']>=-1 for v in criteria.values()),
                low_protection=all(v['low_vs_plain']>=-1 for v in criteria.values()),
                resource_limits=all(all(r<=.01 for r in v['resource_excess'].values()) for v in criteria.values()),
                status_frames_identical=True,
                uncertain_positive=uncertain_net>0,uncertain_positive_sources=len(unique_gains)>=2)
    summary=dict(continuous=384,branches=len(local),positions=positions,
                 changed_event_rows=sum(map(len,ids.values())),
                 aggregate={group(k):dict(v) for k,v in aggregate.items()},
                 pair={group(k):dict(v) for k,v in obs.items()},
                 mechanism={group(k):dict(v) for k,v in mechanisms.items()},
                 public_retry_windows={group(k):dict(v) for k,v in opportunities.items()},
                 undecoded_action_classes=dict(action_classes),undecoded_selected_debts=dict(debt_classes),
                 calibration={group(k):dict(v) for k,v in bins.items()},
                 primary=dict(by_source=primary,mean=np.mean(primary),
                              ci95=np.quantile(estimates,[.025,.975]).tolist()),
                 criteria=criteria,undecoded_net=uncertain_net,undecoded_gain_sources=unique_gains,
                 checks=checks,expand=all(checks.values()))
    (folder/'audit.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8')
    print('Verified',len(unique),'complete journals,',positions,'changed decisions,',len(trial),'single-action branches')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=OUT)
    run(parser.parse_args().out)
