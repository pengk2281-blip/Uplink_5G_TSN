"""Frozen paired-grant intervention audit and independent deadline comparison."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
import gzip
import os
from pathlib import Path
import time

import torch

from tools import train_kj1_paired_grant as trial

base,old,policy,prefix,scales=trial.base,trial.old,trial.policy,trial.prefix,trial.scales
aux=trial.aux_eval
OUT=trial.OUT
NAMES=('bc','no16','vq16','noPair','vqPair')


def setup():
    scales.setup()
    for rep in base.REPLICAS:
        for name in NAMES:
            p=OUT/f'{name}_{rep}.pt' if name in trial.ARMS else prefix.weights(rep,name)
            model=scales.GrantNet(1 if name=='bc' else 128)
            model.load_state_dict(torch.load(p,weights_only=True))
            prefix.MODELS[rep,name]=model.eval()


def timely_fraction(req,end):
    return Fraction(max(0,req.high_us-max(req.low_us,end-20000)+1),req.high_us-req.low_us+1)


def deadline_layout(state,batch):
    template=policy.WindowPolicy(policy.WINDOW,False)
    template.choose(state)
    plan=template.batches[-1]['actual']
    event_slots=[(u,pos,r) for u,pos,r in plan if u>=12]
    if not event_slots:
        return plan
    ends=policy.previous.window_ends(batch)
    legal={}
    for grant in state.legal_actions():
        if grant.ue<12:
            continue
        req=(state.retry_requests if grant.retry else state.pending)[grant.ue]
        code=policy.action_id(grant)
        current=timely_fraction(req,ends[grant.slot%2])
        legal.setdefault(grant.ue,[]).append((code,grant.slot%2,current-timely_fraction(req,ends[2]),current))
    # Each UE can fill at most one fixed slot. For a fixed mask, all future UEs are identical
    # across partial plans, so only the lexicographically best score and placement are needed.
    n=len(event_slots)
    dp={0:((0,0,0),(-1,)*n)}
    for u,opts in sorted(legal.items()):
        updated=dp.copy()
        for used,(score,codes) in dp.items():
            for a,pos,urg,now in opts:
                for i,ref in enumerate(event_slots):
                    if used&(1<<i) or pos!=ref[1]:
                        continue
                    is_same=(u,pos,old.mode(a)=='retry')==ref
                    result=(score[0]+urg,score[1]+now,score[2]+int(is_same))
                    ids=codes[:i]+(a,)+codes[i+1:]
                    mask=used|(1<<i)
                    best=updated.get(mask)
                    if best is None or result>best[0] or (result==best[0] and ids<best[1]):
                        updated[mask]=(result,ids)
        dp=updated
    choices=iter(dp[(1<<n)-1][1])
    layout=[]
    for u,pos,r in plan:
        if u>=12:
            a=next(choices)
            assert a%2==pos
            u,r=old.ue_of(a),old.mode(a)=='retry'
        layout.append((u,pos,r))
    assert len(layout)==len(plan) and len({u for u,_,_ in layout})==len(plan)
    return layout


class DeadlineRule:
    collect=False

    def __init__(self):
        self.batch=-1
        self.remaining=[]
        self.picks=[]
        self.stats=Counter()

    def choose(self,state):
        b,m=state.tick//old.CYCLE,len(state.issued)
        if b!=self.batch:
            assert not self.remaining
            self.batch=b
            self.context=policy.BatchHistory(state)
            self.remaining=list(deadline_layout(state,b))
        menu,physical=self.context.menu(state)
        if self.remaining:
            u,pos,r=self.remaining.pop(0)
            grant=next(g for g in menu.values() if g and (g.ue,g.slot%2,g.retry)==(u,pos,r))
        else:
            grant=menu[policy.STOP]
        self.picks.append([b,m,policy.action_id(grant),physical,len(menu),None])
        return grant


class ArchiveMenus:
    collect=False

    def __init__(self,parent,rows):
        self.grants=old.original_grants(parent)
        self.original={tuple(d[:2]):d for d in parent['decisions']}
        self.rows={(r['b'],r['m']):r for r in rows}
        self.cases={}
        self.stats=Counter()
        self.picks=[]

    def choose(self,state):
        b,m=state.tick//old.CYCLE,len(state.issued)
        key=b,m
        grant=self.grants.get(key)
        decision=self.original[key]
        assert policy.action_id(grant)==decision[2]
        self.picks.append(decision)
        if key in self.rows:
            row=self.rows[key]
            menu,_=policy.BatchHistory(state).menu(state)
            assert state.history_digest.hex()==row['history'] and row['f'] in menu and row['r'] in menu
            self.cases[key]=dict(batch=b,micro=m,menu=sorted(menu),history=row['history'],
                                 nominations=[row['f'],row['r']],orig=row['orig'])
        return grant


def mechanism(job):
    key,parent,metrics_hash,deadline=job
    seed,lag,rep=key
    tag='_'.join(map(str,key))
    prior_path=aux.OUT/f'positions_{tag}.json'
    assert base.checksum(prior_path)==metrics_hash
    cached=trial.read(prior_path)['rows']
    src=base.inputs(seed,lag)
    ids=[[m.ue,m.seq,m.born,m.due] for m in sorted(src[0])]
    scanner=ArchiveMenus(parent,cached)
    ep,j=base.rollout(src,scanner)
    check=base.capture(ep,j,scanner)
    assert check['messages']==parent['messages'] and old.normalize(check['grants'])==parent['grants']
    results=[]
    archive=OUT/f'branches_{tag}.jsonl.gz'
    with gzip.open(archive,'xt',encoding='utf8',compresslevel=1) as stream:
        for r in cached:
            case=scanner.cases[r['b'],r['m']]
            item={k:r[k] for k in ('scope','b','m','f','r','orig','history')}
            item['arms']={k:r['arms'][k] for k in ('bc','no16','vq16')}
            for arm in trial.ARMS:
                pair=[]
                for side,a in (('f',r['f']),('r',r['r'])):
                    scales.budget(deadline)
                    out,delta=prefix.branch(src,ids,parent,scanner.original,scanner.grants,rep,case,arm,None,a)
                    pair.append(out)
                    old.write_line(stream,[[r['b'],r['m'],arm,side],delta])
                item['arms'][arm]=aux.compact_sides(pair,arm,r['f'],r['r'])
            results.append(item)
    path=OUT/f'positions_{tag}.json'
    base.save(path,dict(key=key,rows=results))
    return [*key,len(results),base.checksum(path),base.checksum(archive)]


def business(job):
    seed,deadline=job
    archive=OUT/f'new_{seed}.jsonl.gz'
    rows=[]
    with gzip.open(archive,'xt',encoding='utf8',compresslevel=1) as stream:
        for lag in base.CLOCKS:
            src=base.inputs(seed,lag)
            ids=[[m.ue,m.seq,m.born,m.due] for m in sorted(src[0])]
            configs=[(r,n) for r in base.REPLICAS for n in NAMES]+[(0,'deadline'),(0,'window')]
            for rep,name in configs:
                scales.budget(deadline)
                if name=='deadline':
                    ctrl=DeadlineRule()
                elif name=='window':
                    ctrl=policy.Controller()
                else:
                    ctrl=policy.Controller(prefix.MODELS[rep,name],vq=prefix.queues(name))
                ep,j=base.rollout(src,ctrl)
                block=base.capture(ep,j,ctrl)
                metrics,flows,timely=old.audit.metrics(block,ids,src[2])
                key=[seed,lag,rep,name]
                old.write_line(stream,[key,block])
                rows.append([key,metrics,flows,prefix.encode_bits(timely[1200:])])
    path=OUT/f'metrics_{seed}.json'
    base.save(path,rows)
    return [seed,len(rows),base.checksum(path),base.checksum(archive)]


def main():
    from tools import audit_kj1_paired_grant as audit
    tr=trial.read(OUT/'training.json')
    assert tr['status']=='complete'
    assert all(base.checksum(OUT/n)==h for n,h in tr['files'].items())
    assert all(base.checksum(base.ROOT/p)==h for p,h in tr['inputs'].items())
    prior=trial.read(aux.OUT/'run.json')
    assert prior['status']=='complete'
    hashes={tuple(r[:3]):r[6] for r in prior['mechanism']}
    mothers=old.OUT/'mothers.jsonl.gz'
    assert base.checksum(mothers)==trial.read(old.OUT/'census.json')['mothers']
    reg=OUT/'run.json'
    if reg.exists():
        raise FileExistsError(reg)
    record=dict(status='running',pid=os.getpid(),mechanism=[],business=[],inputs={
        str(p.relative_to(base.ROOT)):base.checksum(p) for p in
        (OUT/'training.json',aux.OUT/'run.json',Path(aux.__file__),Path(audit.__file__),Path(__file__).resolve())})
    deadline=tr['start']+40*60
    base.save(reg,record)
    try:
        with ProcessPoolExecutor(max_workers=4,initializer=setup) as pool:
            jobs=((key,p,hashes[tuple(key)],deadline) for key,p in old.items(mothers) if tuple(key) in hashes)
            for chunk in pool.map(mechanism,jobs):
                record['mechanism'].append(chunk)
                base.save(reg,record)
            results=audit.mechanism(record['mechanism'])
            base.save(OUT/'mechanism.json',results)
            record['mechanism_hash']=base.checksum(OUT/'mechanism.json')
            base.save(reg,record)
            print('mechanism checked',results['coverage'],flush=True)
            for chunk in pool.map(business,[(s,deadline) for s in trial.NEW]):
                record['business'].append(chunk)
                base.save(reg,record)
        assert all(base.checksum(OUT/p)==h for p,h in tr['files'].items() if p.endswith('.pt'))
        record['status']='complete'
    except Exception as exc:
        record.update(status='failed',error=repr(exc))
        raise
    finally:
        record['seconds']=time.time()-tr['start']
        base.save(reg,record)
    audit.finish(record)


if __name__=='__main__':
    main()
