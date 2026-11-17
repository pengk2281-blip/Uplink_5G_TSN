"""Same-history bidirectional retry check, then paired fresh business deployment."""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import gzip
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
import torch

from tools import check_kj1_window_last_event_capacity as capacity
from tools import run_kj1_credit_prefix as prefix
from tools import train_kj1_grant_aux as train

base, policy, scales, old = train.base, train.policy, train.scales, prefix.old
OUT = train.OUT
NAMES = ('bc','no16','vq16','noAux','vqAux')
HEADS={}


def setup():
    scales.setup()
    for rep in base.REPLICAS:
        for name in (*NAMES,'old'):
            if name.endswith('Aux'):
                arm=name[:2]
                stem=train.basename(rep,arm)
                p=OUT/(stem.name+'_deploy.pt')
                full=train.AuxiliaryNet()
                full.load_state_dict(torch.load(stem.with_suffix('.pt'),weights_only=True))
                HEADS[rep,name]=(full.eval(),train.read(stem.with_suffix('.json'))['aux_units'])
            else:
                p=prefix.weights(rep,name)
            net=scales.GrantNet(1 if name in ('bc','old') else 128)
            net.load_state_dict(torch.load(p,weights_only=True))
            prefix.MODELS[rep,name]=net.eval()


class Scan(policy.Controller):
    def __init__(self,rep,last):
        super().__init__(prefix.MODELS[rep,'old'],vq=True)
        self.last=last
        self.early={}
        self.inputs={}
        self.eligible=0

    def choose(self,state):
        grant=super().choose(state)
        b,m=self.context.batch,len(state.issued)
        key=b,m
        if key in self.last:
            case=self.last[key]
            menu,_=self.context.menu(state)
            assert sorted(menu)==case['menu'] and state.history_digest.hex()==case['history']
            self.inputs[key]=policy.encode(state,self.context,menu)
        a=policy.action_id(grant)
        if not state.retry_requests or not state.pending or old.mode(a) not in ('fresh','retry'):
            return grant
        menu,_=self.context.menu(state)
        opts=[g for g in menu.values() if g is not None and g.ue>=12]
        if {g.retry for g in opts}!={False,True} or not capacity.fits_two(state,self.context,opts):
            return grant
        if not any(old.mode(k) in ('fresh','retry') and old.mode(k)!=old.mode(a) and k%2==a%2 for k in menu):
            return grant
        self.eligible+=1
        if b not in self.early:
            case=old.public_view(state,self.context,menu,a,self.model)
            case['nominations']=list(capacity.nominate(case))
            case['scope']='earlier'
            assert case['nominations'][0]%2==case['nominations'][1]%2 and key not in self.last
            self.early[b]=case
            self.inputs[key]=policy.encode(state,self.context,menu)
        return grant


def head_difference(rep,name,inputs,nominees):
    model,units=HEADS[rep,name]
    raw,q,mask=inputs
    if not prefix.queues(name):
        q=np.zeros_like(q)
    tensors=[torch.from_numpy(v[None]) for v in (raw,q,mask)]
    with torch.no_grad():
        scores,value,pred=model.heads(*tensors)
        bare,eval_value=prefix.MODELS[rep,name](*tensors)
        assert torch.equal(scores,bare) and torch.equal(value,eval_value)
        f,r=nominees
        return float(pred[0,r]-pred[0,f])*units


def compact_sides(pair,name,f,r):
    first,second=pair
    assert first['focus']['choice']==f and second['focus']['choice']==r
    assert first['focus']['digest']==second['focus']['digest']
    dist=first['focus']['distributions'][name]
    assert second['focus']['distributions'][name]==dist
    def side(o):
        return dict(metrics=o['metrics'],event_bits=o['event_bits'])
    return dict(pf=dist['p'][dist['menu'].index(f)],pr=dist['p'][dist['menu'].index(r)],
                pair_r=dist['retry_pair'],best=dist['best'],fresh=side(first),retry=side(second))


def mechanism_job(job):
    key,parent,group,reference_hash,deadline=job
    seed,lag,rep=key
    tag='_'.join(map(str,key))
    ref_path=prefix.OUT/(tag+'.json')
    assert base.checksum(ref_path)==reference_hash
    reference={(r['b'],r['m']):r for r in train.read(ref_path)['rows']}
    last={(c['batch'],c['micro']):c for c in group}
    assert last.keys()==reference.keys()
    src=base.inputs(seed,lag)
    scanner=Scan(rep,last)
    ep,journal=base.rollout(src,scanner)
    check=base.capture(ep,journal,scanner)
    assert [list(d)[:5] for d in check['decisions']]==[d[:5] for d in parent['decisions']]
    assert old.normalize(check['grants'])==parent['grants'] and check['messages']==parent['messages']
    earlier=sorted(scanner.early.values(),key=lambda c:hashlib.sha256(
        f"{seed}/{lag}/{rep}/{c['batch']}/{c['micro']}".encode('ascii')).digest())[:4]
    cases=sorted([*group,*earlier],key=lambda c:(c['batch'],c['micro']))
    grants=old.original_grants(parent)
    index={tuple(d[:2]):d for d in parent['decisions']}
    identities=[[m.ue,m.seq,m.born,m.due] for m in sorted(src[0])]
    results=[]
    n=0
    archive=OUT/('branches_'+tag+'.jsonl.gz')
    with gzip.open(archive,'xt',encoding='utf8',compresslevel=1) as stream:
        for c in cases:
            point=(c['batch'],c['micro'])
            scope='last' if point in last else 'earlier'
            f,r=c['nominations']
            row=dict(scope=scope,b=point[0],m=point[1],f=f,r=r,orig=c['orig'],history=c['history'],arms={})
            for name in NAMES:
                if scope=='last' and not name.endswith('Aux'):
                    ref=reference[point]
                    assert (f,r,c['history'])==(ref['f'],ref['r'],ref['history'])
                    pair=ref['local'][name]
                else:
                    pair=[]
                    for side,a in [('f',f),('r',r)]:
                        scales.budget(deadline)
                        out,delta=prefix.branch(src,identities,parent,index,grants,rep,c,name,None,a)
                        old.write_line(stream,[[*point,name,side],delta])
                        pair.append(out)
                        n+=1
                row['arms'][name]=compact_sides(pair,name,f,r)
                if name.endswith('Aux'):
                    row['arms'][name]['estimated_gap']=head_difference(rep,name,scanner.inputs[point],[f,r])
            results.append(row)
    path=OUT/('positions_'+tag+'.json')
    base.save(path,dict(key=key,eligible_decisions=scanner.eligible,eligible_batches=len(scanner.early),rows=results))
    return [*key,len(group),len(earlier),n,base.checksum(path),base.checksum(archive)]


def business(seed_deadline):
    seed,deadline=seed_deadline
    archive=OUT/f'new_{seed}.jsonl.gz'
    summaries=[]
    with gzip.open(archive,'xt',encoding='utf8',compresslevel=1) as stream:
        for lag in base.CLOCKS:
            src=base.inputs(seed,lag)
            identities=[[m.ue,m.seq,m.born,m.due] for m in sorted(src[0])]
            configs=[(rep,name) for rep in base.REPLICAS for name in NAMES]+[(0,'window')]
            for rep,name in configs:
                scales.budget(deadline)
                ctrl=policy.Controller(prefix.MODELS.get((rep,name)),vq=prefix.queues(name))
                assert ctrl.model is not None or name=='window'
                ep,journal=base.rollout(src,ctrl)
                block=base.capture(ep,journal,ctrl)
                metrics,flows,timely=old.audit.metrics(block,identities,src[2])
                k=[seed,lag,rep,name]
                old.write_line(stream,[k,block])
                summaries.append([k,metrics,flows,prefix.encode_bits(timely[1200:])])
    path=OUT/f'metrics_{seed}.json'
    base.save(path,summaries)
    return [seed,len(summaries),base.checksum(path),base.checksum(archive)]


def main():
    from tools import audit_kj1_grant_aux as audit
    tr=train.read(OUT/'training.json')
    assert tr['status']=='complete' and len(tr['frozen'])==8
    for name,h in {**tr['frozen'],**tr['logs']}.items():
        assert base.checksum(OUT/name)==h
    for p,h in tr['inputs'].items():
        assert base.checksum(base.ROOT/p)==h
    previous=train.read(prefix.OUT/'run.json')
    assert previous['status']=='complete'
    ref_hash={tuple(c[:3]):c[5] for c in previous['chunks']}
    cases=defaultdict(list)
    for folder in (old.OUT,old.OUT/'event_capacity'):
        path=folder/'public_cases.jsonl.gz'
        assert base.checksum(path)==train.read(folder/'census.json')['public']
        for key,group in old.items(path):
            if key[0] in old.FRESH_SOURCES:
                cases[tuple(key)].extend(group)
    mothers=old.OUT/'mothers.jsonl.gz'
    assert base.checksum(mothers)==train.read(old.OUT/'census.json')['mothers']
    assert len(cases)==48 and sum(map(len,cases.values()))==198
    reg=OUT/'run.json'
    if reg.exists():
        raise FileExistsError(reg)
    deadline=tr['start']+35*60
    record=dict(status='running',pid=os.getpid(),mechanism=[],business=[],code={
        str(p.relative_to(base.ROOT)):base.checksum(p) for p in
        (Path(__file__).resolve(),Path(audit.__file__),Path(capacity.__file__),Path(prefix.__file__),
         prefix.OUT/'run.json',OUT/'training.json')})
    base.save(reg,record)
    try:
        jobs=((key,parent,cases[tuple(key)],ref_hash[tuple(key)],deadline)
              for key,parent in old.items(mothers) if key[0] in old.FRESH_SOURCES)
        with ProcessPoolExecutor(max_workers=4,initializer=setup) as pool:
            for chunk in pool.map(mechanism_job,jobs):
                record['mechanism'].append(chunk)
                base.save(reg,record)
            evidence=audit.mechanism(record['mechanism'])
            base.save(OUT/'mechanism.json',evidence)
            record['mechanism_sha256']=base.checksum(OUT/'mechanism.json')
            record['before_new_seconds']=time.time()-tr['start']
            base.save(reg,record)
            print('mechanism completed',evidence['coverage'],flush=True)
            for chunk in pool.map(business,[(seed,deadline) for seed in train.NEW]):
                record['business'].append(chunk)
                base.save(reg,record)
        assert all(base.checksum(OUT/name)==h for name,h in tr['frozen'].items())
        record.update(status='complete')
    except Exception as exc:
        record.update(status='failed',error=repr(exc))
        raise
    finally:
        record['seconds']=time.time()-tr['start']
        base.save(reg,record)
    audit.finish(record)


if __name__=='__main__':
    main()
