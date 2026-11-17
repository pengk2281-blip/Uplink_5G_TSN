"""Train a full-menu PPO actor with explicitly paired grant-return supervision."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import gzip
import hashlib
import json
import os
import sys
from pathlib import Path
import time

import numpy as np
import torch

from tools import eval_kj1_grant_aux as aux_eval
from tools import run_kj1_credit_prefix as prefix

base, scales, policy, old = prefix.base, prefix.scales, prefix.policy, prefix.old
ppo=policy.ppo
OUT=prefix.OUT.with_name('industrial_paired_grant_v1_20261116')
NEW=range(764900,764924)
ARMS=('noPair','vqPair')
read=prefix.read


def ranked(value):
    return hashlib.sha256('/'.join(map(str,value)).encode('ascii')).digest()


class BankScan(policy.Controller):
    def __init__(self,rep):
        super().__init__(scales.start_net(rep,128).eval())
        self.positions={}

    def choose(self,state):
        g=super().choose(state)
        if not state.pending or not state.retry_requests:
            return g
        menu,_=self.context.menu(state)
        events=[(a,h) for a,h in menu.items() if old.mode(a) in ('fresh','retry')]
        pairs=[(f,r) for f,_ in events if old.mode(f)=='fresh' for r,_ in events
               if old.mode(r)=='retry' and f%2==r%2]
        if not pairs:
            return g
        b=self.context.batch
        scope='early' if aux_eval.capacity.fits_two(state,self.context,[h for _,h in events]) else 'last'
        if scope=='early' and (scope,b) in self.positions:
            return g
        raw,q,mask=policy.encode(state,self.context,menu)
        with torch.inference_mode():
            score=self.model(torch.from_numpy(raw[None]),torch.zeros_like(torch.from_numpy(q[None])),
                             torch.from_numpy(mask[None]))[0][0].tolist()
        orig=policy.action_id(g)
        assert int(np.argmax(score))==orig
        nominees=max(pairs,key=lambda p:(orig in p,score[p[0]]+score[p[1]],-p[0],-p[1]))
        self.positions[scope,b]=dict(scope=scope,batch=b,micro=len(state.issued),history=state.history_digest.hex(),
            menu=sorted(menu),nominations=list(nominees),orig=orig,raw=raw.tolist(),q=q.tolist())
        return g


def bank(job):
    group,deadline=job
    candidates={}
    parents={}
    counts={}
    for rep in base.REPLICAS:
        candidates[rep]={'early':[],'last':[]}
        for i in range(group*4,group*4+4):
            scales.budget(deadline)
            seed,lag=base.TRAIN[i],base.CLOCKS[i%2]
            ctrl=BankScan(rep)
            ep,journal=base.rollout(base.inputs(seed,lag),ctrl)
            parent=old.normalize(base.capture(ep,journal,ctrl))
            base.verify_contract(parent['messages'])
            parents[rep,seed]=parent
            for (scope,b),c in ctrl.positions.items():
                candidates[rep][scope].append(dict(seed=seed,lag=lag,case=c))
        counts[rep]={s:len(v) for s,v in candidates[rep].items()}
    quota={s:min(4,*(counts[r][s] for r in base.REPLICAS)) for s in ('early','last')}
    for rep in base.REPLICAS:
        selected=[]
        for s in ('early','last'):
            choices=candidates[rep][s]
            choices.sort(key=lambda x:ranked((group,rep,x['seed'],x['case']['batch'],x['case']['micro'])))
            selected+=choices[:quota[s]]
        path=OUT/f'bank_{rep}_{group}.json.gz'
        with gzip.open(path,'xt',encoding='utf8',compresslevel=1) as f:
            json.dump(dict(cases=selected,parents={s:parents[rep,s] for s in sorted({c['seed'] for c in selected})}),
                      f,separators=(',',':'))
    return dict(group=group,quota=quota,available=counts)


def targets(rep,arm,group,model,deadline,stream):
    with gzip.open(OUT/f'bank_{rep}_{group}.json.gz','rt',encoding='utf8') as f:
        bank_data=json.load(f)
    storage={}
    samples=[]
    prefix.MODELS[rep,arm]=model.eval()
    for entry in bank_data['cases']:
        seed,lag,c=entry['seed'],entry['lag'],entry['case']
        src=base.inputs(seed,lag)
        if seed not in storage:
            parent=bank_data['parents'][str(seed)]
            storage[seed]=(parent,{tuple(d[:2]):d for d in parent['decisions']},old.original_grants(parent))
        parent,index,grants=storage[seed]
        ids=[[m.ue,m.seq,m.born,m.due] for m in sorted(src[0])]
        pair=[]
        for a in c['nominations']:
            scales.budget(deadline)
            outcome,delta=prefix.branch(src,ids,parent,index,grants,rep,c,arm,None,a)
            pair.append(outcome)
            old.write_line(stream,[[group,seed,lag,c['batch'],c['micro'],a],delta])
        assert pair[0]['focus']['distributions']==pair[1]['focus']['distributions']
        gap=pair[1]['metrics']['on']-pair[0]['metrics']['on']
        f,r=c['nominations']
        mask=np.zeros(policy.STOP+1,dtype=bool)
        mask[c['menu']]=True
        dist=pair[0]['focus']['distributions'][arm]
        raw=np.array(c['raw'],np.float32)
        q=np.array(c['q'],np.float32)
        if not prefix.queues(arm):
            q.fill(0)
        with torch.inference_mode():
            prob=model(*(torch.from_numpy(x[None]) for x in (raw,q,mask)))[0][0].double().softmax(0)
            assert abs(float(prob[f])-dist['p'][dist['menu'].index(f)])<1e-7
            assert abs(float(prob[r])-dist['p'][dist['menu'].index(r)])<1e-7
        samples.append((raw,q,mask,f,r,gap,dict(seed=seed,lag=lag,b=c['batch'],m=c['micro'],scope=c['scope'],
            history=c['history'],f=f,r=r,gap=gap,sides=[dict(on=o['metrics']['on'],bits=o['event_bits']) for o in pair])))
    return samples


def update(model,opt,eps,enabled,rng,pairs):
    rows=[r for ep,_ in eps for r in ep]
    credits=[ppo.credit(ep,j) for ep,j in eps]
    adv,target=(torch.from_numpy(np.concatenate(v).astype(np.float32)) for v in zip(*credits))
    raw,q,mask,act=ppo.packed(rows,enabled)
    control=mask.sum(1)>1
    adv=(adv-adv[control].mean())/(adv[control].std(unbiased=False)+1e-8)
    old_log=torch.tensor([r.logp for r in rows],dtype=torch.float32)
    with torch.no_grad():
        scores,_=model(raw,q,mask)
        mismatch=float((scores.log_softmax(1).gather(1,act[:,None]).squeeze(1)-old_log).abs().max())
        assert mismatch<3e-5
    if pairs:
        x,y,m=(torch.from_numpy(np.stack([p[i] for p in pairs])) for i in range(3))
        fs,rs=(torch.tensor([p[i] for p in pairs]) for i in (3,4))
        gap=torch.tensor([p[5] for p in pairs],dtype=torch.float32)
    visits=Counter()
    for epoch in range(4):
        chunks=torch.randperm(len(rows),generator=rng).tensor_split(8)
        # Cycle the small paired set across epoch groups, separately from the PPO sampling RNG.
        slices=torch.arange(len(pairs)).roll(epoch).tensor_split(8)
        for ix,pix in zip(chunks,slices):
            logits,values=model(raw[ix],q[ix],mask[ix])
            logs=logits.log_softmax(1)
            ratio=(logs.gather(1,act[ix,None]).squeeze(1)-old_log[ix]).exp()
            keep=control[ix]
            loss=.5*((values-target[ix])/128).square().mean()
            if keep.any():
                clipped=torch.minimum(ratio*adv[ix],ratio.clamp(.8,1.2)*adv[ix])
                entropy=-(logs.exp()*logs).sum(1)
                loss=loss-clipped[keep].mean()-.005*entropy[keep].mean()
            if pix.numel():
                z,_=model(x[pix],y[pix],m[pix])
                dr=(z.gather(1,rs[pix,None])-z.gather(1,fs[pix,None])).squeeze(1)
                d=gap[pix]
                loss=loss+(8/len(pairs))*(d.abs()*torch.nn.functional.softplus(-d.sign()*dr)).sum()
                visits.update(pix.tolist())
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),.5)
            opt.step()
    assert visits==Counter({i:4 for i in range(len(pairs))})
    return mismatch


def train(job):
    rep,arm,deadline=job
    model=scales.start_net(rep,128)
    prefix.MODELS[rep,'bc']=scales.start_net(rep,1).eval()
    opt=torch.optim.Adam(model.parameters(),lr=.0003)
    rng=torch.Generator().manual_seed(rep+1)
    old_log=read(scales.OUT/f'train_{rep}_{"vq" if prefix.queues(arm) else "no_vq"}_s128.json')
    records=[]
    with gzip.open(OUT/f'train_{rep}_{arm}.jsonl.gz','xt',encoding='utf8',compresslevel=1) as f:
        for group in range(16):
            pairs=targets(rep,arm,group,model,deadline,f)
            eps,traces=[],[]
            for i in range(4*group,4*group+4):
                scales.budget(deadline)
                seed,lag=base.TRAIN[i],base.CLOCKS[i%2]
                ctrl=policy.Controller(model,vq=prefix.queues(arm),draw=f'{rep}/{seed}',collect=True)
                ep,j=base.rollout(base.inputs(seed,lag),ctrl)
                base.verify_contract(base.capture(ep,j,ctrl)['messages'])
                eps.append((ctrl.decisions,j))
                traces.append([seed,lag,len(ep.grant_log),sum(ok for msg,(_,ok) in j.items() if not msg.periodic)])
            if group==0:
                assert traces==old_log[0]['episodes']
            error=update(model,opt,eps,prefix.queues(arm),rng,pairs)
            records.append(dict(group=group,episodes=traces,replay_error=error,positions=[p[-1] for p in pairs]))
    torch.save(model.state_dict(),OUT/f'{arm}_{rep}.pt')
    base.save(OUT/f'train_{rep}_{arm}.json',records)
    return [rep,arm,sum(len(g['positions']) for g in records)]


def main():
    start=time.time()
    reg=OUT/'training.json'
    resume='--resume-bank' in sys.argv
    previous=read(reg) if resume else None
    if reg.exists() and not resume:
        raise FileExistsError(reg)
    if resume:
        assert previous['status']=='failed' and previous['error'].startswith('KeyError(')
        assert previous['quota'] and not list(OUT.glob('*.pt')) and not list(OUT.glob('train_*.json'))
        files=list(OUT.glob('train_*.jsonl.gz'))
        assert all(not list(old.items(p)) for p in files)
        first=OUT/'startup_receipts'
        first.mkdir(exist_ok=False)
        for p in [reg,*files]:
            p.rename(first/p.name)
        start=previous['start']
    scaled=read(scales.OUT/'run.json')
    orig=read(base.OUT/'run.json')
    assert orig['status']==scaled['status']=='complete' and scaled['scale']==128
    inputs={}
    for manifest in (orig,scaled):
        for p,h in manifest['code'].items():
            assert base.checksum(base.ROOT/p)==h
            inputs[p]=h
    for rep in base.REPLICAS:
        for name in ('bc','no16','vq16'):
            p=prefix.weights(rep,name)
            assert base.checksum(p)==(orig['frozen_weights'] if name=='bc' else scaled['weights'])[p.name]
            inputs[str(p.relative_to(base.ROOT))]=base.checksum(p)
    for p in (Path(__file__).resolve(),OUT/'PROTOCOL.md',Path(prefix.__file__),Path(old.__file__),Path(aux_eval.capacity.__file__)):
        inputs[str(p.relative_to(base.ROOT))]=base.checksum(p)
    assert not set(NEW)&(set(base.TRAIN)|set(base.DEMO)|set(scales.NEW)|set(base.HELD)|set(aux_eval.train.NEW)|set(old.FRESH_SOURCES)|set(scales.DEV))
    regdata=dict(status='running',start=start,pid=os.getpid(),inputs=inputs)
    base.save(reg,regdata)
    try:
        deadline=start+40*60
        with ProcessPoolExecutor(max_workers=4,initializer=scales.setup) as pool:
            banked=previous['banked'] if resume else list(pool.map(bank,[(g,deadline) for g in range(16)]))
            if resume:
                for g in banked:
                    for rep in base.REPLICAS:
                        with gzip.open(OUT/f'bank_{rep}_{g["group"]}.json.gz','rt',encoding='utf8') as f:
                            entries=json.load(f)['cases']
                        assert Counter(e['case']['scope'] for e in entries)==Counter(g['quota'])
            quota=Counter()
            for g in banked:
                quota.update(g['quota'])
            assert quota['early'] and quota['last']
            regdata.update(banked=banked,quota=quota)
            base.save(reg,regdata)
            print('pairs per arm',dict(quota),flush=True)
            arms=list(pool.map(train,[(r,a,deadline) for r in base.REPLICAS for a in ARMS]))
        assert all(v[2]==sum(quota.values()) for v in arms)
        files=[*OUT.glob('*.pt'),*OUT.glob('bank_*.gz'),*OUT.glob('train_*')]
        regdata.update(arms=arms,status='complete',files={p.name:base.checksum(p) for p in files})
    except Exception as exc:
        regdata.update(status='failed',error=repr(exc))
        raise
    finally:
        regdata['seconds']=time.time()-start
        base.save(reg,regdata)
    print('frozen',arms,flush=True)


if __name__=='__main__':
    main()
