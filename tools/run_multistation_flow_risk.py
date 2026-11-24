"""Finite, CRPO-inspired per-flow correction; unchanged causal bearer/actor."""
import argparse
import copy
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np
import torch
from torch import nn

from tools import run_multistation_value_update as previous
from tools import audit_multistation_resource_rl as endpoint

old,b=previous.old,previous.b
REPO=old.REPO
ROOT=REPO/'r20_6g_tsn/artifacts/multistation_flow_risk_v4_20261123'
BOX=REPO/'tmp/multistation_flow_risk_v4_20261123'
PREV=previous.ROOT
b.ROOT,b.BOX=ROOT,BOX
save,load,HASH=old.save,old.load,old.HASH
ARMS=('aggregate','flow_rectify')
CHECKPOINTS=(0,8,16)
UPDATES=16
FULL_END=68524.474273201
SCALE=torch.tensor([64.]+[1.]*50)
REFERENCE_CACHE={}


def references(radio):
    jobs=load(old.ROOT/'full_jobs.json')
    common=Path(next(x['out'] for x in jobs if x['roles']==['common_reference'] and x['seed']==radio))
    original=b.prior.ROOT/str(radio)/'continuous'
    return original,common


def protected_for(a,radio):
    if radio not in REFERENCE_CACHE:
        paths=references(radio);x,y=[endpoint.ends(p) for p in paths]
        assert np.array_equal(x['id'],y['id'])
        REFERENCE_CACHE[radio]=(x['id'].copy(),endpoint.timely(x)|endpoint.timely(y))
    ids,protected=REFERENCE_CACHE[radio]
    ix=np.searchsorted(ids,a['id'])
    assert np.array_equal(ids[ix],a['id'])
    return protected[ix]


def flow_rewards(d,rr,a,start,end,radio):
    """Only post-episode labels; sum-check against the original evaluator."""
    normal=(a['born']>=max(.5,start)*1e9)&(a['born']<end*1e9)
    bad=normal&~endpoint.timely(a)
    due=a['due'][bad]
    tick=np.searchsorted(rr['cut'],due,side='right')
    assert (tick<len(rr)).all()
    reconstructed=np.bincount(tick,minlength=len(rr))
    np.testing.assert_array_equal(reconstructed,rr['miss'])
    protected=normal&protected_for(a,radio)
    failed=protected&~endpoint.timely(a)
    counts=np.bincount(a['flow'][protected],minlength=50)
    misses=np.bincount(a['flow'][failed],minlength=50)
    r=np.zeros((len(d),51),np.float32)
    ix=np.searchsorted(d['cut'],rr['cut'],side='left')-1
    valid=ix>=0
    np.add.at(r[:,0],ix[valid],rr['area'][valid]/1272.)
    ftick=np.searchsorted(rr['cut'],a['due'][failed],side='right')
    decision=ix[ftick]
    assert (decision>=0).all(),'failure has no preceding learner decision'
    np.add.at(r,(decision,a['flow'][failed]+1),1.)
    np.testing.assert_array_equal(r[:,1:].sum(0),misses)
    return r,counts,misses,int(bad.sum())


def returns_and_advantages(d,r,values=None):
    result=np.zeros_like(r);tail=np.zeros(r.shape[1],np.float64)
    for i in range(len(d)-1,-1,-1):
        dt=max(0,(int(d['cut'][i+1])-int(d['cut'][i]))/5e6) if i+1<len(d) else 1
        gamma=.999**dt
        if values is None:tail=r[i]+gamma*tail
        else:
            nextv=values[i+1] if i+1<len(d) else 0
            tail=r[i]+gamma*nextv-values[i]+gamma*(.98**dt)*tail
        result[i]=tail
    return result


class Critic(nn.Module):
    def __init__(self,actor):
        super().__init__()
        self.raw=copy.deepcopy(actor.raw);self.queue=copy.deepcopy(actor.queue)
        self.value=nn.Linear(2*old.H,51)
        nn.init.zeros_(self.value.weight);nn.init.zeros_(self.value.bias)
    def forward(self,x):
        h=torch.tanh(self.raw(x['raw'])+self.queue(x['extra']))
        return self.value(torch.cat((h.mean(1),h.amax(1)),1))*SCALE


def infer(critic,data):
    with torch.no_grad():
        return torch.cat([critic(b.slice_data(data,idx)) for idx in torch.arange(len(data['action'])).split(1024)]).numpy()


def fit_critic(critic,opt,data,target,seed):
    generator=torch.Generator().manual_seed(seed);losses=[]
    for _ in range(16):
        total=0.
        for idx in torch.randperm(len(target),generator=generator).split(1024):
            e=((critic(b.slice_data(data,idx))-target[idx])/SCALE).square()
            loss=(e[:,0]+e[:,1:].sum(1)).mean()/2
            opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(critic.parameters(),.5);opt.step()
            total+=float(loss.detach())*len(idx)
        losses.append(total/len(target))
    return dict(epochs=16,records_seen=16*len(target),loss=losses)


def choose_objective(arm,counts,misses,multiplier):
    if arm=='aggregate':return dict(mode='aggregate',flow=None,entropy=.01,multiplier=multiplier)
    if misses.sum():
        rates=np.divide(misses,np.maximum(1,counts));flow=int(np.argmax(rates))
        return dict(mode='risk',flow=flow,entropy=0.,observed_rate=float(rates[flow]))
    return dict(mode='resource',flow=None,entropy=.01)


def actor_update(net,opt,data,d,adv,seed,objective):
    mode=objective['mode']
    scalar=adv[:,0]+objective['multiplier']*adv[:,1:].sum(1) if mode=='aggregate' else adv[:,0] if mode=='resource' else adv[:,1+objective['flow']]
    av=torch.from_numpy(-scalar);av=(av-av.mean())/(av.std()+1e-8)
    oldlp=torch.from_numpy(d['logp'].copy());gen=torch.Generator().manual_seed(seed)
    seen=0;logs=[];stop=False
    for epoch in range(4):
        for idx in torch.randperm(len(d),generator=gen).split(1024):
            lp,ent,_=b.probability(net,b.slice_data(data,idx));ratio=(lp-oldlp[idx]).exp()
            loss=-torch.minimum(ratio*av[idx],ratio.clamp(.8,1.2)*av[idx]).mean()-objective['entropy']*ent.mean()
            opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(net.parameters(),.5);opt.step()
            kl=float((oldlp[idx]-lp).mean().detach());logs.append(kl);seen+=len(idx)
            if kl>.03:stop=True;break
        if stop:break
    return dict(**objective,epochs=epoch+1,records_seen=seen,mean_approx_kl=float(np.mean(logs)))


def verify(budget=True):
    r=load(ROOT/'registration.json')
    if budget:assert time.time()<r['registered_epoch']+7200,'registered wall budget exhausted'
    for path,h in r['frozen'].items():assert HASH(Path(path))==h,path


def prepare():
    BOX.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(previous.BOX/'ResourceRL.exe',BOX/'ResourceRL.exe')
    assert HASH(BOX/'ResourceRL.exe')==HASH(previous.BOX/'ResourceRL.exe')
    checked=[]
    # Include zero and positive deadline labels; use archived runs only.
    for seed in (73,137):
        folder=ROOT/f'init_{seed}';folder.mkdir(exist_ok=True)
        for name in ('bc.pt','bc.bin'):
            source=old.ROOT/f'init_{seed}'/name;target=folder/name
            if target.exists():assert HASH(target)==HASH(source)
            else:shutil.copyfile(source,target)
        logs=load(old.ROOT/f'{seed}_history/training.json')
        selected=[logs[0],next(x for x in logs if x['misses']>0)]
        for row in selected:
            for m in row['runs']:
                out=Path(m['out']) if 'out' in m else old.BOX/'runs'/m['label']/str(m['seed'])/'output'
                data,d=b.records(out);rr=b.read_binary(out/'rl_rewards.bin',b.REW);a=endpoint.ends(out)
                r,c,f,total=flow_rewards(d,rr,a,m['start'],m['end'],m['seed'])
                assert total==m['counts']['deadline_misses']
                checked.append(dict(label=m['label'],all_misses=total,protected_misses=int(f.sum()),flow_counts=c.tolist()))
    # Same-cut discount and objective selection, without a simulator call.
    d=np.zeros(3,dtype=old.DT);d['cut']=[0,0,5000000]
    r=np.zeros((3,51),np.float32);r[1,0]=1;r[2,3]=1
    mc=returns_and_advantages(d,r)
    np.testing.assert_allclose(mc[:,0],[1,1,0]);np.testing.assert_allclose(mc[:,3],[.999,.999,1])
    assert choose_objective('flow_rectify',np.array([100,2]),np.array([1,1]),100)['flow']==1
    assert choose_objective('flow_rectify',np.ones(50),np.zeros(50),100)['mode']=='resource'
    net=old.Net(True);net.load_state_dict(torch.load(ROOT/'init_73/bc.pt',weights_only=True))
    critic=Critic(net);before=previous.fingerprint(net)
    sample=b.slice_data(data,torch.arange(min(64,len(data['action']))));opt=torch.optim.Adam(critic.parameters(),lr=.001)
    fit_critic(critic,opt,sample,torch.ones(len(sample['action']),51),9024)
    assert before==previous.fingerprint(net)
    save(ROOT/'preflight.json',dict(complete=True,executor_identical=True,deadline_label_checks=checked,
        same_cut_discount=True,flow_objective=True,critic_actor_isolated=True,no_new_business_replay=True))


def register():
    assert not (ROOT/'registration.json').exists()
    pre=load(ROOT/'preflight.json');assert pre['complete']
    frozen={}
    for path,h in load(PREV/'registration.json')['frozen'].items():
        assert HASH(Path(path))==h;frozen[path]=h
    for p in (ROOT/'PROTOCOL.md',BOX/'ResourceRL.exe',Path(__file__),Path(__file__).with_name('audit_multistation_flow_risk.py'),PREV/'closeout.json'):
        frozen[str(p)]=HASH(p)
    for seed in (73,137):
        for name in ('bc.pt','bc.bin'):
            p=ROOT/f'init_{seed}'/name;frozen[str(p)]=HASH(p)
    save(ROOT/'registration.json',dict(registered_epoch=time.time(),wall_budget_seconds=7200,frozen=frozen,
        arms=ARMS,seeds=[73,137],radio=[1811,1812],updates=16,episode_seconds=120,
        starts=[1120*i for i in range(16)],checkpoints=CHECKPOINTS,validation_end=21600,score_end=21599,
        max_new_training_episodes=128,max_new_validation=16,max_new_full=8,preflight=pre,
        data_role='previously examined development source; no independent confirmation'))
    snap=ROOT/'sources';snap.mkdir(exist_ok=True)
    for p in (ROOT/'PROTOCOL.md',Path(__file__),Path(__file__).with_name('audit_multistation_flow_risk.py')):shutil.copyfile(p,snap/p.name)


def evaluate(folder,u):
    if u==0:
        # Existing continuous BC full replay; the audit applies the same causal cutoff.
        h=HASH(folder/'u00.bin');rows=[]
        for radio in (1811,1812):
            m=next(m for m in load(PREV/'full_jobs.json') if m.get('model_sha256')==h and m['seed']==radio)
            rows.append({**m,'reused':True,'evaluation_cutoff':21599})
    else:
        rows=[]
        for radio in (1811,1812):
            verify();out,m=b.run(f'{folder.name}_eval_u{u:02d}_{radio}',radio,0,21600,model=folder/f'u{u:02d}.bin',extra=True,log=False,limit=max(1,load(ROOT/'registration.json')['registered_epoch']+7200-time.time()))
            rows.append({**m,'out':str(out),'reused':False,'evaluation_cutoff':21599})
    save(folder/f'u{u:02d}_evaluation.json',rows)


def train(seed,arm):
    verify();torch.manual_seed(seed);key=f'{seed}_{arm}';folder=ROOT/key;folder.mkdir(exist_ok=False)
    net=old.Net(True);net.load_state_dict(torch.load(ROOT/f'init_{seed}/bc.pt',weights_only=True))
    for p in net.value.parameters():p.requires_grad_(False)
    critic=Critic(net);cop=torch.optim.Adam(critic.parameters(),lr=.001)
    opt=torch.optim.Adam([p for p in net.parameters() if p.requires_grad],lr=.0003)
    old.export(net,folder/'u00.bin');torch.save(net.state_dict(),folder/'u00.pt');evaluate(folder,0)
    logs=[];multiplier=100.
    for u in range(1,17):
        verify();began=time.time();start=1120*(u-1);model=folder/'rollout.bin';old.export(net,model)
        parts=[];ds=[];rewards=[];runs=[];counts=np.zeros(50,dtype=np.int64);misses=counts.copy();targets=[]
        for radio in (1811,1812):
            out,m=b.run(f'{key}_u{u:02d}_{radio}',radio,start,start+120,model=model,extra=True,sample=True,rng=seed+u*100+radio,
                        limit=max(1,load(ROOT/'registration.json')['registered_epoch']+7200-time.time()))
            data,d=b.records(out);rr=b.read_binary(out/'rl_rewards.bin',b.REW);a=endpoint.ends(out)
            r,c,f,allmiss=flow_rewards(d,rr,a,start,start+120,radio)
            assert allmiss==m['counts']['deadline_misses']
            with torch.no_grad():lp,_,_=b.probability(net,b.slice_data(data,torch.arange(min(256,len(d)))))
            error=float(np.max(abs(lp.numpy()-d['logp'][:len(lp)])));assert error<2e-5,error
            runs.append({**m,'out':str(out),'flow_generated':c.tolist(),'flow_misses':f.tolist(),'probability_max_error':error})
            counts+=c;misses+=f;parts.append(data);ds.append(d.copy());rewards.append(r);targets.append(returns_and_advantages(d,r));b.compact(out)
        data={k:torch.cat([x[k] for x in parts]) for k in parts[0]};target=torch.from_numpy(np.concatenate(targets))
        before=previous.fingerprint(net);fit=fit_critic(critic,cop,data,target,seed+u*10007)
        assert previous.fingerprint(net)==before
        values=infer(critic,data);advantages=[];at=0
        for d,r in zip(ds,rewards):advantages.append(returns_and_advantages(d,r,values[at:at+len(d)]));at+=len(d)
        d=np.concatenate(ds);adv=np.concatenate(advantages);objective=choose_objective(arm,counts,misses,multiplier)
        actor=actor_update(net,opt,data,d,adv,seed+u*20011,objective)
        multiplier=min(10000.,max(100.,multiplier+5000*misses.sum()/max(1,counts.sum())))
        info=dict(update=u,start=start,decisions=len(d),all_misses=sum(m['counts']['deadline_misses'] for m in runs),
            protected_misses=int(misses.sum()),flow_generated=counts.tolist(),flow_misses=misses.tolist(),actor=actor,critic=fit,
            multiplier_next=multiplier,runs=runs,seconds=time.time()-began)
        logs.append(info);save(folder/'training.json',logs)
        torch.save(net.state_dict(),folder/f'u{u:02d}.pt');old.export(net,folder/f'u{u:02d}.bin');torch.save(critic.state_dict(),folder/f'critic_u{u:02d}.pt')
        print(f'{key} update {u}: protected_misses={int(misses.sum())} objective={objective}',flush=True)
        if u in CHECKPOINTS:evaluate(folder,u)
    save(folder/'completed.json',dict(complete=True,updates=16,finished_epoch=time.time()))


def pipeline():
    verify();began=time.time()
    def worker(job):
        seed,arm=job;log=ROOT/f'{seed}_{arm}_worker.log'
        with log.open('w',encoding='utf-8') as f:
            p=subprocess.Popen([sys.executable,'-B','-m','tools.run_multistation_flow_risk','train','--seed',str(seed),'--arm',arm],cwd=REPO,stdout=f,stderr=subprocess.STDOUT)
            print(f'train {seed}_{arm} pid={p.pid}',flush=True)
            while p.poll() is None:
                if time.time()>load(ROOT/'registration.json')['registered_epoch']+7200:
                    p.terminate();p.wait();raise TimeoutError('registered budget exhausted')
                try:p.wait(timeout=20)
                except subprocess.TimeoutExpired:pass
            if p.returncode:raise RuntimeError(log.read_text(encoding='utf-8')[-6000:])
        return dict(seed=seed,arm=arm,complete=True)
    with ThreadPoolExecutor(max_workers=2) as pool:rows=list(pool.map(worker,[(s,a) for s in (73,137) for a in ARMS]))
    save(ROOT/'training_completion.json',rows)
    from tools import audit_multistation_flow_risk as audit
    audit.select();audit.full();audit.training()
    save(ROOT/'completion.json',dict(complete=True,seconds=time.time()-began,finished_epoch=time.time()))


if __name__=='__main__':
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['prepare','register','pipeline','train']);p.add_argument('--seed',type=int);p.add_argument('--arm',choices=ARMS);a=p.parse_args()
    if a.stage=='train':train(a.seed,a.arm)
    else:globals()[a.stage]()
