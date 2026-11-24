"""Separate-critic, ordered-update diagnostic; frozen v2 execution semantics."""
import argparse
import copy
import hashlib
import json
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from torch import nn
from tools import run_multistation_service_action_rl as old

b=old.base
PREV_ROOT,PREV_BOX=old.ROOT,old.BOX
ROOT=old.REPO/'r20_6g_tsn/artifacts/multistation_value_update_v3_20261123'
BOX=old.REPO/'tmp/multistation_value_update_v3_20261123'
save,load,HASH=old.save,old.load,old.HASH
b.ROOT,b.BOX=ROOT,BOX
ARMS=('critic_late','critic_first')
CHECKPOINTS=(0,8,16,32)
SCALE=torch.tensor([64.,1.])

class Critic(nn.Module):
    def __init__(self,actor):
        super().__init__()
        self.raw=copy.deepcopy(actor.raw);self.queue=copy.deepcopy(actor.queue)
        self.value=nn.Linear(2*old.H,2)
        nn.init.zeros_(self.value.weight);nn.init.zeros_(self.value.bias)
    def forward(self,x):
        h=torch.tanh(self.raw(x['raw'])+self.queue(x['extra']))
        return self.value(torch.cat((h.mean(1),h.amax(1)),1))*SCALE

def infer(critic,data):
    with torch.no_grad():
        return torch.cat([critic(b.slice_data(data,idx)) for idx in torch.arange(len(data['action'])).split(1024)]).numpy()

def fingerprint(net):
    h=hashlib.sha256()
    for k,v in net.state_dict().items():h.update(k.encode());h.update(v.detach().numpy().tobytes())
    return h.hexdigest()

def rewards(d,rr):
    r=np.zeros((len(d),2),np.float32)
    ix=np.searchsorted(d['cut'],rr['cut'],side='left')-1;good=ix>=0
    np.add.at(r[:,0],ix[good],rr['area'][good]/1272.)
    np.add.at(r[:,1],ix[good],rr['miss'][good])
    return r

def monte_carlo(d,rr):
    r=rewards(d,rr);returns=np.zeros_like(r);tail=np.zeros(2,np.float64)
    for i in range(len(d)-1,-1,-1):
        dt=max(0,(int(d['cut'][i+1])-int(d['cut'][i]))/5e6) if i+1<len(d) else 1
        tail=r[i]+(.999**dt)*tail;returns[i]=tail
    return returns

def fit_critic(critic,opt,data,target,seed):
    generator=torch.Generator().manual_seed(seed);losses=[]
    for epoch in range(16):
        total=0.
        for idx in torch.randperm(len(target),generator=generator).split(1024):
            pred=critic(b.slice_data(data,idx));loss=((pred-target[idx])/SCALE).square().mean()
            opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(critic.parameters(),.5);opt.step()
            total+=float(loss.detach())*len(idx)
        losses.append(total/len(target))
    return dict(epochs=16,records_seen=16*len(target),normalized_mse=losses)

def actor_update(net,opt,data,d,adv,seed):
    av=torch.from_numpy(-(adv[:,0]+100*adv[:,1]))
    av=(av-av.mean())/(av.std()+1e-8)
    oldlp=torch.from_numpy(d['logp'].copy());generator=torch.Generator().manual_seed(seed)
    logs=[];stop=False;seen=0
    for epoch in range(4):
        for idx in torch.randperm(len(d),generator=generator).split(1024):
            x=b.slice_data(data,idx);lp,ent,_=b.probability(net,x);ratio=(lp-oldlp[idx]).exp()
            policy=-torch.minimum(ratio*av[idx],ratio.clamp(.8,1.2)*av[idx]).mean()
            loss=policy-.01*ent.mean()
            opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(net.parameters(),.5);opt.step()
            kl=float((oldlp[idx]-lp).mean().detach());seen+=len(idx);logs.append(kl)
            if kl>.03:stop=True;break
        if stop:break
    return dict(epochs=epoch+1,records_seen=seen,mean_approx_kl=float(np.mean(logs)))

def verify():
    r=load(ROOT/'registration.json')
    assert time.time()<r['registered_epoch']+7200,'registered wall budget exhausted'
    for path,h in r['frozen'].items():assert HASH(Path(path))==h,path

def prepare():
    BOX.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(PREV_BOX/'ResourceRL.exe',BOX/'ResourceRL.exe')
    # Same executable, only training-side critic changes. All imported source is frozen.
    assert HASH(BOX/'ResourceRL.exe')==HASH(PREV_BOX/'ResourceRL.exe')
    for seed in (73,137):
        folder=ROOT/f'init_{seed}';folder.mkdir(exist_ok=True)
        for name in ('bc.pt','bc.bin'):shutil.copyfile(PREV_ROOT/f'init_{seed}'/name,folder/name)
    # Exact synthetic checks of credit/discount and isolation; no business run.
    d=np.zeros(3,dtype=old.DT);d['cut']=[0,0,5000000]
    rr=np.array([(5000000,1272,0),(10000000,0,1)],dtype=b.REW)
    mc=monte_carlo(d,rr)
    np.testing.assert_allclose(mc,[[1,.999],[1,.999],[0,1]],rtol=1e-6)
    data,_=b.records(PREV_BOX/'runs'/'73_history_u01_1811'/'1811'/'output')
    sample=b.slice_data(data,torch.arange(64));torch.manual_seed(73);net=old.Net(True)
    net.load_state_dict(torch.load(ROOT/'init_73/bc.pt',weights_only=True))
    critic=Critic(net);before=fingerprint(net)
    opt=torch.optim.Adam(critic.parameters(),lr=.001)
    fit_critic(critic,opt,sample,torch.ones(64,2),9023)
    assert fingerprint(net)==before,'critic fitting modified actor'
    save(ROOT/'preflight.json',dict(executor_identical=True,credit_discount_passed=True,critic_actor_isolated=True,
        no_new_business_run=True,actor_probability_semantics='exact v2 executable and unchanged actor/export'))

def register():
    assert not (ROOT/'registration.json').exists()
    frozen={str(ROOT/'PROTOCOL.md'):HASH(ROOT/'PROTOCOL.md'),str(BOX/'ResourceRL.exe'):HASH(BOX/'ResourceRL.exe')}
    prior=load(PREV_ROOT/'registration.json')
    for group in ('sources','scripts'):
        for path,h in prior[group].items():
            p=old.REPO/path;assert HASH(p)==h;frozen[str(p)]=h
    for p in (Path(__file__),Path(__file__).with_name('audit_multistation_value_update.py'),
              PREV_ROOT/'registration.json',ROOT/'diagnostic.json',b.prior.cost.ROOT/'inputs.json'):
        frozen[str(p)]=HASH(p)
    for seed in (73,137):
        for n in ('bc.pt','bc.bin'):p=ROOT/f'init_{seed}'/n;frozen[str(p)]=HASH(p)
    save(ROOT/'registration.json',dict(registered_epoch=time.time(),wall_budget_seconds=7200,
        frozen=frozen,initializations=[73,137],arms=list(ARMS),radio=[1811,1812],
        updates=32,episodes_per_arm=64,critic_epochs_per_update=16,actor_epochs_max=4,
        training_cost='same interaction schedule and critic-fit allowance in new arms; old PPO has less fitting cost',
        main='full granted area under unchanged identity-level protection',representation='history fixed',
        preflight=load(ROOT/'preflight.json')))
    snap=ROOT/'sources';snap.mkdir(exist_ok=True)
    for p in (Path(__file__),Path(__file__).with_name('audit_multistation_value_update.py'),ROOT/'PROTOCOL.md'):
        shutil.copyfile(p,snap/p.name)

def evaluate(net,folder,u):
    path=folder/f'u{u:02d}.bin';old.export(net,path)
    if u==0:
        rows=load(PREV_ROOT/f'{folder.name.split("_")[0]}_history/u00_evaluation.json')
        assert HASH(path)==HASH(PREV_ROOT/f'{folder.name.split("_")[0]}_history/u00.bin')
        save(folder/f'u{u:02d}_evaluation.json',rows);return
    rows=[]
    for radio in (1811,1812):
        verify();out,m=b.run(f'{folder.name}_eval_u{u:02d}_{radio}',radio,3600,4200,model=path,extra=True,log=False)
        rows.append(dict(**m,out=str(out)))
    save(folder/f'u{u:02d}_evaluation.json',rows)

def train(seed,arm):
    verify();torch.manual_seed(seed);name=f'{seed}_{arm}';folder=ROOT/name;folder.mkdir(exist_ok=False)
    net=old.Net(True);net.load_state_dict(torch.load(ROOT/f'init_{seed}/bc.pt',weights_only=True))
    critic=Critic(net)
    for p in net.value.parameters():p.requires_grad_(False)
    actor_opt=torch.optim.Adam([p for p in net.parameters() if p.requires_grad],lr=3e-4)
    critic_opt=torch.optim.Adam(critic.parameters(),lr=.001)
    evaluate(net,folder,0);logs=[];multiplier=100.
    for u in range(1,33):
        verify();began=time.time();start=60*((u-1)*29%59);parts=[];ds=[];rrs=[];runs=[];targets=[]
        model=folder/'rollout.bin';old.export(net,model)
        for radio in (1811,1812):
            if u==1:
                out=PREV_BOX/'runs'/f'{seed}_history_u01_{radio}'/str(radio)/'output'
                m=load(out/'run.json');assert m['model_sha256']==HASH(model)
                m={**m,'out':str(out),'reused':True}
            else:
                out,m=b.run(f'{name}_u{u:02d}_{radio}',radio,start,start+60,model=model,extra=True,sample=True,rng=seed+u*100+radio)
                m={**m,'out':str(out),'reused':False}
            data,d=b.records(out);rr=b.read_binary(out/'rl_rewards.bin',b.REW)
            with torch.no_grad():
                lp,_,_=b.probability(net,b.slice_data(data,torch.arange(min(256,len(d)))))
            error=float(np.max(abs(lp.numpy()-d['logp'][:len(lp)])));assert error<2e-5,error
            m['probability_max_error']=error
            parts.append(data);ds.append(d.copy());rrs.append(rr);runs.append(m);targets.append(monte_carlo(d,rr))
            if u>1:b.compact(out)
        data={k:torch.cat([x[k] for x in parts]) for k in parts[0]};target=torch.from_numpy(np.concatenate(targets))
        old_values=infer(critic,data);before=fingerprint(net)
        if arm=='critic_first':fit=fit_critic(critic,critic_opt,data,target,seed+u*10007)
        assert fingerprint(net)==before
        values=infer(critic,data);adv=[];at=0
        for d,rr in zip(ds,rrs):
            d['value']=values[at:at+len(d)];at+=len(d)
            adv.append(b.advantages(d,rr)[0])
        d=np.concatenate(ds);a=np.concatenate(adv)
        # Keep the inherited multiplier and objective, not the initial constant.
        a[:,1]*=multiplier/100.
        actor=actor_update(net,actor_opt,data,d,a,seed+u*20011)
        if arm=='critic_late':fit=fit_critic(critic,critic_opt,data,target,seed+u*10007)
        after_values=infer(critic,data)
        misses=sum(x['counts']['deadline_misses'] for x in runs);messages=0
        for m in runs:
            ends=b.read_binary(Path(m['out'])/'receipts.bin',b.END)
            messages+=int(((ends['born']>=max(.5,start)*1e9)&(ends['born']<(start+60)*1e9)).sum())
        before_multiplier=multiplier
        multiplier=min(10000.,max(100.,multiplier+5000*misses/max(1,messages)))
        info=dict(update=u,start=start,decisions=len(d),misses=misses,generated_messages=messages,
            multiplier_used=before_multiplier,multiplier_next=multiplier,actor=actor,critic=fit,
            critic_mc_mse_before=((old_values-target.numpy())**2).mean(0).tolist(),
            critic_mc_mse_after=((after_values-target.numpy())**2).mean(0).tolist(),
            note='MC fit error on training trajectories, not validation accuracy',runs=runs,seconds=time.time()-began)
        logs.append(info);save(folder/'training.json',logs)
        torch.save(net.state_dict(),folder/f'u{u:02d}.pt');old.export(net,folder/f'u{u:02d}.bin')
        torch.save(critic.state_dict(),folder/f'critic_u{u:02d}.pt')
        print(f'{name} update {u} misses={misses} actor_epochs={actor["epochs"]} critic_mse={info["critic_mc_mse_after"]}',flush=True)
        if u in CHECKPOINTS:evaluate(net,folder,u)
    save(folder/'completed.json',dict(complete=True,updates=32,finished_epoch=time.time()))

def pipeline():
    verify();started=time.time()
    def worker(job):
        seed,arm=job;log=ROOT/f'{seed}_{arm}_worker.log'
        with log.open('w',encoding='utf-8') as f:
            p=subprocess.Popen([sys.executable,'-B','-m','tools.run_multistation_value_update','train','--seed',str(seed),'--arm',arm],
                cwd=old.REPO,stdout=f,stderr=subprocess.STDOUT)
            print(f'train {seed}_{arm} pid={p.pid}',flush=True)
            while p.poll() is None:
                if time.time()>load(ROOT/'registration.json')['registered_epoch']+7200:
                    p.terminate();p.wait();raise TimeoutError('registered wall budget')
                try:p.wait(timeout=20)
                except subprocess.TimeoutExpired:pass
            if p.returncode:raise RuntimeError(log.read_text(encoding='utf-8')[-7000:])
        return dict(seed=seed,arm=arm,returncode=p.returncode)
    with ThreadPoolExecutor(max_workers=2) as pool:
        result=list(pool.map(worker,[(seed,arm) for seed in (73,137) for arm in ARMS]))
    save(ROOT/'training_completion.json',result)
    from tools import audit_multistation_value_update as audit
    audit.select();audit.full();audit.audit_training()
    save(ROOT/'completion.json',dict(complete=True,seconds=time.time()-started,finished_epoch=time.time()))

def main():
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['prepare','register','pipeline','train']);p.add_argument('--seed',type=int);p.add_argument('--arm',choices=ARMS)
    a=p.parse_args()
    if a.stage=='train':train(a.seed,a.arm)
    else:globals()[a.stage]()

if __name__=='__main__':main()
