"""Registered coverage / PPO / V-trace replay comparison, same public executor."""
import argparse
import copy
import csv
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from torch import nn
from tools import run_multistation_flow_risk as prev
from tools import audit_multistation_resource_rl as endpoint

old,b=prev.old,prev.b
REPO=old.REPO
ROOT=REPO/'r20_6g_tsn/artifacts/multistation_risk_replay_v5_20261124'
BOX=REPO/'tmp/multistation_risk_replay_v5_20261124'
PREV=prev.ROOT
b.ROOT,b.BOX=ROOT,BOX
save,load,HASH=old.save,old.load,old.HASH
ARMS=('ppo_calendar','ppo_risk','replay_ac')
SEEDS=(73,137)
RADIOS=(1811,1812)
CHECKPOINTS=(0,4)
FULL_END=prev.FULL_END
BLOCK=128


def remaining():
    x=load(ROOT/'registration.json')
    return x['registered_epoch']+x['wall_budget_seconds']-time.time()


def verify(hashes=False):
    assert remaining()>0,'registered three-hour scientific budget exhausted'
    if hashes:
        for p,h in load(ROOT/'registration.json')['frozen'].items():
            assert HASH(Path(p))==h,p


def build():
    BOX.mkdir(parents=True,exist_ok=True)
    info=load(old.ROOT/'build.json');files=[]
    for rel,h in info['sources'].items():
        p=REPO/rel;assert HASH(p)==h,p
        if p.name=='ServiceActionRL.cs':
            text=p.read_text(encoding='utf-8')
            def change(a,z):
                nonlocal text
                assert text.count(a)==1,a
                text=text.replace(a,z)
            change('Random rlRandom; RLNet rlNet;', '''Random rlRandom; RLNet rlNet;
    readonly List<long[]> recordWindows=new List<long[]>();
    bool windowSampling;
    bool InRecordWindow(long cut){if(recordWindows.Count==0)return true;foreach(var w in recordWindows)if(cut>=w[0]&&cut<w[1])return true;return false;}''')
            change('rlRandom=new Random(int.Parse(f[6]));', '''windowSampling=rlSample;
        string capture=Path.Combine(cfg,"capture.cfg");
        if(File.Exists(capture))foreach(string line in File.ReadAllLines(capture)){var w=line.Split(',');recordWindows.Add(new long[]{long.Parse(w[0]),long.Parse(w[1])});}
        rlRandom=new Random(int.Parse(f[6]));''')
            change('++rlDecisions;if(!rlLog)return;', '++rlDecisions;if(!rlLog || !InRecordWindow(cut))return;')
            change('long t=Stopwatch.GetTimestamp();', 'long t=Stopwatch.GetTimestamp();\n        rlSample=windowSampling && InRecordWindow(cut);')
            target=BOX/'CapturedServiceActionRL.cs';target.write_text(text,encoding='utf-8');files.append(target)
        else:files.append(p)
    compiler=Path(os.environ['SystemRoot'])/'Microsoft.NET/Framework64/v4.0.30319/csc.exe'
    subprocess.run([str(compiler),'/nologo','/optimize+','/platform:x64','/out:'+str(BOX/'ResourceRL.exe'),*map(str,files)],check=True)
    subprocess.run([str(BOX/'ResourceRL.exe'),'--selftest'],check=True)
    save(ROOT/'build.json',dict(sources={str(p):HASH(p) for p in files},executable_sha256=HASH(BOX/'ResourceRL.exe'),
        change='logging windows and greedy own-policy prefix only; public view, actions, radio and endpoint unchanged'))


def prepare():
    ROOT.mkdir(parents=True,exist_ok=True);build()
    rows=[]
    for seed in SEEDS:
        folder=ROOT/f'init_{seed}';folder.mkdir(exist_ok=True)
        for n in ('bc.pt','bc.bin'):shutil.copyfile(old.ROOT/f'init_{seed}'/n,folder/n)
        h=HASH(folder/'bc.bin')
        for radio in RADIOS:
            job=next(j for j in load(prev.PREV/'full_jobs.json') if j.get('model_sha256')==h and j['seed']==radio)
            a=endpoint.ends(Path(job['out']));mask=(a['born']>=1e9)&(a['born']<18000e9)&prev.protected_for(a,radio)&~endpoint.timely(a)
            for z in a[mask]:rows.append(dict(id=int(z['id']),flow=int(z['flow']),born_ns=int(z['born']),seed=seed,radio=radio,
                                            old_out=job['out'],start=max(0,int(z['born']//120000000000)*120-1)))
    risk=sorted(set(x['start'] for x in rows));assert len(risk)==14
    starts=sorted(risk+[0,11200]);assert len(set(starts))==16 and max(starts)+120<18000
    save(ROOT/'risk_windows.json',dict(observations=rows,unique_ids=len(set(x['id'] for x in rows)),risk_starts=risk,
        enriched_starts=starts,ordinary_starts=[1120*i for i in range(16)],selection='archived BC failures before 18000s only'))
    unit_tests()


def register():
    assert not (ROOT/'registration.json').exists()
    files=[ROOT/'PROTOCOL.md',ROOT/'risk_windows.json',ROOT/'preflight.json',ROOT/'build.json',BOX/'ResourceRL.exe',Path(__file__),
           Path(__file__).with_name('audit_multistation_risk_replay.py'),Path(prev.__file__),Path(prev.previous.__file__),Path(old.__file__),Path(b.__file__),Path(endpoint.__file__)]
    files += [ROOT/f'init_{s}'/n for s in SEEDS for n in ('bc.pt','bc.bin')]
    frozen={str(p):HASH(p) for p in files}
    for p,h in load(PREV/'registration.json')['frozen'].items():
        assert HASH(Path(p))==h,p
        frozen[p]=h
    save(ROOT/'registration.json',dict(registered_epoch=time.time(),wall_budget_seconds=10800,frozen=frozen,
        arms=ARMS,seeds=SEEDS,radio=RADIOS,updates=16,checkpoints=CHECKPOINTS,validation_end=21600,score_end=21599,
        max_training_episodes=192,max_capture=4,max_transparency=2,max_validation=24,max_full=12,
        data_role='examined development source; windows >=18000 not used for gradients; no independent confirmation'))
    snap=ROOT/'sources';snap.mkdir(exist_ok=True)
    for p in files:
        if p.suffix in ('.py','.md','.cs'):shutil.copyfile(p,snap/p.name)


def run(label,radio,end,model,windows=(),sample=False,log=False,executable=None,rng=73):
    verify();cfg,out=b.configure(label,radio,0,end,'policy',model,True,sample,log,rng)
    if windows:(cfg/'capture.cfg').write_text('\n'.join(f'{int(lo*1e9)},{int(hi*1e9)}' for lo,hi in windows)+'\n',encoding='utf-8')
    began=time.time();exe=executable or BOX/'ResourceRL.exe'
    with (out/'execution.log').open('w',encoding='utf-8') as f:
        p=subprocess.Popen([str(exe),str(cfg),str(out)],stdout=f,stderr=subprocess.STDOUT)
        try:p.wait(timeout=max(1,remaining()))
        except subprocess.TimeoutExpired:p.terminate();p.wait();raise TimeoutError(label)
    assert p.returncode==0,(label,(out/'execution.log').read_text(encoding='utf-8')[-3000:])
    m=dict(label=label,seed=radio,start=0,end=end,mode='policy',model_sha256=HASH(model),out=str(out),windows=list(windows),
           sample=sample,extra=True,log=log,rng=rng,seconds=time.time()-began,counts=b.row(out/'rl_counts.csv'),resources=b.row(out/'costs.csv'),
           executor_sha256=HASH(exe))
    save(out/'run.json',m);return out,m


def capture():
    model=ROOT/'init_73/bc.bin'
    a,ma=run('transparency_old',1811,5,model,executable=prev.BOX/'ResourceRL.exe')
    z,mz=run('transparency_new',1811,5,model,windows=[(1,4)],log=True)
    names=('receipts.bin','widths.bin','costs.csv','radio_costs.csv','flows.csv')
    assert all(HASH(a/n)==HASH(z/n) for n in names)
    x,d=b.records(z);assert len(d)>0 and (d['cut']>=1e9).all() and (d['cut']<4e9).all()
    save(ROOT/'logging_transparency.json',dict(passed=True,files=names,old=ma,new=mz,logged_decisions=len(d)))
    starts=load(ROOT/'risk_windows.json')['risk_starts'];jobs=[]
    def task(pair):
        seed,radio=pair;out,m=run(f'capture_{seed}_{radio}',radio,18000,ROOT/f'init_{seed}/bc.bin',[(s,s+120) for s in starts],log=True)
        prior=next(j for j in load(prev.PREV/'full_jobs.json') if j.get('model_sha256')==m['model_sha256'] and j['seed']==radio)
        orig=Path(prior['out']);x,y=endpoint.ends(orig),endpoint.ends(out)
        xx=x[x['due']<17999e9];yy=y[y['due']<17999e9];np.testing.assert_array_equal(xx,yy)
        wx=endpoint.binary(orig,'widths.bin',endpoint.WIRE);wy=endpoint.binary(out,'widths.bin',endpoint.WIRE)
        np.testing.assert_array_equal(wx[wx['batch']<3599800],wy[wy['batch']<3599800])
        data,d=b.records(out);expected=load(ROOT/'risk_windows.json')['observations']
        bad={int(t['id']) for t in y[(y['born']>=1e9)&(y['born']<18000e9)&prev.protected_for(y,radio)&~endpoint.timely(y)]}
        assert bad=={r['id'] for r in expected if r['seed']==seed and r['radio']==radio}
        m.update(logged_decisions=len(d),risk_ids=sorted(bad),prefix_exact=True,used_for_gradient=False)
        b.compact(out);return m
    with ThreadPoolExecutor(max_workers=2) as pool:
        for m in pool.map(task,[(s,r) for s in SEEDS for r in RADIOS]):jobs.append(m);save(ROOT/'capture_jobs.json',jobs)


def labels(out,d,start,end,radio,tail_end=None,cached=None):
    rr,a=cached if cached is not None else (b.read_binary(out/'rl_rewards.bin',b.REW),endpoint.ends(out))
    normal=(a['born']>=max(.5,start)*1e9)&(a['born']<end*1e9)
    protected=normal&prev.protected_for(a,radio);failed=protected&~endpoint.timely(a)
    counts=np.bincount(a['flow'][protected],minlength=50);misses=np.bincount(a['flow'][failed],minlength=50)
    r=np.zeros((len(d),51),np.float32)
    ix=np.searchsorted(d['cut'],rr['cut'],side='left')-1
    use=(ix>=0)&(rr['cut']<=(tail_end if tail_end is not None else end+5)*1e9+1)
    np.add.at(r[:,0],ix[use],rr['area'][use]/1272.)
    j=np.searchsorted(d['cut'],a['due'][failed],side='right')-1
    assert (j>=0).all()
    np.add.at(r,(j,a['flow'][failed]+1),1.)
    np.testing.assert_array_equal(r[:,1:].sum(0),misses)
    ids=[dict(id=int(z['id']),flow=int(z['flow']),born_ns=int(z['born']),due_ns=int(z['due'])) for z in a[failed]]
    return r,counts,misses,ids


@torch.no_grad()
def vtrace(values,rewards,discount,log_ratio):
    """Costs, B x T x heads; B x (T+1) x heads values. Eq 1 / 4, IMPALA."""
    rho=log_ratio.clamp(-30,30).exp().clamp_max(1)
    delta=rho[:,:,None]*(rewards+discount[:,:,None]*values[:,1:]-values[:,:-1])
    tail=torch.zeros_like(values[:,0]);out=torch.empty_like(rewards)
    for t in range(rewards.shape[1]-1,-1,-1):
        tail=delta[:,t]+discount[:,t,None]*rho[:,t,None]*tail
        out[:,t]=values[:,t]+tail
    nxt=torch.cat((out[:,1:],values[:,-1:]),1)
    adv=rho[:,:,None]*(rewards+discount[:,:,None]*nxt-values[:,:-1])
    return out,adv,rho


def unit_tests():
    v=torch.tensor([[[.1],[.2],[.3],[.4]]]);r=torch.tensor([[[1.],[2.],[3.]]]);g=torch.tensor([[1.,.9,0.]])
    target,adv,rho=vtrace(v,r,g,torch.zeros(1,3))
    np.testing.assert_allclose(target.numpy().ravel(),[5.7,4.7,3.],atol=1e-6)
    np.testing.assert_allclose(adv.numpy().ravel(),[5.6,4.5,2.7],atol=1e-6)
    other,_,_=vtrace(v,r,g,torch.full((1,3),-1.));assert not torch.allclose(other,target)
    boot,_,_=vtrace(torch.tensor([[[0.],[4.]]]),torch.tensor([[[1.]]]),torch.tensor([[.5]]),torch.zeros(1,1))
    assert float(boot[0,0,0])==3
    net=old.Net(True);net.load_state_dict(torch.load(ROOT/'init_73/bc.pt',weights_only=True));critic=prev.Critic(net)
    before=prev.previous.fingerprint(net);opt=torch.optim.Adam(critic.parameters(),lr=.001)
    fake=dict(raw=torch.randn(2,35,45),extra=torch.randn(2,35,12))
    loss=critic(fake).square().mean()+critic(fake).sum();loss.backward();opt.step()
    assert before==prev.previous.fingerprint(net)
    save(ROOT/'preflight.json',dict(complete=True,vtrace_onpolicy_mc=True,offpolicy_ratio_changes_target=True,
        bootstrap=True,same_cut_discount=True,independent_critic=True,no_new_simulation=True))


class Replay:
    def __init__(self):self.episodes=[];self.blocks=[]
    def add(self,data,d,r,counts,misses):
        ep=dict(data=data,d=d,r=r,counts=counts,misses=misses);i=len(self.episodes);self.episodes.append(ep)
        for j in range(0,len(d),BLOCK):self.blocks.append((i,j))
    def draw(self,rng,nblocks=8):
        samples=[self.blocks[i] for i in rng.integers(len(self.blocks),size=nblocks)]
        chunks=[];rewards=[];discs=[];mus=[];valid=[];terminal=[]
        for epid,start in samples:
            ep=self.episodes[epid];n=len(ep['d']);idx=np.minimum(np.arange(start,start+BLOCK+1),n-1)
            chunks.append(b.slice_data(ep['data'],torch.from_numpy(idx)))
            actual=np.arange(start,start+BLOCK)<n;nextactual=np.arange(start+1,start+BLOCK+1)<n
            dt=np.maximum(0,np.diff(ep['d']['cut'][idx]).astype(np.float64)/5e6)
            discount=(.999**dt)*actual*nextactual
            rewards.append(ep['r'][idx[:-1]]*actual[:,None]);discs.append(discount);valid.append(actual)
            mus.append(ep['d']['logp'][idx[:-1]].copy());terminal.append(~nextactual)
        flat={k:torch.cat([x[k] for x in chunks]) for k in chunks[0]}
        return flat,torch.tensor(np.array(rewards)),torch.tensor(np.array(discs),dtype=torch.float32),torch.tensor(np.array(mus)),torch.tensor(np.array(valid)),samples
    def totals(self):
        return sum((e['counts'] for e in self.episodes)),sum((e['misses'] for e in self.episodes))


def replay_update(net,critic,opt,cop,buffer,decisions,seed):
    rng=np.random.default_rng(seed);counts,misses=buffer.totals()
    objective=prev.choose_objective('flow_rectify',counts,misses,100.)
    logs={};baseline=copy.deepcopy(net);before=prev.previous.fingerprint(net)
    for phase,epochs in [('critic',16),('actor',4)]:
        seen=0;losses=[];ratios=[];kls=[];old_draws=0;bud=epochs*decisions
        while seen<bud:
            flat,r,g,mu,valid,samples=buffer.draw(rng);batch=len(samples)
            # Bootstrap observation belongs to the same episode; the discount is zero at a real end.
            ii=torch.arange(batch*(BLOCK+1)).reshape(batch,BLOCK+1)[:,:-1].reshape(-1)
            x=b.slice_data(flat,ii);lp,ent,_=b.probability(net,x)
            with torch.no_grad():
                vv=critic(flat).reshape(batch,BLOCK+1,51)
                target,pg,rho=vtrace(vv,r,g,lp.detach().reshape(batch,BLOCK)-mu)
            take=valid.reshape(-1).clone();positions=torch.nonzero(take,as_tuple=True)[0]
            if len(positions)>bud-seen:take[positions[bud-seen:]]=False
            n=int(take.sum());assert n>0
            if phase=='critic':
                pred=critic(x);err=((pred-target.reshape(-1,51))/prev.SCALE).square()
                loss=(err[:,0]+err[:,1:].sum(1))[take].mean()/2
                cop.zero_grad();loss.backward();nn.utils.clip_grad_norm_(critic.parameters(),.5);cop.step()
            else:
                cost=pg[:,:,0] if objective['mode']=='resource' else pg[:,:,1+objective['flow']]
                cost=cost.reshape(-1)[take];cost=(cost-cost.mean())/(cost.std(unbiased=False)+1e-8)
                loss=(lp[take]*cost.detach()).mean()-objective['entropy']*ent[take].mean()
                opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(net.parameters(),.5);opt.step()
                with torch.no_grad():
                    anchor,_,_=b.probability(baseline,x);current,_,_=b.probability(net,x)
                    kl=float(((current[take]-anchor[take]).square()/2).mean());kls.append(kl)
            seen+=n;losses.append(float(loss.detach()));ratios.append(float(rho[valid].mean()))
            old_draws+=sum(ep<len(buffer.episodes)-8 for ep,j in samples)
            if phase=='actor' and kl>.03:break
        logs[phase]=dict(records_seen=seen,loss=float(np.mean(losses)),mean_clipped_ratio=float(np.mean(ratios)),old_episode_blocks=old_draws,
                         max_anchor_log_ratio_square=float(max(kls,default=0)))
        if phase=='critic':assert before==prev.previous.fingerprint(net)
    logs['objective']=objective;logs['buffer_episodes']=len(buffer.episodes)
    return logs


def evaluate(folder,u):
    rows=[];h=HASH(folder/f'u{u:02d}.bin')
    for radio in RADIOS:
        if u==0:
            m=next(x for x in load(prev.PREV/'full_jobs.json') if x.get('model_sha256')==h and x['seed']==radio)
            rows.append({**m,'reused':True})
        else:
            out,m=run(f'{folder.name}_eval_u{u:02d}_{radio}',radio,21600,folder/f'u{u:02d}.bin');rows.append(m)
    save(folder/f'u{u:02d}_evaluation.json',rows)


def train(seed,arm):
    verify(True);torch.manual_seed(seed);folder=ROOT/f'{seed}_{arm}';folder.mkdir(exist_ok=False)
    net=old.Net(True);net.load_state_dict(torch.load(ROOT/f'init_{seed}/bc.pt',weights_only=True))
    for p in net.value.parameters():p.requires_grad_(False)
    critic=prev.Critic(net);cop=torch.optim.Adam(critic.parameters(),lr=.001)
    opt=torch.optim.Adam([p for p in net.parameters() if p.requires_grad],lr=.0003)
    old.export(net,folder/'u00.bin');torch.save(net.state_dict(),folder/'u00.pt');evaluate(folder,0)
    starts=load(ROOT/'risk_windows.json')['ordinary_starts' if arm=='ppo_calendar' else 'enriched_starts']
    logs=[];buffer=Replay()
    for u in range(1,5):
        group=starts[(u-1)*4:u*4];start=group[0]
        verify();began=time.time();model=folder/'rollout.bin';old.export(net,model);parts=[];ds=[];rs=[];runs=[]
        counts=np.zeros(50,dtype=np.int64);misses=counts.copy();allids=[]
        for radio in RADIOS:
            out,m=run(f'{folder.name}_u{u:02d}_{radio}',radio,group[-1]+121,model,[(s,s+121) for s in group],True,True,rng=seed+u*100+radio)
            whole,dwhole=b.records(out);cached=(b.read_binary(out/'rl_rewards.bin',b.REW),endpoint.ends(out))
            for lo in group:
                ix=np.flatnonzero((dwhole['cut']>=lo*1e9)&(dwhole['cut']<(lo+121)*1e9))
                data=b.slice_data(whole,torch.from_numpy(ix));d=dwhole[ix].copy()
                r,c,f,ids=labels(out,d,lo,lo+120,radio,tail_end=lo+121,cached=cached)
                with torch.no_grad():lp,_,_=b.probability(net,b.slice_data(data,torch.arange(min(256,len(d)))))
                error=float(np.max(abs(lp.numpy()-d['logp'][:len(lp)])));assert error<2e-5,error
                mm={**m,'window_start':lo,'window_end':lo+120,'flow_generated':c.tolist(),'flow_misses':f.tolist(),'failed_ids':ids,
                    'probability_max_error':error,'logged_decisions':len(d)}
                runs.append(mm);allids+=ids;counts+=c;misses+=f;parts.append(data);ds.append(d);rs.append(r)
                if arm=='replay_ac':buffer.add(data,d,r,c,f)
            b.compact(out)
        n=sum(map(len,ds))
        if arm=='replay_ac':
            update=replay_update(net,critic,opt,cop,buffer,n,seed+u*10007)
        else:
            data={k:torch.cat([x[k] for x in parts]) for k in parts[0]}
            target=torch.from_numpy(np.concatenate([prev.returns_and_advantages(d,r) for d,r in zip(ds,rs)]))
            before=prev.previous.fingerprint(net);fit=prev.fit_critic(critic,cop,data,target,seed+u*10007)
            assert before==prev.previous.fingerprint(net)
            values=prev.infer(critic,data);adv=[];at=0
            for d,r in zip(ds,rs):adv.append(prev.returns_and_advantages(d,r,values[at:at+len(d)]));at+=len(d)
            objective=prev.choose_objective('flow_rectify',counts,misses,100.)
            actor=prev.actor_update(net,opt,data,np.concatenate(ds),np.concatenate(adv),seed+u*20011,objective)
            update=dict(critic=fit,actor=actor,objective=objective)
        info=dict(update=u,start=start,decisions=n,protected_misses=int(misses.sum()),unique_failed_ids=len(set(x['id'] for x in allids)),
                  flow_misses=misses.tolist(),runs=runs,learning=update,seconds=time.time()-began)
        logs.append(info);save(folder/'training.json',logs);torch.save(net.state_dict(),folder/f'u{u:02d}.pt')
        old.export(net,folder/f'u{u:02d}.bin');torch.save(critic.state_dict(),folder/f'critic_u{u:02d}.pt')
        print(f'{folder.name} u{u}: risk={int(misses.sum())} objective={update["objective"]}',flush=True)
        if u in CHECKPOINTS:evaluate(folder,u)
    save(folder/'completed.json',dict(complete=True,updates=4,windows=32))


def pipeline():
    verify(True);capture()
    def worker(job):
        seed,arm=job
        with (ROOT/f'{seed}_{arm}_worker.log').open('w',encoding='utf-8') as f:
            p=subprocess.Popen([sys.executable,'-B','-m','tools.run_multistation_risk_replay','train','--seed',str(seed),'--arm',arm],cwd=REPO,stdout=f,stderr=subprocess.STDOUT)
            print(f'training {seed}_{arm} pid={p.pid}',flush=True)
            try:p.wait(timeout=max(1,remaining()))
            except subprocess.TimeoutExpired:p.terminate();p.wait();raise TimeoutError(f'{seed}_{arm}')
        if p.returncode:raise RuntimeError((ROOT/f'{seed}_{arm}_worker.log').read_text(encoding='utf-8')[-4000:])
        return dict(seed=seed,arm=arm,complete=True)
    jobs=[]
    with ThreadPoolExecutor(max_workers=2) as pool:
        for result in pool.map(worker,[(s,a) for s in SEEDS for a in ARMS]):jobs.append(result);save(ROOT/'training_completion.json',jobs)
    from tools import audit_multistation_risk_replay as audit
    audit.select();audit.full();audit.training();audit.closeout()


if __name__=='__main__':
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['prepare','register','pipeline','train']);p.add_argument('--seed',type=int);p.add_argument('--arm',choices=ARMS)
    args=p.parse_args()
    if args.stage=='train':train(args.seed,args.arm)
    else:globals()[args.stage]()
