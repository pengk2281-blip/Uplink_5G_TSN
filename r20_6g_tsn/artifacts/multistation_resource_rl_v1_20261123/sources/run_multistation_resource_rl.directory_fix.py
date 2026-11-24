"""Bounded on-policy resource diagnostic on the unchanged multi-station bearer.

The C# executor samples the exported policy; Python performs batched PPO
updates on those exact actions/log probabilities. No teacher fallback in RL.
"""
import argparse
import csv
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import time

import numpy as np
import torch
from torch import nn

from tools import replay_vibration_joint_planner as legacy

prior=legacy.prior
REPO=Path(__file__).resolve().parents[1]
ROOT=REPO/'r20_6g_tsn/artifacts/multistation_resource_rl_v1_20261123'
BOX=REPO/'tmp/multistation_resource_rl_v1_20261123'
CS=Path(__file__).with_name('MultistationResourceRL.cs')
R,Q,G,H=40,12,35,12
DT=np.dtype([('cut','<i8'),('action','<i4'),('width','<i4'),('logp','<f4'),('value','<f4',(2,)),
             ('mask','<u8'),('low','<i4'),('high','<i4'),('raw','<f4',(G,R)),('extra','<f4',(G,Q))])
REW=np.dtype([('cut','<i8'),('area','<i8'),('miss','<i8')])
END=np.dtype([('id','<i8'),('born','<i8'),('due','<i8'),('end','<i8'),('open','<i8'),('flow','<i4')])
HASH=legacy.HASH

def save(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8')

def load(path): return json.loads(path.read_text(encoding='utf-8'))

def row(path):
    with path.open(encoding='utf-8-sig',newline='') as f:return {k:int(v) for k,v in next(csv.DictReader(f)).items()}

class Net(nn.Module):
    def __init__(self,extra=False):
        super().__init__();self.extra=extra
        self.raw=nn.Linear(R,H);self.queue=nn.Linear(Q,H,bias=False)
        self.actor=nn.Linear(3*H,H);self.score=nn.Linear(H,1)
        self.width=nn.Linear(H,106);self.value=nn.Linear(2*H,2)
        nn.init.zeros_(self.queue.weight)
        nn.init.zeros_(self.value.weight);nn.init.zeros_(self.value.bias)
    def forward(self,raw,extra,mask,action=None,low=None,high=None):
        h=torch.tanh(self.raw(raw)+(self.queue(extra) if self.extra else 0))
        pooled=torch.cat((h.mean(1),h.amax(1)),1)
        a=torch.tanh(self.actor(torch.cat((h,pooled[:,None,:].expand(-1,G,-1)),2)))
        logits=self.score(a).squeeze(-1).masked_fill(~mask,-1e9)
        values=self.value(pooled)
        if action is None:return logits,values,a
        width=self.width(a[torch.arange(len(action)),action])
        ids=torch.arange(1,107)[None,:]
        wm=(ids>=low[:,None])&(ids<=high[:,None])
        wm[action==34,:]=True
        return logits,values,width.masked_fill(~wm,-1e9)

def export(net,path):
    keys=('raw.weight','raw.bias','queue.weight','actor.weight','actor.bias','score.weight','score.bias',
          'width.weight','width.bias','value.weight','value.bias')
    with path.open('wb') as f:
        f.write(struct.pack('<4i',6231123,R,Q,H))
        state=net.state_dict()
        for k in keys:f.write(state[k].detach().cpu().numpy().astype('<f4').tobytes())

def build():
    BOX.mkdir(parents=True,exist_ok=True);exe,original=prior.build(BOX)
    reference=BOX/'Reference.exe';shutil.copyfile(exe,reference)
    main=BOX/'Executor.cs';text=main.read_text(encoding='utf-8')
    hooks=[
        ('void Plan(long b,long cut,int[] bg)','void PlanReference(long b,long cut,int[] bg)'),
        ('OpenPendingFeedback(config,box);','OpenPendingFeedback(config,box); OpenRL(config,box);'),
        ('ClosePendingFeedback();','ClosePendingFeedback(); CloseRL(box);'),
        ('state.Issue(start,link[n],best<14);','RLTeacher(cut,g); state.Issue(start,link[n],best<14);'),
        ('grants.Add(g); AccountBooking(g,cut);','grants.Add(g); AccountBooking(g,cut); RLBook(cut,g);'),
        ('var m=next; queues[','var m=next; RLRegister(m); queues['),
        ('Release(cut);','Release(cut); RLTick(cut);'),
        ('bool timely=m.End<=due;','bool timely=m.End>=0 && m.End<=due;'),
        ('if(m.OpenEnd<=due)','if(m.OpenEnd>=0 && m.OpenEnd<=due)'),
        ('m.End-m.Born','(m.End>=0?m.End:horizon)-m.Born'),
        ('due-m.End','m.End>=0?due-m.End:due-horizon'),
        ('Require(next==null && totalQueued==0 && inputCount==finishCount && inputBytes==finishedBytes && usedBytes==inputBytes,"incomplete accounting");',
         'RLSettleUnsent(); Require(next==null && inputCount==finishCount && inputBytes==finishedBytes && usedBytes+totalQueued==inputBytes,"incomplete accounting");'),
        ('new InfeedOverlapReplay().Run(args[0],args[1]);',
         'if(args.Length==1 && args[0]=="--selftest"){RLSelfTest();return;} new InfeedOverlapReplay().Run(args[0],args[1]);')]
    for before,after in hooks:text=prior.cost.change(text,before,after)
    main.write_text(text,encoding='utf-8')
    files=[main,BOX/'Radio.cs',prior.old.local.radio.HERE/'VibrationService.cs',prior.old.local.radio.HERE/'VibrationGlobal.cs',
           BOX/'Packing.cs',BOX/'VibrationServiceInterval.cs',prior.cost.AREA_CS,CS.with_name('VibrationGrantCostPolicy.cs'),
           CS.with_name('VibrationPendingFeedback.cs'),CS]
    exe=BOX/'ResourceRL.exe';compiler=Path(os.environ['SystemRoot'])/'Microsoft.NET/Framework64/v4.0.30319/csc.exe'
    subprocess.run([str(compiler),'/nologo','/optimize+','/platform:x64','/out:'+str(exe),*map(str,files)],check=True)
    subprocess.run([str(exe),'--selftest'],check=True)
    oldbox=legacy.BOX
    inputs=load(prior.cost.ROOT/'inputs.json')
    assert HASH(oldbox/'mixed.bin')==inputs['mixed_sha256']
    # Shared immutable inputs are referenced, not rewritten or duplicated.
    save(ROOT/'build.json',dict(sources={str(p.relative_to(REPO)):HASH(p) for p in files},original=original,
         executable_sha256=HASH(exe),inputs_sha256=HASH(prior.cost.ROOT/'inputs.json'),source= str(oldbox/'mixed.bin')))
    return exe

def configure(label,seed,start,end,mode='policy',model=None,extra=False,sample=False,log=True,rng=73):
    parent=BOX/'runs'/label;parent.mkdir(parents=True,exist_ok=False)
    inputs=load(prior.cost.ROOT/'inputs.json')
    config={**inputs,'source_end_exclusive_ns':int(end*1e9),'drain_end_ns':int((end+5)*1e9)}
    if end>=68524:config=inputs
    cfg,out=prior.reserve.setup(parent,legacy.BOX/'common',seed,legacy.BOX/'mixed.bin',config)
    (cfg/'interval.cfg').write_text('stat_window',encoding='utf-8')
    (cfg/'pending.cfg').write_text('continuous',encoding='utf-8')
    (cfg/'rl.cfg').write_text('\n'.join(map(str,[mode,int(start*1e9),config['source_end_exclusive_ns'],int(log),int(sample),int(extra),rng,model or '']))+'\n',encoding='utf-8')
    return cfg,out

def run(label,seed,start,end,mode='policy',model=None,extra=False,sample=False,log=True,rng=73,limit=1200):
    cached=BOX/'runs'/label/str(seed)/'output/run.json'
    if cached.exists():
        m=load(cached)
        for k,v in dict(seed=seed,start=start,end=end,mode=mode,extra=extra,sample=sample,rng=rng,
                        model_sha256=HASH(model) if model else None).items():assert m[k]==v,(label,k,'cached run differs')
        print('reuse completed '+label,flush=True)
        return cached.parent,m
    cfg,out=configure(label,seed,start,end,mode,model,extra,sample,log,rng)
    began=time.monotonic()
    with (out/'execution.log').open('w',encoding='utf-8') as f:
        p=subprocess.Popen([str(BOX/'ResourceRL.exe'),str(cfg),str(out)],stdout=f,stderr=subprocess.STDOUT)
        print(f'run {label} pid={p.pid}',flush=True)
        try:p.wait(timeout=limit)
        except subprocess.TimeoutExpired:p.terminate();p.wait();raise TimeoutError(label)
    if p.returncode:raise RuntimeError((out/'execution.log').read_text(encoding='utf-8',errors='replace'))
    elapsed=time.monotonic()-began
    data=dict(label=label,seed=seed,start=start,end=end,mode=mode,extra=extra,sample=sample,rng=rng,seconds=elapsed,
              model_sha256=HASH(model) if model else None,counts=row(out/'rl_counts.csv'),resources=row(out/'costs.csv'))
    save(out/'run.json',data)
    print(f'done {label}: {elapsed:.2f}s decisions={data["counts"]["decisions"]} miss={data["counts"]["deadline_misses"]}',flush=True)
    return out,data

def records(out):
    d=read_binary(out/'rl_decisions.bin',DT)
    return dict(raw=torch.from_numpy(d['raw'].copy()),extra=torch.from_numpy(d['extra'].copy()),
      mask=torch.from_numpy(((d['mask'][:,None]>>np.arange(G,dtype=np.uint64))&1).astype(bool)),
      action=torch.from_numpy(d['action'].astype(np.int64)),width=torch.from_numpy(np.maximum(0,d['width']-1).astype(np.int64)),
      low=torch.from_numpy(d['low'].astype(np.int64)),high=torch.from_numpy(d['high'].astype(np.int64))),d

def read_binary(path,dtype):
    if path.exists():return np.fromfile(path,dtype=dtype)
    with gzip.open(str(path)+'.gz','rb') as f:return np.frombuffer(f.read(),dtype=dtype)

def probability(net,data):
    logits,values,width=net(data['raw'],data['extra'],data['mask'],data['action'],data['low'],data['high'])
    gd=torch.distributions.Categorical(logits=logits);wd=torch.distributions.Categorical(logits=width)
    active=data['action']!=34
    return gd.log_prob(data['action'])+wd.log_prob(data['width'])*active,gd.entropy()+wd.entropy()*active,values

def slice_data(data,index):return {k:v[index] for k,v in data.items()}

def compact(out):
    # Preserve exact records compressed; remove only our verified temporary
    # uncompressed copies after checking the gzip stream round-trips.
    for name in ('rl_decisions.bin','rl_rewards.bin'):
        p=out/name
        if not p.exists():continue
        z=out/(name+'.gz')
        with p.open('rb') as r,gzip.open(z,'wb',compresslevel=1) as w:shutil.copyfileobj(r,w)
        h=hashlib.sha256()
        with gzip.open(z,'rb') as f:
            while block:=f.read(1<<20):h.update(block)
        assert h.hexdigest()==HASH(p)
        assert p.resolve().is_relative_to((BOX/'runs').resolve())
        p.unlink()

def prepare():
    ROOT.mkdir(parents=True,exist_ok=True);torch.set_num_threads(2);build()
    out,meta=run('off_probe',1811,0,10,'off',log=False)
    # Compare against the unmodified reference built from frozen components.
    cfg=out.parent;reference=cfg/'reference';reference.mkdir()
    subprocess.run([str(BOX/'Reference.exe'),str(cfg),str(reference)],check=True)
    names=('receipts.bin','widths.bin','costs.csv','radio_costs.csv','flows.csv')
    assert all(HASH(out/n)==HASH(reference/n) for n in names),'executor compatibility'
    teacher,tm=run('teacher_probe',1811,0,10,'teacher')
    assert tm['counts']['teacher_rejected']==0,'necessary condition rejected successful teacher'
    assert all(HASH(teacher/n)==HASH(reference/n) for n in names),'teacher observation changed execution'
    torch.manual_seed(73);net=Net();path=ROOT/'probe_model.bin';export(net,path)
    sample,sm=run('sampling_probe',1811,0,10,model=path,sample=True)
    data,d=records(sample)
    with torch.no_grad():lp,_,v=probability(net,data)
    error=float(np.max(np.abs(lp.numpy()-d['logp']))) if len(d) else 0
    assert error<2e-5,(error,'C#/Python probability drift')
    assert len(d)>0 and np.isfinite(lp.numpy()).all()
    save(ROOT/'preflight.json',dict(off_equal=True,teacher_equal=True,teacher_mask_rejections=0,export_logp_max_error=error,
         sampling=sm,teacher=tm,registered_before_performance=True))
    print('preflight passed',flush=True)

def register():
    assert load(ROOT/'preflight.json')['off_equal']
    assert load(ROOT/'extra_numeric_probe.json')['logp_max_error']<2e-5
    build=load(ROOT/'build.json');files={k:HASH(REPO/k) for k in build['sources']}
    assert files==build['sources']
    entry=dict(protocol_sha256=HASH(ROOT/'PROTOCOL.md'),sources=files,
        runner_sha256=HASH(Path(__file__)),executable_sha256=HASH(BOX/'ResourceRL.exe'),
        input_sha256=HASH(prior.cost.ROOT/'inputs.json'),torch=torch.__version__,device='cpu',threads=2,
        training_seeds=[73,137],radio_seeds=[1811,1812],max_updates=32,episodes_per_update=2,
        checkpoint_updates=[0,8,16,32],wall_budget_seconds=7200,
        cost_probe=load(ROOT/'cost_probe.json')['seconds'],registered_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
    assert not (ROOT/'registration.json').exists()
    snap=ROOT/'sources';snap.mkdir(exist_ok=True)
    for k in files:shutil.copyfile(REPO/k,snap/Path(k).name)
    shutil.copyfile(Path(__file__),snap/Path(__file__).name)
    save(ROOT/'registration.json',entry)

def verify_registration():
    r=load(ROOT/'registration.json')
    assert HASH(ROOT/'PROTOCOL.md')==r['protocol_sha256']
    assert HASH(BOX/'ResourceRL.exe')==r['executable_sha256']
    current=HASH(Path(__file__))
    if (ROOT/'correctness_fix.json').exists():assert current==load(ROOT/'correctness_fix.json')['runner_sha256']
    else:assert current==r['runner_sha256']
    assert all(HASH(REPO/k)==v for k,v in r['sources'].items())

def bc(seed):
    torch.manual_seed(seed);net=Net(False);data_parts=[]
    for radio in (1811,1812):
        label=f'demo_{radio}'
        old=BOX/'runs'/label/str(radio)/'output'
        if not old.exists():old,_=run(label,radio,0,480,'teacher')
        assert row(old/'rl_counts.csv')['teacher_rejected']==0,'teacher support differs'
        data,d=records(old);data_parts.append(data)
    data={k:torch.cat([x[k] for x in data_parts]) for k in data_parts[0]}
    optimizer=torch.optim.Adam(net.parameters(),lr=3e-4);log=[]
    for epoch in range(12):
        perm=torch.randperm(len(data['action']));total=0
        for index in perm.split(1024):
            b=slice_data(data,index);lp,_,_=probability(net,b);loss=-lp.mean()
            optimizer.zero_grad();loss.backward();nn.utils.clip_grad_norm_(net.parameters(),.5);optimizer.step();total+=float(loss)*len(index)
        log.append(dict(epoch=epoch+1,loss=total/len(perm)));print(f'BC {seed} epoch {epoch+1}: {log[-1]["loss"]:.4f}',flush=True)
    folder=ROOT/f'init_{seed}';folder.mkdir(exist_ok=True);torch.save(net.state_dict(),folder/'bc.pt');export(net,folder/'bc.bin');save(folder/'bc_log.json',log)
    return net

def advantages(d,rewards):
    n=len(d);r=np.zeros((n,2),np.float32)
    if n==0:return r,r
    # Immediate resource costs and later endpoint failures attach to the most
    # recent action before the evaluator's next cut, not to a future action.
    ix=np.searchsorted(d['cut'],rewards['cut'],side='left')-1
    good=ix>=0
    np.add.at(r[:,0],ix[good],rewards['area'][good]/1272.0)
    np.add.at(r[:,1],ix[good],rewards['miss'][good])
    adv=np.zeros_like(r);tail=np.zeros(2,np.float64)
    for i in range(n-1,-1,-1):
        dt=max(0,(int(d['cut'][i+1])-int(d['cut'][i]))/5e6) if i+1<n else 1
        discount=.999**dt;lam=.98**dt;nextv=d['value'][i+1] if i+1<n else 0
        tail=r[i]+discount*nextv-d['value'][i]+discount*lam*tail
        adv[i]=tail
    return adv,adv+d['value']

def evaluate(net,folder,label,start=3600,end=4200):
    path=folder/(label+'.bin');export(net,path);results=[]
    for radio in (1811,1812):
        name=f'{folder.name}_eval_{label}_{radio}'
        if label=='u00' and (BOX/'runs'/f'{folder.name}_{label}_{radio}'/str(radio)/'output/run.json').exists():name=f'{folder.name}_{label}_{radio}'
        out,m=run(name,radio,start,end,model=path,extra=net.extra,log=False)
        results.append(dict(out=str(out),**m))
    save(folder/(label+'_evaluation.json'),results)
    return results

def train(seed,extra):
    name=f'{seed}_{"history" if extra else "raw"}';folder=ROOT/name;folder.mkdir(exist_ok=True)
    torch.manual_seed(seed);net=Net(extra);net.load_state_dict(torch.load(ROOT/f'init_{seed}/bc.pt',weights_only=True))
    optimizer=torch.optim.Adam(net.parameters(),lr=3e-4);multiplier=100.;logs=[]
    evaluate(net,folder,'u00')
    for update in range(1,33):
        arrays=[];all_d=[];adv_parts=[];ret_parts=[];run_meta=[]
        path=folder/'rollout.bin';export(net,path)
        # Fixed evenly spaced training starts, independent of observed losses.
        start=60*((update-1)*29%59)
        for radio in (1811,1812):
            out,m=run(f'{name}_u{update:02d}_{radio}',radio,start,start+60,model=path,extra=extra,sample=True,rng=seed+update*100+radio)
            data,d=records(out);a,returns=advantages(d,read_binary(out/'rl_rewards.bin',REW))
            arrays.append(data);all_d.append(d);adv_parts.append(a);ret_parts.append(returns);run_meta.append(m)
            compact(out)
        data={k:torch.cat([x[k] for x in arrays]) for k in arrays[0]};d=np.concatenate(all_d)
        a=torch.from_numpy(np.concatenate(adv_parts));target=torch.from_numpy(np.concatenate(ret_parts));oldlp=torch.from_numpy(d['logp'].copy())
        policy_adv=-(a[:,0]+multiplier*a[:,1]);policy_adv=(policy_adv-policy_adv.mean())/(policy_adv.std()+1e-8)
        stop=False;kl_sum=0.;batches=0
        for epoch in range(4):
            for index in torch.randperm(len(d)).split(1024):
                b=slice_data(data,index);lp,ent,values=probability(net,b);ratio=(lp-oldlp[index]).exp();av=policy_adv[index]
                policy=-torch.minimum(ratio*av,ratio.clamp(.8,1.2)*av).mean()
                # Separate unweighted cost critics avoid folding resource and
                # per-flow loss units into one target.
                value=.5*((values-target[index])**2).mean()
                loss=policy+.5*value-.01*ent.mean();optimizer.zero_grad();loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(),.5);optimizer.step()
                kl=float((oldlp[index]-lp).mean());kl_sum+=kl;batches+=1
                if kl>.03:stop=True;break
            if stop:break
        losses=sum(x['counts']['deadline_misses'] for x in run_meta)
        generated=sum(x['resources']['used_IP_B'] for x in run_meta) # diagnostic only, not sample denominator
        # The 60-second source has the exact generated count in receipts,
        # independent of what the policy transmitted.
        messages=0
        for radio in (1811,1812):
            ends=np.fromfile(BOX/'runs'/f'{name}_u{update:02d}_{radio}'/str(radio)/'output/receipts.bin',dtype=END)
            messages+=int(((ends['born']>=max(.5,start)*1e9)&(ends['born']<(start+60)*1e9)).sum())
        multiplier=min(10000.,max(100.,multiplier+5*1000*losses/max(1,messages)))
        info=dict(update=update,decisions=len(d),start=start,misses=losses,generated_messages=messages,multiplier=multiplier,kl=kl_sum/max(1,batches),epochs=epoch+1,runs=run_meta)
        logs.append(info);save(folder/'training.json',logs)
        check=folder/f'u{update:02d}.pt'
        if check.exists():
            old=torch.load(check,weights_only=True)
            assert all(torch.equal(v,old[k]) for k,v in net.state_dict().items()),'resume did not reconstruct exact update'
        else:torch.save(net.state_dict(),check)
        export(net,folder/f'u{update:02d}.bin')
        print(f'UPDATE {name} {update}: misses={losses}/{messages} multiplier={multiplier:.2f}',flush=True)
        if update in (8,16,32):evaluate(net,folder,f'u{update:02d}')
    return folder

def main():
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['prepare','register','bc','train']);p.add_argument('--seed',type=int,default=73);p.add_argument('--history',action='store_true');a=p.parse_args()
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    if a.stage=='prepare':prepare()
    elif a.stage=='register':register()
    else:
        verify_registration()
        if a.stage=='bc':bc(a.seed)
        else:train(a.seed,a.history)

if __name__=='__main__':main()
