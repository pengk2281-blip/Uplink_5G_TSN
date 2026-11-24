"""Service-target successor; reuse the frozen bearer and PPO update algorithm.

No scientific input, old source, old checkpoint or old result is overwritten.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import time

import numpy as np
import torch
from torch import nn
from tools import run_multistation_resource_rl as base

REPO=base.REPO
ROOT=REPO/'r20_6g_tsn/artifacts/multistation_service_action_rl_v2_20261123'
BOX=REPO/'tmp/multistation_service_action_rl_v2_20261123'
EXTRA=Path(__file__).with_name('MultistationServiceActions.cs')
OLD_ROOT,OLD_BOX=base.ROOT,base.BOX
OldNet,old_build=base.Net,base.build
R,Q,G,H,W=45,12,35,12,11
DT=np.dtype([('cut','<i8'),('action','<i4'),('width','<i4'),('logp','<f4'),('value','<f4',(2,)),
             ('mask','<u8'),('low','<i4'),('high','<i4'),('raw','<f4',(G,R)),('extra','<f4',(G,Q))])
CAPS=torch.from_numpy(np.loadtxt(base.legacy.BOX/'common/tbs',delimiter=',',dtype=np.int64)[:,1:])
WIDTHS=torch.arange(1,107)[None,:]
save,load,HASH=base.save,base.load,base.HASH


def service_features(raw,action,low,high):
    chosen=raw[torch.arange(len(action)),action]
    mcs=torch.round(chosen[:,42]*28).long().clamp(0,28)
    cap=(CAPS[mcs]-(chosen[:,5]>.5).long()[:,None]*5).clamp_min(0)
    safe_low=torch.where(action==34,torch.ones_like(low),low)
    safe_high=torch.where(action==34,torch.full_like(high,106),high)
    full=cap.gather(1,safe_high[:,None]).float().clamp_min(1)
    amount=cap[:,1:].float()
    goal=torch.round(chosen[:,43]*120000).clamp_min(0)
    lower=torch.round(chosen[:,41]*120000).clamp_min(0)
    wave=torch.where(chosen[:,44]>=0,torch.round(chosen[:,44]*120000).clamp_min(0),goal)
    legal=(WIDTHS>=safe_low[:,None])&(WIDTHS<=safe_high[:,None])
    canonical=(WIDTHS==safe_low[:,None])|(cap[:,1:]>cap[:,:-1])
    features=[WIDTHS.expand(len(action),-1)/106.,amount/full]
    for target in (goal,lower,wave):
        scale=torch.minimum(target[:,None],full).clamp_min(1)
        features.extend([((target[:,None]-amount).clamp_min(0)/scale).clamp_max(4),
                         (amount-target[:,None]).clamp_min(0)/full])
        clipped=torch.minimum(target[:,None],full)
        anchor=torch.where(legal&(amount>=clipped),WIDTHS,107).amin(1)
        features.append((WIDTHS==anchor[:,None]).float())
    return torch.stack(features,2),legal&canonical


class Net(OldNet):
    def __init__(self,extra=False):
        super().__init__(extra)
        self.width=nn.Linear(H+W,H)
        self.amount_score=nn.Linear(H,1)

    def forward(self,raw,extra,mask,action=None,low=None,high=None):
        logits,values,hidden=super().forward(raw,extra,mask)
        if action is None:return logits,values,hidden
        features,allowed=service_features(raw,action,low,high)
        selected=hidden[torch.arange(len(action)),action]
        inputs=torch.cat((selected[:,None,:].expand(-1,106,-1),features),2)
        scores=self.amount_score(torch.tanh(self.width(inputs))).squeeze(-1)
        return logits,values,scores.masked_fill(~allowed,-1e9)


def export(net,path):
    keys=('raw.weight','raw.bias','queue.weight','actor.weight','actor.bias','score.weight','score.bias',
          'width.weight','width.bias','amount_score.weight','amount_score.bias','value.weight','value.bias')
    with path.open('wb') as f:
        f.write(struct.pack('<4i',6231124,R,Q,H))
        state=net.state_dict()
        for k in keys:f.write(state[k].detach().cpu().numpy().astype('<f4').tobytes())


def build():
    old_build()
    source=base.CS.read_text(encoding='utf-8')
    replace=base.prior.cost.change
    for before,after in (
        ('RlR=40','RlR=45'),('sealed class RLNet','sealed partial class RLNet'),
        ('6231123','6231124'),
        ('ww=Read(r,106*RlH);wb=Read(r,106);','ww=Read(r,RlH*(RlH+ServiceFeatures));wb=Read(r,RlH);sw=Read(r,RlH);sb=Read(r,1);'),
        ('rlMode=="policy","RL mode"','rlMode=="policy" || rlMode=="reference","RL mode"'),
        ('m.End<0 || m.End>row.Key','m.End<0 || (m.Code>=firstWaveFlow ? m.End>=row.Key : m.End>row.Key)'),
        ('if(rlMode!="teacher" || !RlActive(cut))return;',
         'if((rlMode!="teacher" && rlMode!="reference") || !RlActive(cut))return;'),
        ('if(rlMode=="teacher"&&RlActive(cut)&&',
         'if((rlMode=="teacher" || rlMode=="reference")&&RlActive(cut)&&'),
        ('int free=106-(pos==0?used0:used1);','RLServiceObservation(v,cut,gw,a);\n                int free=106-(pos==0?used0:used1);'),
        ('var ws=rlNet.Width(hidden[a]);width=1+RLChoose(ws,i=>i+1>=v.Low[a]&&i+1<=v.High[a],out wp);',
         'var caps=RadioCaps(a/2);var ws=rlNet.ServiceScores(v,a,hidden[a],caps);int target=1+RLChoose(ws,i=>ws[i]>-1e50,out wp);width=ServiceDecode(caps,caps[target],v.Low[a],v.High[a]);Require(width==target,"service action probability alias");'),
        ('Console.WriteLine("RL shared-capacity necessary-condition selftest passed");',
         'ServiceSelfTest();Console.WriteLine("RL shared-capacity necessary-condition selftest passed");'),
    ):source=replace(source,before,after)
    derived=BOX/'ServiceActionRL.cs';derived.write_text(source,encoding='utf-8')
    main=BOX/'Executor.cs';text=main.read_text(encoding='utf-8')
    text=replace(text,'bool canEarly=used0+n<=106','if(rlMode!="off")n=ServiceDecode(link,link[n],1,n);\n            bool canEarly=used0+n<=106')
    main.write_text(text,encoding='utf-8')
    info=load(ROOT/'build.json')
    files=[derived if REPO/k==base.CS else REPO/k for k in info['sources']]+[EXTRA]
    compiler=Path(os.environ['SystemRoot'])/'Microsoft.NET/Framework64/v4.0.30319/csc.exe'
    exe=BOX/'ResourceRL.exe'
    subprocess.run([str(compiler),'/nologo','/optimize+','/platform:x64','/out:'+str(exe),*map(str,files)],check=True)
    subprocess.run([str(exe),'--selftest'],check=True)
    info.update(sources={str(p.relative_to(REPO)):HASH(p) for p in files},executable_sha256=HASH(exe),
                parent_source_sha256=HASH(base.CS),parent_runner_sha256=HASH(Path(base.__file__)))
    save(ROOT/'build.json',info)
    return exe


def configure_base():
    base.ROOT,base.BOX,base.R,base.DT=ROOT,BOX,R,DT
    base.Net,base.export,base.build=Net,export,build


configure_base()


def prepare():
    ROOT.mkdir(parents=True,exist_ok=True);build()
    out,_=base.run('off_probe',1811,0,10,'off',log=False)
    original=out.parent/'reference';original.mkdir(exist_ok=False)
    subprocess.run([str(BOX/'Reference.exe'),str(out.parent),str(original)],check=True)
    names=('receipts.bin','widths.bin','costs.csv','radio_costs.csv','flows.csv')
    assert all(HASH(out/n)==HASH(original/n) for n in names)
    canonical,_=base.run('common_reference_probe',1811,0,10,'reference',log=False)
    teacher,tm=base.run('teacher_probe',1811,0,10,'teacher')
    assert all(HASH(teacher/n)==HASH(canonical/n) for n in names)
    assert tm['counts']['teacher_rejected']==0
    x,d=base.records(teacher)
    _,allowed=service_features(x['raw'],x['action'],x['low'],x['high'])
    assert allowed[torch.arange(len(d)),x['width']][x['action']!=34].all()
    tests=[]
    for extra in (False,True):
        torch.manual_seed(73);net=Net(extra)
        if extra:nn.init.normal_(net.queue.weight,std=.03)
        path=ROOT/f'probe_{extra}.bin';export(net,path)
        sample,m=base.run(f'numeric_{extra}',1811,0,10,model=path,extra=extra,sample=True)
        data,d=base.records(sample)
        with torch.no_grad():lp,_,v=base.probability(net,data)
        error=float(np.max(np.abs(lp.numpy()-d['logp'])))
        assert error<2e-5,(extra,error)
        assert np.isfinite(lp.numpy()).all()
        tests.append(dict(history=extra,logp_error=error,decisions=len(d)))
        base.compact(sample)
    cost,m=base.run('cost_probe_60s',1811,60,120,model=path,extra=True,sample=True)
    base.compact(cost)
    save(ROOT/'preflight.json',dict(off_equal=True,teacher_common_reference_equal=True,
        teacher_mask_rejections=0,teacher_service_supported=True,numeric=tests,cost=m))


def register():
    pre=load(ROOT/'preflight.json');assert pre['off_equal'] and pre['teacher_service_supported']
    info=load(ROOT/'build.json')
    scripts=[Path(__file__),Path(base.__file__),Path(__file__).with_name('audit_multistation_resource_rl.py')]
    r=dict(protocol_sha256=HASH(ROOT/'PROTOCOL.md'),sources=info['sources'],
        scripts={str(p.relative_to(REPO)):HASH(p) for p in scripts},input_sha256=HASH(base.prior.cost.ROOT/'inputs.json'),
        executable_sha256=HASH(BOX/'ResourceRL.exe'),training_seeds=[73,137],radio_seeds=[1811,1812],
        max_bc_epochs=48,max_updates_per_arm=32,max_episodes_per_arm=64,max_total_episodes=256,
        checkpoint_updates=[0,8,16,32],max_full_policy_runs=12,max_full_common_reference_runs=2,
        wall_budget_seconds=7200,registered_epoch=time.time(),registered_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
        torch=torch.__version__,device='cpu',threads=2,preflight=pre,
        inherited_prior_cost='multistation_resource_rl_v1_20261123; 256 episodes / 1223752 decisions / 42.9 min closed')
    assert not (ROOT/'registration.json').exists()
    snap=ROOT/'sources';snap.mkdir(exist_ok=True)
    for k in list(r['sources'])+list(r['scripts']):shutil.copyfile(REPO/k,snap/Path(k).name)
    save(ROOT/'registration.json',r)


def verify():
    r=load(ROOT/'registration.json')
    assert HASH(ROOT/'PROTOCOL.md')==r['protocol_sha256']
    assert HASH(BOX/'ResourceRL.exe')==r['executable_sha256']
    assert all(HASH(REPO/k)==v for k,v in {**r['sources'],**r['scripts']}.items())
    assert time.time()-r['registered_epoch']<r['wall_budget_seconds'],'registered wall budget exhausted'


def groups(data):
    a=data['action'];chosen=data['raw'][torch.arange(len(a)),a];g=a//2
    result=torch.full_like(a,5)
    result[g>=14]=1;result[(g>=9)&(g<14)]=2
    result[(g<9)&(chosen[:,7]>.5)]=3
    result[(g<2)&(chosen[:,44]>=0)]=4
    result[a==34]=0
    return result


def fit_report(net,data):
    result={};classes=groups(data);all_a=[];all_w=[];loss=0.
    with torch.no_grad():
        for idx in torch.arange(len(classes)).split(1024):
            b=base.slice_data(data,idx);logits,_,width=net(b['raw'],b['extra'],b['mask'],b['action'],b['low'],b['high'])
            all_a.append(logits.argmax(1));all_w.append(width.argmax(1));lp,_,_=base.probability(net,b);loss-=float(lp.sum())
    a=torch.cat(all_a);w=torch.cat(all_w)
    labels=['wait','infeed','vehicle','workcell_request','wave_balance','workcell_balance']
    for i,name in enumerate(labels):
        sel=classes==i
        if not sel.any():continue
        result[name]=dict(count=int(sel.sum()),gateway_position_accuracy=float((a[sel]==data['action'][sel]).float().mean()),
            width_accuracy=None if i==0 else float((w[sel]==data['width'][sel]).float().mean()),
            width_mae=None if i==0 else float((w[sel]-data['width'][sel]).abs().float().mean()))
    return dict(nll=loss/len(classes),classes=result)


def demonstrations():
    parts=[]
    for radio in (1811,1812):
        out,m=base.run(f'demo_{radio}',radio,0,480,'teacher')
        assert m['counts']['teacher_rejected']==0
        data,d=base.records(out);_,allowed=service_features(data['raw'],data['action'],data['low'],data['high'])
        assert allowed[torch.arange(len(d)),data['width']][data['action']!=34].all()
        parts.append(data);base.compact(out)
    return {k:torch.cat([x[k] for x in parts]) for k in parts[0]}


def bc(seed,data):
    verify();torch.manual_seed(seed);net=Net(False);labels=groups(data)
    count=torch.bincount(labels,minlength=6);weight=1/count[labels].float()
    optimizer=torch.optim.Adam(net.parameters(),lr=3e-4);logs=[]
    folder=ROOT/f'init_{seed}';folder.mkdir(exist_ok=False)
    save(folder/'fit_initial.json',fit_report(net,data));draws=torch.zeros(6,dtype=torch.long)
    for epoch in range(48):
        index=torch.multinomial(weight,len(labels),replacement=True);draws+=torch.bincount(labels[index],minlength=6)
        total=0.
        for idx in index.split(1024):
            batch=base.slice_data(data,idx);lp,_,_=base.probability(net,batch);loss=-lp.mean()
            optimizer.zero_grad();loss.backward();nn.utils.clip_grad_norm_(net.parameters(),.5);optimizer.step();total+=float(loss)*len(idx)
        logs.append(dict(epoch=epoch+1,balanced_nll=total/len(labels)));save(folder/'bc_log.json',logs)
        if epoch+1 in (12,24,48):save(folder/f'fit_{epoch+1:02d}.json',fit_report(net,data))
        if (epoch+1)%4==0:print(f'BC {seed} epoch {epoch+1}: {total/len(labels):.5f}',flush=True)
    torch.save(net.state_dict(),folder/'bc.pt');export(net,folder/'bc.bin')
    save(folder/'demonstration_budget.json',dict(unique_records=len(labels),epochs=48,draws=int(draws.sum()),
         original_class_counts=count.tolist(),drawn_class_counts=draws.tolist()))


def run_worker(seed,arm):
    path=ROOT/f'{seed}_{arm}_worker.log'
    with path.open('w',encoding='utf-8') as f:
        p=subprocess.Popen([sys.executable,'-B','-m','tools.run_multistation_service_action_rl','train','--seed',str(seed),
            *(['--history'] if arm=='history' else [])],cwd=REPO,stdout=f,stderr=subprocess.STDOUT)
        print(f'TRAIN {seed}_{arm} pid={p.pid}',flush=True)
        deadline=load(ROOT/'registration.json')['registered_epoch']+7200
        while p.poll() is None:
            if time.time()>deadline:p.terminate();p.wait();raise TimeoutError('registered total wall budget')
            try:p.wait(timeout=20)
            except subprocess.TimeoutExpired:continue
        if p.returncode:raise RuntimeError(path.read_text(encoding='utf-8')[-6000:])
    return dict(seed=seed,arm=arm,returncode=p.returncode)


def audit_module():
    from tools import audit_multistation_resource_rl as audit
    audit.ROOT,audit.BOX=ROOT,BOX
    return audit


def union_protection(audit,original,common,candidate):
    a,b,c=[audit.ends(p) for p in (original,common,candidate)]
    assert np.array_equal(a['id'],b['id']) and np.array_equal(a['id'],c['id'])
    old,new,out=map(audit.timely,(a,b,c));normal=a['born']>=500000000
    displaced=int((normal&(old|new)&~out).sum());pairs=0
    for gw in range(9):
        i=np.flatnonzero(a['flow']==3*gw);j=np.flatnonzero(a['flow']==3*gw+1)
        m=np.maximum(a['born'][i],a['born'][j])>=500000000
        pairs+=int((m&((old[i]&old[j])|(new[i]&new[j]))&~(out[i]&out[j])).sum())
    return dict(displaced=displaced,pair_displaced=pairs)


def select():
    audit=audit_module();report={};flowrows=[];pairrows=[]
    for seed in (73,137):
        for arm in ('raw','history'):
            key=f'{seed}_{arm}';folder=ROOT/key;cases={}
            for u in (0,8,16,32):
                results=load(folder/f'u{u:02d}_evaluation.json');score=[0,0,0,u];matched={}
                for m in results:
                    radio=m['seed'];out=Path(m['out'])
                    common=BOX/'runs'/f'validation_common_{radio}'/str(radio)/'output'
                    original=BOX/'runs'/f'validation_original_{radio}'/str(radio)/'output'
                    s,f,p,_=audit.compare(f'{key}_u{u}',radio,common,out,3600,4200)
                    old,_,_,_=audit.compare(f'{key}_u{u}',radio,original,out,3600,4200)
                    protection=union_protection(audit,original,common,out)
                    score[0]+=protection['displaced']
                    score[1]+=protection['pair_displaced']
                    score[2]+=s['resource_levels']['candidate']['window_area']
                    matched[str(radio)]={'common':s,'original':old,'union_protection':protection};flowrows+=f;pairrows+=p
                cases[str(u)]=dict(score=score,seeds=matched)
            chosen=min(cases,key=lambda x:cases[x]['score'])
            report[key]=dict(selected_update=int(chosen),model=str(folder/f'u{int(chosen):02d}.bin'),
                             extra=arm=='history',checkpoints=cases)
    save(ROOT/'validation.json',report);audit.csvsave('validation_flows.csv',flowrows);audit.csvsave('validation_pairs.csv',pairrows)
    print({k:v['selected_update'] for k,v in report.items()},flush=True)


def full():
    verify();selected=load(ROOT/'validation.json');roles=[]
    for key,v in selected.items():roles.append((key,Path(v['model']),v['extra']))
    for seed in (73,137):roles.append((f'{seed}_bc',ROOT/f'init_{seed}/bc.bin',False))
    unique={}
    for name,path,extra in roles:
        # A zero history layer makes the raw/history export physically identical.
        key=HASH(path)
        if key not in unique:unique[key]=dict(name=name,path=path,extra=extra,roles=[])
        unique[key]['roles'].append(name)
    save(ROOT/'full_plan.json',dict(models=[{**x,'path':str(x['path'])} for x in unique.values()],
         selected_before_full=True,common_reference_runs=2))
    jobs=[]
    for radio in (1811,1812):jobs.append(dict(label=f'full_common_{radio}',seed=radio,mode='reference',roles=['common_reference']))
    for x in unique.values():
        for radio in (1811,1812):jobs.append(dict(label=f'full_{x["name"]}_{radio}',seed=radio,mode='policy',
             model=x['path'],extra=x['extra'],roles=x['roles']))
    results=[];began=time.time()
    def invoke(job):
        verify();out,m=base.run(job['label'],job['seed'],0,68524.474273201,job['mode'],
            job.get('model'),job.get('extra',False),False,False,limit=max(1,int(load(ROOT/'registration.json')['registered_epoch']+7200-time.time())))
        if job['mode']=='reference':assert m['counts']['teacher_rejected']==0,'shared necessary constraint rejected common rule'
        return dict(**m,out=str(out),roles=job['roles'])
    with ThreadPoolExecutor(max_workers=2) as pool:
        for result in pool.map(invoke,jobs):
            results.append(result);save(ROOT/'full_jobs.json',results)
    save(ROOT/'full_completion.json',dict(expected=len(jobs),completed=len(results),failures=[],seconds=time.time()-began))


def pipeline():
    verify();began=time.time();data=demonstrations()
    for seed in (73,137):bc(seed,data)
    for radio in (1811,1812):
        base.run(f'validation_original_{radio}',radio,3600,4200,'off',log=False)
        base.run(f'validation_common_{radio}',radio,3600,4200,'reference',log=False)
    with ThreadPoolExecutor(max_workers=2) as pool:
        result=list(pool.map(lambda v:run_worker(*v),[(73,'raw'),(73,'history'),(137,'raw'),(137,'history')]))
    save(ROOT/'training_completion.json',result);select();full()
    save(ROOT/'pipeline_completion.json',dict(completed=True,seconds=time.time()-began,finished_epoch=time.time()))


def main():
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['prepare','register','pipeline','train','select','full']);p.add_argument('--seed',type=int,default=73);p.add_argument('--history',action='store_true');args=p.parse_args()
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    if args.stage=='prepare':prepare()
    elif args.stage=='register':register()
    elif args.stage=='pipeline':pipeline()
    elif args.stage=='train':verify();base.train(args.seed,args.history)
    elif args.stage=='select':select()
    elif args.stage=='full':full()


if __name__=='__main__':main()
