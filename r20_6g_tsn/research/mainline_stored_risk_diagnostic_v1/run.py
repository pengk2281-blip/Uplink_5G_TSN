import argparse
from collections import Counter
import contextlib
import os
import subprocess
import sys
from time import monotonic,sleep
import numpy as np
import torch
from rl_training.stage8c4n_learning import Learner
from ..mainline_behavior_contract_review_20261008.common import load_metadata
from ..mainline_behavior_repair_trial_v1 import worker
from ..mainline_behavior_repair_trial_v1.math_core import flat,forward,policy_loss,value_loss,predict_adam
from ..mainline_behavior_repair_trial_v1.transaction import snapshot,clone
from ..mainline_behavior_repair_design_v1.numeric_spec import compare,binary_weight_risks
from ..mainline_behavior_repair_trial_v1.resource_guard import working_set
from .common import *
from .checks import check

@contextlib.contextmanager
def forbidden():
    import scipy.optimize as opt
    def reject(*a,**k):raise AssertionError('diagnostic prohibits training/solver/checkpoint save')
    targets=[(Learner,'update'),(torch.optim.Adam,'step'),(torch,'save'),(opt,'minimize')]
    old=[getattr(o,n) for o,n in targets]
    try:
        for o,n in targets:setattr(o,n,reject)
        yield
    finally:
        for (o,n),v in zip(targets,old):setattr(o,n,v)
        assert all(getattr(o,n) is v for (o,n),v in zip(targets,old))

def copied(module,theta):
    offset=0
    with torch.no_grad():
        for p in module.parameters():p.copy_(theta[offset:offset+p.numel()].reshape(p.shape));offset+=p.numel()
    assert offset==len(theta)
    return flat(module)

def load(cell):
    v,s,cp=cell.split('_');learner=Learner.load(OLD/v/s/f'checkpoint{int(cp[2:])}.pt')
    with np.load(BOUND/'bundles'/f'{cell}.npz',allow_pickle=False) as a:arrays={k:a[k].copy() for k in a.files}
    b={k:torch.from_numpy(a.copy()) for k,a in arrays.items() if k in KEYS}
    b['lam']=learner.config['guide_schedule']['start']+(learner.config['guide_schedule']['end']-learner.config['guide_schedule']['start'])*int(cp[2:])/(learner.config['episodes']-1)
    with np.load(SOURCE/'screen'/f'{cell}.npz',allow_pickle=False) as a:screen={k:a[k].copy() for k in a.files}
    return learner,arrays,b,screen

def proxy_values(l,b,meta,theta,delta,old,u,oldloss):
    lay=layout(meta,old);radius=float(delta.norm());proxytheta=torch.tensor(theta.numpy()+radius*np.asarray(u),dtype=torch.float64)
    active=lay['active']
    with torch.no_grad():
        z=forward(l.policy,proxytheta,b['dx'][active],b['dp'][active],b['dm'][active]).numpy()
        p=torch.tensor(z).softmax(-1);p0=torch.tensor(old[active]).softmax(-1)
        rr=torch.tensor(lay['reg'],dtype=torch.float64);hh=torch.tensor(lay['bad'],dtype=torch.float64)
        e=(p*rr).sum(1);e0=(p0*rr).sum(1);h=(p*hh).sum(1);h0=(p0*hh).sum(1)
        loss=float(policy_loss(l,b,proxytheta))
    values=[float(z[k,q]-z[k,j]) for i,k,q,j in lay['witness']]
    values.extend(float(e0[k]-e[k]) for i,k in lay['expected']);values.extend(float(h0[k]-h[k]) for i,k in lay['high'])
    nn=float(np.dot(u,u));values.extend((oldloss-loss,1-nn,nn-.0025))
    return lay,proxytheta.numpy(),z,p.numpy(),np.asarray(values,dtype=np.float64)

def negative_review(meta,lay,full,old,proxy,proxyw,oldw,states):
    details=[];categories=Counter();hidden=Counter();pos=0
    for i,k,q,j in lay['witness']:
        if full[pos]<0:
            r=states[i];storedgap=float(F(float(r['_logits'][q]))-F(float(r['_logits'][j])))
            category='GENUINE_GREEDY_REGRESSION' if F(r['after_regret'])>F(r['before_regret']) else 'PROXY_EVALUATION_DOMAIN_DIFFERENCE' if storedgap>=0 else 'WITNESS_NEGATIVE_WITHOUT_GREEDY_REGRESSION'
            details.append(dict(row=pos,kind='witness',global_index=i,q=q,j=j,proxy_value=str(F(float(full[pos]))),stored_gap=str(F(storedgap)),category=category))
            categories[category]+=1
        pos+=1
    for kind in ('expected','high'):
        for i,k in lay[kind]:
            r=states[i];stored=r['sampling'][kind]['status'];binary=F(r['binary_after'][kind])>F(r['binary_before'][kind])
            if full[pos]>=0 and (stored=='CERTIFIED_INCREASE' or binary):hidden[kind]+=1
            if full[pos]<0:
                n=len(meta[i]['mask']);m=meta[i]
                pp=compare(old[i,:n].tolist(),proxy[k,:n].tolist(),m['guidance'],m['mask'])[kind]['status']
                bw=binary_weight_risks(oldw[i,:n],m['guidance'],m['mask']);aw=binary_weight_risks(proxyw[k,:n],m['guidance'],m['mask'])
                pb=aw[kind]>bw[kind];category=classify_risk(pp,pb,stored,binary)
                details.append(dict(row=pos,kind=kind,global_index=i,config=m['config'],record_index=m['record_index'],proxy_value=str(F(float(full[pos]))),
                    proxy_ideal_direction=pp,proxy_binary_increase=pb,stored_ideal_direction=stored,stored_binary_increase=binary,category=category))
                categories[category]+=1
            pos+=1
    assert pos+3==len(full)
    return dict(negative_details=details,categories=dict(categories),nonnegative_proxy_with_actual_risk_increase=dict(hidden),
                negative_count=int((full<0).sum()),loss_norm_negative=int((full[-3:]<0).sum()))

def primary_cell(cell):
    start=monotonic();end=start+read(PLAN)['cell_seconds'];torch.set_num_threads(1)
    live,a,b,archive=load(cell);before=snapshot(live);shadow=clone(live);theta=flat(live.policy);delta=torch.tensor(a['delta_predicted'])
    meta,pairs=load_metadata();assert len(meta)==7680 and np.array_equal(theta.numpy(),a['theta_before'])
    assert all(np.array_equal(a['dm'][i,:len(m['mask'])],m['mask']) and not a['dm'][i,len(m['mask']):].any() for i,m in enumerate(meta))
    u=archive['raw_final_x'];assert u.shape==(2305,)
    with forbidden():
        with torch.no_grad():
            baseline=forward(live.policy,theta,b['dx'],b['dp'],b['dm']).numpy();oldw=torch.tensor(baseline).softmax(-1).numpy()
            oldloss=float(policy_loss(live,b,theta))
        assert np.array_equal(baseline,a['logits_before'])
        lay,ptheta,pz,pw,full=proxy_values(live,b,meta,theta,delta,baseline,u,oldloss)
        assert full.tobytes()==archive['full_proxy'].tobytes()
        candidate=theta+float(delta.norm())*torch.tensor(u,dtype=torch.float64);stored=copied(shadow.policy,candidate)
        with torch.no_grad():
            after=shadow.policy(b['dx'],b['dp'],b['dm']).numpy();neww=torch.tensor(after).softmax(-1).numpy();newloss=float(policy_loss(shadow,b,stored))
        vb=va=None;vd=np.empty(0);sv=np.empty(0)
        if live.variant=='B4':
            vt=flat(live.value).requires_grad_(True);vl=value_loss(live,b,vt);vg=torch.autograd.grad(vl,vt)[0].detach()
            value_delta,_,_,_=predict_adam(live.value,live.vopt,vg,live.config['max_grad_norm']);vb=float(vl.detach())
            sv=copied(shadow.value,vt.detach()+value_delta).numpy();vd=value_delta.numpy()
            with torch.no_grad():va=float(value_loss(shadow,b,torch.tensor(sv)))
        oldout=worker.OUT;worker.OUT=OUT/'primary'
        try:finite=worker.certificate(cell,baseline,after,oldw,neww,meta,pairs,lay['entry'],theta,stored,delta,oldloss,newloss,vb,va,end)
        finally:worker.OUT=oldout
    records=rows(OUT/'primary/states'/f'{cell}.jsonl.gz')
    for i,r in enumerate(records):r['_logits']=after[i]
    negatives=negative_review(meta,lay,full,baseline,pz,pw,oldw,records)
    save_at(OUT,'primary/proposals/'+cell+'.npz',dict(u=u,stored_parameters=stored.numpy(),actual_delta=(stored-theta).numpy(),
        value_delta=vd,stored_value_parameters=sv,logits_before=baseline,logits_after=after,weights_before=oldw,weights_after=neww,
        proxy_parameters=ptheta,proxy_logits=pz,proxy_weights=pw,active=np.asarray(lay['active']),full_proxy=full))
    unchanged=snapshot(live).fingerprint()==before.fingerprint();assert unchanged
    active=np.asarray(lay['active']);samez=(pz==after[active])|(~np.isfinite(pz)&~np.isfinite(after[active]))
    result=dict(cell=cell,status=finite['status'],finite=finite,retrospective_diagnostic=True,old_status=read(SOURCE/'cells'/f'{cell}.json')['status'],
        parameter_construction_differences=int(np.count_nonzero(ptheta!=stored.numpy())),proxy_vs_stored_logit_differences=int((~samez).sum()),
        negative_audit=negatives,live_before=before.fingerprint(),live_after=snapshot(live).fingerprint(),full_proxy_bitwise_equal=True,
        solver_calls=0,new_parameter_points=0,optimizer_step_calls=0,Learner_update_calls=0,checkpoint_saves=0,
        environment_replays=0,new_teacher_O_queries=0,held_out_semantic_reads=0,admission_reopened=False,seconds=monotonic()-start)
    deadline(end);write_at(OUT,'primary/cells/'+cell+'.json',result)
    print(cell,finite['status'],finite['counts'],flush=True)

def bounded(argv,name,seconds):
    start=monotonic();peak=0;stop=None;logs=OUT/'logs';logs.mkdir(parents=True,exist_ok=True)
    with (logs/(name+'.out.log')).open('xb') as stdout,(logs/(name+'.err.log')).open('xb') as stderr:
        opts=dict(cwd=str(ROOT),stdout=stdout,stderr=stderr)
        if os.name=='nt':opts['creationflags']=subprocess.CREATE_NO_WINDOW
        p=subprocess.Popen(argv,**opts)
        try:
            while p.poll() is None:
                try:mem=working_set(p.pid)
                except OSError:
                    if p.poll() is None:stop='MONITOR_ERROR';break
                    mem=0
                peak=max(peak,mem)
                size=sum(x.stat().st_size for x in OUT.rglob('*') if x.is_file());c=read(PLAN)
                if monotonic()-start>=seconds:stop='TIME_LIMIT';break
                if mem>c['worker_memory_bytes']:stop='MEMORY_LIMIT';break
                if size>c['output_bytes']:stop='OUTPUT_LIMIT';break
                sleep(.1)
            if stop and p.poll() is None:p.kill()
            code=p.wait(timeout=5)
        except BaseException:
            if p.poll() is None:p.kill();p.wait(timeout=5)
            raise
    return dict(exit_code=code,stop_reason=stop,seconds=monotonic()-start,sampled_peak_working_set_bytes=peak,budget_seconds=seconds)

def freeze():
    if OUT.exists():raise FileExistsError('one diagnosis registration; no overwrite/retry')
    cfg=read(PLAN);parent=ROOT/cfg['parent'];m=read(parent);verify(m['bindings'],m['external'])
    preflight=check();assert preflight['passed']
    paths=[PLAN,PROTO,parent,*sorted(Path(__file__).parent.glob('*.py'))]
    entry=dict(bindings={**m['bindings'],**{p.relative_to(ROOT).as_posix():sha(p) for p in paths}},external=m['external'],
        scope='archived 18 points only; no solver; old gate unchanged',settings=cfg)
    write_at(OUT,'entry.json',entry);write_at(OUT,'preflight.json',preflight)

def execute(stage):
    start=monotonic();cfg=read(PLAN);end=start+cfg['primary_seconds' if stage=='primary' else 'review_seconds']
    entry=read(OUT/'entry.json');verify(entry['bindings'],entry['external']);completed=[];stop=None
    if stage=='review':assert read(OUT/'primary_execution.json')['complete']
    for cell in cells():
        remaining=end-monotonic()
        if remaining<=0:stop='TOTAL_TIME_LIMIT';break
        argv=[sys.executable,'-m',__package__+'.'+('run' if stage=='primary' else 'review'),'--cell',cell]
        result=bounded(argv,stage+'_'+cell,min(cfg['cell_seconds'],remaining));write_at(OUT,'supervision/'+stage+'_'+cell+'.json',result)
        if result['exit_code'] or result['stop_reason']:stop=dict(cell=cell,**result);break
        completed.append(cell);print(stage,len(completed),cell,round(result['seconds'],3),flush=True)
    verify(entry['bindings'],entry['external'])
    write_at(OUT,stage+'_execution.json',dict(completed=completed,expected=18,complete=len(completed)==18,stop_reason=stop,seconds=monotonic()-start,retries=0,solver_calls=0))

def main():
    p=argparse.ArgumentParser();p.add_argument('mode',nargs='?',choices=['preflight','register','execute','review']);p.add_argument('--cell');a=p.parse_args()
    if a.cell:primary_cell(a.cell)
    elif a.mode=='preflight':print(check())
    elif a.mode=='register':freeze()
    else:execute('primary' if a.mode=='execute' else 'review')

if __name__=='__main__':main()
