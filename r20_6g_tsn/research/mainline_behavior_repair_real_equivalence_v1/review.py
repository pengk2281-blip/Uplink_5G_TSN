"""All original rows independently rebuilt using per-action automatic differentiation."""
from fractions import Fraction as F
import gzip
import hashlib
import json
from time import monotonic
from unittest.mock import patch
import numpy as np
import torch
from torch.nn import functional as nnf
from rl_training.stage8c4n_learning import Learner
from ..mainline_boundary_attribution.run import calculate
from ..mainline_behavior_repair_trial_v1 import constructor as forbidden_module
from ..mainline_behavior_repair_trial_v1.transaction import snapshot
from .common import *


def logits(l,parameters,x,present,mask):
    named={};offset=0
    for name,v in l.policy.named_parameters():named[name]=parameters[offset:offset+v.numel()].view_as(v);offset+=v.numel()
    return torch.func.functional_call(l.policy,named,(x,present,mask))


def single_score(t,x):
    # Independent autodiff graph of the frozen original 54->32->16->1 network.
    h1=torch.tanh(nnf.linear(x,t[:1728].reshape(32,54),t[1728:1760]))
    h2=torch.tanh(nnf.linear(h1,t[1760:2272].reshape(16,32),t[2272:2288]))
    return nnf.linear(h2,t[2288:2304].reshape(1,16),t[2304:2305]).squeeze()


def main():
    begin=monotonic();cfg=read(CONFIG);end=begin+cfg['review_seconds'];torch.set_num_threads(1)
    entry=read(OUT/'entry.json');verify(entry['bindings'],entry['external']);phase('independent_preparation')
    execution=read(OUT/'execution.json');assert execution['passed']
    execution_hash=sha(OUT/'execution.json')
    with gzip.open(ROOT/cfg['metadata'],'rt',encoding='utf-8') as f:meta=[json.loads(line) for line in f]
    with np.load(ROOT/cfg['bundle'],allow_pickle=False) as z:a={k:z[k] for k in z.files}
    l=Learner.load(ROOT/cfg['checkpoint']);before=snapshot(l).fingerprint()
    def blocked(*args,**kwargs):raise AssertionError('Independent review cannot optimize or update')
    l.update=l.opt.step=l.vopt.step=blocked
    theta=torch.cat([p.detach().flatten() for p in l.policy.parameters()]);assert np.array_equal(theta.numpy(),a['theta_before'])
    stored_delta=np.load(OUT/'arrays/original_Adam_input.npy',allow_pickle=False)
    assert array_hash(stored_delta)==execution['original_Adam_input_hash']
    assert np.allclose(stored_delta,a['delta_predicted'],atol=1e-10,rtol=1e-8)
    delta=torch.tensor(stored_delta);radius=float(delta.norm());u=delta.numpy()/radius
    assert array_hash(u)==execution['methods']['dense']['point_hash']
    t=theta+radius*torch.tensor(u,dtype=torch.float64)
    active=[];witness=[];expected=[];high=[];reg=[];bad=[];layout=[]
    for i,m in enumerate(meta):
        if i%64==0:deadline(end)
        n=len(m['features']);assert a['dx'][i,:n].tolist()==m['features'] and not a['dx'][i,n:].any()
        assert a['dm'][i,:n].tolist()==m['mask'] and not a['dm'][i,n:].any()
        assert a['dp'][i,:n].all() and not a['dp'][i,n:].any()
        assert a['dt'][i]==m['target'] and a['dw'][i]==m['weight']
        d={k:m[k] for k in ('features','mask','target','weight')}
        assert hashlib.sha256(json.dumps(d,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()).hexdigest()==m['input_hash']
        legal=[j for j,ok in enumerate(m['mask']) if ok];g={j:F(m['guidance'][j]) for j in legal};best=max(g.values())
        for j in range(len(m['actions'])):
            exact=sum((F(v['Z'])*F(x)- (F(v['Y'])*F(y)/v['period']**2 if v['Y'] is not None else 0)
                       for v,x,y in zip(m['exact_debt'],m['delta_X'][j],m['delta_U'][j])),F())
            assert exact==F(m['guidance'][j])
        if min(g.values())==best:continue
        top=max(a['logits_before'][i,j] for j in legal)
        winner=sorted([j for j in legal if a['logits_before'][i,j]==top],key=lambda j:(m['deadlines'].get(m['actions'][j],10**30),m['actions'][j]))[0]
        safe=[j for j in legal if g[j]>=g[winner]]
        q=sorted(safe,key=lambda j:(-a['logits_before'][i,j],m['deadlines'].get(m['actions'][j],10**30),m['actions'][j]))[0]
        k=len(active);active.append(i)
        for j in legal:
            if g[j]<g[winner]:witness.append((k,q,j))
        reg.append([float(best-g[j]) if j in legal else 0. for j in range(9)])
        bad.append([float(best-g[j]>F(1,20)) if j in legal else 0. for j in range(9)])
        if m['critical']:
            expected.append(k)
            if max(best-g[j] for j in legal)>F(1,20):high.append(k)
    active=np.asarray(active,dtype=np.int64);x=torch.tensor(a['dx'][active]);present=torch.tensor(a['dp'][active]);mask=torch.tensor(a['dm'][active])
    r=torch.tensor(reg,dtype=torch.float64);h=torch.tensor(bad,dtype=torch.float64)
    phase('independent_values')
    with torch.no_grad():
        z=logits(l,t,x,present,mask);p=z.softmax(-1)
        e=(p*r).sum(1);hp=(p*h).sum(1)
        pold=torch.tensor(a['logits_before'][active]).softmax(-1);e0=(pold*r).sum(1);h0=(pold*h).sum(1)
    b={k:torch.from_numpy(a[k].copy()) for k in ('dx','dp','dm','dt','dw','x','p','mask','t','w','idx','ids','adv','action','oldlogp')}
    b['lam']=l.config['guide_schedule']['start']
    base_loss=float(calculate(l,b,'B4',l.config,theta)['total'].detach())
    tt=t.detach().requires_grad_(True);newloss=calculate(l,b,'B4',l.config,tt)['total']
    policy_gradient=torch.autograd.grad(newloss,tt)[0].detach().numpy()
    val=[float(z[k,q]-z[k,j]) for k,q,j in witness]
    val.extend(float(e0[k]-e[k]) for k in expected);val.extend(float(h0[k]-hp[k]) for k in high)
    norm2=float(np.dot(u,u));val.extend((base_loss-float(newloss.detach()),1-norm2,norm2-.0025))
    phase('independent_jacobian')
    # Original present aggregation; no mask substitution in the context.
    pool=(x*present.unsqueeze(-1)).sum(1)/present.sum(1).unsqueeze(-1)
    inputs=torch.cat([x,pool[:,None,:].expand(-1,9,-1)],dim=-1)
    legal=torch.nonzero(mask);jac=np.zeros((len(active),9,2305),dtype=np.float64)
    derivative=torch.func.vmap(torch.func.jacrev(single_score,argnums=0),in_dims=(None,0))
    block_calls=0
    with patch.object(forbidden_module,'minimize',side_effect=blocked) as solver:
        for start in range(0,len(legal),128):
            deadline(end);ids=legal[start:start+128]
            j=derivative(t,inputs[ids[:,0],ids[:,1]]).detach().numpy()
            jac[ids[:,0].numpy(),ids[:,1].numpy()]=j;block_calls+=1
        assert solver.call_count==0
    reference=np.empty((4825,2305),dtype=np.float64);pos=0
    def state_row(label,k,**kwargs):
        m=meta[int(active[k])]
        return dict(row_index=pos,kind=label,global_index=int(active[k]),config=m['config'],record_index=m['record_index'],input_hash=m['input_hash'],**kwargs)
    for k,q,j in witness:
        reference[pos]=radius*(jac[k,q]-jac[k,j]);layout.append(state_row('witness',k,safe_action=meta[int(active[k])]['actions'][q],other_action=meta[int(active[k])]['actions'][j]));pos+=1
    pn=p.numpy();rr=r.numpy();hh=h.numpy()
    for k in expected:reference[pos]=-radius*((pn[k]*(rr[k]-float(e[k])))[:,None]*jac[k]).sum(0);layout.append(state_row('expected',k));pos+=1
    for k in high:reference[pos]=-radius*((pn[k]*(hh[k]-float(hp[k])))[:,None]*jac[k]).sum(0);layout.append(state_row('high',k));pos+=1
    reference[pos]=-radius*policy_gradient;reference[pos+1]=-2*u;reference[pos+2]=2*u
    layout.extend(dict(row_index=pos+i,kind=kind) for i,kind in enumerate(('original_policy_loss','radius_upper','radius_lower')))
    assert pos+3==4825 and len(legal)==4867
    with gzip.open(OUT/'constraint_layout.jsonl.gz','rt',encoding='utf-8') as f:original_layout=[json.loads(line) for line in f]
    assert layout==original_layout
    stats={}
    saved=[]
    for name in ('dense','stream'):
        values=np.load(OUT/'arrays'/f'{name}_values.npy',mmap_mode='r',allow_pickle=False)
        matrix=np.load(OUT/'arrays'/f'{name}_jacobian.npy',mmap_mode='r',allow_pickle=False)
        assert matrix.shape==(4825,2305) and values.shape==(4825,)
        assert np.allclose(values,val,atol=cfg['independent_autograd_atol'],rtol=cfg['independent_autograd_rtol'])
        assert np.allclose(matrix,reference,atol=cfg['independent_autograd_atol'],rtol=cfg['independent_autograd_rtol'])
        assert array_hash(matrix)==execution['methods'][name]['jacobian_hash']
        assert array_hash(values)==execution['methods'][name]['value_hash']
        stats[name]=dict(max_value_absolute_error=float(np.max(np.abs(values-val))),
                        max_Jacobian_absolute_error=float(np.max(np.abs(matrix-reference))))
        saved.append((values,matrix))
    assert saved[0][0].tobytes()==saved[1][0].tobytes() and saved[0][1].tobytes()==saved[1][1].tobytes()
    assert snapshot(l).fingerprint()==before and execution_hash==sha(OUT/'execution.json')
    verify(entry['bindings'],entry['external']);deadline(end)
    write('review.json',dict(passed=True,independent_constraint_layout=True,full_rows=4825,full_columns=2305,
          input_rows_verified=7680,active_rows=len(active),autograd_legal_action_rows=len(legal),autograd_blocks=block_calls,
          independent_per_action_autograd_graph=True,shared_Torch_kernels_disclosed=True,method_comparisons=stats,
          full_dense_stream_saved_bytes_equal=True,Learner_snapshot_unchanged=True,
          execution_report_hash=execution_hash,solver_calls=0,policy_updates=0,environment_replays=0,teacher_queries=0,
          fixed_original_points=1,seconds=monotonic()-begin))
    phase('review_complete');print(dict(review_passed=True,comparisons=stats,seconds=monotonic()-begin),flush=True)


if __name__=='__main__':
    try:main()
    except BaseException as ex:
        write('review_failure.json',dict(passed=False,type=type(ex).__name__,error=str(ex),scientific_solver_trial_started=False));raise
