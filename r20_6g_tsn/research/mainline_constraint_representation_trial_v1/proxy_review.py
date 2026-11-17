"""Independent full-proxy oracle; no execution mapper/Constructor/math functions."""
from fractions import Fraction as F
import numpy as np
import torch
from ..mainline_boundary_attribution.run import calculate as independent_objective
from ..mainline_constraint_representation_adapter_v1.review import own_map


def full_proxy(learner,b,meta,theta,delta,baseline,old_loss,u):
    active=[];witness=[];expected=[];high=[];risk=[];bad=[]
    for i,m in enumerate(meta):
        legal=[j for j,ok in enumerate(m['mask']) if ok];g={j:F(m['guidance'][j]) for j in legal}
        best=max(g.values());r={j:best-v for j,v in g.items()}
        if max(r.values())==min(r.values()):continue
        a=sorted(legal,key=lambda j:(-float(baseline[i,j]),m['deadlines'].get(m['actions'][j],10**30),m['actions'][j]))[0]
        safe=[j for j in legal if r[j]<=r[a]]
        q=sorted(safe,key=lambda j:(-float(baseline[i,j]),m['deadlines'].get(m['actions'][j],10**30),m['actions'][j]))[0]
        k=len(active);active.append(i);witness.extend((k,q,j) for j in legal if r[j]>r[a])
        risk.append([float(r.get(j,0)) for j in range(9)]);bad.append([float(r.get(j,0)>F(1,20)) for j in range(9)])
        if m['critical']:
            expected.append(k)
            if min(r.values())<=F(1,20)<max(r.values()):high.append(k)
    radius=float(torch.tensor(delta,dtype=torch.float64).norm())
    t=torch.tensor(np.asarray(theta,dtype=np.float64)+radius*np.asarray(u,dtype=np.float64),dtype=torch.float64)
    named={};offset=0
    for key,p in learner.policy.named_parameters():named[key]=t[offset:offset+p.numel()].reshape(p.shape);offset+=p.numel()
    assert offset==2305
    with torch.no_grad():
        logits=torch.func.functional_call(learner.policy,named,(b['dx'][active],b['dp'][active],b['dm'][active]))
        p=logits.softmax(-1);p0=torch.tensor(baseline[active],dtype=torch.float64).softmax(-1)
        rr=torch.tensor(risk,dtype=torch.float64);hh=torch.tensor(bad,dtype=torch.float64)
        e0=(p0*rr).sum(1);e=(p*rr).sum(1);h0=(p0*hh).sum(1);h=(p*hh).sum(1)
        loss=float(independent_objective(learner,b,learner.variant,learner.config,t)['total'])
    values=[float(logits[k,q]-logits[k,j]) for k,q,j in witness]
    values.extend(float(e0[k]-e[k]) for k in expected);values.extend(float(h0[k]-h[k]) for k in high)
    norm2=float(np.dot(u,u));values.extend((old_loss-loss,1-norm2,norm2-.0025))
    out=np.array(values,dtype=np.float64)
    if not np.isfinite(out).all():raise ValueError('independent full proxy nonfinite')
    return out


def verify_screen(screen,plan,archive,recomputed):
    full=archive['full_proxy'];x=archive['raw_final_x']
    if x.shape!=(2305,) or full.shape!=(plan['original_rows'],):raise ValueError('full screen scope')
    if full.dtype!=np.float64 or not np.isfinite(full).all() or full.tobytes()!=recomputed.tobytes():
        raise ValueError('independent full proxy not bitwise equal')
    if any(full[r['expected_row']]<0<=full[r['retained_high_row']] for r in plan['relations']):
        raise ValueError('independent implication violated')
    status='FULL_PROXY_PASS' if np.all(full>=0) else 'REJECT_FULL_PROXY'
    if status!=screen['full_proxy_status'] or (status=='FULL_PROXY_PASS')!=screen['proposal_branch_permission']:
        raise ValueError('independent proxy gate mismatch')
    return status
