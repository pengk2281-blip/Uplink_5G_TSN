"""Independent original-position autodiff, exact domains and stored targets."""
import math
from fractions import Fraction as F
from time import monotonic
from unittest.mock import patch
import numpy as np
import torch
from .common import *
from ..mainline_behavior_repair_trial_v1 import review as original
from ..mainline_behavior_repair_trial_v1.transaction import digest
from ..mainline_behavior_repair_trial_v1.review import scalar

original_setup=original.setup_review


def setup_review(cell,meta):
    # Independently retain the old complete layout check, then check its insertion.
    p=RUN/'setup'/f'{cell}.json';actual=read(p);legacy=dict(actual)
    legacy['witness']=actual['joint_correction']['original_witness_count']
    legacy['constraints']=actual['joint_correction']['original_proxy_rows']
    oldread=original.read
    with patch.object(original,'read',lambda path:legacy if path==p else oldread(path)):
        old=original_setup(cell,meta)
    assert actual['constraints']==legacy['constraints']+actual['target_constraints']
    assert actual['witness']==legacy['witness']+actual['target_constraints']
    return dict(**old,joint_row_insertion_verified=True)


def scalar_network(theta,inp):
    # An independently differentiated scalar expression, not analytic_jacobian.
    h=torch.tanh(inp@theta[:1728].reshape(32,54).T+theta[1728:1760])
    h=torch.tanh(h@theta[1760:2272].reshape(16,32).T+theta[2272:2288])
    return h@theta[2288:2304]+theta[2304]


def main(meta,end):
    ex=read(RUN/'execution.json');rows=[];maximum=0.;actionrows=0
    for cell in ex['attempted']:
        deadline(end);file=RUN/'selection'/f'{cell}.json'
        if not file.exists():
            assert cell not in ex['completed'];rows.append(dict(cell=cell,selection='NOT_COMPLETED'));continue
        r=read(file);p=read(RUN/'representation'/f'{cell}.json');record=p['joint_correction'];table=r['table']
        assert r['plan']==record and digest(record)==r['target_binding'] and digest(table)==r['table_hash']==record['selection']['table_hash']
        assert r['counts']['target_selection_derivative_passes']==1
        with np.load(original.BOUND/'bundles'/f'{cell}.npz',allow_pickle=False) as f:
            theta=f['theta_before'];delta=f['delta_predicted'];x=f['dx'];present=f['dp'];old=f['logits_before']
        radius=float(torch.from_numpy(delta).norm());vt=torch.from_numpy(theta.copy())
        # Pool over all present actions, including illegal-but-present ones.
        xt=torch.from_numpy(x);pt=torch.from_numpy(present)
        pool=(xt*pt[:,:,None]).sum(1)/pt.sum(1)[:,None]
        inputs=torch.cat((xt,pool[:,None,:].expand(-1,9,-1)),dim=2)
        errors=[]
        for i,m in enumerate(meta):
            legal=[j for j,ok in enumerate(m['mask']) if ok];g={j:F(m['guidance'][j]) for j in legal};best=max(g.values())
            def pick(domain):
                top=max(float(old[i,j]) for j in domain)
                return sorted((j for j in domain if float(old[i,j])==top),key=lambda j:(m['deadlines'].get(m['actions'][j],10**30),m['actions'][j]))[0]
            a=pick(legal)
            if g[a]<best:
                good=[j for j in legal if g[j]==best];bad=[j for j in legal if g[j]<best]
                errors.append(dict(i=i,q=pick(good),good=good,bad=bad,legal=legal))
        assert len(errors)==len(table)==record['selection']['candidate_errors']
        indices=[(e['i'],j) for e in errors for j in e['legal']]
        grads={};block=settings()['analytic_derivative_block_legal_actions']
        gradfn=torch.func.grad(scalar_network,argnums=0)
        for first in range(0,len(indices),block):
            deadline(end);part=indices[first:first+block]
            batch=torch.stack([inputs[i,j] for i,j in part])
            value=torch.func.vmap(gradfn,in_dims=(None,0))(vt,batch).detach().numpy()
            for (i,j),vector in zip(part,value):grads[i,j]=vector
            actionrows+=len(part)
        scores=[]
        for e,primary in zip(errors,table):
            i,q=e['i'],e['q'];assert (primary['global_index'],primary['q'],primary['bad'],primary['good'])==(i,q,e['bad'],e['good'])
            values=[]
            for j,pair in zip(e['bad'],primary['single_pair_bounds']):
                gap=F(float(old[i,q]))-F(float(old[i,j]));dn=float(np.linalg.norm(grads[i,q]-grads[i,j]))
                assert pair['action']==j and pair['gap']==str(gap)
                error=abs(dn-pair['derivative_norm']);maximum=max(maximum,error)
                assert np.isclose(dn,pair['derivative_norm'],rtol=1e-10,atol=2e-13)
                need=max(F(0),F(record['positive_margin'])-gap)
                score=0. if not need else math.inf if dn==0 else float(need)/(radius*dn)
                assert pair['infinite_linear_requirement']==math.isinf(score)
                if not math.isinf(score):assert np.isclose(score,pair['required_norm'],rtol=1e-10,atol=2e-13)
                values.append(score)
            score=max(values);scores.append((math.inf if primary['infinite_score'] else primary['score'],i))
            assert primary['infinite_score']==math.isinf(score)
            if not math.isinf(score):assert np.isclose(score,primary['score'],rtol=1e-10,atol=2e-13)
        chosen=min(scores,key=lambda a:(a[0],a[1])) if scores else None
        target=record['target'];assert (chosen is None)==(target is None)
        if target:assert chosen[1]==target['global_index']
        assert r['counts']['target_selection_analytic_actions']==len(indices)==record['selection']['analytic_actions']
        checked=None
        if (RUN/'proposals'/f'{cell}.npz').exists():
            with np.load(RUN/'proposals'/f'{cell}.npz',allow_pickle=False) as f:new=f['logits_after'];weights=f['weights_after']
            i=target['global_index'];m=meta[i];action,regret,_,_=scalar(new[i],weights[i],m)
            exact=[F(float(new[i,target['q']]))-F(float(new[i,j])) for j in target['bad']]
            assert regret==0 and min(exact)>=F(record['positive_margin'])
            proof=r['actual_stored_target_certificate'];assert proof['status']=='STORED_TARGET_PASS' and proof['global_index']==i
            assert proof['actual_action']==action and proof['actual_regret']=='0' and proof['exact_gaps']==list(map(str,exact))
            checked=dict(global_index=i,corrected=True,minimum_exact_gap=str(min(exact)))
        rows.append(dict(cell=cell,selection_verified=True,all_original_error_candidate_bounds=len(table),
                         analytic_actions_independently_differentiated=len(indices),stored_target=checked,
                         selected_target=target,solver_risk_J_all_columns_revalidated=False))
    write_at(RUN,'joint_review.json',dict(passed=True,cells=rows,maximum_derivative_norm_error=maximum,
                                        autodiff_action_rows=actionrows,parameter_columns=2305,
                                        source_original_position_only=True,new_solver_calls=0,nonlinear_joint_feasibility='UNKNOWN'))
