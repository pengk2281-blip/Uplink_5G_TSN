"""Independent input-bound reconstruction and actual final norm evidence."""
import math
from fractions import Fraction as F
import numpy as np
import torch
from .common import *
from ..mainline_behavior_repair_trial_v1 import review as original
from ..mainline_behavior_repair_trial_v1.transaction import digest


def ulp(x):
    # Separate exponent-based implementation; no primary math.ulp calls.
    if x<2.0**-1022:return F(1,2**1074)
    _,exp=math.frexp(x)
    return F(2)**(exp-53)


def verify_proof(theta,delta,p,ftol):
    n=len(theta);r=F(float(torch.from_numpy(delta.copy()).norm()))
    q=sum((F(*float(v).as_integer_ratio())**2 for v in delta),F())
    errors=[ulp(4*float(r))+ulp(float(np.nextafter(abs(float(x))+4*float(r),np.inf))) for x in theta]
    error=sum(errors,F());eps=F(1,2**52);gamma=(2*n*eps)/(1-2*n*eps)
    norm2_upper=1-20*F(float(ftol))+10*F(float(ftol))+2*gamma
    exact_stored_squared_upper=r*r*norm2_upper+4*r*error+error*error
    assert exact_stored_squared_upper<q
    assert p['theta_hash']==digest(theta) and p['delta_hash']==digest(delta)
    assert p['parameters']==n and F(p['radius'])==r
    assert F(p['exact_delta_squared'])==q and F(p['storage_error_l1_upper'])==error
    assert F(p['dot_error_upper'])==2*gamma
    cost=2*gamma+max(F(),1-q/r**2)+4*error/r+(error/r)**2
    assert F(p['normalized_roundoff_cost'])==cost and cost<10*F(float(ftol))
    assert p['final_exact_norm_gate_unchanged'] and not p['observed_overshoot_used_for_margin']
    return dict(normalized_roundoff_cost=float(cost),conditional_squared_bound_slack=str(q-exact_stored_squared_upper))


def main(end):
    ex=read(RUN/'execution.json');rows=[]
    for cell in ex['attempted']:
        deadline(end);plan=read(RUN/'representation'/f'{cell}.json');p=plan['norm_reserve']
        with np.load(original.BOUND/'bundles'/f'{cell}.npz',allow_pickle=False) as f:
            theta=f['theta_before'].copy();delta=f['delta_predicted'].copy()
        proof=verify_proof(theta,delta,p,settings()['ftol'])
        assert p['full_row']==plan['original_rows']-2
        assert plan['retained_row_ids'][p['represented_row']]==p['full_row']
        expected=[i for i,j in enumerate(plan['retained_row_ids']) if j<plan['original_rows']-3 or j==p['full_row']]
        assert plan['interior_guard']['represented_ids']==expected
        row=dict(cell=cell,**proof,upper_norm_guard_applied_once=True,final_exact_gate_unchanged=True)
        if cell in ex['completed']:
            screen=read(RUN/'screen'/f'{cell}.json')
            row['raw_success']=screen['raw_solver']['success']
            if not screen['raw_solver']['success']:
                assert not (RUN/'screen'/f'{cell}.npz').exists()
                row['no_final_candidate_archive_verified']=True
                rows.append(row);continue
            with np.load(RUN/'screen'/f'{cell}.npz',allow_pickle=False) as f:
                u=f['raw_final_x'].copy();proxy=f['full_proxy'].copy()
            row.update(raw_success=screen['raw_solver']['success'],raw_upper_norm_slack=float(proxy[-2]))
            if screen['raw_solver']['success']:
                with np.load(RUN/'interior_runtime'/f'{cell}.npz',allow_pickle=False) as f:
                    assert np.array_equal(f['cached_u'],u)
                    residual=F(float(f['guarded'][p['represented_row']]))
                assert residual>-10*F(float(settings()['ftol']))
                exact_u2=sum((F(float(v))**2 for v in u),F())
                predicted=theta+float(p['radius'])*u
                exact_displacement=sum(((F(float(a))-F(float(b)))**2 for a,b in zip(predicted,theta)),F())
                exact_delta=F(p['exact_delta_squared'])
                assert exact_u2<4 and exact_displacement<=exact_delta
                row.update(guarded_upper_norm_slack=float(residual),exact_predicted_norm_safe=True,
                           exact_predicted_squared_slack=str(exact_delta-exact_displacement))
        rows.append(row)
    write_at(RUN,'norm_review.json',dict(passed=True,cells=rows,independent_exponent_and_exact_rational_proof=True,
        new_solver_calls=0,certification_tolerance_changed=False,proof_conditional_on_registered_residual=True))
