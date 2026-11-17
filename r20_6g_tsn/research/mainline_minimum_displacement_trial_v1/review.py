"""Reconstruct full endpoint constraints and unchanged actual certification."""
from time import monotonic
from unittest.mock import patch
from fractions import Fraction as F
import numpy as np,torch
from .common import *
from .domain import exact_domain,norm_rows
from ..mainline_safe_witness_trial_v1.base_review import arrays_for
from ..mainline_safe_witness_trial_v1.oracle import joint_proxy,joint_layout
from ..mainline_baseline_cache_trial_v1.oracle import signed_vector
from ..mainline_safe_witness_trial_v1 import candidate_review as independent
from ..mainline_behavior_contract_review_20261008.common import load_metadata
from ..mainline_behavior_repair_trial_v1.transaction import digest

def main():
    begin=monotonic();e=entry();end=begin+settings()['review_seconds'];torch.set_num_threads(1);meta,pairs=load_metadata();rows=[]
    for cell in read(OUT/'execution.json')['completed']:
        deadline(end);r=read(OUT/'cells'/f'{cell}.json');k=r['factor'];plan=read(OUT/'representation'/f'{cell}.json')
        with np.load(OUT/'proposals'/f'{cell}.npz',allow_pickle=False) as z:p={key:z[key].copy() for key in z.files}
        l,b,a,loss=arrays_for(cell);assert p['u'].tobytes()==(k*p['v']).tobytes()
        assert np.array_equal(p['stored_parameters'],a['theta_before']+plan['norm_reserve']['radius']*p['u'])
        original=joint_proxy(cell,l,b,meta,a['theta_before'],a['delta_predicted'],a['logits_before'],loss,p['u'],plan)
        independent_signed,_=signed_vector(original,joint_layout(cell,meta,a['logits_before'],plan),meta,a['logits_before'],p['logits_after'],lambda:deadline(end))
        original[-2:]=independent_signed[-2:]=norm_rows(p['v'],k)
        assert original.tobytes()==p['full_diagnostic'].tobytes()
        assert independent_signed.tobytes()==p['signed_diagnostic'].tobytes()
        exact=exact_domain(a['theta_before'],p['stored_parameters'],a['delta_predicted'],k);assert exact==r['exact_norm']
        # Independent exact comparison, separately written from Domain helper.
        actual=sum(((F(float(a))-F(float(b)))**2 for b,a in zip(a['theta_before'],p['stored_parameters'])),F())
        q=sum((F(float(d))**2 for d in a['delta_predicted']),F())
        assert (q/400<=actual<=q)==r['finite']['norm_safe'] and (q/400<=actual<=k*k*q)==exact['pass_diagnostic']
        assert r['original_live_hash_before']==r['original_live_hash_after']
        assert r['solver']['iterations']<=200 and r['solver']['objective_calls']<=1000
        assert r['counts']['parameter_evaluations']<=1000 and r['counts']['jacobian_evaluations']<=1000
        assert r['counts']['solver_calls']==1
        assert r['counts']['minimum_norm_solver_calls']==1 and r['counts']['restoration_solver_calls']==r['counts']['distance_solver_calls']==0
        assert len(r['solver']['stages'])==1 and r['solver']['stages'][0]['stage']=='minimum_norm'
        parent=read(PARENT/'cells'/f'{cell}.json')
        with np.load(PARENT/'proposals'/f'{cell}.npz',allow_pickle=False) as z:
            pv=z['v'].copy();pt=z['stored_parameters'].copy()
        with np.load(OUT/'basis'/f'{cell}.npz',allow_pickle=False) as z:assert np.array_equal(z['seed'],pv)
        assert np.array_equal(a['theta_before']+plan['norm_reserve']['radius']*k*pv,pt)
        assert r['parent_exact_squared']==parent['exact_norm']['actual_squared']
        assert r['exact_smaller_than_parent']==(actual<F(r['parent_exact_squared']))
        assert r['solver']['normalized_final_objective']==.5*float(np.dot(p['v'],p['v']))
        assert r['global_minimum_certified'] is False
        assert all(r['counts'][x]==0 for x in ['research_live_commits','optimizer_step_calls','Learner_update_calls','checkpoint_saves'])
        with patch.object(independent,'OUT',OUT):cert=independent.candidate_review(cell,meta,pairs,r,end)
        reduced=bool(r['all_other_original_protections_pass'] and exact['pass_diagnostic'] and np.all(original>=0) and
            np.all(independent_signed>=0) and actual<F(r['parent_exact_squared']))
        assert reduced==r['new_lower_displacement_witness']
        assert r['best_certified_norm_ratio']==(exact['norm_ratio'] if reduced else parent['exact_norm']['norm_ratio'])
        rows.append(dict(cell=cell,full_proxy_and_signed_bitwise=True,exact_original_and_shadow_norm=True,certificate=cert,
            exact_displacement_comparison_verified=True,initializer_bitwise_verified=True,new_lower_witness=reduced,
            new_solver_calls=0,new_parameter_positions=0,new_J_calls=0))
    verify(e['bindings'],e['external'])
    write_at(OUT,'review.json',dict(passed=True,cells=rows,completed=len(rows),seconds=monotonic()-begin,
        new_solver_calls=0,new_parameter_positions=0,new_J_calls=0,original_acceptance_changed=False))
    print(dict(review_passed=True,completed=len(rows)),flush=True)

if __name__=='__main__':main()
