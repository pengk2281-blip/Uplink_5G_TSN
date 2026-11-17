"""Inherited independent safety arithmetic plus two-stage archive reconstruction."""
from time import monotonic
from unittest.mock import patch
import hashlib,json
import numpy as np
from fractions import Fraction as F
from .common import *
from . import base_review,selection_review
from ..mainline_full_coverage_trial_v1 import review as full
from ..mainline_full_coverage_trial_v1 import diagnostic_review
from ..mainline_behavior_repair_trial_v1.transaction import digest
from ..mainline_baseline_cache_trial_v1.oracle import signed_vector,deployed
from .oracle import joint_proxy,joint_layout


def reconstruction(meta,end):
    ex=read(RUN/'execution.json');answers=[]
    for cell in ex['attempted']:
        deadline(end)
        if cell not in ex['completed']:
            answers.append(dict(cell=cell,stopped=True,final_candidate_not_certified=True));continue
        r=read(RUN/'restoration'/f'{cell}.json');cfg=settings();plan=read(RUN/'representation'/f'{cell}.json')
        with np.load(RUN/'restoration_basis'/f'{cell}.npz',allow_pickle=False) as z:
            seed=z['u'];cc=z['c'];J=z['J'];sigma=z['sigma']
        assert J.shape==(plan['represented_rows'],2305)
        independent_sigma=np.array([max(float(np.sqrt(sum(float(v)*float(v) for v in row))),abs(float(c)),plan['interior_guard']['guard']) for row,c in zip(J,cc)])
        assert np.allclose(sigma,independent_sigma,rtol=3e-14,atol=1e-20) and (sigma>0).all()
        assert digest(sigma)==r['sigma_hash'] and digest(seed)==r['initial_point_hash'] and digest(J)==r['initial_J_hash']
        learner,b,arrays,loss=base_review.arrays_for(cell)
        radius=float(__import__('torch').from_numpy(arrays['delta_predicted'].copy()).norm())
        start=arrays['delta_predicted']/radius
        expected=start*(np.sqrt(1-2*plan['interior_guard']['guard'])/np.linalg.norm(start))
        assert np.array_equal(expected,seed) and .0025<float(np.dot(seed,seed))<1-plan['interior_guard']['guard']
        raw=joint_proxy(cell,learner,b,meta,arrays['theta_before'],arrays['delta_predicted'],arrays['logits_before'],loss,seed)
        _,logits,_=deployed(learner,b,arrays['theta_before'],arrays['delta_predicted'],seed)
        sv,_=signed_vector(raw,joint_layout(cell,meta,arrays['logits_before']),meta,arrays['logits_before'],logits)
        wanted=sv[np.array(plan['retained_row_ids'])].copy();ids=plan['interior_guard']['represented_ids']
        wanted[ids]=np.nextafter(wanted[ids]-plan['interior_guard']['guard'],-np.inf)
        assert wanted.tobytes()==cc.tobytes()
        counts=read(RUN/'cells'/f'{cell}.json')['counts'];stages=r['stages']
        assert [v['stage'] for v in stages] in [['restoration'],['restoration','distance']]
        assert sum(v['iterations'] for v in stages)==r['total_iterations']<=200
        assert counts['restoration_solver_calls']==1 and counts['distance_solver_calls']==len(stages)-1
        assert counts['parameter_evaluations']<=1000 and counts['jacobian_evaluations']<=1000
        assert counts['restoration_objective_calls']+counts['distance_objective_calls']<=1000
        if len(stages)==2:assert stages[0]['permission'] and stages[0]['slack']<=cfg['ftol']
        native=[json.loads(x) for x in (RUN/'telemetry'/f'{cell}.jsonl').read_bytes().splitlines()]
        from ..mainline_baseline_cache_trial_v1.oracle import layout
        lay=layout(meta,arrays['logits_before']);domains=[]
        for i in lay['active']:
            m=meta[i];legal=[j for j,ok in enumerate(m['mask']) if ok]
            a=min(legal,key=lambda j:(-float(arrays['logits_before'][i,j]),m['deadlines'].get(m['actions'][j],10**30),m['actions'][j]))
            domains.append(tuple(j for j in legal if F(m['guidance'][j])>=F(m['guidance'][a])))
        envelope=plan['safe_witness_envelope']
        assert digest(tuple(domains))==envelope['domain_hash']
        assert envelope['original_action_rows']==len(lay['witness']) and envelope['all_original_stored_gates_retained']
        assert not plan['native_backend']['mathematical_callbacks_unchanged']
        extra=[v for v in native if v['kind']=='exit' and v['stage']=='safe_witness_derivatives']
        assert all(v['error'] is None for v in extra)
        assert len(extra)==counts['safe_witness_derivative_passes']
        entered={v['id']:v for v in native if v['kind']=='enter' and v['stage']=='safe_witness_derivatives'}
        assert sum(entered[v['id']]['details']['actions'] for v in extra)==counts['safe_witness_analytic_actions']
        byseq={v['sequence']:v for v in native};positions=[]
        for path in sorted((RUN/'accepted_positions'/cell).glob('*.json')):
            pos=read(path);i=pos['index'];event=byseq[pos['event_sequence']]
            assert event['kind']=='exit' and event['stage']=='slsqp_backend' and event['error'] is None
            assert event['after']['mode_after']==pos['mode'] in (-1,0)
            assert event['after']['major_iteration_after']==pos['major_iteration']
            with np.load(RUN/'accepted_arrays'/cell/f'position{i:03d}.npz',allow_pickle=False) as z:u=z['u'];v=z['represented']
            assert hashlib.sha256(u.tobytes()).hexdigest()==pos['point_hash'] and digest(v)==pos['represented_hash']
            assert float(v.min())==pos['minimum'] and int((v<0).sum())==pos['negative']
            assert pos['new_forward_or_J_evaluations']==0
            positions.append(dict(index=i,stage=pos['restoration_stage'],major=pos['major_iteration'],minimum=pos['minimum'],
                norm2=pos['norm2'],negative=pos['negative'],slack=pos['slack']))
        assert [v['index'] for v in positions]==list(range(1,len(positions)+1)) and len(positions)==counts['accepted_position_records']
        answers.append(dict(cell=cell,initial_full_signed_values_bitwise=True,scale_reconstructed=True,
            safe_domain_independently_verified=True,extra_derivative_cost_event_verified=True,
            action_sufficient_condition_replaced=True,actual_stored_safety_gates_unchanged=True,
            initial_J_all_columns_independently_revalidated=False,shared_budget_verified=True,stages=stages,
            accepted_positions=positions,new_solver_calls=0))
    write_at(RUN,'restoration_review.json',dict(passed=True,cells=answers,new_solver_calls=0))


def main():
    end=monotonic()+settings()['review_seconds'];e=entry();base_review.main()
    meta,_=base_review.original.load_metadata();selection_review.main(meta,end)
    with patch.object(full,'RUN',RUN):
        for name,fn in [('guard_review',full.guard_review),('marshal_review',full.marshal_review),('exp_review',full.exp_review),('cache_review',full.cache_review)]:
            write_at(RUN,name+'.json',dict(passed=True,cells=fn(end),new_solver_calls=0))
    with patch.object(diagnostic_review,'RUN',RUN),patch.object(diagnostic_review,'settings',settings):diagnostic_review.review_diagnostics(end)
    from .norm_review import main as norm_review
    norm_review(end);reconstruction(meta,end)
    verify(e['bindings'],e['external']);print(dict(independent_restoration_review_passed=True),flush=True)


if __name__=='__main__':main()
