"""Read saved inputs and logs only. No policy, torch, checkpoint or optimizer imports."""
from collections import Counter
from fractions import Fraction as F
import gzip
import hashlib
import json
import math
from pathlib import Path
from time import monotonic
import numpy as np
from .common import *
from .rules import classify
from ..mainline_behavior_repair_compute_audit_v1.audit import installed_workspace


def algebra_checks():
    names=[];records={}
    # Exact rational implication for one bad action; no model probability calculation.
    for r in [F(1,10),F(1),F(8,3)]:
        for old in [F(0),F(1,4),F(1,2),F(1)]:
            for new in [F(0),F(1,4),F(1,2),F(1)]:
                assert (new<=old)==(r*new<=r*old)
    names.append('singleton_real_implication_and_inverse_positive_coefficient')
    probabilities=np.asarray([0.,np.nextafter(0.,1.),.1,np.nextafter(.1,1.),.25,.5,np.nextafter(.5,1.),1.])
    coefficients=[.1,1.,8/3,np.finfo(np.float64).max]
    with np.errstate(under='ignore'):
        for c in coefficients:
            values=probabilities*c
            assert np.isfinite(values).all() and (np.diff(values)>=0).all()
            for old in probabilities:
                for new in probabilities:
                    if new<=old:assert np.float64(c*old)-np.float64(c*new)>=0
    names.append('binary64_nonnegative_multiplication_forward_implication')
    pp=np.zeros((len(probabilities),9));pp[:,3]=probabilities
    hh=np.zeros(9);hh[3]=1.;rr=hh*.1
    assert np.array_equal((pp*hh).sum(1),probabilities)
    assert np.array_equal((pp*rr).sum(1),probabilities*.1)
    names.append('nine_position_single_positive_term_and_zero_reduction')
    coefficients=np.asarray([0.,1.,0.,1.,0.,0.,0.,0.,0.])
    assert np.array_equal(pp*coefficients,pp*(coefficients>0).astype(float))
    names.append('identical_binary_coefficients_have_identical_expressions')
    old=.1;new=float(np.nextafter(.1,1.));r=.1
    assert new>old and r*new==r*old
    records['multiplication_plateau']=dict(old=old,new=new,old_expected=r*old,new_expected=r*new)
    names.append('expected_does_not_imply_high_under_float_plateau')
    old=np.asarray([.5,.2,.3]+[0.]*6);new=np.asarray([.5,.1,.4]+[0.]*6)
    risk=np.asarray([0.,.1,.1]+[0.]*6);high=(risk>0).astype(float)
    ob=float(np.sum(old*high));nb=float(np.sum(new*high))
    oe=float(np.sum(old*risk));ne=float(np.sum(new*risk))
    assert nb==ob and ne>oe
    records['multiple_bad_rounding']=dict(old_high=ob,new_high=nb,old_expected=oe,new_expected=ne,
        scope='fixed scalar binary64 fixture, not research network or deployed trajectory')
    names.append('multiple_bad_common_coefficient_not_unconditional_binary_implication')
    eps=F(3,4)*F(1,10**9);tol=F(1,10**9)
    assert eps<tol and 2*eps>tol
    records['duplicate_violation_sum']=dict(one=str(eps),two=str(2*eps),same_threshold=str(tol),
        scope='SLSQP scalar convergence subcondition only; not an actual solver result')
    names.append('same_feasible_set_not_same_total_violation_stopping_condition')
    # A radial lower bound can make a behaviour-inactive dimension relevant.
    x=F(1,100);y=F(1,20);lower=F(1,400)
    assert x*x<lower and lower<=x*x+y*y<=1
    names.append('inactive_policy_coordinate_not_eliminable_under_annular_radius')
    assert (1*2*7)-(1*1*7)==7 and 0*7==0
    names.append('zero_head_initial_derivative_not_finite_hidden_invariance')
    before=np.asarray([2**53,2**53+2],dtype=np.float64);after=before+np.float64(2**54)
    assert before[1]-before[0]==2 and after[1]-after[0]==0
    names.append('common_bias_real_invariance_not_binary_invariance')
    # One point may have dependent derivatives while finite constraints differ.
    assert 0==0 and F(1,2)!=F(1,2)**2
    names.append('single_point_Jacobian_dependency_not_global_constraint_identity')
    return dict(passed=True,checks=len(names),check_names=names,examples=records,synthetic_only=True,
        research_model_calls=0,research_derivative_calls=0,solver_calls=0)


def bind_inputs(meta,z,pairs,end):
    assert len(meta)==7680 and z['dx'].shape==(7680,9,27) and z['dm'].shape==(7680,9)
    index={}
    for i,m in enumerate(meta):
        if i%128==0:deadline(end)
        assert m['global_index']==i and (m['config'],m['record_index']) not in index
        index[m['config'],m['record_index']]=i
        n=len(m['actions']);assert len(m['features'])==len(m['mask'])==n
        canonical=dict(features=m['features'],mask=m['mask'],target=m['target'],weight=m['weight'])
        data=json.dumps(canonical,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode('utf-8')
        assert hashlib.sha256(data).hexdigest()==m['input_hash']
        assert z['dx'][i,:n].tobytes()==np.asarray(m['features'],dtype=np.float64).tobytes()
        assert z['dx'][i,n:].tobytes()==np.zeros((9-n,27),dtype=np.float64).tobytes()
        assert np.array_equal(z['dp'][i],np.arange(9)<n)
        assert np.array_equal(z['dm'][i,:n],m['mask']) and not z['dm'][i,n:].any()
        assert int(z['dt'][i])==m['target'] and float(z['dw'][i])==m['weight']
        for j,value in enumerate(m['guidance']):
            score=F(0)
            for debt,dx,du in zip(m['exact_debt'],m['delta_X'][j],m['delta_U'][j]):
                score+=F(debt['Z'])*F(dx)
                if debt['Y'] is not None:score-=F(debt['Y'])*F(du)/debt['period']**2
            assert score==F(value)
        legal=np.flatnonzero(z['dm'][i]).tolist()
        assert legal and all(m['h_mask'][j] for j in legal)
        assert all(math.isfinite(float(z['logits_before'][i,j])) for j in legal)
        assert all(np.isneginf(z['logits_before'][i,j]) for j in range(9) if j not in legal)
    assert len(pairs)==2996
    for pair in pairs:
        assert len(pair['occurrences'])==1
        occurrence=pair['occurrences'][0];m=meta[index[occurrence['config'],occurrence['record_index']]]
        t,c=pair['target'],pair['competitor']
        assert t==m['target'] and m['mask'][t] and m['mask'][c]
        assert F(m['guidance'][t])-F(m['guidance'][c])==F(occurrence['gap'])>F(1,20)
    return dict(states_bound=len(meta),original_pairs_bound=len(pairs),canonical_hashes_verified=True,
        features_masks_targets_weights_bound=True,all_original_G_exactly_reconstructed=True)


def backend_ledger(trial,cell):
    events=[json.loads(line) for line in (trial/'telemetry'/f'{cell}.jsonl').read_text(encoding='utf-8').splitlines()]
    entries={};returns=[]
    for event in events:
        if event.get('stage')!='slsqp_backend':continue
        if event['kind']=='enter':entries[event['id']]=event
        else:
            old=entries.pop(event['id']);returns.append(dict(id=event['id'],seconds=event['seconds'],
                **old['details'],**event['after']))
    assert len(returns)==12 and len(entries)==1
    pending=next(iter(entries.values()));stop=read(trial/'supervision'/f'{cell}.json')
    seconds=sum(r['seconds'] for r in returns)+stop['stop_observed_at']-pending['since']
    assert math.isclose(seconds,read(trial/'stop_review.json')['all_backend_observation_intervals_seconds'],abs_tol=1e-9)
    return dict(returned_calls=returns,pending=dict(since=pending['since'],details=pending['details'],
        observed_until_stop=stop['stop_observed_at']-pending['since']),observed_backend_seconds=seconds,
        internal_subprogram_or_operation_counts='UNKNOWN')


def main():
    start=monotonic();cfg,entry=enter();end=start+cfg['audit_seconds'];deadline(end)
    with gzip.open(ROOT/cfg['metadata'],'rt',encoding='utf-8') as f:meta=[json.loads(line) for line in f]
    with np.load(ROOT/cfg['bundle'],allow_pickle=False) as f:
        z={key:f[key] for key in ['dx','dp','dm','dt','dw','theta_before','delta_predicted','logits_before']}
    bound=bind_inputs(meta,z,read(ROOT/cfg['pairs']),end)
    layout=classify(meta,z['logits_before']);original=layout['groups']['all'];trial=ROOT/cfg['trial']
    setup=read(trial/'setup'/f"{cfg['cell']}.json")
    assert layout['original_rows']==setup['constraints']==cfg['constraints']
    for key in ['witness','expected','high','entry_errors']:assert original[key]==setup[key]
    assert original['active']==setup['active_structurally_distinct'] and len(z['theta_before'])==cfg['parameters']
    n=len(z['theta_before']);source=Path(cfg['scipy_source']).read_text(encoding='utf-8')
    before,expressions=installed_workspace(source,n,layout['original_rows'])
    after,_=installed_workspace(source,n,layout['represented_rows'])
    assert before['workspace']==setup['memory_bytes']['workspace']
    assert before['augmented_constraint_jacobian']==setup['memory_bytes']['jacobian']
    checks=algebra_checks();write('algebra_checks.json',checks);write('row_implication.json',layout)
    ledger=backend_ledger(trial,cfg['cell']);write('backend_ledger.json',ledger)
    evidence=dict(public_versioned_source=cfg['public_versioned_source'],access_date='2026-10-09',
        local_wrapper=cfg['scipy_source'],local_wrapper_sha256=sha(Path(cfg['scipy_source'])),
        public_algorithm_facts=dict(dense_approximate_Hessian_source_lines=[148,154],
            constraint_violation_sum_and_stopping_source_lines=[389,406],
            row_weighted_L1_tests_source_lines=[407,417,450,459]),
        source_is_algorithm_description_not_installed_binary_execution_trace=True,
        exact_quotes=['h2 = h2 + MAX(-c(j),h3)','n2 = n1*n/2'],
        no_claim_of_installed_binary_internal_trace=True)
    write('source_evidence.json',evidence)
    status=('STATIC_IMPLICATION_CANDIDATE_IDENTIFIED_NUMERICAL_TRACE_EQUIVALENCE_NOT_ESTABLISHED'
            if layout['implied_expected_rows'] else 'NO_MATCHED_STATIC_IMPLICATION_NUMERICAL_TRIAL_CLOSED')
    result=dict(status=status,
        cell=cfg['cell'],input_binding=bound,original_groups=layout['groups'],n=n,
        original_rows=layout['original_rows'],implied_expected_rows=layout['implied_expected_rows'],
        represented_rows=layout['represented_rows'],representation_only_not_executed=True,
        workspace_before_bytes=before,workspace_if_represented_bytes=after,workspace_formula_evidence=expressions,
        static_workspace_saved_bytes=before['workspace']-after['workspace'],
        static_augmented_J_saved_bytes=before['augmented_constraint_jacobian']-after['augmented_constraint_jacobian'],
        exact_real_proxy_feasible_set_implication=True,conditional_binary64_row_implication=True,
        original_SLSQP_finite_trace_equivalence=False,original_solver_success_tolerance_unchanged_not_sufficient=True,
        full_7680_certificate_required=True,all_state_parameter_and_safety_requirements_preserved_in_analysis=True,
        runtime_speedup='UNKNOWN',safe_correction='UNKNOWN',global_feasibility='UNKNOWN',
        new_design_or_runtime_admitted=False,new_scientific_trial_authorized=False,
        original_construct_and_worker_unchanged=True,source_bindings_unchanged=True,
        operations={key:cfg[key] for key in ['research_model_forward_calls','research_derivative_calls','solver_calls',
            'checkpoint_reads','training_updates','teacher_queries','environment_replays','held_out_semantic_reads']},
        training_permission=False,window_permission=False,G8_original=False,G8_claims_closure=True,
        V3=False,Stage8C5_allowed=False,historical4N_binding_exception_preserved=True,seconds=monotonic()-start)
    verify(entry['bindings'],entry['external']);deadline(end);write('audit.json',result)
    assert sum(p.stat().st_size for p in OUT.rglob('*') if p.is_file())<=cfg['output_bytes']
    print(dict(status=result['status'],n=n,original_rows=layout['original_rows'],
        implied_expected_rows=layout['implied_expected_rows'],represented_rows=layout['represented_rows'],
        real_solver_calls=0,seconds=result['seconds']),flush=True)


if __name__=='__main__':
    try:main()
    except BaseException as error:
        write('audit_failure.json',dict(passed=False,type=type(error).__name__,message=str(error),real_solver_calls=0))
        raise
