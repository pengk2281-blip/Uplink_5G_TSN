import sys,gc
from time import monotonic
from fractions import Fraction as F
from unittest.mock import patch
import numpy as np,torch
from .common import *
from .counts import initial_counts
from ..mainline_continuous_correction_trial_v1.constructor import common_gap
from ..mainline_continuous_full18_v1.target import select_original
from .adapter import solve_and_advance
from ..mainline_fast_current_origin_v1.origin import FastIssuedOrigin
from ..mainline_current_origin_chain_v1_2.origin import CurrentOrigin,ShadowSession
from ..mainline_current_origin_chain_v1_2.runtime import archive,opt_arrays,predicted_arrays
from ..mainline_safe_witness_trial_v1.base_review import arrays_for
from ..mainline_behavior_repair_trial_v1 import worker
from ..mainline_behavior_repair_trial_v1.math_core import flat,policy_loss,value_loss
from ..mainline_behavior_repair_trial_v1.transaction import snapshot,digest
from ..mainline_behavior_contract_review_20261008.common import load_metadata
from ..mainline_behavior_repair_append_log_v1.transport import AppendOnlySink
from ..mainline_zero_guard_trial_v1.telemetry import GuardRecorder
from ..mainline_explicit_correction_target_audit_v1.spec import state,margins

def blocked(*a,**k):raise AssertionError('actual training, publication or model saving forbidden')

def terminal(logits,target,margin,meta):
    i=target['global_index'];proof=margins(logits[i],target,margin)
    return bool(proof['satisfied'] and state(logits[i],meta[i])['regret']=='0')

def bootstrap(origin,cell):
    p=origin.packet;bm=opt_arrays(origin.l.policy,origin.l.opt);pm=predicted_arrays(p['Adam_states'])
    bv=opt_arrays(origin.l.value,origin.l.vopt) if origin.l.variant=='B4' else dict(m=np.empty(0),v=np.empty(0),steps=np.empty(0))
    pv=predicted_arrays(p['value_Adam_states'])
    save_at(OUT,f'bootstrap/{cell}.npz',dict(theta=p['theta_before'],value=p['value_before'],delta=p['Adam_delta'],
        m_before=bm['m'],v_before=bm['v'],step_before=bm['steps'],m_predicted=pm['m'],v_predicted=pm['v'],step_predicted=pm['steps'],
        value_m_before=bv['m'],value_v_before=bv['v'],value_step_before=bv['steps'],value_m_predicted=pv['m'],
        value_v_predicted=pv['v'],value_step_predicted=pv['steps']))

def cumulative(original,session,last,cell,b,meta,pairs,counts,end):
    p=original.packet;leaf=OUT/'cumulative'/cell;theta=flat(session.shadow.policy).numpy().copy()
    with torch.no_grad():
        loss=float(policy_loss(session.shadow,b,torch.tensor(theta),counts))
        vt=flat(session.shadow.value).numpy().copy() if cell.startswith('B4_') else np.empty(0)
        value=float(value_loss(session.shadow,b,torch.tensor(vt),counts)) if cell.startswith('B4_') else None
    errors=[i for i,m in enumerate(meta) if state(p['logits_before'][i],m)['regret']!='0']
    with patch.object(worker,'OUT',leaf):
        finite=worker.certificate(cell,p['logits_before'],last['logits_after'],p['weights_before'],last['weights_after'],meta,pairs,
            errors,p['theta_before'],theta,p['Adam_delta'],p['policy_loss_before'],loss,p['value_loss_before'],value,end)
    counts['cumulative_certificates']+=1
    source={k:v.detach().numpy() if isinstance(v,torch.Tensor) else np.asarray(v) for k,v in b.items()}
    source.update(theta_before=p['theta_before'],delta_predicted=p['Adam_delta'])
    save_at(leaf,f'source/bundles/{cell}.npz',source)
    save_at(leaf,f'proposals/{cell}.npz',dict(stored_parameters=theta,logits_before=p['logits_before'],logits_after=last['logits_after'],
        weights_before=p['weights_before'],weights_after=last['weights_after'],stored_value_parameters=vt))
    write_at(leaf,'record.json',dict(cell=cell,status=finite['status'],finite=finite,cumulative_only=True))
    unsafe=['greedy_regression','mask_errors','H_errors','last_errors','retry_errors','expected_increase','high_increase',
        'binary_expected_increase','binary_high_increase','unresolved']
    progress=F(finite['entry_binary_expected_after'])<F(finite['entry_binary_expected_before']) and F(finite['entry_ideal_expected']['160'][1][1])<F(finite['entry_ideal_expected']['160'][0][0])
    nonnorm=bool(finite['objectives_safe'] and not any(finite['counts'][k] for k in unsafe) and progress and
        finite['counts']['corrected']>0 and F(finite['entry_greedy_regret_after'])<F(finite['entry_greedy_regret_before']))
    return finite,nonnorm

def public_step(origin,target,leaf,cell,observer,end):
    """Check the strongest content-identical wrong-object counterexample before adoption."""
    from copy import deepcopy
    from ..mainline_current_origin_chain_v1_2.origin import Step
    adopt=origin.advance_shadow
    def guarded(step):
        before=snapshot(origin.l).fingerprint()
        try:adopt(Step(deepcopy(step.payload),step.fingerprint))
        except ValueError as exc:
            if 'not issued' not in str(exc):raise
        else:raise AssertionError('repacked proof accepted')
        assert snapshot(origin.l).fingerprint()==before and not origin.consumed
        write_at(leaf,'issuance_check.json',dict(repacked_proof_rejected=True,same_payload_and_digest=True,shadow_unchanged=True))
        return adopt(step)
    with patch.object(origin,'advance_shadow',guarded):
        step,record=solve_and_advance(origin,target,out=leaf,cell=cell,observer=observer,end=end)
    # A rejected numerical candidate never reaches guarded adoption.
    if not record['adopted']:
        try:adopt(Step(deepcopy(step.payload),step.fingerprint))
        except ValueError as exc:
            if 'not issued' not in str(exc):raise
        else:raise AssertionError('repacked rejected proof accepted')
        assert snapshot(origin.l).fingerprint()==origin.before_hash
        write_at(leaf,'issuance_check.json',dict(repacked_proof_rejected=True,same_payload_and_digest=True,shadow_unchanged=True))
    before=F(record['target_gap_before']);after=F(record['target_gap_after'])
    write_at(leaf,'progress_evidence.json',dict(target_gain=str(after-before)))
    return step,record

def main(cell):
    if cell in RECOVERED:
        from .recovery import main as recover
        return recover(cell)
    e=entry();assert cell in CELLS;begin=monotonic();end=begin+settings()['cell_seconds'];torch.set_num_threads(1)
    counts=initial_counts();sink=AppendOnlySink(cell,OUT,65536);observer=GuardRecorder(sink);observer.external_phase('preparation',counts)
    frame=None;validation=[]
    try:
        with patch.object(worker.Learner,'update',blocked),patch.object(torch.optim.Adam,'step',blocked),patch.object(torch,'save',blocked),patch.object(worker,'publish',blocked):
            meta,pairs=load_metadata();live,b,a,_=arrays_for(cell)
            counts['policy_forward_batches']+=2
            counts['policy_forward_states']+=len(b['ids'])+len(b['second'] if cell.startswith('B5_') else b['idx'])
            root=snapshot(live).fingerprint();session=ShadowSession(live)
            origin=observer.call('current_origin_capture',FastIssuedOrigin,session,b,meta,pairs,counts,generation=0,source_kind='original_checkpoint')
            original=origin;bootstrap(origin,cell);assert np.array_equal(origin.packet['theta_before'],a['theta_before'])
            assert np.allclose(origin.packet['Adam_delta'],a['delta_predicted'],atol=1e-10,rtol=1e-8)
            goal_plan,selection,plan=observer.call('original_target_selection',select_original,origin,observer=observer,cell=cell,end=end)
            target=goal_plan['target'];margin=goal_plan['original_terminal_positive_margin']
            write_at(OUT,f'targets/{cell}.json',goal_plan)
            write_at(OUT,f'selection/{cell}.json',selection)
            write_at(OUT,f'representation/{cell}.json',plan)
            attempts=[];adopted=[];stop=None;last=None;goal=False
            observer.external_phase('solver',counts);frame=observer.begin('solver')
            for n in range(1,MAX_STEPS+1):
                deadline(end)
                if counts['continuous_iterations']>=200:stop='SHARED_ITERATION_CAP_AFTER_CERTIFIED_STEPS';break
                if n>1:
                    origin=observer.call('current_origin_capture',FastIssuedOrigin,session,b,meta,pairs,counts,
                        generation=session.generation,source_kind='certified_shadow_successor')
                leaf=OUT/'origins'/cell/f'path{n:02d}'
                try:step,record=public_step(origin,target,leaf,cell,observer,end)
                except TimeoutError as exc:
                    stop='REGISTERED_RESOURCE_OR_EVALUATION_CAP: '+str(exc)
                    write_at(leaf,'budget_stop.json',dict(reason=stop,counts=dict(counts),candidate_certified=False))
                    assert snapshot(session.shadow).fingerprint()==origin.before_hash
                    validation.append(dict(origin.validation_counts));break
                attempts.append(f'path{n:02d}');validation.append(dict(origin.validation_counts))
                if record['adopted']:
                    adopted.append(f'path{n:02d}');last=step.payload
                    goal=terminal(step.payload['logits_after'],target,margin,meta)
                else:
                    stop=record['status'] if record['status'] not in ('SAFE_PROGRESS','SAFE_CORRECTION') else 'STRUCTURAL_OR_TARGET_PROGRESS_GATE_FAILED'
                print(dict(cell=cell,step=n,status=record['status'],adopted=record['adopted'],target_reached=goal,
                    iterations=counts['continuous_iterations'],policy_points=counts['parameter_evaluations'],J=counts['jacobian_evaluations']),flush=True)
                gc.collect()
                if not record['adopted'] or goal:break
            if not goal and stop is None:stop='REGISTERED_16_STEP_CAP'
            observer.end(frame);frame=None;observer.external_phase('certificate',counts)
            total=None;total_ok=False
            if adopted:total,total_ok=observer.call('cumulative_certificate',cumulative,original,session,last,cell,b,meta,pairs,counts,end)
            session.validate_live();assert snapshot(live).fingerprint()==root
            success=bool(goal and total_ok and adopted)
            result=dict(cell=cell,path_attempted=attempts,path_adopted=adopted,path_stop=stop,
                path_complete=success,final_fixed_target_pass=goal,cumulative=total,cumulative_non_norm_correction_pass=total_ok,
                finite_step_shadow_correction_verified=success,unexecuted_suffix=MAX_STEPS-len(attempts),
                counts=counts,actual_live_hash_before=root,actual_live_hash_after=snapshot(live).fingerprint(),
                source_teacher_and_batch_frozen=True,original_single_step_acceptance_changed=False,original18_revalidated=False,
                original_single_step_passes=sum(read(OUT/'origins'/cell/r/'record.json')['status']=='SAFE_CORRECTION' for r in adopted),
                validation_counts=dict(origins=len(validation),**{k:sum(v[k] for v in validation) for k in ['legacy_packet_calls','fast_packet_calls','fast_packet_bytes']}),
                seconds=monotonic()-begin)
            write_at(OUT,f'cells/{cell}.json',result);observer.external_phase('complete',counts)
            write_at(OUT,f'timing/{cell}.json',observer.summary());print(dict(cell=cell,chain_success=success,adopted=len(adopted),stop=stop),flush=True)
    except BaseException as exc:
        write_at(OUT,f'cell_failures/{cell}.json',dict(error=repr(exc),counts=counts,automatic_retries=0,seconds=monotonic()-begin));raise
    finally:sink.close()

if __name__=='__main__':main(sys.argv[1])

