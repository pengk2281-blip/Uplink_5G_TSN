import sys,gc
from time import monotonic
from fractions import Fraction as F
from unittest.mock import patch
import numpy as np,torch
from .common import *
from .counts import initial_counts
from .constructor import ProgressConstructor,fixed_selection,common_gap
from .domain import ProgressDomain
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

def main(cell):
    e=entry();assert cell in CELLS;begin=monotonic();end=begin+settings()['cell_seconds'];torch.set_num_threads(1)
    counts=initial_counts();sink=AppendOnlySink(cell,OUT,65536);observer=GuardRecorder(sink);observer.external_phase('preparation',counts)
    observed=set();frame=None
    try:
        with patch.object(worker.Learner,'update',blocked),patch.object(torch.optim.Adam,'step',blocked),patch.object(torch,'save',blocked),patch.object(worker,'publish',blocked):
            meta,pairs=load_metadata();live,b,a,_=arrays_for(cell)
            # arrays_for's independent checkpoint loss has two policy calls.
            counts['policy_forward_batches']+=2
            counts['policy_forward_states']+=len(b['ids'])+len(b['second'] if cell.startswith('B5_') else b['idx'])
            root=snapshot(live).fingerprint();session=ShadowSession(live)
            origin=observer.call('current_origin_capture',CurrentOrigin,session,b,meta,pairs,counts,generation=0,source_kind='original_checkpoint')
            original=origin;bootstrap(origin,cell);assert np.array_equal(origin.packet['theta_before'],a['theta_before'])
            assert np.allclose(origin.packet['Adam_delta'],a['delta_predicted'],atol=1e-10,rtol=1e-8)
            target_plan=read(MINIMUM/'representation'/f'{cell}.json')['joint_correction']
            target=target_plan['target'];margin=target_plan['positive_margin'];attempts=[];adopted=[];stop=None;last=None;goal=False
            observed.add(digest(origin.packet['theta_before']));counts['diagnostic_policy_positions']=len(observed)
            write_at(OUT,f'targets/{cell}.json',dict(target=target,original_terminal_positive_margin=margin,search_calls=0))
            observer.external_phase('solver',counts);frame=observer.begin('solver')
            for n in range(1,MAX_STEPS+1):
                deadline(end);remaining=200-counts['continuous_iterations']
                if remaining<=0:stop='SHARED_ITERATION_CAP_AFTER_CERTIFIED_STEPS';break
                if n>1:
                    origin=observer.call('current_origin_capture',CurrentOrigin,session,b,meta,pairs,counts,
                        generation=session.generation,source_kind='certified_shadow_successor')
                leaf=OUT/'origins'/cell/f'path{n:02d}';solver_leaf=leaf/'solver';obj=None;domain=None
                try:
                    with fixed_selection(target):
                        obj=ProgressConstructor(origin,settings(),counts,end,observer=observer,cell=cell,
                            proxy_source_hash=e['bindings']['r20_6g_tsn/research/mainline_behavior_repair_trial_v1/constructor.py'])
                        write_at(solver_leaf,'plan.json',obj.plan)
                        domain=ProgressDomain(obj,solver_leaf,remaining);u,solver=domain.solve();obj.started=None
                        candidate=obj.signed_values(u)['theta'].numpy().copy()
                        for key in obj.seen:
                            absolute=obj.theta.numpy()+obj.radius*np.frombuffer(key,dtype=np.float64)
                            observed.add(digest(absolute))
                        counts['diagnostic_policy_positions']=len(observed)
                        gap_before=common_gap(origin.packet['logits_before'],target)
                        structural=solver['structural_gate_pass']
                except TimeoutError as exc:
                    stop='REGISTERED_RESOURCE_OR_EVALUATION_CAP: '+str(exc)
                    write_at(leaf,'budget_stop.json',dict(reason=stop,counts=dict(counts),candidate_certified=False))
                    assert snapshot(session.shadow).fingerprint()==origin.before_hash
                    break
                step=observer.call('current_step_certificate',origin.evaluate,candidate,claim=origin.token,out=leaf,name=cell,end=end)
                record=archive(origin,step,leaf,cell,b);attempts.append(f'path{n:02d}')
                gap_after=common_gap(step.payload['logits_after'],target)
                permitted=bool(structural and gap_after>gap_before and step.payload['finite']['status'] in ('SAFE_PROGRESS','SAFE_CORRECTION'))
                adoption=dict(adopted=False,after_snapshot_hash=origin.before_hash,structural_gate_pass=structural,
                    target_gap_before=str(gap_before),target_gap_after=str(gap_after),target_gain=str(gap_after-gap_before),
                    shared_iteration_cost=counts['continuous_iterations'],remaining_iterations=200-counts['continuous_iterations'])
                if permitted:
                    after=origin.advance_shadow(step);adoption.update(adopted=True,after_snapshot_hash=after)
                    adopted.append(f'path{n:02d}');last=step.payload
                    goal=terminal(step.payload['logits_after'],target,margin,meta)
                else:
                    stop=step.payload['finite']['status'] if step.payload['finite']['status'] not in ('SAFE_PROGRESS','SAFE_CORRECTION') else 'STRUCTURAL_OR_TARGET_PROGRESS_GATE_FAILED'
                    assert snapshot(session.shadow).fingerprint()==origin.before_hash;adoption['rejection']=stop
                write_at(leaf,'adoption.json',adoption)
                print(dict(cell=cell,step=n,status=record['status'],adopted=adoption['adopted'],target_reached=goal,
                    iterations=counts['continuous_iterations'],policy_points=counts['parameter_evaluations'],J=counts['jacobian_evaluations']),flush=True)
                del obj,domain;gc.collect()
                if not permitted or goal:break
            if not goal and stop is None:stop='REGISTERED_16_STEP_CAP'
            observer.end(frame);frame=None;observer.external_phase('certificate',counts)
            total=None;total_ok=False
            if adopted:total,total_ok=observer.call('cumulative_certificate',cumulative,original,session,last,cell,b,meta,pairs,counts,end)
            session.validate_live();assert snapshot(live).fingerprint()==root
            success=bool(goal and total_ok and len(adopted)>0)
            result=dict(cell=cell,path_attempted=attempts,path_adopted=adopted,path_stop=stop,
                path_complete=success,final_fixed_target_pass=goal,cumulative=total,cumulative_non_norm_correction_pass=total_ok,
                finite_step_shadow_correction_verified=success,unexecuted_suffix=MAX_STEPS-len(attempts),
                counts=counts,actual_live_hash_before=root,actual_live_hash_after=snapshot(live).fingerprint(),
                source_teacher_and_batch_frozen=True,original_single_step_acceptance_changed=False,original18_revalidated=False,
                original_single_step_passes=sum(read(OUT/'origins'/cell/r/'record.json')['status']=='SAFE_CORRECTION' for r in adopted),
                seconds=monotonic()-begin)
            write_at(OUT,f'cells/{cell}.json',result);observer.external_phase('complete',counts)
            write_at(OUT,f'timing/{cell}.json',observer.summary());print(dict(cell=cell,chain_success=success,adopted=len(adopted),stop=stop),flush=True)
    except BaseException as exc:
        write_at(OUT,f'cell_failures/{cell}.json',dict(error=repr(exc),counts=counts,automatic_retries=0,seconds=monotonic()-begin));raise
    finally:sink.close()

if __name__=='__main__':main(sys.argv[1])
