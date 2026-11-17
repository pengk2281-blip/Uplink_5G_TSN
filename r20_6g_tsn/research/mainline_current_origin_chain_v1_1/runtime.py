import sys,copy
from time import monotonic
from fractions import Fraction as F
from unittest.mock import patch
import numpy as np,torch
from .common import *
from .origin import CurrentOrigin,ShadowSession
from .counts import initial_counts
from ..mainline_safe_witness_trial_v1.base_review import arrays_for
from ..mainline_behavior_repair_trial_v1 import worker
from ..mainline_behavior_repair_trial_v1.math_core import flat,install_prediction
from ..mainline_behavior_repair_trial_v1.transaction import snapshot,digest
from ..mainline_behavior_contract_review_20261008.common import load_metadata
from ..mainline_behavior_repair_append_log_v1.transport import AppendOnlySink
from ..mainline_behavior_repair_timed_trial_v1.telemetry import Recorder
from ..mainline_explicit_correction_target_audit_v1.spec import state,margins

def blocked(*a,**k):raise AssertionError('live training/publication/checkpoint saving forbidden')

def opt_arrays(module,opt):
    rows=[opt.state.get(p,{}) for p in module.parameters()]
    return dict(m=torch.cat([r.get('exp_avg',torch.zeros_like(p)).flatten() for p,r in zip(module.parameters(),rows)]).numpy(),
        v=torch.cat([r.get('exp_avg_sq',torch.zeros_like(p)).flatten() for p,r in zip(module.parameters(),rows)]).numpy(),
        steps=np.array([float(r['step']) if r else 0. for r in rows],dtype=np.float64))

def predicted_arrays(states):
    if not states:return dict(m=np.empty(0),v=np.empty(0),steps=np.empty(0))
    return dict(m=torch.cat([s['exp_avg'].flatten() for s in states]).numpy(),
        v=torch.cat([s['exp_avg_sq'].flatten() for s in states]).numpy(),steps=np.array([float(s['step']) for s in states]))

def archive(origin,step,leaf,cell,b):
    p=origin.packet;d=step.payload;bm=opt_arrays(origin.l.policy,origin.l.opt);pm=predicted_arrays(p['Adam_states'])
    bv=opt_arrays(origin.l.value,origin.l.vopt) if origin.l.variant=='B4' else dict(m=np.empty(0),v=np.empty(0),steps=np.empty(0))
    pv=predicted_arrays(p['value_Adam_states'])
    source={k:v.detach().numpy() if isinstance(v,torch.Tensor) else np.asarray(v) for k,v in b.items()}
    source.update(theta_before=p['theta_before'],delta_predicted=p['Adam_delta'])
    save_at(leaf,f'source/bundles/{cell}.npz',source)
    save_at(leaf,f'proposals/{cell}.npz',dict(stored_parameters=d['policy_after'],logits_before=p['logits_before'],logits_after=d['logits_after'],
        weights_before=p['weights_before'],weights_after=d['weights_after'],stored_value_parameters=d['value_after'],value_delta=p['value_Adam_delta']))
    save_at(leaf,'origin.npz',dict(theta_before=p['theta_before'],value_before=p['value_before'],gradient=p['gradient'],
        clipped_gradient=p['clipped_gradient'],Adam_delta=p['Adam_delta'],value_Adam_delta=p['value_Adam_delta'],
        m_before=bm['m'],v_before=bm['v'],step_before=bm['steps'],m_predicted=pm['m'],v_predicted=pm['v'],step_predicted=pm['steps'],
        value_m_before=bv['m'],value_v_before=bv['v'],value_step_before=bv['steps'],value_m_predicted=pv['m'],value_v_predicted=pv['v'],value_step_predicted=pv['steps']))
    group={k:copy.deepcopy(v) for k,v in origin.l.opt.param_groups[0].items() if k!='params'}
    vg={k:copy.deepcopy(v) for k,v in origin.l.vopt.param_groups[0].items() if k!='params'}
    record=dict(cell=cell,status=d['finite']['status'],finite=d['finite'],origin_token=origin.token,generation=origin.generation,
        parent_step_hash=p['parent_step_hash'],step_fingerprint=step.fingerprint,before_snapshot_hash=origin.before_hash,
        source_kind=origin.source_kind,policy_group=group,value_group=vg,unclipped_gradient_norm=p['unclipped_gradient_norm'],
        comparison_origin='current shadow snapshot',full_original_scope=True)
    write_at(leaf,'record.json',record);return record

def main(cell):
    e=entry();assert cell in CELLS;begin=monotonic();end=begin+settings()['cell_seconds'];torch.set_num_threads(1)
    counts=initial_counts();sink=AppendOnlySink(cell,OUT,65536);observer=Recorder(sink);observer.attach(counts)
    observer.external_phase('preparation',counts);observed=set()
    def position(theta):
        observed.add(digest(np.asarray(theta)));counts['diagnostic_policy_positions']=len(observed)
    try:
        with patch.object(worker.Learner,'update',blocked),patch.object(torch.optim.Adam,'step',blocked),patch.object(torch,'save',blocked),patch.object(worker,'publish',blocked):
            meta,pairs=load_metadata();live,b,a,_=arrays_for(cell);initial=flat(live.policy).numpy().copy();root=snapshot(live).fingerprint()
            assert np.array_equal(initial,a['theta_before'])
            with np.load(MINIMUM/'proposals'/f'{cell}.npz',allow_pickle=False) as z:target_theta=z['stored_parameters'].copy()
            with np.load(WIDE/'proposals'/f'{cell}.npz',allow_pickle=False) as z:parent_theta=z['stored_parameters'].copy();parent_value=z['stored_value_parameters'].copy();parent_logits=z['logits_after'].copy()
            path=ShadowSession(live);origin=observer.call('current_origin_capture',CurrentOrigin,path,b,meta,pairs,counts,generation=0,source_kind='original_checkpoint')
            position(origin.packet['theta_before'])
            assert np.allclose(origin.packet['Adam_delta'],a['delta_predicted'],atol=1e-10,rtol=1e-8)
            pm0=predicted_arrays(origin.packet['Adam_states']);pv0=predicted_arrays(origin.packet['value_Adam_states'])
            bm0=opt_arrays(path.shadow.policy,path.shadow.opt)
            bv0=opt_arrays(path.shadow.value,path.shadow.vopt) if cell.startswith('B4_') else dict(m=np.empty(0),v=np.empty(0),steps=np.empty(0))
            save_at(OUT,f'bootstrap/{cell}.npz',dict(theta=origin.packet['theta_before'],value=origin.packet['value_before'],
                gradient=origin.packet['gradient'],clipped_gradient=origin.packet['clipped_gradient'],delta=origin.packet['Adam_delta'],
                m_before=bm0['m'],v_before=bm0['v'],step_before=bm0['steps'],m_predicted=pm0['m'],v_predicted=pm0['v'],step_predicted=pm0['steps'],
                value_m_before=bv0['m'],value_v_before=bv0['v'],value_step_before=bv0['steps'],
                value_m_predicted=pv0['m'],value_v_predicted=pv0['v'],value_step_predicted=pv0['steps']))
            # Reconstruct the hypothetical archived parent including the Adam
            # moments that its original corrected proposal would have installed.
            replay=ShadowSession(live)
            install_prediction(replay.shadow.policy,replay.shadow.opt,torch.tensor(parent_theta),origin.packet['Adam_states'])
            if cell.startswith('B4_'):
                assert np.array_equal(parent_value,origin.packet['value_parameters_predicted'])
                install_prediction(replay.shadow.value,replay.shadow.vopt,torch.tensor(parent_value),origin.packet['value_Adam_states'])
            current=observer.call('hypothetical_current_origin_capture',CurrentOrigin,replay,b,meta,pairs,counts,generation=0,source_kind='hypothetical_archive')
            position(current.packet['theta_before']);assert np.array_equal(current.packet['logits_before'],parent_logits)
            try:current.require_before(origin.token)
            except ValueError as exc:assert str(exc)=='stale certificate comparison origin';stale_rejected=True
            else:raise AssertionError('actual old baseline was accepted at new current origin')
            replay_leaf=OUT/'origins'/cell/'replay';position(target_theta)
            rejudged=observer.call('current_origin_rejudgment',current.evaluate,target_theta,claim=current.token,out=replay_leaf,name=cell,end=end)
            rr=archive(current,rejudged,replay_leaf,cell,b)
            assert rejudged.payload['finite']['status']=='UNSAFE' and rejudged.payload['finite']['counts']['binary_expected_increase']>0
            write_at(OUT,f'rejudgments/{cell}.json',dict(stale_origin_rejected=stale_rejected,true_current_rejection=rr,
                hypothetical_parent_not_certified_chain=True,new_current_Adam_recomputed=True))
            observer.external_phase('path',counts);attempts=[];adopted=[];stop=None;last_logits=origin.packet['logits_before'].copy()
            fractions=[F(n,SEGMENTS) for n in range(1,SEGMENTS+1)]
            for n,fraction in enumerate(fractions,1):
                deadline(end)
                if n>1:
                    origin=observer.call('current_origin_capture',CurrentOrigin,path,b,meta,pairs,counts,generation=path.generation,source_kind='certified_shadow_successor')
                    position(origin.packet['theta_before'])
                candidate=np.array([float(F(float(v))+fraction*(F(float(t))-F(float(v)))) for v,t in zip(initial,target_theta)],dtype=np.float64)
                if n==SEGMENTS:assert np.array_equal(candidate,target_theta)
                position(candidate);leaf=OUT/'origins'/cell/f'path{n:02d}'
                step=observer.call('path_certificate',origin.evaluate,candidate,claim=origin.token,out=leaf,name=cell,end=end)
                record=archive(origin,step,leaf,cell,b);attempts.append(f'path{n:02d}')
                try:
                    after=origin.advance_shadow(step)
                except ValueError as exc:
                    assert str(exc)=='unsafe or non-progress step cannot advance origin'
                    assert snapshot(path.shadow).fingerprint()==origin.before_hash
                    stop=step.payload['finite']['status'];record.update(adopted=False,after_snapshot_hash=origin.before_hash,rejection=str(exc))
                    write_at(leaf,'adoption.json',dict(adopted=False,after_snapshot_hash=origin.before_hash,rejection=str(exc)));break
                record.update(adopted=True,after_snapshot_hash=after);write_at(leaf,'adoption.json',dict(adopted=True,after_snapshot_hash=after))
                adopted.append(f'path{n:02d}');last_logits=step.payload['logits_after'].copy()
            target=read(MINIMUM/'representation'/f'{cell}.json')['joint_correction']['target']
            margin=read(MINIMUM/'representation'/f'{cell}.json')['joint_correction']['positive_margin']
            proof=margins(last_logits[target['global_index']],target,margin)
            target_ok=bool(proof['satisfied'] and state(last_logits[target['global_index']],meta[target['global_index']])['regret']=='0')
            cumulative=None
            if len(adopted)==SEGMENTS:
                # Only a cumulative diagnostic; cannot serve as the next step's before.
                with torch.no_grad():
                    from ..mainline_behavior_repair_trial_v1.math_core import policy_loss,value_loss
                    pl=float(policy_loss(path.shadow,b,flat(path.shadow.policy),counts))
                    vl=float(value_loss(path.shadow,b,flat(path.shadow.value),counts)) if cell.startswith('B4_') else None
                initial_record=read(OUT/'origins'/cell/'path01/record.json')
                with np.load(OUT/'origins'/cell/'path01/proposals'/f'{cell}.npz',allow_pickle=False) as z:old=z['logits_before'].copy();oldw=z['weights_before'].copy()
                with np.load(OUT/'origins'/cell/'path01/source/bundles'/f'{cell}.npz',allow_pickle=False) as z:delta0=z['delta_predicted'].copy()
                errors=[i for i,m in enumerate(meta) if state(old[i],m)['regret']!='0']
                with patch.object(worker,'OUT',OUT/'cumulative'/cell):
                    cumulative=worker.certificate(cell,old,last_logits,oldw,torch.tensor(last_logits).softmax(-1).numpy(),meta,pairs,errors,
                        initial,flat(path.shadow.policy).numpy(),delta0,initial_record['finite']['policy_objective_before'],pl,
                        initial_record['finite']['value_objective_before'],vl,end)
            path.validate_live();replay.validate_live();assert snapshot(live).fingerprint()==root
            result=dict(cell=cell,rejudgment_complete=True,stale_origin_rejected=stale_rejected,replay_status=rr['status'],
                path_attempted=attempts,path_adopted=adopted,path_complete=len(adopted)==SEGMENTS,
                path_stop=stop,unexecuted_suffix=SEGMENTS-len(attempts),final_fixed_target_pass=target_ok,
                cumulative=cumulative,counts=counts,actual_live_hash_before=root,actual_live_hash_after=snapshot(live).fingerprint(),
                source_teacher_and_batch_frozen=True,original_single_step_acceptance_changed=False,seconds=monotonic()-begin)
            write_at(OUT,f'cells/{cell}.json',result);observer.external_phase('complete',counts)
            write_at(OUT,f'timing/{cell}.json',observer.summary());print(dict(cell=cell,adopted=len(adopted),attempted=len(attempts),path_stop=stop,final_target=target_ok),flush=True)
    except BaseException as exc:
        write_at(OUT,f'cell_failures/{cell}.json',dict(error=repr(exc),counts=counts,automatic_retries=0));raise
    finally:sink.close()

if __name__=='__main__':main(sys.argv[1])
