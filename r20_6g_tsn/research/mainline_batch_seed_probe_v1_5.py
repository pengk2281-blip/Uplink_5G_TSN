"""Six archived current origins; deterministic seed comparison without solves."""
import gc,os
from pathlib import Path
from time import monotonic
from unittest.mock import patch
import numpy as np,torch
from .mainline_batch_window_v1_3.common import ROOT,BASE,read,sha,verify,write_at,save_at,seal,settings
from .mainline_batch_window_v1.window import BatchWindow,BatchOrigin
from .mainline_continuous_full18_v1_1.review import arrays
from .mainline_continuous_full18_v1_1.counts import initial_counts
from .mainline_safe_witness_trial_v1 import candidate_review as reference
from .mainline_behavior_repair_trial_v1.math_core import install_prediction,named
from .mainline_behavior_repair_trial_v1 import worker
from .mainline_behavior_repair_trial_v1.transaction import digest,snapshot
from .mainline_current_origin_chain_v1_2.runtime import blocked
from .mainline_behavior_contract_review_20261008.common import load_metadata
from .mainline_behavior_repair_timed_trial_v1.telemetry import MemorySink
from .mainline_zero_guard_trial_v1.telemetry import GuardRecorder
from .mainline_continuous_correction_trial_v1.constructor import ProgressConstructor,fixed_selection,common_gap
from .mainline_safe_witness_trial_v1.method import interior_start,scales
from .mainline_radius_compatibility_trial_v1_1.domain import norm_rows,norm_J,exact_domain
from .mainline_safe_witness_trial_v1.oracle import joint_proxy,joint_layout
from .mainline_signed_risk_trial_v1.oracle import signed_vector,deployed
from .mainline_behavior_repair_trial_v1.resource_guard import working_set

OUT=BASE/'artifacts/mainline_batch_seed_probe_v1_5'
SOURCE=BASE/'artifacts/mainline_batch_window_v1_3'
CLOSE=BASE/'artifacts/mainline_batch_window_close_v1_3'
PROTO=BASE/'docs/MAINLINE_BATCH_SEED_PROBE_V1_PROTOCOL.md'
CELL='B5_seed19_cp3'

def states(module,a):
    out=[];at=0
    for i,p in enumerate(module.parameters()):
        n=p.numel();out.append(dict(step=torch.tensor(float(a['step_before'][i]),dtype=torch.float32),
            exp_avg=torch.tensor(a['m_before'][at:at+n]).reshape(p.shape),
            exp_avg_sq=torch.tensor(a['v_before'][at:at+n]).reshape(p.shape)));at+=n
    assert at==len(a['m_before']);return out

def main():
    if OUT.exists():raise FileExistsError('one additive seed probe, no overwrite')
    begin=monotonic();m=read(BASE/'artifacts/mainline_batch_seed_probe_v1_4/delivery_manifest.json')
    e=dict(bindings=dict(m['bindings']),external=m['external'],scope=list(range(2,8)),
           source_kind='hypothetical_archive',new_solver_calls=0,new_adoptions=0,new_warm_policy_positions=6,
           automatic_retries=0,training_permission=False)
    for p in [Path(__file__),PROTO,CLOSE/'delivery_manifest.json',BASE/'artifacts/mainline_batch_seed_probe_v1_4/delivery_manifest.json',BASE/'artifacts/mainline_batch_seed_probe_control_v1/failure.json',BASE/'artifacts/mainline_batch_seed_probe_control_v1_5/launch.ps1']:
        e['bindings'][p.relative_to(ROOT).as_posix()]=sha(p)
    verify(e['bindings'],e['external']);write_at(OUT,'entry.json',e)
    torch.set_num_threads(1);counts=initial_counts();review_counts=dict(policy_forward_batches=0,policy_forward_states=0,autograd=0)
    meta,pairs=load_metadata();goal=read(SOURCE/'windows'/CELL/'batch01/targets'/f'{CELL}.json');target=goal['target'];rows=[]
    try:
        with patch.object(worker.Learner,'update',blocked),patch.object(torch.optim.Adam,'step',blocked),\
             patch.object(torch,'save',blocked),patch.object(worker,'publish',blocked),fixed_selection(target):
            for n in range(2,8):
                assert monotonic()-begin<1800 and working_set(os.getpid())<3221225472
                base=SOURCE/'windows'/CELL/'batch01/origins'/CELL
                leaf=base/f'path{n:02d}';prev=base/f'path{n-1:02d}'
                a=arrays(leaf/'origin.npz');pa=arrays(prev/'origin.npz')
                proposal=arrays(leaf/f'proposals/{CELL}.npz');pp=arrays(prev/f'proposals/{CELL}.npz')
                assert read(prev/'adoption.json')['adopted']
                assert np.array_equal(a['theta_before'],pp['stored_parameters'])
                for k,pk in [('m_before','m_predicted'),('v_before','v_predicted'),('step_before','step_predicted')]:assert np.array_equal(a[k],pa[pk])
                source=arrays(leaf/f'source/bundles/{CELL}.npz')
                b={k:torch.tensor(v) for k,v in source.items() if k not in ('theta_before','delta_predicted','lam')};b['lam']=float(source['lam'])
                live=reference.Learner.load(reference.OLD/'B5/seed19/checkpoint3.pt');root=snapshot(live).fingerprint();window=BatchWindow(live)
                install_prediction(window.shadow.policy,window.shadow.opt,torch.tensor(a['theta_before']),states(window.shadow.policy,a));window.open_batch(b)
                sink=MemorySink();observer=GuardRecorder(sink);observer.external_phase('preparation',counts)
                origin=BatchOrigin(window,b,meta,pairs,counts,generation=0,source_kind='hypothetical_archive')
                for k in ('theta_before','gradient','clipped_gradient','Adam_delta'):assert np.array_equal(origin.packet[k],a[k])
                assert np.array_equal(origin.packet['logits_before'],proposal['logits_before'])
                before=dict(counts);result=dict(path=f'path{n:02d}',previous=f'path{n-1:02d}',seeds={},snapshot_arrays_bitwise=True,
                    original_used_iterations_before=read(prev/'adoption.json')['shared_iteration_cost'])
                obj=ProgressConstructor(origin,settings(),counts,begin+1800,observer=observer,cell=CELL,
                    proxy_source_hash=sha(BASE/'research/mainline_behavior_repair_trial_v1/constructor.py'))
                out=OUT/f'path{n:02d}';write_at(out,'plan.json',obj.plan)
                cold=interior_start(obj.start,obj.interior_guard)
                assert np.array_equal(cold,arrays(leaf/'solver/basis.npz')['seed'])
                direction=pp['stored_parameters']-pa['theta_before'];warm=interior_start(direction,obj.interior_guard)
                result['direction_cosine']=float(np.dot(direction,obj.start)/(np.linalg.norm(direction)*np.linalg.norm(obj.start)))
                cold_sigma=None
                for kind,u in [('cold',cold),('warm',warm)]:
                    assert working_set(os.getpid())<3221225472
                    c=obj.c(u).copy();c[-2:]=norm_rows(u,1,obj.interior_guard)
                    j=obj.J(u).copy();j[-2:]=norm_J(u,1);sigma=scales(c,j,obj.interior_guard)
                    if kind=='cold':cold_sigma=sigma.copy()
                    full=obj.values(u)['constraints'].copy();signed=obj.signed_values(u)['vector'].copy()
                    theta=obj.values(u)['theta'].numpy().copy();z=obj.values(u)['logits'].detach().numpy().copy()
                    target_rows=np.array([int(np.flatnonzero(obj.ids==r)[0]) for r in obj.target_record['target_rows']])
                    record=dict(max_normalized_violation=max(0.,float(np.max(-c[:-2]/sigma[:-2]))),
                        max_cold_scale_violation=max(0.,float(np.max(-c[:-2]/cold_sigma[:-2]))),represented_negative_rows=int((c<0).sum()),
                        full_negative_rows=int((full<0).sum()),signed_negative_rows=int((signed<0).sum()),
                        full_minimum=float(full.min()),signed_minimum=float(signed.min()),
                        original_exact_norm=exact_domain(a['theta_before'],theta,a['Adam_delta'],1),
                        current_target_gap=float(common_gap(origin.packet['logits_before'],target)),
                        candidate_target_gap=float(min(z[target['active_index'],target['q']]-z[target['active_index'],q] for q in target['bad'])),
                        primary_J_hash=digest(j),policy_loss=obj.values(u)['loss'])
                    save_at(out,f'{kind}.npz',dict(u=u,theta=theta,c=c,full=full,signed=signed,sigma=sigma,cold_sigma=cold_sigma,
                        J_row_norm=np.linalg.norm(j,axis=1),target_rows=target_rows,target_J=j[target_rows],active_logits=z))
                    # Independent implementation, with separate hooks/costs.
                    def hook(module,args):
                        review_counts['policy_forward_batches']+=1;review_counts['policy_forward_states']+=len(args[0])
                    handle=origin.l.policy.register_forward_pre_hook(hook)
                    try:
                        f=joint_proxy(CELL,origin.l,b,meta,a['theta_before'],a['Adam_delta'],proposal['logits_before'],origin.packet['policy_loss_before'],u,plan=obj.plan)
                        assert np.array_equal(f,full)
                        rt,new,_=deployed(origin.l,b,a['theta_before'],a['Adam_delta'],u)
                        assert np.array_equal(rt,theta) and np.array_equal(new,obj.signed_values(u)['logits'])
                        legal=b['dm'][obj.active].numpy()
                        assert np.isfinite(new[obj.active][legal]).all() and np.isfinite(z[legal]).all()
                        record['active_vs_full_forward_max_difference']=float(np.max(np.abs(new[obj.active][legal]-z[legal])))
                        s,_=signed_vector(f,joint_layout(CELL,meta,proposal['logits_before'],plan=obj.plan),meta,proposal['logits_before'],new)
                        assert np.array_equal(s,signed)
                        st=torch.tensor(theta,requires_grad=True);i=target['global_index']
                        zz=torch.func.functional_call(origin.l.policy,named(origin.l.policy,st),(b['dx'][i:i+1],b['dp'][i:i+1],b['dm'][i:i+1]))[0]
                        jj=[]
                        for q in target['bad']:
                            jj.append(obj.radius*torch.autograd.grad(zz[target['q']]-zz[q],st,retain_graph=True)[0].detach().numpy());review_counts['autograd']+=1
                        assert np.allclose(np.asarray(jj),j[target_rows],atol=1e-10,rtol=1e-8)
                    finally:handle.remove()
                    record['independent_full_signed_and_all_target_columns_verified']=True;result['seeds'][kind]=record
                    del j;gc.collect()
                assert np.array_equal(origin.packet['Adam_delta'],a['Adam_delta']);origin.verify();window.validate_live();assert snapshot(live).fingerprint()==root
                result['added_counts']={k:counts[k]-before[k] for k in counts};write_at(out,'comparison.json',result);rows.append(result)
                print(dict(path=result['path'],cold=result['seeds']['cold']['max_normalized_violation'],warm=result['seeds']['warm']['max_normalized_violation'],
                    warm_common=result['seeds']['warm']['max_cold_scale_violation']),flush=True)
                del obj,origin,window,live,sink;gc.collect()
            passed=all(r['seeds']['warm']['max_normalized_violation']<r['seeds']['cold']['max_normalized_violation'] and
                       r['seeds']['warm']['max_cold_scale_violation']<r['seeds']['cold']['max_cold_scale_violation'] for r in rows)
            write_at(OUT,'analysis.json',dict(rows=rows,counts=counts,independent_review_counts=review_counts,
                all_six_better_both_scales=passed,seconds=monotonic()-begin,complete_convergence_cost_measured=False))
            write_at(OUT,'decision.json',dict(passed=True,status='READ_ONLY_SIX_SEED_COMPARISONS_COMPLETED',warm_hypothesis_supported_at_all_six=passed,
                new_solver_calls=0,new_adoptions=0,new_warm_policy_positions=6,training_permission=False))
            verify(e['bindings'],e['external'])
    except BaseException as exc:write_at(OUT,'failure.json',dict(error=repr(exc),counts=counts));raise
    finally:seal(OUT,e)
    print(read(OUT/'decision.json'),flush=True)

if __name__=='__main__':main()
