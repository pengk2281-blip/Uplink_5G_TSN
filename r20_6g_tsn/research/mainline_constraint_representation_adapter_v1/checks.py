from time import monotonic
from unittest.mock import patch
from copy import deepcopy
from functools import wraps
import inspect
import numpy as np
import torch
import scipy.optimize as optimize
import scipy.optimize._slsqp_py as py
from .common import *
from .fixtures import make
from .constructor import RepresentationConstructor
from . import bridge
from ..mainline_behavior_repair_trial_v1 import constructor as original
from ..mainline_behavior_repair_trial_v1 import worker as old
from ..mainline_behavior_repair_trial_v1.transaction import snapshot, clone, new_audit, digest
from ..mainline_behavior_repair_trial_v1.math_core import flat, forward
from ..mainline_behavior_repair_stream_v1.constructor import StreamedConstructor
from ..mainline_behavior_repair_timed_trial_v1.telemetry import Recorder, MemorySink
from ..mainline_behavior_repair_timed_trial_v1.checks import fake_engine, forbidden
from ..mainline_behavior_repair_timed_trial_v1.event_review import parse_events
from ..mainline_behavior_repair_append_trial_v1.audit import audit_cell


def hooks():
    return (old.main, old.OUT, old.write, old.save, old.phase, old.Constructor, old.certificate, old.publish,
            old.Learner.update, torch.optim.Adam.step, torch.save, original.minimize,
            py.slsqp, py._eval_constraint, py._eval_con_normals)


def model_case(variant, head, end, entry, cfg, names):
    l, b, meta, theta, delta, logits, loss = make(variant, head, read(ROOT/cfg['learning_config']), cfg['fixture_states'])
    before = snapshot(l).fingerprint(); cnt0 = old.initial_counts(); cnt1 = old.initial_counts()
    ref = StreamedConstructor(l, b, meta, theta, delta, logits, loss, settings(), cnt0, end)
    sink = MemorySink(); obs = Recorder(sink)
    obj = RepresentationConstructor(l, b, meta, theta, delta, logits, loss, settings(), cnt1, end,
            observer=obs, cell=f'{variant}_seed42_cp0', proxy_source_hash=entry['bindings'][bridge.PROXY_PATH], synthetic_only=True)
    records = []; label = variant+'_'+head
    points = [ref.start.copy(), ref.start.copy()*.5]; points[1][1] = .01
    for at, u in enumerate(points):
        deadline(end); vf = ref.values(u)['constraints']; jf = ref.jacobian(u)
        va = obj.values(u)['constraints']; ja = obj.jacobian(u); vh, jh = digest(va), digest(ja)
        assert vf.tobytes() == va.tobytes() and jf.tobytes() == ja.tobytes()
        pv = obj.represented_values(u, lambda x: obj.values(x)['constraints']); pj = obj.represented_J(u, obj.jacobian)
        assert pv.tobytes() == vf[obj.ids].tobytes() and pj.tobytes() == jf[obj.ids].tobytes()
        assert obj.represented_values(u, lambda x: obj.values(x)['constraints']) is pv
        assert obj.represented_J(u, obj.jacobian) is pj
        assert not np.shares_memory(pv, va) and not np.shares_memory(pj, ja)
        assert digest(va) == vh and digest(ja) == jh and not pv.flags.writeable and not pj.flags.writeable
        assert cnt0 == cnt1
        for name in ['full_values_bitwise', 'full_J_bitwise', 'exact_row_slice_all_2305_columns', 'cache_identity',
                     'full_arrays_unchanged_private_copies', 'all_original_counters_identical']:
            names.append(label+'_point'+str(at)+'_'+name)
        records.append(dict(point=at, full_rows=obj.m, represented_rows=len(obj.ids), full_values=digest(vf), full_J=digest(jf),
                            represented_values=digest(pv), represented_J=digest(pj), counters=dict(cnt1)))
    assert snapshot(l).fingerprint() == before; names.append(label+'_full_Learner_snapshot_preserved')
    records_engine=[]; fake, backend = fake_engine(records_engine,{})
    cnt1['solver_calls'] += 1; obs.external_phase('solver',cnt1); saved_hooks=hooks()
    with patch.object(original,'minimize',fake), patch.object(py,'slsqp',backend): result=obj.solve()
    assert not result.success and obj.screen['full_proxy_status']=='NOT_RUN_NORMAL_NONCONVERGENCE'
    assert hooks()==saved_hooks
    obs.external_phase('complete',cnt1)
    parse_events('\n'.join(__import__('json').dumps(e) for e in sink.events)+'\n',True,obs.summary())
    assert records_engine[0]['values']['shape']==[len(obj.ids)] and records_engine[0]['Jacobian']['shape']==[len(obj.ids),2305]
    for name in ['SLSQP_objective_start_options_preserved', 'represented_pack_backend_shape', 'normal_nonconvergence_no_candidate',
                 'timing_arithmetic_and_hooks_restored']:names.append(label+'_'+name)
    # Fixed mutation controls; all inputs restored, no solver retry.
    old_index=int(obj.ids[0]); obj.ids.setflags(write=True);obj.ids[0]=obj.ids[-1]
    try:obj.bound()
    except ValueError:pass
    else:raise AssertionError('row index changed unnoticed')
    obj.ids[0]=old_index;obj.ids.setflags(write=False);names.append(label+'_row_map_mutation_rejected')
    old_guidance=meta[0]['guidance'][0];meta[0]['guidance'][0]='999'
    try:obj.bound()
    except ValueError:pass
    else:raise AssertionError('source state changed unnoticed')
    meta[0]['guidance'][0]=old_guidance;names.append(label+'_metadata_mutation_rejected')
    original_cell=obj.cell;obj.cell='OTHER_CELL'
    try:obj.bound()
    except ValueError:pass
    else:raise AssertionError('cross cell reuse accepted')
    obj.cell=original_cell;names.append(label+'_cross_cell_reuse_rejected')
    try:obj.solve()
    except AssertionError:pass
    else:raise AssertionError('second solver call allowed')
    names.append(label+'_second_attempt_rejected')
    return dict(variant=variant,head=head,synthetic_states=len(meta),plan=obj.plan,points=records,
                engine_record=records_engine[0],counts=cnt1,original_full_storage_preserved=True,synthetic_only=True)


def context_case(mode, end, entry, cfg, names):
    out=OUT/'synthetic_context'/mode;cell='B4_seed42_cp0'
    l,b,meta,theta,delta,logits,loss=make('B4','nonzero',read(ROOT/cfg['learning_config']),4)
    # Establish actual float64 baseline storage before taking the live snapshot.
    with torch.no_grad():
        pos=0
        for p in l.policy.parameters():p.copy_(theta[pos:pos+p.numel()].reshape(p.shape));pos+=p.numel()
    before=snapshot(l).fingerprint();shadow=clone(l);saved_hooks=hooks();captured={};cert_calls=[]
    fake, backend=fake_engine([],{});certificate_source=old.certificate
    @wraps(certificate_source)
    def tracked_certificate(*a,**k):
        cert_calls.append(1);return certificate_source(*a,**k)
    def chosen_minimize(*a,**k):
        result=fake(*a,**k)
        if mode!='nonconvergence':result.success=True;result.status=0;result.message='SYNTHETIC_SUCCESS_BRANCH_ONLY'
        return result
    def body(actual):
        assert actual==cell;cnt=old.initial_counts();old.phase(cell,'preparation',cnt)
        obj=old.Constructor(shadow,b,meta,theta,delta,logits,loss,settings(),cnt,end)
        # Deliberate final-gate controls, not substitutes for numerical equivalence tests.
        source_values=obj.values
        def controlled_values(u):
            v=source_values(u)
            if obj.solve_attempted and not obj.observer.solver_active and mode in ('pass','reject','integrity'):
                v=dict(v);v['constraints']=np.zeros(obj.m,dtype=np.float64)
                if mode=='reject':v['constraints'][-3]=-1e-15
                if mode=='integrity':
                    relation=obj.plan['relations'][0];v['constraints'][relation['expected_row']]=-1e-15
            return v
        if mode!='nonconvergence':obj.values=controlled_values
        cnt['solver_calls']=1;old.phase(cell,'solver',cnt)
        if mode=='backend_exception':
            def exploding(*a,**k):raise RuntimeError('injected backend exception')
            with patch.object(py,'slsqp',exploding):result=obj.solve()
        else:result=obj.solve()
        old.phase(cell,'certificate',cnt);finite=None
        if result.success:
            cnt['final_parameter_proposals']+=1;candidate=theta+obj.radius*torch.tensor(result.x,dtype=torch.float64)
            with torch.no_grad():
                pos=0
                for p in shadow.policy.parameters():p.copy_(candidate[pos:pos+p.numel()].reshape(p.shape));pos+=p.numel()
                stored=flat(shadow.policy)
                after=forward(shadow.policy,stored,b['dx'],b['dp'],b['dm'],cnt).numpy()
            oldw=torch.tensor(logits).softmax(-1).numpy();neww=torch.tensor(after).softmax(-1).numpy()
            finite=old.certificate(cell,logits,after,oldw,neww,meta,[[] for _ in meta],obj.entry_errors,
                     theta,stored,delta,loss,float(obj.values(result.x)['loss']),None,None,end)
        audit=new_audit();assert old.publish(l,snapshot(shadow),certified=False,parent_hash=before,
                                    planned_rng_after=l.rng.get_state(),audit=audit) is False
        for fn in [lambda:old.publish(None,None,certified=True),lambda:l.update(None),lambda:l.opt.step(),lambda:torch.save(None,out/'bad.pt')]:
            try:fn()
            except AssertionError:pass
            else:raise AssertionError('training/live save guard bypass')
        record=dict(cell=cell,counts=cnt,finite=finite,solver=dict(success=bool(result.success),status=int(result.status),
               message=result.message,iterations=result.nit,function_evaluations=result.nfev,jacobian_evaluations=result.njev,objective=result.fun),
               status=finite['status'] if finite else 'SOLVER_NO_CERTIFIED_CANDIDATE',
               original_live_hash_before=before,original_live_hash_after=snapshot(l).fingerprint(),synthetic_only=True)
        old.write('cells/'+cell+'.json',record);old.phase(cell,'complete',cnt);captured.update(constructor=obj,record=record)
    exceptional=mode in ('integrity','backend_exception')
    with patch.object(old,'main',body),patch.object(old,'certificate',tracked_certificate),\
         patch.object(original,'minimize',chosen_minimize),patch.object(py,'slsqp',backend):
        try:
            with bridge.worker_context(out,cell,entry,synthetic_only=True):old.main(cell)
        except (RuntimeError,ValueError):
            if not exceptional:raise
        else:
            if exceptional:raise AssertionError('exception swallowed')
    assert hooks()==saved_hooks and snapshot(l).fingerprint()==before
    names.extend([mode+'_full_live_payload_preserved',mode+'_all_hooks_restored'])
    if exceptional:
        item=audit_cell(out,cell,False);assert not cert_calls
        names.append(mode+'_exception_propagates_and_pending_counts_not_full')
        return dict(mode=mode,synthetic_only=True,certificate_calls=0,abnormal_journal=item)
    item=audit_cell(out,cell,True);r=read(out/'cells'/f'{cell}.json');screen=r['representation_screen']
    assert r['solver']['success_role']=='proposal_branch_gate'
    if mode=='reject':
        assert screen['raw_solver']['success'] is True and r['solver']['success'] is False
        assert r['status']=='REJECT_FULL_PROXY' and not cert_calls and r['counts']['final_parameter_proposals']==0
        names.append('raw_solver_success_not_confused_with_full_proxy_rejection')
    elif mode=='pass':
        assert len(cert_calls)==1 and r['finite']['states']==4
        assert r['eligibility_before_independent_review']=='REJECT_FULL_CERTIFICATE'
        names.extend(['original_certificate_actual_stored_parameters_called','four_state_fixture_not_a_7680_certificate'])
    else:assert not cert_calls and r['finite'] is None
    names.extend([mode+'_complete_append_journal_independently_linked',mode+'_publication_update_save_guards'])
    return dict(mode=mode,synthetic_only=True,certificate_calls=len(cert_calls),screen=screen,
                journal_states=item['state_records'],journal_events=item['event_records'],cell_record=r,
                controlled_final_proxy_vector=mode in ('pass','reject'))


def main():
    cfg,entry=enter();start=monotonic();end=start+cfg['preflight_seconds'];torch.set_num_threads(1)
    names=[];cases=[];contexts=[];rng=torch.random.get_rng_state().clone()
    with patch.object(optimize,'minimize',side_effect=forbidden) as solver,patch.object(original,'minimize',side_effect=forbidden),\
         patch.object(py,'slsqp',side_effect=forbidden) as compiled,patch('torch.load',side_effect=forbidden) as load:
        for variant in cfg['variants']:
            for head in cfg['head_modes']:cases.append(model_case(variant,head,end,entry,cfg,names))
        for mode in ['nonconvergence','pass','reject','integrity','backend_exception']:
            deadline(end);contexts.append(context_case(mode,end,entry,cfg,names))
        assert solver.call_count==compiled.call_count==load.call_count==0
    assert torch.equal(rng,torch.random.get_rng_state());names.append('global_torch_RNG_preserved')
    assert cells()==[f'{v}_seed{s}_cp{cp}' for cp in [0,3] for v in ['B4','B5','B6'] for s in [42,7,19]]
    names.append('original_18_cell_order_and_direct_settings')
    try:bridge.admission(RUN,cells()[0],entry,False)
    except PermissionError:pass
    else:raise AssertionError('unregistered research use allowed')
    assert not RUN.exists();names.append('no_research_directory_or_unregistered_run')
    verify(entry['bindings'],entry['external']);deadline(end)
    result=dict(passed=True,checks=len(names),names=names,cases=cases,contexts=contexts,synthetic_only=True,
       research_solver_calls=0,research_checkpoint_reads=0,research_parameter_points=0,research_updates=0,
       actual_original_research_worker_calls=0,actual_original_numeric_review_calls=0,real_compiled_backend_calls=0,
       environment_replays=0,new_teacher_queries=0,held_out_semantic_reads=0,live_publications=0,optimizer_steps=0,checkpoint_saves=0,
       original_120_supervision_inherited_not_repeated=True,seconds=monotonic()-start)
    write_at(OUT,'implementation_checks.json',result)
    files=sorted(p for p in OUT.rglob('*') if p.is_file())
    write_at(OUT,'primary_manifest.json',dict(bindings={**entry['bindings'],**{p.relative_to(ROOT).as_posix():sha(p) for p in files}},external=entry['external']))
    assert sum(p.stat().st_size for p in OUT.rglob('*') if p.is_file())<=cfg['preflight_output_bytes']
    print(dict(passed=True,checks=len(names),research_solver_calls=0,seconds=result['seconds']))


if __name__=='__main__':
    try:main()
    except BaseException as e:
        write_at(OUT,'implementation_failure.json',dict(type=type(e).__name__,error=str(e)));raise
