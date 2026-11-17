"""One bounded factorized-policy support/probability and cold-cost preflight."""
import time
ENTER=time.perf_counter()
from collections import Counter,defaultdict
import gc
import json
from pathlib import Path
import pickle
import struct
import sys
import traceback
from r20_6g_tsn.research.kj1_durable_meter_v1 import atomic,read,sha
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'r20_6g_tsn/artifacts/standard_nr_kj1_factorized_policy_probe_v1_20261030'
PREV=ROOT/'r20_6g_tsn/artifacts/standard_nr_kj1_incremental_shared_probe_v1_20261030'
FULL=ROOT/'r20_6g_tsn/artifacts/standard_nr_kj1_durable_full_cost_v1_20261030'
MODULE='r20_6g_tsn.research.standard_nr_kj1_factorized_policy_probe_v1'


def freeze():
    if (OUT/'protocol.json').exists():raise FileExistsError('one freeze')
    parent=read(PREV/'protocol.json');cost=read(PREV/'review.json')['costs'];inputs=dict(parent['inputs'])
    for f in [Path(__file__),Path(__file__).with_name('standard_nr_kj1_factorized_policy_v1.py'),OUT/'PLAN.md',
              PREV/'protocol.json',PREV/'results.json',PREV/'review.json',PREV/'settlement.json',PREV/'task_cleanup.json']:
        inputs[f.relative_to(ROOT).as_posix()]=sha(f)
    for f,h in inputs.items():assert sha(ROOT/f)==h,f
    p=dict(id='KJ1_FACTORIZED_POLICY_COST_PREFLIGHT_V1_20261030',
        authorization='user: is the recommended factorized policy still cost reduction, if so execute; explicitly changed joint policy, no training/full episode',
        inputs=inputs,learning=parent['learning'],seed=42,
        roots=parent['roots'],wall_cap_seconds=600,validation_phase_wall_seconds=480,aggregate_RSS_bytes=2*1024**3,
        replay_bytes=256*1024**2,output_bytes=64*1024**2,attempts=1,
        budget_basis='prior37-state exact calibration165.52s, allow600s for added full support stream and two-stage checks, no episode',
        method=dict(free='cohort first legal original action witness -> complete selected-cohort actions',
            maintenance='unchanged common paid FIFO-UE all-NEW menu',
            actor='same original24/32/16 actor, shared weights for both stages, no new hyperparameters',
            law='p(a|s)=p(cohort|s)*p(a|cohort,s); wait has no child; maintenance remains one stage',
            critic='FREE root witness-menu pool, MAINTENANCE original full conditional pool',
            entropy='joint entropy not approximated as an exact quantity; original entropy coefficient0, no backward implemented',
            deterministic='first stable argmax at each stage, not global joint argmax',
            original_flat_probability_equivalence=False,all_original_physical_canonical_actions_reachable=True),
        calibration_gate=dict(roots=['epoch_100','epoch_500','epoch_750'],minimum_each_cold_speedup_over_best_flat=3.,
            minimum_each_chain_speedup_over_best_flat=1005/410,minimum_median_chain_speedup=3.,
            minimum_each_maintenance_ratio_limit=None,
            scope='engineering preflight only; changed behavior invalidates replaying old action cost as a full-trace prediction'),
        inherited_lower=cost['cumulative_charge_lower_seconds'],inherited_occupancy=cost['cumulative_conservative_occupancy_seconds'],
        inherited_E1_lineage_spent=cost['E1_lineage_spent_including_engineering_seconds'],
        optimizer_updates=0,backward_calls=0,full_episodes=0,EVAL_access=False,VQ=False,NOMA=False,P2=False,
        training_ready=False,training_update_decoder_implemented=False,
        on_failure='stop, preserve evidence, no automatic retry/threshold change or full-episode launch')
    atomic(OUT/'protocol.json',p);atomic(OUT/'launch.json',dict(protocol_sha256=sha(OUT/'protocol.json'),registration_seconds=time.perf_counter()-ENTER))


def verify():
    p=read(OUT/'protocol.json');assert sha(OUT/'protocol.json')==read(OUT/'launch.json')['protocol_sha256']
    for f,h in p['inputs'].items():assert sha(ROOT/f)==h,f
    return p


def prepare():
    p=verify();start=time.perf_counter();reg=read(OUT/'launch.json')['registration_seconds']
    if (OUT/'spec.json').exists():raise FileExistsError('one attempt')
    atomic(OUT/'spec.json',dict(module=MODULE,args=['worker',str(start+590-reg)],
        workload='FACTORIZED_POLICY_SUPPORT_AND_COST_NO_EPISODE',wall_cap_seconds=600-reg,
        cooperative_grace_seconds=2,journal_interval_seconds=1,aggregate_RSS_bytes=p['aggregate_RSS_bytes'],
        inherited_lower=p['inherited_lower']+reg,inherited_occupancy=p['inherited_occupancy']+reg,
        inherited_evidence=str(OUT/'protocol.json'),inherited_evidence_sha256=sha(OUT/'protocol.json'),
        source_sha256=sha(ROOT/'r20_6g_tsn/research/kj1_durable_meter_v2.py'),billing_entry_perf=start,billing_entry_utc_ns=time.time_ns(),
        business_endpoint_accesses=0,training_updates=0))
    atomic(OUT/'binding.json',dict(spec_sha256=sha(OUT/'spec.json')))


def worker(deadline):
    p=verify();spec=read(OUT/'spec.json');cases=[];coverage=[];phase='IMPORT';next_progress=0.
    def guard():
        nonlocal next_progress
        now=time.perf_counter()
        if now>=deadline:raise TimeoutError('FACTORIZED_ENGINEERING_WALL')
        if (OUT/'STOP_REQUEST.json').exists():raise RuntimeError('COOPERATIVE_STOP')
        if now-spec['billing_entry_perf']>p['validation_phase_wall_seconds']:raise TimeoutError('VALIDATION_WALL')
        if now>=next_progress:
            atomic(OUT/'progress.json',dict(phase=phase,cases=len(cases),support_checks=len(coverage),elapsed=now-spec['billing_entry_perf'],updates=0))
            next_progress=now+1
    try:
        import hashlib
        import math
        import statistics
        import torch
        from r20_6g_tsn.research import standard_nr_kj1_factorized_policy_v1 as H
        from r20_6g_tsn.research import standard_nr_kj1_incremental_shared_menu_v1 as I
        from r20_6g_tsn.research import standard_nr_kj1_common_maintenance_v1 as C
        from r20_6g_tsn.research import standard_nr_kj1_causal_adapter_v1 as A
        from r20_6g_tsn.research import standard_nr_kj1_fine_dg_v1 as F
        from r20_6g_tsn.research.standard_nr_kj1_shared_distribution_v1 import CountedDistribution,pack,replay_terms
        from r20_6g_tsn.research.standard_nr_kj1_shared_ppo_v1 import SharedCandidatePPO
        torch.set_num_threads(1)
        learner=SharedCandidatePPO(p['learning'],seed=42,feature_names=A.FEATURE_NAMES,max_buffer_bytes=p['replay_bytes'],guard=guard,allow_updates=False)
        digest=learner.parameter_digest();rng=torch.Generator().manual_seed(42).get_state()
        def release():
            F.FinePolicyMixin._rows.cache_clear();A.CausalAdapter._rows.cache_clear();gc.collect();guard()
        def restore(raw,factor):
            a=(H.FactorizedAdapter if factor else I.IncrementalSharedAdapter)(guard=guard)
            a.__dict__.update(pickle.loads(raw)['public_state']);return a
        def timed(fn,*args):
            guard();start=time.perf_counter();value=fn(*args);elapsed=time.perf_counter()-start;guard();return value,elapsed
        def flat_step(owner):
            menu=I.IncrementalSharedMenu(owner);learner.buffer.clear();learner.buffer_bytes=0;learner.generator.set_state(rng)
            index,lp,value=learner.select_menu(menu,record=True)
            return menu,index,lp,value,learner.buffer[-1]['payload']
        def hierarchy_step(owner,actual=False):
            learner.generator.set_state(rng)
            result=(H.select if actual else H.select_free)(learner,owner)
            blob=H.encode(result[1])
            assert len(blob)<=p['replay_bytes']
            return result,blob
        def check_record(row):
            with torch.no_grad():lp,value=H.replay(learner.model,row)
            assert float(lp)==row['log_prob'] and float(value)==row['value']
            blob=H.encode(row);n,m=struct.unpack_from('<QQ',blob)
            assert blob[16:16+n]==row['root_payload'] and blob[16+n:]==(row['child_payload'] or b'') and len(blob)==16+n+m
            return len(blob)
        def validate(flat_owner,owner,name,step):
            flat,ft=timed(flat_step,flat_owner)
            (sample,blob),ht=timed(hierarchy_step,owner)
            action,row,root,child,times=sample;menu=flat[0]
            assert root.view.rows==menu.view.rows and root.view.cohorts==menu.view.cohorts
            assert len(root.cohorts)==len(menu.blocks)
            for i,(starts,_,_) in enumerate(menu.blocks):
                j=starts[0]
                assert root.menu.action(i)==menu.action(j),'first original legal witness'
                assert root.menu.feature_bytes[root.menu.inverse[i]]==menu.feature_bytes[menu.inverse[j]],'real witness feature bits'
            assert root.menu.action(root.menu.size-1)==menu.view.advance
            with torch.no_grad():
                d=CountedDistribution(learner.model,root.menu.features,root.menu.multiplicities)
                assert abs(float((root.menu.multiplicities.double()*d.individual_log_probs.exp()).sum())-1)<1e-12
                assert torch.isfinite(d.individual_log_probs).all()
                if child is not None:
                    cd=CountedDistribution(learner.model,child.features,child.multiplicities)
                    assert abs(float((child.multiplicities.double()*cd.individual_log_probs.exp()).sum())-1)<1e-12
                    block=root.menu.action(row['root_index']).ue_ids
                    assert all(a.ue_ids==block for a in child.options)
                    expected=tuple(a for a in menu.view.for_cohort(root.cohorts[row['root_index']]))
                    assert child.options==expected
            assert action in menu.view and math.isfinite(row['log_prob'])
            check_record(row)
            # Actual common maintenance may be active; FREE stress samples
            # above are never committed when that would bypass its contract.
            (oldmenu,meta),oldbuild=timed(C.applied_menu,flat_owner)
            learner.generator.set_state(rng);oldstats,oldsample=timed(learner.select_menu,oldmenu)
            (actual,actual_blob),actualtime=timed(hierarchy_step,owner,True)
            selected,record,actualroot,actualchild,actualtimes=actual
            assert selected in flat_owner.menu();check_record(record)
            if meta['mode']=='MAINTENANCE':
                assert record['mode']=='MAINTENANCE' and record['target_ue']==meta['target_ue']
                assert actualchild.options==oldmenu.options and pack(actualchild)==pack(oldmenu)
                assert selected==oldmenu.action(oldstats[0]) and record['log_prob']==oldstats[1] and record['value']==oldstats[2]
            else:assert record['mode']=='FREE_FACTORIZED'
            assert flat_owner.rule_select()==owner.rule_select(),'unchanged same-authority reference'
            cases.append(dict(root=name,step=step,used=owner.used,physical_rows=menu.size,root_rows=root.menu.size,
                selected_child_rows=child.size if child else 0,flat_seconds=ft,factorized_seconds=ht,speedup=ft/ht,
                factor_sections=times,witness_work=dict(root.work),record_bytes=len(blob),old_flat_record_bytes=len(flat[-1]),
                actual_mode=record['mode'],actual_seconds=actualtime,old_actual_seconds=oldbuild+oldsample,
                actual_record_bytes=len(actual_blob),selected=selected.action_id,
                witnesses_all_original_and_features_exact=True,selected_condition_complete=True,
                root_and_selected_child_mass=True,joint_log_prob_replay_exact=True,reference_action_unchanged=True,
                old_flat_probability_equivalence=False))
            atomic(OUT/'partial.json',dict(cases=cases,coverage=coverage));guard()
            return selected,root,actualroot,actualchild,menu
        for name,steps in p['roots'].items():
            phase=name;raw=(FULL/f'full/public_roots/{name}.pkl').read_bytes()
            assert sha(FULL/f'full/public_roots/{name}.pkl')==read(FULL/f'full/public_roots/{name}.json')['sha256']
            flat_owner=restore(raw,False);owner=restore(raw,True)
            for step in range(steps):
                selected,root,actualroot,actualchild,menu=validate(flat_owner,owner,name,step)
                if step==0 and name in p['calibration_gate']['roots']:
                    # Disposable support-only clone: never warms timed state.
                    disposable=restore(raw,True);tree=H.FreeRoot(disposable);count=0;hasher=hashlib.sha256()
                    for i,cohort in enumerate(tree.cohorts):
                        guard();options=tree.view.for_cohort(cohort);start=menu.blocks[i][0][0];end=menu.ends[i]
                        assert len(options)==end-start and options[0]==tree.menu.action(i)
                        for j,action in enumerate(options):
                            assert action==menu.action(start+j)
                            hasher.update((action.action_id+'\n').encode());count+=1
                        disposable._inc_cohorts.clear()
                    assert count+1==menu.size
                    coverage.append(dict(root=name,all_canonical_actions=count+1,all_children_nonempty=True,
                        full_ordered_partition_equal=True,action_id_chain_sha256=hasher.hexdigest(),
                        timing_state_not_warmed=True))
                    del disposable,tree;release()
                if selected.kind=='advance':break
                flat_owner.commit(selected);owner.commit(selected)
                for stale in (root.menu,actualroot.menu if actualroot else actualchild):
                    try:stale.action(0)
                    except RuntimeError as exc:assert str(exc)=='STALE_SHARED_MENU_AFTER_COMMIT_OR_OBSERVE'
                    else:raise AssertionError('stale after commit')
            for a in (flat_owner,owner):a.observe(a.tick)
            assert not owner._factor_witness
            validate(flat_owner,owner,name+'_same_tick_observe',0)
            del flat_owner,owner,root,actualroot,actualchild,menu;release()
        phase='strict_feedback_recovery'
        flat_owner=I.IncrementalSharedAdapter(guard=guard);owner=H.FactorizedAdapter(guard=guard)
        for a in (flat_owner,owner):a.observe(0)
        full=next(a for a in flat_owner.menu() if a.kind=='full' and a.ue_ids[0]>=4)
        for a in (flat_owner,owner):a.commit(full)
        v=dict(full.payload);receipt=A.span(v['epoch'],v['slot'],v['symbol'])[1]+A.DECODE
        failure=dict(ue=full.ue_ids[0],kind='PUSCH',grant_id=v['grant_id'],pid=v['pid'],crc='FAIL_OR_DTX',bsr=(),rlc=(),complete_protocols=())
        for a in (flat_owner,owner):
            a.observe(receipt,((receipt,failure),));assert not a._states[full.ue_ids[0]].recoveries
            a.observe(receipt+1);assert a._states[full.ue_ids[0]].recoveries
            a.observe(next(t for t in A.control_ticks() if t>receipt))
        validate(flat_owner,owner,'strict_recovery',0)
        tree=H.FreeRoot(owner);target=next(i for i,c in enumerate(tree.cohorts) if full.ue_ids[0] in c.ue_ids)
        child=tree.conditional(target);assert any(a.kind=='recovery' for a in child.options)
        assert any(dict(a.payload).get('mode')=='new' for a in child.options)
        recovery_support=dict(complete_child=child.size,recovery_count=sum(a.kind=='recovery' for a in child.options),
            all_recovery_PID_NDI_and_origin_from_existing_menu=True)
        assert learner.parameter_digest()==digest and learner.updates==0 and all(t.grad is None for t in learner.model.parameters())
        for fn in (H.update,learner.update):
            try:fn()
            except ValueError:pass
            else:raise AssertionError('updates permitted')
        calibration=[]
        for name in p['calibration_gate']['roots']:
            chain=[c for c in cases if c['root']==name]
            oldsum=sum(c['flat_seconds'] for c in chain);newsum=sum(c['factorized_seconds'] for c in chain)
            calibration.append(dict(root=name,states=len(chain),flat_chain_seconds=oldsum,factorized_chain_seconds=newsum,
                chain_speedup=oldsum/newsum,cold_speedup=chain[0]['speedup'],
                cold_flat_seconds=chain[0]['flat_seconds'],cold_factorized_seconds=chain[0]['factorized_seconds']))
        worth=all(c['cold_speedup']>=3 and c['chain_speedup']>=1005/410 for c in calibration) and statistics.median(c['chain_speedup'] for c in calibration)>=3
        result=dict(status='COMPLETE_FACTORIZED_SUPPORT_PROBABILITY_COST_PREFLIGHT',complete=True,cases=cases,coverage=coverage,
            calibration=calibration,worth_next_full_cost_attempt=worth,recovery_support=recovery_support,
            all_action_permissions_preserved=True,policy_law_changed=True,shared_actor_no_new_hyperparameters=True,
            initial_policy_digest=digest,final_policy_digest=learner.parameter_digest(),parameters_unchanged=True,
            optimizer_updates=0,backward_calls=0,full_episodes=0,EVAL_access=False,training_ready=False,
            training_update_decoder_implemented=False,entropy_scope='no joint entropy claim; old coefficient0 unchanged',
            method_quality_or_business_comparison=None)
    except BaseException as exc:
        result=dict(status='INCOMPLETE_FACTORIZED_PREFLIGHT_STOP',complete=False,phase=phase,reason=str(exc),traceback=traceback.format_exc(),
            cases=cases,coverage=coverage,worth_next_full_cost_attempt=False,optimizer_updates=0,backward_calls=0,full_episodes=0,EVAL_access=False,training_ready=False)
    atomic(OUT/'results.json',result)
    return 0 if result['complete'] else 1


if __name__=='__main__':
    if sys.argv[1]=='freeze':freeze()
    elif sys.argv[1]=='prepare':prepare()
    elif sys.argv[1]=='worker':sys.exit(worker(float(sys.argv[2])))


