"""Bounded forensic replay and fixed public-menu diagnosis; never train."""
import time
ENTER=time.perf_counter()
import json,struct,sys,traceback
from collections import Counter
from pathlib import Path
from r20_6g_tsn.research.kj1_durable_meter_v1 import atomic,read,sha
ROOT=Path(__file__).resolve().parents[2]
SOURCE=ROOT/'r20_6g_tsn/artifacts/standard_nr_kj1_windowless_evaluation_v1_20261031'
BOUNDARY=ROOT/'r20_6g_tsn/artifacts/standard_nr_kj1_phase_boundary_e1_v1_20261031'
OUT=ROOT/'r20_6g_tsn/artifacts/kj1_sr_policy_diagnosis_v1_20261031'
MODULE='r20_6g_tsn.research.kj1_sr_policy_diagnosis_v1'

def prepare():
    if (OUT/'protocol.json').exists():raise FileExistsError('one diagnostic attempt')
    original=read(SOURCE/'protocol.json');old=read(SOURCE/'review.json')['cost']
    inputs={('THESIS_GOALS.md' if f=='goals.md' else f):h for f,h in original['inputs'].items()}
    extra=[Path(__file__),OUT/'PLAN.md',SOURCE/'protocol.json',SOURCE/'results.json',SOURCE/'review.json',
        SOURCE/'private_scope_snapshot.json',SOURCE/'EVAL_FINAL_RL/actions.jsonl',
        ROOT/'r20_6g_tsn/tools/start_windowless_python_task.ps1']
    checkpoints=dict(INIT=ROOT/'r20_6g_tsn/artifacts/standard_nr_kj1_factorized_collection_v2_20261030/collection_session.pt',
        UPDATE0=ROOT/read(BOUNDARY/'protocol.json')['recovery']['checkpoint_path'],
        LAST=ROOT/original['recovery']['checkpoint_path'])
    for file in extra+list(checkpoints.values()):inputs[file.relative_to(ROOT).as_posix()]=sha(file)
    for f,h in inputs.items():assert sha(ROOT/f)==h,f
    protocol=dict(authorization='User approved diagnosis, necessary implementation repair and targeted validation; no full rerun or training',
        inputs=inputs,wall_cap_seconds=120,attempts=1,inherited=old,
        checkpoints={k:str(v.relative_to(ROOT)) for k,v in checkpoints.items()},
        fixed_training_mixed_menus=8,fixed_live_mixed_menus=8,original=original,
        source_goal_alias=dict(old='goals.md',new='THESIS_GOALS.md',body_unchanged=True),
        scientific_training_authorized=False,no_tuning=True,no_new_business_comparison=True)
    atomic(OUT/'protocol.json',protocol)
    atomic(OUT/'spec.json',dict(module=MODULE,args=['worker'],workload='AUTHORIZED_SR_FORENSIC_PREFIX_AND_PUBLIC_MENUS',
        wall_cap_seconds=120,cooperative_grace_seconds=2,journal_interval_seconds=1,aggregate_RSS_bytes=2*1024**3,
        inherited_lower=old['cumulative_charge_lower_seconds'],inherited_occupancy=old['cumulative_conservative_occupancy_seconds'],
        inherited_evidence=str(OUT/'protocol.json'),inherited_evidence_sha256=sha(OUT/'protocol.json'),
        source_sha256=sha(ROOT/'r20_6g_tsn/research/kj1_durable_meter_v5.py'),
        progress_journal_source_sha256=sha(ROOT/'r20_6g_tsn/research/kj1_progress_journal_v1.py'),
        billing_entry_perf=ENTER,billing_entry_utc_ns=time.time_ns(),business_endpoint_accesses=0,
        forensic_prefix_replays_authorized=1))
    atomic(OUT/'binding.json',dict(spec_sha256=sha(OUT/'spec.json')))

def worker():
    from r20_6g_tsn.research.kj1_progress_journal_v1 import AppendProgress
    p=read(OUT/'protocol.json');spec=read(OUT/'spec.json');deadline=spec['billing_entry_perf']+115
    log=AppendProgress(OUT/'progress.jsonl');phase='IMPORT';next_report=0.;progress=0
    result=dict(complete=False,diagnostic_complete=False,optimizer_updates=0,new_full_business_evaluations=0,
        forensic_prefix_replays=0,training_authorized=False,model_changed=False)
    def guard():
        nonlocal next_report
        now=time.perf_counter()
        if now>=deadline:raise TimeoutError('DIAGNOSTIC_WALL')
        if (OUT/'STOP_REQUEST.json').exists():raise RuntimeError('COOPERATIVE_STOP')
        if now>=next_report:
            log.publish(dict(phase=phase,optimizer_updates=0,records=progress));next_report=now+1
    try:
        for f,h in p['inputs'].items():assert sha(ROOT/f)==h,f
        guard()
        import torch
        from r20_6g_tsn.research.standard_nr_kj1_rl_learner_v1 import CandidateActorCritic
        from r20_6g_tsn.research.standard_nr_kj1_shared_distribution_v1 import CountedDistribution,unpack
        from r20_6g_tsn.research.kj1_frozen_last_evaluation_v1 import _DeterministicFixture,restore_and_validate,assert_unchanged
        from r20_6g_tsn.research import standard_nr_kj1_runtime_v1 as R
        from r20_6g_tsn.research import standard_nr_kj1_public_model_v1 as M
        from r20_6g_tsn.research import standard_nr_kj1_fine_dg_v1 as F
        from r20_6g_tsn.research import standard_nr_kj1_empty_menu_shortcut_v1 as H
        from r20_6g_tsn.research import standard_nr_kj1_common_runner_v1 as C
        from r20_6g_tsn.research import standard_nr_kj1_sr_successor_v1 as S
        from r20_6g_tsn.research.standard_nr_kj1_controllers_v1 import Action
        torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
        profile=read(R.PROFILE);assert sha(R.PARENT)==profile['bindings']['parent_design_sha256']
        # Match the original evaluated entry's frozen profile override. Its
        # historical goals reference predates the governance/body migration.
        assert sha(ROOT/'THESIS_GOALS.md')==p['inputs']['THESIS_GOALS.md']
        R.load_profile=M.load_profile=lambda:json.loads(json.dumps(profile))
        policy,session=restore_and_validate(p['original'],guard,OUT)
        models={};model_boundaries={}
        for name,path in p['checkpoints'].items():
            state=torch.load(ROOT/path,map_location='cpu',weights_only=True)
            assert state['complete'] is True
            model=CandidateActorCritic(24,state['config']['hidden_dims']);model.load_state_dict(state['model']);model.eval()
            models[name]=model
            model_boundaries[name]=dict(updates=state['updates'],complete=state['complete'],sha256=sha(ROOT/path))
        result['inspected_model_boundaries']=model_boundaries
        def inspect(model,menu):
            guard()
            with torch.no_grad():
                d=CountedDistribution(model,menu.features,menu.multiplicities)
                inverse=torch.tensor(list(menu.inverse),dtype=torch.long)
                expanded=d.logits[inverse];chosen=menu.deterministic_index(d.logits)
                assert chosen==int(torch.argmax(expanded))
                probabilities=d.individual_log_probs.exp()[inverse]
                assert abs(float(probabilities.sum())-1)<1e-12
                assert torch.allclose(probabilities,torch.softmax(expanded.double(),0),atol=1e-14,rtol=1e-12)
                full=menu.features[:,1]==1;small=menu.features[:,0]==1
                return dict(rows=menu.size,small_rows=int(menu.multiplicities[small].sum()),
                    full_rows=int(menu.multiplicities[full].sum()),
                    small_probability=float(d.group_probs[small].sum()),full_probability=float(d.group_probs[full].sum()),
                    chosen_kind='small' if float(menu.features[menu.inverse[chosen],0])==1 else 'full',
                    index=chosen,full_minus_small_best_logit=float(d.logits[full].max()-d.logits[small].max()),
                    expanded_index_and_probabilities_match=True)
        phase='TRAIN_PUBLIC_MENUS';fixed=[]
        with (BOUNDARY/'TRAIN_1/replay_records.jsonl').open(encoding='utf-8') as metadata, (BOUNDARY/'TRAIN_1/replay_payloads.bin').open('rb') as payloads:
            for line in metadata:
                guard();row=json.loads(line)
                if row['mode']!='MAINTENANCE':continue
                payloads.seek(row['offset']);length=struct.unpack('<Q',payloads.read(8))[0]
                assert length==row['payload_bytes'];frame=payloads.read(length)
                a,b=struct.unpack_from('<QQ',frame);assert b==0 and len(frame)==16+a
                menu=_DeterministicFixture(frame[16:])
                if not ((menu.features[:,0]==1).any() and (menu.features[:,1]==1).any()):continue
                fixed.append(dict(tick=row['tick'],used=row['used'],target_ue=row['target_ue'],
                    models={name:inspect(model,menu) for name,model in models.items()}))
                if len(fixed)==8:break
        assert len(fixed)==8;atomic(OUT/'training_menu_diagnosis.json',fixed)
        phase='FORENSIC_FIXED_ACTION_REPLAY';result['forensic_prefix_replays']=1
        class ForensicRunner:
            inject_sources=C.CommonRunner.inject_sources
            def __init__(self):
                self.runtime=F.FineRuntime(mode='IDEAL_STRUCTURE');self.public=H.FactorizedAdapter(guard=guard)
                self._source_rows={};self.cursor=0
            def advance(self,point):
                self.runtime.advance(point);records=[]
                while self.cursor<len(self.runtime._public) and self.runtime._public[self.cursor][0]<point:
                    records.append(self.runtime._public[self.cursor]);self.cursor+=1
                self.public.observe(point,records)
        runner=ForensicRunner();tape=ROOT/p['original']['recovery']['eval_tape_path']
        assert sha(tape)==p['original']['recovery']['eval_tape_sha256']
        runner.inject_sources(tuple(json.loads(x) for x in tape.read_text('utf-8').splitlines()),guard)
        actions=[json.loads(x) for x in (SOURCE/'EVAL_FINAL_RL/actions.jsonl').read_text('utf-8').splitlines()]
        expected=read(SOURCE/'private_scope_snapshot.json')['snapshot'];index=0;live=[];window=[];caught=None
        with (OUT/'public_fault_window.jsonl').open('x',encoding='utf-8') as windowlog:
            try:
                for point in C.control_ticks():
                    guard();assert point<=245*R.MS
                    runner.advance(point)
                    while index<len(actions) and actions[index]['tick']==point:
                        guard();row=actions[index];assert row['used']==runner.public.used
                        action=Action(row['action_id'],row['kind'],tuple(row['ue_ids']),tuple(row['action_payload'].items()))
                        assert action in runner.public.menu(),'recorded action is no longer physical'
                        target,options=H.maintenance_options(runner.public)
                        if options:assert action in options,'recorded actor bypassed common maintenance'
                        if len(live)<8 and options and {x.kind for x in options}>={'small','full'}:
                            menu=H.original.ListMenu(runner.public,options)
                            observation=inspect(policy.model,menu)
                            chosen,_,_=policy.select_menu(menu,deterministic=True,record=False)
                            assert chosen==observation['index'] and menu.action(chosen)==action
                            live.append(dict(tick=point,used=row['used'],target_ue=target,**observation))
                        if 235*R.MS<=point:
                            covered={u for u,t in runner.public._cleanup_new.values() if t>=point}
                            owed=sorted((q[0],u) for u,q in runner.public._cleanup_SR.items() if q and u not in covered)
                            own=tuple(a for a in runner.public.menu().for_ue(7408) if dict(a.payload).get('mode')=='new')
                            item=dict(tick=point,used=row['used'],action_ue=row['ue_ids'],action_kind=row['kind'],
                                common_target=target,owed_count=len(owed),oldest_owed=owed[0] if owed else None,
                                ue7408_pending=list(runner.public._cleanup_SR.get(7408,())),
                                ue7408_covered=7408 in covered,ue7408_legal_kinds=dict(Counter(a.kind for a in own)))
                            window.append(item);windowlog.write(json.dumps(item)+'\n')
                        index+=1;progress=index
                        if action.kind=='advance':break
                        runner.runtime.commit_action(action);runner.public.commit(action)
            except S.SrScopeExit as error:caught=error.snapshot
        assert index==len(actions)==3448
        assert caught==expected,'forensic replay did not reproduce the exact registered failure'
        assert len(live)==8
        atomic(OUT/'live_menu_diagnosis.json',live);atomic(OUT/'reproduced_snapshot.json',caught)
        assert_unchanged(policy,session,p['original']['recovery'])
        result.update(complete=True,diagnostic_complete=True,status='EXACT_SR_FAILURE_REPRODUCED__DECODER_AND_MAINTENANCE_CHECKS_PASS',
            replay_actions=index,training_public_menus=len(fixed),live_menus=len(live),
            common_maintenance_respected=True,all_recorded_actions_still_physical=True,
            same_fault_and_costs=True,model_optimizer_generator_unchanged=True,
            stop_ue=caught['ue'],stop_tick=caught['tick'],future_business_recovery_authorized=False)
    except BaseException as error:result.update(status='DIAGNOSIS_INCOMPLETE',reason=str(error),traceback=traceback.format_exc())
    atomic(OUT/'results.json',result);log.close()
    return 0 if result['diagnostic_complete'] else 1

if __name__=='__main__':
    if sys.argv[1]=='prepare':prepare()
    elif sys.argv[1]=='worker':sys.exit(worker())
    else:raise ValueError('unknown command')
