"""One authorized engineering recovery for the output-size scan race.

Reuse frozen LAST/EVAL0 from empty environments; inherit every failed charge
inside the original4380/4200/180 caps. Old attempts and sources are immutable.
"""
import time
ENTER=time.perf_counter()
from collections import Counter, defaultdict
import ast
import contextlib
import gc
import hashlib
import json
import math
from pathlib import Path
import sys
import traceback
import types
from r20_6g_tsn.research.kj1_durable_meter_v1 import atomic,read,sha
from r20_6g_tsn.research.kj1_output_size_scan_v1 import output_size_bytes

ROOT=Path(__file__).resolve().parents[2]
PREV=ROOT/'r20_6g_tsn/artifacts/standard_nr_kj1_evaluation_remainder_v1_20261031'
OUT=ROOT/'r20_6g_tsn/artifacts/standard_nr_kj1_evaluation_recovery_v1_20261031'
MODULE='r20_6g_tsn.research.standard_nr_kj1_evaluation_recovery_v1'
ORIGINAL=ROOT/'r20_6g_tsn/research/standard_nr_kj1_evaluation_remainder_v1.py'
HELPER=ROOT/'r20_6g_tsn/research/kj1_frozen_last_evaluation_v1.py'
SCAN=ROOT/'r20_6g_tsn/research/kj1_output_size_scan_v1.py'
OVERHEAD='integration_data_import_save_closeout'
EVAL_PHASES=('EVAL_RULE','EVAL_FINAL_RL')


def cumulative_seconds(seconds,p):
    names=(OVERHEAD,*EVAL_PHASES)
    if set(seconds)-set(names):raise ValueError('unregistered recovery phase')
    prior=p['budget']['phase_spent_before_recovery']
    return {name:seconds.get(name,0.)+prior[name] for name in names}


def validate_inherited_budget(p,checker):
    prior=p['budget']['phase_spent_before_recovery']
    evaluation_remaining=4200-sum(prior[k] for k in EVAL_PHASES)
    common_active_remaining=170-prior[OVERHEAD]
    cases=[({},0.,1.,None),
        ({'EVAL_RULE':1801.},0.,1.,None),
        ({'EVAL_RULE':evaluation_remaining-.001},0.,1.,None),
        ({'EVAL_RULE':evaluation_remaining},0.,1.,'PHASE_WALL:EVAL_SHARED_4200'),
        ({'EVAL_RULE':2000.,'EVAL_FINAL_RL':evaluation_remaining-2000.+.001},0.,1.,'PHASE_WALL:EVAL_SHARED_4200'),
        ({OVERHEAD:common_active_remaining-.001},0.,1.,None),
        ({OVERHEAD:common_active_remaining},0.,1.,'PHASE_WALL:'+OVERHEAD),
        ({},1.,1.,'E1_TOTAL_WALL')]
    for fresh,now,deadline,expected in cases:
        observed=None
        try:checker(cumulative_seconds(fresh,p),now,deadline)
        except (TimeoutError,ValueError) as error:observed=str(error)
        assert observed==expected,(fresh,observed,expected)
    old=read(PREV/'budget_validation.json')
    assert old['status']=='PASS' and old['cases']==13
    return dict(status='PASS',new_inherited_offset_cases=len(cases),prior_cases_reused=13,
        prior_evidence_sha256=sha(PREV/'budget_validation.json'),
        inherited_evaluation_seconds=sum(prior[k] for k in EVAL_PHASES),
        inherited_common_seconds=prior[OVERHEAD],shared_cap_not_reset=True,common_cap_not_reset=True,
        new_future_wall_cap_seconds=p['budget']['new_future_wall_cap_seconds'])


def static_binding():
    old=ast.parse(ORIGINAL.read_text(encoding='utf-8'))
    new=ast.parse(Path(__file__).read_text(encoding='utf-8'))
    def nested(tree,name):
        matches=[x for x in ast.walk(tree) if isinstance(x,(ast.FunctionDef,ast.ClassDef)) and x.name==name]
        assert len(matches)==1,name
        return ast.dump(matches[0],include_attributes=False)
    identical=['Runner','rollout','save_session','timed','switch','stage','tape']
    for name in identical:assert nested(old,name)==nested(new,name),name
    calls=[x for x in ast.walk(new) if isinstance(x,ast.Call)]
    rolls=[x for x in calls if isinstance(x.func,ast.Name) and x.func.id=='rollout']
    assert [(x.args[0].value,x.args[2].value) for x in rolls]==[('EVAL_RULE','EVAL/0'),('EVAL_FINAL_RL','EVAL/0')]
    assert not any(isinstance(x.func,ast.Attribute) and x.func.attr in ('update_episode','backward','step') for x in calls)
    for file in (HELPER,SCAN):compile(file.read_text(encoding='utf-8'),str(file),'exec')
    return dict(unchanged_AST=identical,training_calls=0,
        changes=['output-size scanner','inherit failed total/evaluation/common costs','bounded filesystem gate'],
        previous_entry_sha256=sha(ORIGINAL),dynamic_gate='required before new empty EVAL environments')


def freeze():
    if (OUT/'protocol.json').exists():raise FileExistsError('one engineering recovery only')
    old=read(PREV/'protocol.json');review=read(PREV/'review.json');cost=review['cost']
    result=read(PREV/'results.json');settle=read(PREV/'settlement.json')
    assert not result['complete'] and result['phase']=='EVAL_RULE'
    assert 'fees_latest.json.tmp' in result['reason'] and 'FileNotFoundError' in result['traceback']
    assert settle['final'] and settle['target_return_code']==1 and review['task_cleanup']['removed']
    assert review['stopped_policy_review']['model_optimizer_generator_exact_to_LAST']
    assert review['all_incurred_optimizer_updates']==10387 and result['optimizer_updates']==0
    assert cost['new_recorded_seconds']==cost['evaluation_shared_seconds']+cost['common_including_supervisor_tail_seconds']
    assert cost['same_E1_identity_authorized_cap_seconds']==old['budget']['identity_total_cap_seconds']
    inputs=dict(old['inputs'])
    for file,digest in inputs.items():assert sha(ROOT/file)==digest,file
    files=[Path(__file__),SCAN,OUT/'PLAN.md',
        *[PREV/n for n in ('protocol.json','launch.json','results.json','review.json','REPORT.md','settlement.json',
            'task_cleanup.json','budget_validation.json','restore_validation.json','stopped_forensic_state.pt',
            'EVAL_RULE/actions.jsonl','EVAL_RULE/results.json','data/EVAL_0/manifest.json')]]
    for file in files:inputs[file.relative_to(ROOT).as_posix()]=sha(file)
    spent={OVERHEAD:cost['common_including_supervisor_tail_seconds'],
        'EVAL_RULE':cost['evaluation_shared_seconds'],'EVAL_FINAL_RL':0.}
    remaining=4380-cost['new_recorded_seconds']
    assert remaining==cost['new_4380_package_remaining_seconds']
    p=dict(id='KJ1_SAME_E1_OUTPUT_SCAN_ENGINEERING_RECOVERY_20261031',
        authorization='User explicitly requested the proposed narrow scan fix, non-business gate and one recovery inside existing balance; no budget increase, no training, empty environments, checks every9min',
        diagnostic_identity=old['diagnostic_identity'],same_original_diagnostic=True,
        old_stops_and_fees_preserved=True,engineering_recovery_number=1,
        inputs=inputs,design=old['design'],learning=old['learning'],seed=old['seed'],
        recovery=old['recovery'],inherited=cost,static_binding=static_binding(),
        budget=dict(new_future_wall_cap_seconds=remaining,original_package_cap_seconds=4380,
            failed_attempt_charged_seconds=cost['new_recorded_seconds'],
            phase_spent_before_recovery=spent,evaluation_shared_cap_seconds=4200,common_cap_seconds=180,
            evaluation_remaining_seconds=4200-cost['evaluation_shared_seconds'],
            common_remaining_seconds=180-cost['common_including_supervisor_tail_seconds'],
            planning_shares_not_hard_caps=dict(EVAL_RULE=1800,EVAL_FINAL_RL=2400),
            original_identity_spent_seconds=cost['same_E1_identity_spent_seconds'],
            identity_total_cap_seconds=cost['same_E1_identity_authorized_cap_seconds'],
            no_budget_reset_or_increase=True,closeout_reserve_seconds=10),
        scientific_training_authorized=False,evaluation_authorized=True,attempts=1,output_bytes=old['output_bytes'],
        no_tuning=True,no_automatic_retry=True,
        stop='any failed gate,exception,shared/common/total cap,resource,numeric,data,SR or scientific scope exit stops this recovery',
        meter='v5;new optimizer steps0,lifetime6604,all historical10387;inherit all previous fees',
        interpretation=old['interpretation'])
    atomic(OUT/'protocol.json',p)
    atomic(OUT/'launch.json',dict(protocol_sha256=sha(OUT/'protocol.json'),registration_seconds=time.perf_counter()-ENTER,
        registered_utc_ns=time.time_ns()))


def verify():
    p=read(OUT/'protocol.json')
    assert sha(OUT/'protocol.json')==read(OUT/'launch.json')['protocol_sha256']
    for file,digest in p['inputs'].items():assert sha(ROOT/file)==digest,file
    assert not p['scientific_training_authorized'] and p['evaluation_authorized']
    return p


def prepare():
    p=verify();reg=read(OUT/'launch.json')['registration_seconds'];start=ENTER
    remaining=p['budget']['new_future_wall_cap_seconds']
    if (OUT/'spec.json').exists():raise FileExistsError('no attempt reuse')
    atomic(OUT/'spec.json',dict(module=MODULE,args=['worker',str(start+remaining-reg-10)],
        workload='AUTHORIZED_SINGLE_SCAN_FIX_PAIRED_EVALUATION_RECOVERY',
        wall_cap_seconds=remaining-reg,cooperative_grace_seconds=2,journal_interval_seconds=1,
        aggregate_RSS_bytes=2*1024**3,inherited_lower=p['inherited']['cumulative_charge_lower_seconds']+reg,
        inherited_occupancy=p['inherited']['cumulative_conservative_occupancy_seconds']+reg,
        inherited_evidence=str(OUT/'protocol.json'),inherited_evidence_sha256=sha(OUT/'protocol.json'),
        source_sha256=sha(ROOT/'r20_6g_tsn/research/kj1_durable_meter_v5.py'),
        progress_journal_source_sha256=sha(ROOT/'r20_6g_tsn/research/kj1_progress_journal_v1.py'),
        launcher_sha256=sha(ROOT/'r20_6g_tsn/tools/start_persistent_python_task.ps1'),
        wrapper_sha256=sha(ROOT/'r20_6g_tsn/research/jf_r20_persistent_task_wrapper_v1.py'),
        billing_entry_perf=start,billing_entry_utc_ns=time.time_ns(),business_endpoint_accesses=None,
        inherited_optimizer_updates=10387,restored_policy_updates=6604,
        optimizer_count_scope='NEW0;policy lifetime6604;all historical paid10387'))
    atomic(OUT/'binding.json',dict(spec_sha256=sha(OUT/'spec.json')))


def worker(deadline):
    p=verify();spec=read(OUT/'spec.json');reg=read(OUT/'launch.json')['registration_seconds']
    from r20_6g_tsn.research.kj1_progress_journal_v1 import AppendProgress
    publisher=AppendProgress(OUT/'progress.jsonl')
    overhead='integration_data_import_save_closeout'
    phase=overhead;phase_start=spec['billing_entry_perf'];spent=defaultdict(float);spent[overhead]=reg
    policy=runner=session=None;completed=[];rollouts={};accesses=[];next_check=next_progress=0.
    selections=grants=0;timings=defaultdict(float);failure=None
    def clocked():return dict(spent,**{phase:spent[phase]+time.perf_counter()-phase_start})
    def guard():
        nonlocal next_check,next_progress
        now=time.perf_counter()
        check_budget(cumulative_seconds(clocked(),p),now,deadline)
        if now<next_check:return
        next_check=now+.1
        if (OUT/'STOP_REQUEST.json').exists():raise RuntimeError('COOPERATIVE_STOP')
        if now>=next_progress:
            if output_size_bytes(OUT)>p['output_bytes']:raise RuntimeError('OUTPUT_CAP')
            publisher.publish(dict(phase=phase,phase_seconds=clocked(),
                current_tick=getattr(getattr(runner,'runtime',None),'tick',None),selections=selections,grants=grants,
                optimizer_updates=policy.updates-6604 if policy else 0,
                policy_lifetime_optimizer_updates=policy.updates if policy else None,
                all_incurred_optimizer_updates=10387+(policy.updates-6604 if policy else 0),
                completed_episode_updates=policy.completed_episode_updates if policy else 0,
                completed_phases=completed,timings=dict(timings)))
            next_progress=now+1
    def switch(name,checked=True):
        nonlocal phase,phase_start
        if checked:guard()
        now=time.perf_counter();spent[phase]+=now-phase_start;phase=name;phase_start=now
        if checked:guard()
    @contextlib.contextmanager
    def stage(name):
        switch(name)
        try:yield
        except BaseException:raise
        else:
            guard();completed.append(name);switch(overhead)
    def timed(label,fn,*args,**kwargs):
        guard();t=time.perf_counter()
        try:return fn(*args,**kwargs)
        finally:timings[label]+=time.perf_counter()-t
    try:
        import torch
        from r20_6g_tsn.research import standard_nr_kj1_empty_menu_shortcut_v1 as H
        from r20_6g_tsn.research.standard_nr_kj1_factorized_collection_v2 import MacroStore
        from r20_6g_tsn.research import standard_nr_kj1_common_runner_v1 as C
        from r20_6g_tsn.research import standard_nr_kj1_development_tape_v1 as D
        from r20_6g_tsn.research import standard_nr_kj1_runtime_v1 as R
        from r20_6g_tsn.research import standard_nr_kj1_public_model_v1 as M
        from r20_6g_tsn.research import standard_nr_kj1_sr_successor_v1 as S
        from r20_6g_tsn.research import standard_nr_kj1_fine_dg_v1 as F
        from r20_6g_tsn.research import standard_nr_kj1_causal_adapter_v1 as A
        torch.set_num_threads(1)
        profile=read(R.PROFILE);assert sha(R.PARENT)==profile['bindings']['parent_design_sha256']
        R.load_profile=M.load_profile=lambda:json.loads(json.dumps(profile))
        S.FAULT_SINK=lambda snapshot:atomic(OUT/'private_scope_snapshot.json',dict(phase=phase,snapshot=snapshot))
        from r20_6g_tsn.research.kj1_frozen_last_evaluation_v1 import (
            restore_and_validate,assert_unchanged,check_budget)
        from r20_6g_tsn.research.kj1_output_size_scan_v1 import validate_scan
        atomic(OUT/'budget_validation.json',validate_inherited_budget(p,check_budget))
        atomic(OUT/'output_scan_validation.json',validate_scan(OUT/'scan_fixture',guard))
        policy,session=restore_and_validate(p,guard,OUT)
        assert policy.updates==6604 and policy.completed_episode_updates==2
        assert policy.frozen and not policy.allow_updates and not policy.buffer

        class Runner:
            inject_sources=C.CommonRunner.inject_sources
            evaluate=C.CommonRunner.evaluate
            def __init__(self):
                self.runtime=F.FineRuntime(mode='IDEAL_STRUCTURE');self.public=H.FactorizedAdapter(guard=guard)
                self._source_rows={};self.costs=Counter();self.cursor=0
            def advance(self,point):
                timed('environment_events',self.runtime.advance,point);records=[]
                while self.cursor<len(self.runtime._public) and self.runtime._public[self.cursor][0]<point:
                    records.append(self.runtime._public[self.cursor]);self.cursor+=1
                timed('public_observation',self.public.observe,point,records)
            def commit(self,action):
                if action not in self.public.menu():raise RuntimeError('nonphysical commitment')
                timed('environment_commit',self.runtime.commit_action,action)
                timed('public_commit',self.public.commit,action)

        def tape(role):
            if role!='EVAL/0':raise ValueError('evaluation-only data role')
            namespace=p['design']['data'][role]['namespace']
            assert namespace==p['recovery']['eval_namespace']
            def mapping(ue):
                word=int.from_bytes(hashlib.sha256((namespace+'/'+str(ue)).encode()).digest()[:8],'big')
                u=word/2**64;one=u==1
                if one:u=math.nextafter(1.,0.)
                ep,tail=D._inverse_uniform(u,*D._law());return ep,one,tail
            validator=types.FunctionType(D.validate_rows.__code__,dict(D.validate_rows.__globals__,_event_mapping=mapping))
            source=ROOT/p['recovery']['eval_tape_path'];raw=source.read_bytes()
            assert hashlib.sha256(raw).hexdigest()==p['recovery']['eval_tape_sha256']
            rows=tuple(json.loads(line) for line in raw.splitlines())
            valid=validator(rows,guard=guard)
            folder=OUT/'data'/'EVAL_0';folder.mkdir(parents=True,exist_ok=False)
            (folder/'private_tape.jsonl').write_bytes(raw)
            atomic(folder/'manifest.json',dict(role=role,namespace=namespace,
                sha256=p['recovery']['eval_tape_sha256'],validation=valid,
                private_not_actor_input=True,sealed_before_policy_access=True,
                reused_source=str(source),same_bytes_as_frozen_EVAL0=True,
                previously_accessed=True,independent_confirmation=False))
            accesses.append(role);return rows

        guard()

        def save_session(folder,complete,record_format='KJ1_FACTORIZED_MACRO_RECORDS_V1',protocol_hash=None):
            torch.save(dict(format='KJ1_FACTORIZED_COLLECTION_SESSION_V1',config=policy.config,
                model=policy.model.state_dict(),optimizer=policy.optimizer.state_dict(),generator=policy.generator.get_state(),
                feature_names=policy.feature_names,seed=policy.seed,updates=policy.updates,
                completed_episode_updates=policy.completed_episode_updates,complete=complete,
                environment_resume=False,training_authorized=True,record_format=record_format,
                protocol_sha256=protocol_hash or sha(OUT/'protocol.json')),folder/'collection_session.pt')

        def rollout(name,rows,role,rule=False):
            nonlocal runner,selections,grants
            folder=OUT/name;folder.mkdir();selections=grants=0
            train=name=='TRAIN_1';store=None;log=None;complete=False;started=time.perf_counter()
            before=policy.parameter_digest();rng=policy.generator.get_state().clone();nupdates=policy.updates
            data_hash=sha(OUT/'data'/role.replace('/','_')/'private_tape.jsonl')
            assert read(OUT/'data'/role.replace('/','_')/'manifest.json')['sha256']==data_hash
            child_protocol=dict(parent_sha256=sha(OUT/'protocol.json'),learning=p['learning'],seed=p['seed'],
                namespace=p['design']['data'][role]['namespace'],tape_sha256=data_hash,role=role)
            atomic(folder/'protocol.json',child_protocol)
            runner=Runner();runner.inject_sources(rows,guard)
            if train:store=MacroStore(folder,256*1024**2)
            log=(folder/'actions.jsonl').open('x',encoding='utf-8',newline='\n')
            try:
                for point in C.control_ticks():
                    guard();runner.advance(point)
                    while True:
                        guard();selections+=1
                        if selections>26676:raise RuntimeError('SELECT_CAP')
                        if rule:
                            action=timed('rule_select',runner.public.rule_select)
                            _,options=H.maintenance_options(runner.public)
                            if options and action not in options:raise RuntimeError('rule common menu violation')
                            row=None;root=child=None
                        else:action,row,root,child,_=timed('factorized_select',H.select,policy,runner.public,deterministic=not train)
                        if action not in runner.public.menu():raise RuntimeError('nonphysical selection')
                        context=dict(tick=point,used=runner.public.used,kind=action.kind,ue_ids=action.ue_ids,
                            action_id=action.action_id,action_payload=dict(action.payload))
                        if store:
                            context.update(root_rows=root.menu.size if root else child.size,child_rows=child.size if root and child else 0,
                                factor_work=dict(root.work) if root else {})
                            meta=store.append(row,context)
                        else:meta=context
                        log.write(json.dumps(meta,separators=(',',':'))+'\n')
                        if action.kind=='advance':break
                        runner.commit(action);grants+=1
                        if grants>23712:raise RuntimeError('DG_CAP')
                runner.advance(C.CHARGED_END);guard()
                runner.costs.update(select_close_calls=selections,DG_commits=grants)
                evaluation=runner.evaluate(guard);assert evaluation['generated']==11500
                assert policy.parameter_digest()==before and policy.updates==nupdates
                if not train:assert torch.equal(rng,policy.generator.get_state())
                complete=True
                outcome=dict(complete=True,evaluation=evaluation,records=len(store.records) if store else 0,
                    selections=selections,grants=grants,seconds=time.perf_counter()-started,role=role,tape_sha256=data_hash)
            except BaseException as error:
                outcome=dict(complete=False,reason=str(error),last_tick=runner.runtime.tick,
                    records=len(store.records) if store else 0,selections=selections,grants=grants,evaluation=None,
                    seconds=time.perf_counter()-started,role=role,tape_sha256=data_hash)
                raise
            finally:
                # Preserve partial evidence even after a phase guard fires;
                # charge all final file writes to the common save allowance.
                accounting_phase=phase;switch(overhead,checked=False)
                if log:log.flush();log.close()
                if store:
                    manifest=store.finish(complete,outcome['evaluation']['timely']/11500 if complete else None)
                    save_session(folder,complete,protocol_hash=sha(folder/'protocol.json'))
                    manifest.update(format='KJ1_FACTORIZED_MACRO_RECORDS_V1',initial_policy_digest=before,
                        final_policy_digest=policy.parameter_digest(),terminal_return=outcome['evaluation']['timely']/11500 if complete else None,
                        session_sha256=sha(folder/'collection_session.pt'))
                    atomic(folder/'replay_manifest.json',manifest)
                atomic(folder/'results.json',outcome)
                switch(accounting_phase,checked=False)
            return outcome

        last_digest=p['recovery']['model_digest']
        evalrows=tape('EVAL/0')
        with stage('EVAL_RULE'):rollouts['EVAL_RULE']=rollout('EVAL_RULE',evalrows,'EVAL/0',rule=True)
        assert_unchanged(policy,session,p['recovery']);guard()
        runner=None;F.FinePolicyMixin._rows.cache_clear();A.CausalAdapter._rows.cache_clear();gc.collect()
        with stage('EVAL_FINAL_RL'):rollouts['EVAL_FINAL_RL']=rollout('EVAL_FINAL_RL',evalrows,'EVAL/0')
        assert policy.parameter_digest()==last_digest
        assert_unchanged(policy,session,p['recovery']);guard()
        atomic(OUT/'frozen_state_validation.json',dict(status='PASS',
            checkpoint_sha256=p['recovery']['checkpoint_sha256'],policy_digest=last_digest,
            model_optimizer_generator_exact_after_both_arms=True,optimizer_updates=0,
            policy_lifetime_updates=6604,all_incurred_optimizer_updates=10387,
            complete_episode_updates=2,buffer_empty=True,frozen=True,allow_updates=False))
        a=rollouts['EVAL_RULE']['evaluation'];b=rollouts['EVAL_FINAL_RL']['evaluation']
        delta={c:b['classes'][c]['timely']-a['classes'][c]['timely'] for c in a['classes']}
        result=dict(status='COMPLETE_FACTORIZED_RL_ONLY_E1',complete=True,
            paired_delta_timely=b['timely']-a['timely'],paired_delta_classes=delta,
            descriptive_protected_signal=b['timely']>a['timely'] and min(delta.values())>=0,
            formal_contract_PASS=None,unknown_thresholds=dict(rho=None,delta=None,epsilon=None))
        guard()
    except BaseException as error:
        failure=traceback.format_exc()
        result=dict(status='INCOMPLETE_FACTORIZED_E1_STOP',complete=False,phase=phase,reason=str(error),traceback=failure,
            last_tick=getattr(getattr(runner,'runtime',None),'tick',None),paired_delta_timely=None,
            paired_delta_classes=None,descriptive_protected_signal=None)
    # Reserved closeout; partial checkpoints are forensic only, never resumed.
    switch(overhead,checked=False)
    result.update(completed_phases=completed,phase_seconds=clocked(),rollouts=rollouts,update_results={},
        optimizer_updates=policy.updates-6604 if policy else 0,
        policy_lifetime_optimizer_updates=policy.updates if policy else None,
        all_incurred_optimizer_updates=10387+(policy.updates-6604 if policy else 0),
        completed_episode_updates=policy.completed_episode_updates if policy else 0,
        new_completed_episode_updates=policy.completed_episode_updates-2 if policy else 0,
        reused_phases=['TRAIN_0','UPDATE_0','TRAIN_1','UPDATE_1'] if policy is not None else [],
        data_roles_accessed=accesses,timings=dict(timings),old_TRAIN0_recollected=False,
        NOMA=False,VQ=False,P2=False,tuning=False,no_automatic_retry=True)
    if failure and policy is not None:
        import torch
        torch.save(dict(model=policy.model.state_dict(),optimizer=policy.optimizer.state_dict(),
            generator=policy.generator.get_state(),optimizer_updates=policy.updates-6604,
            policy_lifetime_optimizer_updates=policy.updates,
            complete=False,environment_resume=False,automatic_training_resume=False),OUT/'stopped_forensic_state.pt')
    result['phase_seconds']=clocked()
    accounted=cumulative_seconds(result['phase_seconds'],p)
    result['cumulative_phase_seconds_in_4380_package']=accounted
    if result['complete'] and (sum(accounted.get(k,0.) for k in ('EVAL_RULE','EVAL_FINAL_RL'))>4200
            or accounted.get(overhead,0.)>180 or time.perf_counter()>=deadline):
        result.update(status='INCOMPLETE_FACTORIZED_E1_CLOSEOUT_BUDGET_STOP',complete=False,reason='CLOSEOUT_BUDGET')
    result.update(inherited_optimizer_updates=10387,restored_optimizer_updates=6604,
        restored_checkpoint=p['recovery']['checkpoint_path'],new_wall_cap_seconds=p['budget']['new_future_wall_cap_seconds'],
        original_4380_package_cap_seconds=4380,
        inherited_failed_attempt_seconds=p['budget']['failed_attempt_charged_seconds'],
        output_scan_recovery=True,
        old_E1_spent_seconds=p['inherited']['same_E1_identity_spent_seconds'],
        EVAL_both_from_empty_environment=True,old_partial_not_resumed=True,
        scientific_training_authorized=False,evaluation_shared_cap_seconds=4200,
        plan_shares_not_hard_caps=dict(EVAL_RULE=1800,EVAL_FINAL_RL=2400),
        prior_EVAL_already_accessed=True,independent_confirmation=False)
    atomic(OUT/'results.json',result)
    publisher.close()
    return 0 if result['complete'] else 1


if __name__=='__main__':
    if sys.argv[1]=='freeze':freeze()
    elif sys.argv[1]=='prepare':prepare()
    elif sys.argv[1]=='worker':sys.exit(worker(float(sys.argv[2])))
    else:raise ValueError('unknown command')
