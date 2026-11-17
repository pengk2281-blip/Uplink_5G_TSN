"""One authorized engineering recovery for the output-size scan race.

One newly approved4380/4200/180 allowance; all old costs and stops retained.
Use validated windowless scheduler; frozen science unchanged.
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
PREV=ROOT/'r20_6g_tsn/artifacts/standard_nr_kj1_evaluation_recovery_v1_20261031'
INFRA=ROOT/'r20_6g_tsn/artifacts/kj1_windowless_probe_v1_20261031'
OUT=ROOT/'r20_6g_tsn/artifacts/standard_nr_kj1_windowless_evaluation_v1_20261031'
MODULE='r20_6g_tsn.research.standard_nr_kj1_windowless_evaluation_v1'
ORIGINAL=ROOT/'r20_6g_tsn/research/standard_nr_kj1_evaluation_recovery_v1.py'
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
    from r20_6g_tsn.research.kj1_frozen_last_evaluation_v1 import validate_budget
    result=validate_budget()
    assert all(v==0 for v in p['budget']['phase_spent_before_recovery'].values())
    assert p['budget']['new_future_wall_cap_seconds']==4380
    assert p['budget']['identity_total_cap_seconds']==p['inherited']['same_E1_identity_spent_upper_seconds']+4380
    assert p['budget']['old_balance_added_seconds']==0
    for fresh in ({},{'EVAL_RULE':1801.},{'EVAL_RULE':2000.,'EVAL_FINAL_RL':2199.999}):
        assert cumulative_seconds(fresh,p)=={k:fresh.get(k,0.) for k in (OVERHEAD,*EVAL_PHASES)}
        checker(cumulative_seconds(fresh,p),0.,1.)
    result.update(inherited_costs_retained_as_interval=True,new_forward_allowance_seconds=4380,
        old_balance_added_seconds=0,zero_phase_offsets_only_for_new_authorized_allowance=True)
    return result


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
        changes=['new explicitly approved4380 allowance with prior cost intervals retained','windowless scheduler binding','reuse prior output scanner gate'],
        previous_entry_sha256=sha(ORIGINAL),dynamic_gate='required before new empty EVAL environments')


def freeze():
    if (OUT/'protocol.json').exists():raise FileExistsError('one explicitly approved evaluation attempt')
    old=read(PREV/'protocol.json');infra=read(INFRA/'review.json');cost=infra['cost']
    assert infra['status']=='PASS__WINDOWLESS_INFRASTRUCTURE_ONLY__E1_NOT_RESTARTED'
    assert infra['task_removed'] and infra['cooperative_stop'] and infra['no_console_all_three_processes']
    inputs=dict(old['inputs'])
    for file,digest in inputs.items():assert sha(ROOT/file)==digest,file
    files=[Path(__file__),OUT/'PLAN.md',PREV/'review.json',PREV/'REPORT.md',PREV/'protocol.json',
        PREV/'output_scan_validation.json',PREV/'budget_validation.json',PREV/'restore_validation.json',
        *[INFRA/n for n in ('review.json','protocol.json','REPORT.md','settlement.json','task_cleanup.json',
            'supervisor_console.json','worker_console.json','scheduled_task.xml')],
        ROOT/'r20_6g_tsn/tools/start_windowless_python_task.ps1']
    for file in files:inputs[file.relative_to(ROOT).as_posix()]=sha(file)
    low=cost['same_E1_identity_spent_lower_seconds'];high=cost['same_E1_identity_spent_upper_seconds']
    old_cap=cost['same_E1_identity_authorized_cap_seconds']
    p=dict(id='KJ1_SAME_E1_WINDOWLESS_PAIRED_EVALUATION_20261031',
        authorization='User approved4380 whole evaluation allowance; inherit old fees/stops, no old balance added; frozen LAST/EVAL0 from empty environments; every9min; stop without retry',
        diagnostic_identity=old['diagnostic_identity'],same_original_diagnostic=True,
        old_stops_and_fees_preserved=True,inputs=inputs,design=old['design'],learning=old['learning'],seed=old['seed'],
        recovery=old['recovery'],inherited=cost,static_binding=static_binding(),
        interpreter='C:/Users/KPP/miniconda3/envs/myenv/pythonw.exe',
        interpreter_sha256=sha(Path('C:/Users/KPP/miniconda3/envs/myenv/pythonw.exe')),
        budget=dict(new_future_wall_cap_seconds=4380,original_package_cap_seconds=4380,
            prior_E1_recorded_lower_seconds=low,prior_E1_conservative_upper_seconds=high,
            phase_spent_before_recovery={OVERHEAD:0.,'EVAL_RULE':0.,'EVAL_FINAL_RL':0.},
            evaluation_shared_cap_seconds=4200,common_cap_seconds=180,
            planning_shares_not_hard_caps=dict(EVAL_RULE=1800,EVAL_FINAL_RL=2400),
            old_identity_cap_seconds=old_cap,identity_total_cap_seconds=high+4380,
            conservative_authorized_cap_increase_seconds=high+4380-old_cap,
            old_balance_added_seconds=0,old_costs_not_erased=True,old_unmetered_tails_unknown=True,
            cumulative_actual_interval_at_full_allowance=[low+4380,high+4380],closeout_reserve_seconds=10),
        scientific_training_authorized=False,evaluation_authorized=True,attempts=1,output_bytes=old['output_bytes'],
        no_tuning=True,no_automatic_retry=True,
        stop=old['stop'],meter='v5,new updates0,lifetime6604,historical10387;preserve old cost intervals',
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
        workload='AUTHORIZED_WINDOWLESS_PAIRED_EVALUATION_4380',
        wall_cap_seconds=remaining-reg,cooperative_grace_seconds=2,journal_interval_seconds=1,
        aggregate_RSS_bytes=2*1024**3,inherited_lower=p['inherited']['cumulative_charge_lower_seconds']+reg,
        inherited_occupancy=p['inherited']['cumulative_conservative_occupancy_seconds']+reg,
        inherited_evidence=str(OUT/'protocol.json'),inherited_evidence_sha256=sha(OUT/'protocol.json'),
        source_sha256=sha(ROOT/'r20_6g_tsn/research/kj1_durable_meter_v5.py'),
        progress_journal_source_sha256=sha(ROOT/'r20_6g_tsn/research/kj1_progress_journal_v1.py'),
        launcher_sha256=sha(ROOT/'r20_6g_tsn/tools/start_windowless_python_task.ps1'),
        wrapper_sha256=sha(ROOT/'r20_6g_tsn/research/jf_r20_persistent_task_wrapper_v1.py'),
        billing_entry_perf=start,billing_entry_utc_ns=time.time_ns(),business_endpoint_accesses=None,
        inherited_optimizer_updates=10387,restored_policy_updates=6604,
        optimizer_count_scope='NEW0;policy lifetime6604;all historical paid10387'))
    atomic(OUT/'binding.json',dict(spec_sha256=sha(OUT/'spec.json')))


def worker(deadline):
    no_console('worker')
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
        atomic(OUT/'budget_validation.json',validate_inherited_budget(p,check_budget))
        scan_evidence=read(PREV/'output_scan_validation.json')
        atomic(OUT/'output_scan_validation.json',dict(reused=True,source=str(PREV/'output_scan_validation.json'),sha256=sha(PREV/'output_scan_validation.json'),evidence=scan_evidence))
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
        prior_E1_spent_interval_seconds=[p['inherited']['same_E1_identity_spent_lower_seconds'],p['inherited']['same_E1_identity_spent_upper_seconds']],
        windowless_evaluation=True,output_scan_fix_retained=True,
        EVAL_both_from_empty_environment=True,old_partial_not_resumed=True,
        scientific_training_authorized=False,evaluation_shared_cap_seconds=4200,
        plan_shares_not_hard_caps=dict(EVAL_RULE=1800,EVAL_FINAL_RL=2400),
        prior_EVAL_already_accessed=True,independent_confirmation=False)
    atomic(OUT/'results.json',result)
    publisher.close()
    return 0 if result['complete'] else 1


def no_console(role):
    import ctypes,os
    k=ctypes.WinDLL('kernel32',use_last_error=True);k.GetConsoleWindow.restype=ctypes.c_void_p
    window=k.GetConsoleWindow();ids=(ctypes.c_uint32*8)()
    ctypes.set_last_error(0);count=k.GetConsoleProcessList(ids,8);own_error=ctypes.get_last_error()
    ctypes.set_last_error(0);attached=k.AttachConsole(os.getppid());parent_error=ctypes.get_last_error()
    if attached:k.FreeConsole()
    atomic(OUT/(role+'_console.json'),dict(pid=os.getpid(),parent_pid=os.getppid(),executable=sys.executable,
        console_window=window or 0,console_process_count=count,own_console_error=own_error,
        parent_console_attached=bool(attached),parent_console_error=parent_error))
    assert Path(sys.executable).name.lower()=='pythonw.exe'
    assert not window and count==0 and own_error==6 and not attached and parent_error==6
    assert sha(Path(sys.executable))==read(OUT/'protocol.json')['interpreter_sha256']


def supervise():
    no_console('supervisor')
    from r20_6g_tsn.research.kj1_durable_meter_v5 import supervise as run
    return run(OUT)


if __name__=='__main__':
    if sys.argv[1]=='freeze':freeze()
    elif sys.argv[1]=='prepare':prepare()
    elif sys.argv[1]=='supervise':sys.exit(supervise())
    elif sys.argv[1]=='worker':sys.exit(worker(float(sys.argv[2])))
    else:raise ValueError('unknown command')
