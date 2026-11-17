"""One explicitly authorized stochastic LAST evaluation arm, from an empty environment.

No freeze/launch default and no budget default. The caller must separately
register protocol/spec/binding, authorization and inherited costs. Existing SR
stops are not reopened by importing this module or registering a receipt.
"""
import time
from collections import Counter,defaultdict
import contextlib,gc,hashlib,json,math,sys,traceback,types
from pathlib import Path
from r20_6g_tsn.research.kj1_durable_meter_v1 import atomic,read,sha
from r20_6g_tsn.research.kj1_output_size_scan_v1 import output_size_bytes
from r20_6g_tsn.research.kj1_stage_reuse_v1 import dispatch_one,check_stage_budget,require,comparison_contract,verify_receipt
from r20_6g_tsn.research.kj1_frozen_probability_evaluator_v1 import FrozenProbabilityEvaluator,MODE,validate_sampling
ROOT=Path(__file__).resolve().parents[2]
PREV=ROOT/'r20_6g_tsn/artifacts/standard_nr_kj1_evaluation_recovery_v1_20261031'
OUT=None
OVERHEAD='integration_data_import_save_closeout'


def verify():
    p=read(OUT/'protocol.json')
    require(sha(OUT/'protocol.json')==read(OUT/'launch.json')['protocol_sha256'],'protocol binding')
    require(p['evaluation_authorized'] is True and p['scientific_training_authorized'] is False,'evaluation-only authorization required')
    e=p['execution'];require(e['stage']=='EVAL_FINAL_RL','only the missing actor arm may execute')
    require(e['sampling_mode']==MODE,'unregistered sampling mode')
    require(e['authorization_reference'] and e['old_stop_disposition_reference'],'explicit new decision required; old stop remains')
    b=p['budget']
    require(0<b['closeout_reserve_seconds']<b['common_cap_seconds'],'common reserve')
    require(0<b['stage_cap_seconds'] and b['stage_cap_seconds']+b['common_cap_seconds']==b['wall_cap_seconds'],'one whole stage budget, no old balance')
    own=Path(__file__).relative_to(ROOT).as_posix()
    require(p['inputs'].get(own)==sha(__file__),'independent entry not frozen')
    for file,h in p['inputs'].items():require(sha(ROOT/file)==h,'changed input: '+file)
    if e.get('reused_rule_receipt'):
        verify_receipt(read(ROOT/e['reused_rule_receipt']),comparison_contract(p))
        for file,h in p['common_input_identity'].items():
            current=p.get('source_path_aliases',{}).get(file,file)
            require(sha(ROOT/current)==h,'reused common input changed: '+file)
    require(p['recovery']['partial_environment_resume'] is False,'no partial restart')
    return p


def cumulative_seconds(seconds,p):return dict(seconds)


def validate_independent_budget(p,checker):
    e=p['execution']['stage'];b=p['budget'];c=OVERHEAD
    cases=[({},0.,1.,None),({e:b['stage_cap_seconds']},0.,1.,'PHASE_WALL:'+e),
        ({c:b['common_cap_seconds']-b['closeout_reserve_seconds']},0.,1.,'PHASE_WALL:'+c),
        ({},1.,1.,'E1_TOTAL_WALL')]
    for values,now,deadline,expected in cases:
        got=None
        try:checker(values,now,deadline)
        except (TimeoutError,ValueError) as error:got=str(error)
        require(got==expected,'independent budget boundary')
    return dict(status='PASS',cases=len(cases),stage=e,unselected_stage_not_called=True)


def worker(deadline):
    no_console('worker')
    p=verify();spec=read(OUT/'spec.json');reg=read(OUT/'launch.json')['registration_seconds']
    from r20_6g_tsn.research.kj1_progress_journal_v1 import AppendProgress
    publisher=AppendProgress(OUT/'progress.jsonl')
    overhead='integration_data_import_save_closeout'
    phase=overhead;phase_start=spec['billing_entry_perf'];spent=defaultdict(float);spent[overhead]=reg+p['budget']['package_spent_before_run_seconds']
    policy=runner=session=sampler=None;completed=[];rollouts={};accesses=[];next_check=next_progress=0.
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
        from r20_6g_tsn.research.kj1_frozen_last_evaluation_v1 import restore_and_validate,assert_unchanged
        check_budget=lambda seconds,now,limit:check_stage_budget(seconds,now,limit,p)
        atomic(OUT/'budget_validation.json',validate_independent_budget(p,check_budget))
        scan_evidence=read(PREV/'output_scan_validation.json')
        atomic(OUT/'output_scan_validation.json',dict(reused=True,source=str(PREV/'output_scan_validation.json'),sha256=sha(PREV/'output_scan_validation.json'),evidence=scan_evidence))
        policy,session=restore_and_validate(p,guard,OUT)
        assert policy.updates==6604 and policy.completed_episode_updates==2
        assert policy.frozen and not policy.allow_updates and not policy.buffer
        # Already validated codec law; a fresh dedicated stream is used here.
        sampler=FrozenProbabilityEvaluator(policy)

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
                        else:action,row,root,child,_=timed('factorized_select',H.select,sampler,runner.public,deterministic=False)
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
        requested_stage=p['execution']['stage']
        with stage(requested_stage):
            rollouts[requested_stage]=dispatch_one(requested_stage,
                lambda:rollout('EVAL_RULE',evalrows,'EVAL/0',rule=True),
                lambda:rollout('EVAL_FINAL_RL',evalrows,'EVAL/0'))
        assert policy.parameter_digest()==last_digest
        assert_unchanged(policy,session,p['recovery']);guard()
        atomic(OUT/'frozen_state_validation.json',dict(status='PASS',
            checkpoint_sha256=p['recovery']['checkpoint_sha256'],policy_digest=last_digest,
            model_optimizer_generator_exact_after_selected_arm=True,optimizer_updates=0,
            policy_lifetime_updates=6604,all_incurred_optimizer_updates=10387,
            complete_episode_updates=2,buffer_empty=True,frozen=True,allow_updates=False))
        result=dict(status='COMPLETE_INDEPENDENT_EVALUATION_STAGE',complete=True,
            stage=requested_stage,paired_delta_timely=None,paired_delta_classes=None,
            descriptive_protected_signal=None,formal_contract_PASS=None,
            unknown_thresholds=dict(rho=None,delta=None,epsilon=None))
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
    if sampler is not None:
        sampler.save_state(OUT)
    if failure and policy is not None:
        import torch
        torch.save(dict(model=policy.model.state_dict(),optimizer=policy.optimizer.state_dict(),
            generator=policy.generator.get_state(),optimizer_updates=policy.updates-6604,
            policy_lifetime_optimizer_updates=policy.updates,
            complete=False,environment_resume=False,automatic_training_resume=False),OUT/'stopped_forensic_state.pt')
    result['phase_seconds']=clocked()
    accounted=cumulative_seconds(result['phase_seconds'],p)
    result['independent_stage_phase_seconds']=accounted
    if result['complete'] and (accounted.get(p['execution']['stage'],0.)>p['budget']['stage_cap_seconds']
            or accounted.get(overhead,0.)>p['budget']['common_cap_seconds'] or time.perf_counter()>=deadline):
        result.update(status='INCOMPLETE_FACTORIZED_E1_CLOSEOUT_BUDGET_STOP',complete=False,reason='CLOSEOUT_BUDGET')
    result.update(inherited_optimizer_updates=10387,restored_optimizer_updates=6604,
        restored_checkpoint=p['recovery']['checkpoint_path'],new_wall_cap_seconds=p['budget']['wall_cap_seconds'],
        prior_E1_spent_interval_seconds=[p['inherited']['same_E1_identity_spent_lower_seconds'],p['inherited']['same_E1_identity_spent_upper_seconds']],
        windowless_evaluation=True,output_scan_fix_retained=True,independent_stage=p['execution']['stage'],
        selected_EVAL_from_empty_environment=True,old_partial_not_resumed=True,
        scientific_training_authorized=False,unselected_stage_executed=False,
        prior_EVAL_already_accessed=True,independent_confirmation=False,
        sampling_mode=MODE,sampling_menu_calls=sampler.menu_calls if sampler else 0,
        deterministic_predecessor_stop_retained=True)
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
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=['worker','supervise'])
    parser.add_argument('folder',type=Path)
    parser.add_argument('--deadline',type=float)
    args=parser.parse_args();OUT=args.folder.resolve()
    require(OUT.is_relative_to(ROOT/'r20_6g_tsn/artifacts'),'output outside artifacts')
    if args.command=='worker':
        require(args.deadline is not None,'registered deadline required')
        sys.exit(worker(args.deadline))
    else:sys.exit(supervise())
