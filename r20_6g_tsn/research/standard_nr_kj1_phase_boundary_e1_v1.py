"""Authorized one-attempt E1 remainder from the completed UPDATE0 boundary.

Only the entry, sealed TRAIN1 reuse and accounting differ from the frozen worker.
The original scientific sources, old partials and all stopped attempts are immutable.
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

ROOT=Path(__file__).resolve().parents[2]
PREV=ROOT/'r20_6g_tsn/artifacts/standard_nr_kj1_factorized_e1_recovery_v3_20261030'
GUARD=ROOT/'r20_6g_tsn/artifacts/standard_nr_kj1_guard_cost_probe_v1_20261030'
OUT=ROOT/'r20_6g_tsn/artifacts/standard_nr_kj1_phase_boundary_e1_v1_20261031'
MODULE='r20_6g_tsn.research.standard_nr_kj1_phase_boundary_e1_v1'
ORIGINAL=ROOT/'r20_6g_tsn/research/standard_nr_kj1_factorized_e1_v1.py'
OVERHEAD='integration_data_import_save_closeout'


def static_binding():
    old=ast.parse(ORIGINAL.read_text(encoding='utf-8'))
    new=ast.parse(Path(__file__).read_text(encoding='utf-8'))
    def nested(tree,name):
        matches=[node for node in ast.walk(tree) if isinstance(node,(ast.FunctionDef,ast.ClassDef)) and node.name==name]
        assert len(matches)==1,name
        return ast.dump(matches[0],include_attributes=False)
    identical=['Runner','rollout','do_update','save_session','timed','switch','stage']
    for name in identical:assert nested(old,name)==nested(new,name),name
    calls=[node for node in ast.walk(new) if isinstance(node,ast.Call)
           and isinstance(node.func,ast.Name) and node.func.id=='do_update']
    assert len(calls)==1 and isinstance(calls[0].args[0],ast.Constant) and calls[0].args[0].value=='UPDATE_1'
    compile((ROOT/'r20_6g_tsn/research/kj1_completed_update_restore_v1.py').read_text(encoding='utf-8'),
            'kj1_completed_update_restore_v1.py','exec')
    return dict(unchanged_AST=identical,only_update_call='UPDATE_1',old_science_sha256=sha(ORIGINAL),
                recovery_validation='runtime required, not yet PASS')


def freeze():
    if (OUT/'protocol.json').exists():raise FileExistsError('one independently authorized attempt')
    old=read(PREV/'protocol.json');prior=read(GUARD/'review.json');result=read(PREV/'results.json')
    assert not result['complete'] and result['reason']=='PHASE_WALL:TRAIN_1'
    assert result['completed_phases']==['UPDATE_0'] and result['optimizer_updates']==3296
    assert result['data_roles_accessed']==['TRAIN/0','TRAIN/1']
    assert not (PREV/'LAST_binding.json').exists() and not (PREV/'data'/'EVAL_0').exists()
    assert prior['all_incurred_optimizer_updates']==7079
    source=PREV/'UPDATE_0'/'collection_session.pt';tape=PREV/'data'/'TRAIN_1'/'private_tape.jsonl'
    assert sha(source)=='e012da7b12b4238ba974a323bbe4ec31ac8e02a34078771f5b40e625c61f4907'
    assert sha(tape)=='4576f5b3f294b307ef5571553c8c89d245480d3dc8b79c34c8745b14cf1342ca'
    inputs=dict(read(GUARD/'protocol.json')['inputs'])
    for f,h in inputs.items():assert sha(ROOT/f)==h,f
    files=[Path(__file__),OUT/'PLAN.md',ROOT/'r20_6g_tsn/research/kj1_completed_update_restore_v1.py',
        ROOT/'r20_6g_tsn/docs/KJ1_E1_REMAINDER_INVESTMENT_20261031.md',
        ROOT/'r20_6g_tsn/tools/start_persistent_python_task.ps1',
        ROOT/'r20_6g_tsn/research/jf_r20_persistent_task_wrapper_v1.py',source,tape,
        *[GUARD/n for n in ('protocol.json','results.json','review.json','settlement.json','task_cleanup.json','REPORT.md')],
        *[PREV/n for n in ('protocol.json','results.json','review.json','settlement.json','task_cleanup.json','REPORT.md',
                           'UPDATE_0_result.json','UPDATE_0_logs.json','UPDATE_0_started.json',
                           'TRAIN_1/protocol.json','TRAIN_1/replay_manifest.json',
                           'TRAIN_1/replay_records.jsonl','TRAIN_1/replay_payloads.bin','data/TRAIN_1/manifest.json')]]
    for f in files:inputs[f.relative_to(ROOT).as_posix()]=sha(f)
    for f,h in inputs.items():assert sha(ROOT/f)==h,f
    check=static_binding()
    caps=dict(TRAIN_1=2400,UPDATE_1=420,EVAL_RULE=900,EVAL_FINAL_RL=2400)
    caps[OVERHEAD]=180;assert sum(caps.values())==6300
    recovery=dict(checkpoint_path=source.relative_to(ROOT).as_posix(),checkpoint_sha256=sha(source),
        checkpoint_protocol_sha256=sha(PREV/'protocol.json'),
        model_digest=read(PREV/'UPDATE_0_result.json')['final_digest'],
        used_replay_identity=read(PREV/'UPDATE_0_started.json')['replay_sha256'],
        first_record_folder=(PREV/'TRAIN_1').relative_to(ROOT).as_posix(),
        train1_tape_path=tape.relative_to(ROOT).as_posix(),train1_tape_sha256=sha(tape),
        restored_optimizer_updates=3296,inherited_optimizer_updates=7079,
        restored_completed_episode_updates=1,partial_environment_resume=False,
        repeat_UPDATE0=False,guard_prototype_integrated=False)
    p=dict(id='KJ1_SAME_E1_COMPLETED_UPDATE0_REMAINDER_20261031',
        authorization='Explicit user approval: one additional <=6300s complete remainder, restore completed UPDATE0 then empty TRAIN1, UPDATE1 and paired strong rule/RL EVAL; every9min; any cap/scope exit stops, no automatic extension',
        diagnostic_identity=old['design'].get('id',read(PREV/'protocol.json')['id']),
        same_original_diagnostic=True,independent_exception_to_execution_stop=True,
        old_stops_and_fees_preserved=True,inputs=inputs,design=old['design'],learning=old['learning'],seed=old['seed'],
        inherited=prior['cost'],recovery=recovery,static_binding=check,
        budget=dict(new_future_wall_cap_seconds=6300,phase_caps_seconds=caps,original_cap_seconds=5100,
                    original_identity_spent_seconds=prior['cost']['E1_5100_package_spent_seconds'],
                    identity_total_cap_seconds=prior['cost']['E1_5100_package_spent_seconds']+6300,
                    old_balance_not_added=True,closeout_reserve_seconds=10),
        scientific_training_authorized=True,attempts=1,output_bytes=1024**3,
        old_TRAIN0_recollection=False,no_tuning=True,no_automatic_retry=True,
        stop='any stage/total/resource/numeric/SR or other scope exit; no automatic repair, repeat, or extension',
        meter='v5; progress and final optimizer_updates count NEW steps only, lifetime and history separate')
    atomic(OUT/'protocol.json',p)
    atomic(OUT/'launch.json',dict(protocol_sha256=sha(OUT/'protocol.json'),
        registration_seconds=time.perf_counter()-ENTER,registered_utc_ns=time.time_ns()))


def verify():
    p=read(OUT/'protocol.json')
    assert sha(OUT/'protocol.json')==read(OUT/'launch.json')['protocol_sha256']
    for f,h in p['inputs'].items():assert sha(ROOT/f)==h,f
    return p


def prepare():
    p=verify();reg=read(OUT/'launch.json')['registration_seconds'];start=ENTER
    if (OUT/'spec.json').exists():raise FileExistsError('no attempt reuse')
    atomic(OUT/'spec.json',dict(module=MODULE,args=['worker',str(start+6300-reg-10)],
        workload='AUTHORIZED_ONE_E1_REMAINDER_FROM_COMPLETE_UPDATE0',
        wall_cap_seconds=6300-reg,cooperative_grace_seconds=2,journal_interval_seconds=1,
        aggregate_RSS_bytes=2*1024**3,inherited_lower=p['inherited']['cumulative_charge_lower_seconds']+reg,
        inherited_occupancy=p['inherited']['cumulative_conservative_occupancy_seconds']+reg,
        inherited_evidence=str(OUT/'protocol.json'),inherited_evidence_sha256=sha(OUT/'protocol.json'),
        source_sha256=sha(ROOT/'r20_6g_tsn/research/kj1_durable_meter_v5.py'),
        progress_journal_source_sha256=sha(ROOT/'r20_6g_tsn/research/kj1_progress_journal_v1.py'),
        launcher_sha256=sha(ROOT/'r20_6g_tsn/tools/start_persistent_python_task.ps1'),
        wrapper_sha256=sha(ROOT/'r20_6g_tsn/research/jf_r20_persistent_task_wrapper_v1.py'),
        billing_entry_perf=start,billing_entry_utc_ns=time.time_ns(),business_endpoint_accesses=None,
        inherited_optimizer_updates=7079,restored_policy_updates=3296,
        optimizer_count_scope='NEW steps only: policy lifetime minus3296; all incurred7079+NEW'))
    atomic(OUT/'binding.json',dict(spec_sha256=sha(OUT/'spec.json')))


def worker(deadline):
    p=verify();spec=read(OUT/'spec.json');reg=read(OUT/'launch.json')['registration_seconds']
    from r20_6g_tsn.research.kj1_progress_journal_v1 import AppendProgress
    publisher=AppendProgress(OUT/'progress.jsonl')
    caps=dict(p['budget']['phase_caps_seconds']);overhead='integration_data_import_save_closeout'
    phase=overhead;phase_start=spec['billing_entry_perf'];spent=defaultdict(float);spent[overhead]=reg
    policy=runner=None;completed=[];rollouts={};updates={};accesses=[];next_check=next_progress=0.
    selections=grants=0;timings=defaultdict(float);failure=None
    def clocked():return dict(spent,**{phase:spent[phase]+time.perf_counter()-phase_start})
    def guard():
        nonlocal next_check,next_progress
        now=time.perf_counter()
        if now>=deadline:raise TimeoutError('E1_TOTAL_WALL')
        for name,value in clocked().items():
            limit=caps[name]-(10 if name==overhead else 0)
            if value>=limit:raise TimeoutError('PHASE_WALL:'+name)
        if now<next_check:return
        next_check=now+.1
        if (OUT/'STOP_REQUEST.json').exists():raise RuntimeError('COOPERATIVE_STOP')
        if now>=next_progress:
            if sum(f.stat().st_size for f in OUT.rglob('*') if f.is_file())>p['output_bytes']:raise RuntimeError('OUTPUT_CAP')
            publisher.publish(dict(phase=phase,phase_seconds=clocked(),
                current_tick=getattr(getattr(runner,'runtime',None),'tick',None),selections=selections,grants=grants,
                optimizer_updates=policy.updates-3296 if policy else 0,
                policy_lifetime_optimizer_updates=policy.updates if policy else None,
                all_incurred_optimizer_updates=7079+(policy.updates-3296 if policy else 0),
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
        from r20_6g_tsn.research import standard_nr_kj1_factorized_update_v1 as U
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
        from r20_6g_tsn.research.kj1_completed_update_restore_v1 import restore_and_validate
        policy=restore_and_validate(p,guard,OUT)
        assert policy.updates==3296 and policy.completed_episode_updates==1
        assert not policy.allow_updates and not policy.frozen and not policy.buffer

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
            if role not in p['design']['data']:raise ValueError('unregistered role')
            namespace=p['design']['data'][role]['namespace']
            def mapping(ue):
                word=int.from_bytes(hashlib.sha256((namespace+'/'+str(ue)).encode()).digest()[:8],'big')
                u=word/2**64;one=u==1
                if one:u=math.nextafter(1.,0.)
                ep,tail=D._inverse_uniform(u,*D._law());return ep,one,tail
            validator=types.FunctionType(D.validate_rows.__code__,dict(D.validate_rows.__globals__,_event_mapping=mapping))
            if role=='TRAIN/1':
                source=ROOT/p['recovery']['train1_tape_path']
                raw=source.read_bytes()
                assert hashlib.sha256(raw).hexdigest()==p['recovery']['train1_tape_sha256']
                rows=tuple(json.loads(line) for line in raw.splitlines())
                valid=validator(rows,guard=guard)
                folder=OUT/'data'/'TRAIN_1';folder.mkdir(parents=True,exist_ok=False)
                (folder/'private_tape.jsonl').write_bytes(raw)
                atomic(folder/'manifest.json',dict(role=role,namespace=namespace,
                    sha256=p['recovery']['train1_tape_sha256'],validation=valid,
                    private_not_actor_input=True,sealed_before_policy_access=True,
                    reused_source=str(source),same_bytes_as_frozen_TRAIN1=True))
                accesses.append(role);return rows
            if role!='EVAL/0':raise ValueError('only TRAIN1 and final EVAL permitted')
            folder=OUT/'data'/role.replace('/','_');folder.mkdir(parents=True,exist_ok=False)
            rows=[]
            for ue in range(10000):
                if ue%256==0:guard()
                rows.append(D._row(ue,'E2',mapping(ue)[0],f'E2:{ue:05d}'))
            for cls,(ue,period,offset) in D.PERIODIC.items():
                for n,ep in enumerate(range(offset,1000,period)):rows.append(D._row(ue,cls,ep,f'{cls}:{n:04d}'))
            rows=tuple(sorted(rows,key=D._order));valid=validator(rows,guard=guard)
            raw=b''.join(D._canonical(row)+b'\n' for row in rows)
            (folder/'private_tape.jsonl').write_bytes(raw)
            manifest=dict(role=role,namespace=namespace,sha256=hashlib.sha256(raw).hexdigest(),
                validation=valid,private_not_actor_input=True,sealed_before_policy_access=True)
            atomic(folder/'manifest.json',manifest);accesses.append(role);return rows

        # The restored learner is untouched by the disposable binding validation.
        # No environment, public root, TRAIN0 replay or partial checkpoint is resumed.
        guard()

        def save_session(folder,complete,record_format='KJ1_FACTORIZED_MACRO_RECORDS_V1',protocol_hash=None):
            torch.save(dict(format='KJ1_FACTORIZED_COLLECTION_SESSION_V1',config=policy.config,
                model=policy.model.state_dict(),optimizer=policy.optimizer.state_dict(),generator=policy.generator.get_state(),
                feature_names=policy.feature_names,seed=policy.seed,updates=policy.updates,
                completed_episode_updates=policy.completed_episode_updates,complete=complete,
                environment_resume=False,training_authorized=True,record_format=record_format,
                protocol_sha256=protocol_hash or sha(OUT/'protocol.json')),folder/'collection_session.pt')

        def do_update(name,episode,role):
            if not role.startswith('TRAIN/') or episode.protocol['namespace']!=p['design']['data'][role]['namespace']:
                raise ValueError('training role violation')
            with stage(name):
                # Durable one-use marker BEFORE any optimizer step.
                with (OUT/(name+'_started.json')).open('x',encoding='utf-8') as f:
                    json.dump(dict(replay_sha256=episode.identity,role=role,optimizer_updates_before=policy.updates),f)
                policy.allow_updates=True;before=policy.parameter_digest();count=policy.updates
                t=time.perf_counter();logs=policy.update_episode(episode);duration=time.perf_counter()-t
                policy.allow_updates=False
                assert policy.updates-count==4*math.ceil(len(episode)/32)
                updates[name]=dict(seconds=duration,records=len(episode),steps=policy.updates-count,
                    initial_digest=before,final_digest=policy.parameter_digest(),complete=True)
            atomic(OUT/(name+'_logs.json'),logs);atomic(OUT/(name+'_result.json'),updates[name])
            checkpoint=OUT/name;checkpoint.mkdir();save_session(checkpoint,True)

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

        rows1=tape('TRAIN/1')
        with stage('TRAIN_1'):rollouts['TRAIN_1']=rollout('TRAIN_1',rows1,'TRAIN/1')
        runner=None;del rows1;F.FinePolicyMixin._rows.cache_clear();A.CausalAdapter._rows.cache_clear();gc.collect()
        episode1=U.CompleteMacroReplay(OUT/'TRAIN_1',protocol_sha256=sha(OUT/'TRAIN_1/protocol.json'),guard=guard)
        atomic(OUT/'TRAIN1_authorization.json',dict(role='TRAIN/1',uses=1,replay_sha256=episode1.identity,
            execution_protocol_sha256=sha(OUT/'protocol.json')))
        do_update('UPDATE_1',episode1,'TRAIN/1');del episode1;gc.collect()
        policy.frozen=True;policy.allow_updates=False
        last=OUT/'LAST';last.mkdir();save_session(last,True)
        last_digest=policy.parameter_digest();atomic(OUT/'LAST_binding.json',dict(checkpoint_sha256=sha(last/'collection_session.pt'),
            policy_digest=last_digest,completed_episode_updates=policy.completed_episode_updates,optimizer_updates=policy.updates,
            selection='last only, no EVAL observed',deterministic='per-stage stable first argmax'))
        evalrows=tape('EVAL/0')
        with stage('EVAL_RULE'):rollouts['EVAL_RULE']=rollout('EVAL_RULE',evalrows,'EVAL/0',rule=True)
        runner=None;F.FinePolicyMixin._rows.cache_clear();A.CausalAdapter._rows.cache_clear();gc.collect()
        with stage('EVAL_FINAL_RL'):rollouts['EVAL_FINAL_RL']=rollout('EVAL_FINAL_RL',evalrows,'EVAL/0')
        assert policy.parameter_digest()==last_digest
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
    result.update(completed_phases=completed,phase_seconds=clocked(),rollouts=rollouts,update_results=updates,
        optimizer_updates=policy.updates-3296 if policy else 0,
        policy_lifetime_optimizer_updates=policy.updates if policy else None,
        all_incurred_optimizer_updates=7079+(policy.updates-3296 if policy else 0),
        completed_episode_updates=policy.completed_episode_updates if policy else 0,
        new_completed_episode_updates=policy.completed_episode_updates-1 if policy else 0,
        reused_phases=['UPDATE_0'] if policy is not None else [],
        data_roles_accessed=accesses,timings=dict(timings),old_TRAIN0_recollected=False,
        NOMA=False,VQ=False,P2=False,tuning=False,no_automatic_retry=True)
    if failure and policy is not None:
        import torch
        torch.save(dict(model=policy.model.state_dict(),optimizer=policy.optimizer.state_dict(),
            generator=policy.generator.get_state(),optimizer_updates=policy.updates-3296,
            policy_lifetime_optimizer_updates=policy.updates,
            complete=False,environment_resume=False,automatic_training_resume=False),OUT/'stopped_forensic_state.pt')
    result['phase_seconds']=clocked()
    if result['complete'] and (any(v>caps[k] for k,v in result['phase_seconds'].items()) or time.perf_counter()>=deadline):
        result.update(status='INCOMPLETE_FACTORIZED_E1_CLOSEOUT_BUDGET_STOP',complete=False,reason='CLOSEOUT_BUDGET')
    result.update(inherited_optimizer_updates=7079,restored_optimizer_updates=3296,
        restored_checkpoint=p['recovery']['checkpoint_path'],new_wall_cap_seconds=6300,
        old_E1_spent_seconds=p['inherited']['E1_5100_package_spent_seconds'],
        TRAIN1_from_empty_environment=True,old_partial_not_resumed=True)
    atomic(OUT/'results.json',result)
    publisher.close()
    return 0 if result['complete'] else 1


if __name__=='__main__':
    if sys.argv[1]=='freeze':freeze()
    elif sys.argv[1]=='prepare':prepare()
    elif sys.argv[1]=='worker':sys.exit(worker(float(sys.argv[2])))
    else:raise ValueError('unknown command')

