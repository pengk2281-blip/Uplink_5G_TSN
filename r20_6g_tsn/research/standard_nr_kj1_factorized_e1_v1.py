"""One authorized finite E1: reuse complete TRAIN0, two updates, paired EVAL.

No restart path. Frozen sources, old failures and old replay permissions remain.
"""
import time
ENTER=time.perf_counter()
from collections import Counter, defaultdict
import contextlib
import gc
import hashlib
import json
import math
from pathlib import Path
import pickle
import sys
import traceback
import types
from r20_6g_tsn.research.kj1_durable_meter_v1 import atomic,read,sha

ROOT=Path(__file__).resolve().parents[2]
PREV=ROOT/'r20_6g_tsn/artifacts/standard_nr_kj1_factorized_update_probe_v1_20261030'
OLD=ROOT/'r20_6g_tsn/artifacts/standard_nr_kj1_factorized_collection_v2_20261030'
DATA0=ROOT/'r20_6g_tsn/artifacts/standard_nr_kj1_train0_collection_v1_20261030/data/TRAIN_0'
FULL=ROOT/'r20_6g_tsn/artifacts/standard_nr_kj1_durable_full_cost_v1_20261030'
OUT=ROOT/'r20_6g_tsn/artifacts/standard_nr_kj1_factorized_e1_v1_20261030'
MODULE='r20_6g_tsn.research.standard_nr_kj1_factorized_e1_v1'


def freeze():
    if (OUT/'protocol.json').exists():raise FileExistsError('one attempt')
    design=read(PREV/'E1_PLAN.frozen.json');prior=read(PREV/'review.json')
    assert prior['decoder_ready'] and read(OLD/'results.json')['complete']
    inputs=dict(read(PREV/'protocol.json')['inputs'])
    inputs.update(design['bindings'])
    for f in [Path(__file__),OUT/'PLAN.md',ROOT/'r20_6g_tsn/research/kj1_durable_meter_v3.py',
              *[PREV/n for n in ('E1_PLAN.frozen.json','results.json','review.json','settlement.json','task_cleanup.json')]]:
        inputs[f.relative_to(ROOT).as_posix()]=sha(f)
    for f,h in inputs.items():assert sha(ROOT/f)==h,f
    p=dict(id='KJ1_FACTORIZED_RL_ONLY_E1_EXECUTION_V1_20261030',
        authorization='user: according to goals analyze next step then continue execution, following explicit5100s E1 recommendation',
        design=design,inputs=inputs,learning=design['learning'],seed=design['seed'],
        inherited=prior['cost'],budget=design['budget'],attempts=1,
        scientific_training_authorized=True,old_TRAIN0_recollection=False,output_bytes=1024**3,
        stop='any phase/total/resource/numeric/SR scope exit; no repair/retry/tuning/resume',
        meter='v3 sampled optimizer_updates, final target results authoritative')
    atomic(OUT/'protocol.json',p)
    atomic(OUT/'launch.json',dict(protocol_sha256=sha(OUT/'protocol.json'),registration_seconds=time.perf_counter()-ENTER))


def verify():
    p=read(OUT/'protocol.json')
    assert sha(OUT/'protocol.json')==read(OUT/'launch.json')['protocol_sha256']
    for f,h in p['inputs'].items():assert sha(ROOT/f)==h,f
    return p


def prepare():
    p=verify();reg=read(OUT/'launch.json')['registration_seconds'];start=time.perf_counter()
    if (OUT/'spec.json').exists():raise FileExistsError('no retry')
    atomic(OUT/'spec.json',dict(module=MODULE,args=['worker',str(start+5090-reg)],
        workload='AUTHORIZED_FACTORIZED_RL_ONLY_E1_TWO_UPDATES_AND_PAIRED_EVAL',
        wall_cap_seconds=5100-reg,cooperative_grace_seconds=2,journal_interval_seconds=1,
        aggregate_RSS_bytes=2*1024**3,inherited_lower=p['inherited']['cumulative_charge_lower_seconds']+reg,
        inherited_occupancy=p['inherited']['cumulative_conservative_occupancy_seconds']+reg,
        inherited_evidence=str(OUT/'protocol.json'),inherited_evidence_sha256=sha(OUT/'protocol.json'),
        source_sha256=sha(ROOT/'r20_6g_tsn/research/kj1_durable_meter_v3.py'),
        billing_entry_perf=start,billing_entry_utc_ns=time.time_ns(),business_endpoint_accesses=None))
    atomic(OUT/'binding.json',dict(spec_sha256=sha(OUT/'spec.json')))


def worker(deadline):
    p=verify();spec=read(OUT/'spec.json');reg=read(OUT/'launch.json')['registration_seconds']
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
            atomic(OUT/'progress.json',dict(phase=phase,phase_seconds=clocked(),
                current_tick=getattr(getattr(runner,'runtime',None),'tick',None),selections=selections,grants=grants,
                optimizer_updates=policy.updates if policy else 0,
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
        def fresh():return U.FactorizedCandidatePPO(p['learning'],seed=p['seed'],feature_names=A.FEATURE_NAMES,
            max_buffer_bytes=256*1024**2,guard=guard,allow_updates=False)
        session=torch.load(OLD/'collection_session.pt',map_location='cpu',weights_only=True)
        reuse=p['design']['complete_TRAIN0_reuse']
        assert sha(OLD/'collection_session.pt')==reuse['session_sha256']
        assert session['complete'] and not session['environment_resume'] and session['updates']==0
        assert session['config']==p['learning'] and session['seed']==p['seed'] and tuple(session['feature_names'])==tuple(A.FEATURE_NAMES)
        def restored():
            obj=fresh();obj.model.load_state_dict(session['model']);obj.optimizer.load_state_dict(session['optimizer'])
            obj.generator.set_state(session['generator']);assert obj.parameter_digest()==reuse['behavior_policy_digest']
            assert not obj.optimizer.state;return obj
        episode0=U.CompleteMacroReplay(OLD,protocol_sha256=reuse['collection_protocol_sha256'],guard=guard)
        assert len(episode0)==reuse['records'] and episode0.identity==reuse['replay_metadata_sha256']
        assert episode0.protocol['namespace']==p['design']['data']['TRAIN/0']['namespace']
        # This sidecar grants one update without changing the old immutable flag.
        atomic(OUT/'TRAIN0_authorization.json',dict(role='TRAIN/0',uses=1,execution_protocol_sha256=sha(OUT/'protocol.json'),
            bindings=reuse,old_update_eligible_remains_false=True,source='current user execute instruction'))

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
            if role=='TRAIN/0':
                raw=(DATA0/'private_tape.jsonl').read_bytes();assert hashlib.sha256(raw).hexdigest()==p['design']['data'][role]['sha256']
                rows=tuple(json.loads(x) for x in raw.splitlines());validator(rows,guard=guard)
                accesses.append(role)
                return rows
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

        # Disposable prefix uses exactly the same runner path and private-source boundary.
        rows0=tape('TRAIN/0');test=restored();probe=Runner();probe.inject_sources(rows0,guard);test_grants=0
        for point in C.control_ticks():
            if point>=2*A.MS:break
            probe.advance(point)
            while True:
                action,row,root,child,_=H.select(test,probe.public)
                with torch.no_grad():lp,value=U.joint_terms(test.model,row)[:2]
                assert float(lp)==row['log_prob'] and float(value)==row['value'] and action in probe.public.menu()
                if action.kind=='advance':break
                probe.commit(action);test_grants+=1
        public=H.FactorizedAdapter(guard=guard)
        public.__dict__.update(pickle.loads((FULL/'full/public_roots/epoch_100.pkl').read_bytes())['public_state'])
        target,options=H.maintenance_options(public);rule=public.rule_select()
        assert options and rule in options and rule in public.menu()
        test.frozen=True;rng=test.generator.get_state().clone();digest=test.parameter_digest()
        action,row,*_=H.select(test,public,deterministic=True)
        assert action in options and torch.equal(rng,test.generator.get_state()) and test.parameter_digest()==digest
        validation=probe.runtime.validation()
        assert test_grants>0 and validation['costs']['DCI']==test_grants
        assert validation['costs']['CCE']==2*test_grants and test.updates==0
        atomic(OUT/'binding_validation.json',dict(status='PASS',actual_prefix_ms=2,DG=test_grants,
            macro_replay=True,common_rule_and_actor_maintenance=True,frozen_eval_RNG_unchanged=True,
            role_and_hash_binding=True,old_partial_not_loaded=True,old_flags_unchanged=True))
        del test,probe,public,root,child,rows0
        F.FinePolicyMixin._rows.cache_clear();A.CausalAdapter._rows.cache_clear();gc.collect()
        policy=restored()
        assert torch.equal(policy.generator.get_state(),session['generator'])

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

        do_update('UPDATE_0',episode0,'TRAIN/0');del episode0;gc.collect()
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
        optimizer_updates=policy.updates if policy else 0,completed_episode_updates=policy.completed_episode_updates if policy else 0,
        data_roles_accessed=accesses,timings=dict(timings),old_TRAIN0_recollected=False,
        NOMA=False,VQ=False,P2=False,tuning=False,no_automatic_retry=True)
    if failure and policy is not None:
        import torch
        torch.save(dict(model=policy.model.state_dict(),optimizer=policy.optimizer.state_dict(),
            generator=policy.generator.get_state(),optimizer_updates=policy.updates,
            complete=False,environment_resume=False,automatic_training_resume=False),OUT/'stopped_forensic_state.pt')
    result['phase_seconds']=clocked()
    if result['complete'] and (any(v>caps[k] for k,v in result['phase_seconds'].items()) or time.perf_counter()>=deadline):
        result.update(status='INCOMPLETE_FACTORIZED_E1_CLOSEOUT_BUDGET_STOP',complete=False,reason='CLOSEOUT_BUDGET')
    atomic(OUT/'results.json',result)
    return 0 if result['complete'] else 1


if __name__=='__main__':
    if sys.argv[1]=='freeze':freeze()
    elif sys.argv[1]=='prepare':prepare()
    elif sys.argv[1]=='worker':sys.exit(worker(float(sys.argv[2])))
