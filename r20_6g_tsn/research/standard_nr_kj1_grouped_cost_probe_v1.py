"""Combined grouped-argmax validation/calibration and one conditional full cost."""
from __future__ import annotations
import time
ENTER=time.perf_counter()
from collections import Counter
import cProfile
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import pickle
import statistics
import struct
import subprocess
import sys
import traceback

ROOT=Path(__file__).resolve().parents[2]
PREV=ROOT/'r20_6g_tsn/artifacts/standard_nr_kj1_indexed_incremental_repair_v1_20261029'
SAVED=ROOT/'r20_6g_tsn/artifacts/standard_nr_kj1_indexed_full_cost_v1_20261029'
OUT=ROOT/'r20_6g_tsn/artifacts/standard_nr_kj1_grouped_active_v1_20261029'
MODULE='r20_6g_tsn.research.standard_nr_kj1_grouped_cost_probe_v1'
CANDIDATE=Path(__file__).with_name('standard_nr_kj1_grouped_active_adapter_v1.py')
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def atomic(p,x):
    tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8');os.replace(tmp,p)

def freeze():
    if (OUT/'launch.json').exists():raise FileExistsError('already registered')
    inputs=dict(read(PREV/'protocol.json')['inputs'])
    binding=read(PREV/'implementation.json');inputs[binding['source']]=binding['sha256']
    for f in PREV.iterdir():
        if f.is_file():inputs[f.relative_to(ROOT).as_posix()]=sha(f)
    for f in (Path(__file__),CANDIDATE,OUT/'PLAN.md'):inputs[f.relative_to(ROOT).as_posix()]=sha(f)
    assert all(sha(ROOT/n)==d for n,d in inputs.items())
    account=read(PREV/'validation_accounting.json')
    p=dict(id='KJ1_GROUPED_ACTIVE_COMBINED_V1_20261029',authorization='用户明确执行4点：分组选择＋活动索引，实现等价/成本定标，信号成立后独立冻结唯一全长，合作停止及可靠收费；不恢复旧停止',
        budget=dict(local_wall_seconds=600,aggregate_RSS_bytes=2*1024**3,implementation_repairs_max=1),
        inherited_lower=account['cumulative_cost_lower'],inherited_upper=account['cumulative_cost_upper'],inherited_exact=None,
        roots=['saved_conditional_next','noSR401','mixed401'],cost_repetitions=3,inputs=inputs,
        promotion=dict(all_technical_pass=True,real_history_median_speedup_min=3.,rank_descriptor_fraction_max=.5,
            no_material_other_root_regression=True,budget_formula='max3600,ceilminute(2*2964*max_new_median+120)',full_cap_seconds_max=7200),
        full_attempts_max=1,training=False,NOMA=False,P2=False,VQ=False)
    atomic(OUT/'protocol.json',p);atomic(OUT/'launch.json',dict(protocol_sha256=sha(OUT/'protocol.json'),registration_seconds=time.perf_counter()-ENTER,input_count=len(inputs)))
    (OUT/'original_sources').mkdir(exist_ok=True)
    for f in (Path(__file__),CANDIDATE):(OUT/'original_sources'/f.name).write_bytes(f.read_bytes())
    print(json.dumps(dict(status='FROZEN',local_seconds=600,input_count=len(inputs))),flush=True)

def verify():
    p=read(OUT/'protocol.json');assert sha(OUT/'protocol.json')==read(OUT/'launch.json')['protocol_sha256']
    overrides={}
    if (OUT/'repair_binding.json').exists():
        b=read(OUT/'repair_binding.json');assert b['repair_number']==1 and not read(OUT/'local_0.json')['complete']
        assert read(OUT/'local_0.json').get('exception_type') not in ('TimeoutError','MemoryError')
        for name,digest in b['new_sha256'].items():
            assert name in (Path(__file__).relative_to(ROOT).as_posix(),CANDIDATE.relative_to(ROOT).as_posix())
            assert sha(OUT/'original_sources'/Path(name).name)==p['inputs'][name]
            overrides[name]=digest
    for name,digest in p['inputs'].items():
        if sha(ROOT/name)!=overrides.get(name,digest):raise RuntimeError(('input changed',name))
    return p

def local_used():
    used=read(OUT/'launch.json')['registration_seconds']
    for i in (0,1):
        f=OUT/f'local_{i}_accounting.json'
        if f.exists():used+=read(f)['phase_charged_seconds']
    if (OUT/'repair_binding.json').exists():used+=read(OUT/'repair_binding.json')['registration_seconds']
    return used

def bind_repair():
    assert not (OUT/'repair_binding.json').exists() and not read(OUT/'local_0.json')['complete']
    b=dict(repair_number=1,reason='pure implementation correction; no resource, policy, data, threshold or timing configuration change',
        failed_result_sha256=sha(OUT/'local_0.json'),failed_cost_sha256=sha(OUT/'local_0_accounting.json'),
        new_sha256={f.relative_to(ROOT).as_posix():sha(f) for f in (Path(__file__),CANDIDATE)},registration_seconds=time.perf_counter()-ENTER)
    atomic(OUT/'repair_binding.json',b);verify()

def local_worker(attempt,deadline):
    from r20_6g_tsn.research.standard_nr_kj1_performance_probe_v1 import MemoryProbe
    memory=MemoryProbe();next_rss=0.;peak=0;checks=[];bench=[];counts=Counter();label=f'local_{attempt}'
    def guard():
        nonlocal next_rss,peak
        now=time.perf_counter()
        if now>=deadline:raise TimeoutError('aggregate600s local wall')
        if now>=next_rss:
            if (OUT/'STOP_REQUEST.json').exists():raise RuntimeError('COOPERATIVE_MANUAL_STOP')
            peak=max(peak,memory.rss());next_rss=now+.1
            if peak>2*1024**3:raise MemoryError('2GiB worker RSS')
    def save():atomic(OUT/(label+'_progress.json'),dict(checks=checks,benchmark=bench,counts=dict(counts),remaining_seconds=max(0,deadline-time.perf_counter()),peak_worker_RSS_bytes=peak))
    try:
        p=verify();guard()
        from r20_6g_tsn.research import standard_nr_kj1_causal_adapter_v1 as A
        from r20_6g_tsn.research import standard_nr_kj1_fine_dg_v1 as F
        from r20_6g_tsn.research import standard_nr_kj1_runtime_v1 as R
        from r20_6g_tsn.research import standard_nr_kj1_public_model_v1 as M
        from r20_6g_tsn.research.standard_nr_kj1_shared_preflight_v1 import public_cost_root
        from r20_6g_tsn.research.standard_nr_kj1_indexed_incremental_adapter_v1 import IndexedIncrementalAdapter as Base
        from r20_6g_tsn.research.standard_nr_kj1_grouped_active_adapter_v1 import GroupedActiveAdapter as New
        profile=read(R.PROFILE);assert sha(R.PARENT)==profile['bindings']['parent_design_sha256']
        R.load_profile=M.load_profile=lambda:json.loads(json.dumps(profile))
        saved=pickle.loads((SAVED/'diagnostic_root.pkl').read_bytes())['public_state']
        target=next(t for t in A.control_ticks() if t>saved['tick'])
        held={r.get('grant_id') for ready,_,r in saved['_pending_records'] if ready<target and r['kind']=='PUSCH'}
        assert not [g for g in saved['_active'] if g.interval[1]+A.DECODE<target and g.grant_id not in saved['_acknowledged'] and g.grant_id not in held]
        def new(cls,name):
            a=cls(guard=guard)
            if name=='saved_conditional_next':a.__dict__.update(pickle.loads((SAVED/'diagnostic_root.pkl').read_bytes())['public_state']);a.guard=guard;a.observe(target)
            elif name=='mixed401':a.observe(*public_cost_root())
            elif name=='noSR401':a.observe(401*A.MS+A.EDGES[8])
            elif name=='empty0':a.observe(0)
            return a
        fields=('_states','_entries','_grants','_by_ue','_by_pid','_active','_acknowledged','_tb_origins','_completed_protocols','_pending_records','_shadow_load','shadow_audit','_cleanup_SR','_cleanup_new','_cleanup_known','_cleanup_watermark','_untouched','_member_tuples','tick','used')
        def causal(a):return {key:getattr(a,key) for key in fields}
        def sequence(a):
            actions=[]
            for _ in range(9):
                guard();action=a.rule_select();actions.append(action)
                if action.kind=='advance':return actions
                a.commit(action)
            raise AssertionError('sequence exceeded8DCI plus close')
        def release():F.FinePolicyMixin._rows.cache_clear();A.CausalAdapter._rows.cache_clear();gc.collect();guard()
        # Current repaired baseline, not the already superseded indexed code.
        a=new(Base,'saved_conditional_next');prof=cProfile.Profile();start=time.perf_counter();prof.enable()
        try:actions=sequence(a)
        finally:prof.disable()
        prof.dump_stats(str(OUT/(label+'_baseline.prof')))
        items=[]
        for e in prof.getstats():
            c=e.code;name=f'{Path(c.co_filename).name}:{c.co_firstlineno}:{c.co_name}' if hasattr(c,'co_name') else str(c)
            items.append(dict(function=name,calls=e.callcount,self_seconds=e.inlinetime,cumulative_seconds=e.totaltime))
        atomic(OUT/(label+'_profile.json'),dict(profiled_seconds=time.perf_counter()-start,commits=len(actions)-1,top_self=sorted(items,key=lambda x:x['self_seconds'],reverse=True)[:25],top_cumulative=sorted(items,key=lambda x:x['cumulative_seconds'],reverse=True)[:20]))
        del a;release()
        def compare(left,right):
            guard();lm=tuple(x for x in left.menu());rm=tuple(x for x in right.menu());assert lm==rm,'ordered physical menu'
            lf,rf=left.features(lm),right.features(rm)
            assert len(lf)==len(rf)==len(lm)
            for x,y in zip(lf,rf):guard();assert struct.pack('<24d',*x)==struct.pack('<24d',*y),'feature bits'
            action=left.rule_select();assert action==right.rule_select(),'original first action/tie'
            assert causal(left)==causal(right),'public state'
            counts['pairs']+=1;counts['full_feature_rows']+=len(lm)
            return action,lm
        for name in p['roots']+['empty0']:
            left=new(Base,name);right=new(New,name);ledger=F.FineLedger(left.parent,profile);steps=[]
            for g,_,_,_ in left._entries.values():ledger.admit(g)
            for _ in range(9):
                action,menu=compare(left,right);steps.append(dict(used=left.used,rows=len(menu),action=action.action_id))
                if action.kind=='advance':break
                v=dict(action.payload);v.pop('mode');v.pop('rv');v['ue']=action.ue_ids[0];ledger.admit(A.Grant(**v))
                left.commit(action);right.commit(action);assert causal(left)==causal(right)
            else:raise AssertionError('did not close')
            checks.append(dict(root=name,passed=True,steps=steps,shared_ledger=True));del left,right,menu;release();save()
        # Force a legal child instead of the rule's choice: parent disappears,
        # next frequency representative, ordering and full permissions agree.
        left=new(Base,'noSR401');right=new(New,'noSR401');menu=tuple(left.menu())
        parent=next(a for a in menu if a.kind=='full' and a.ue_ids[0]>=4 and dict(a.payload)['slot']==1)
        pv=dict(parent.payload)
        child=next(a for a in menu if a.kind=='small' and a.ue_ids==parent.ue_ids and all(dict(a.payload)[k]==pv[k] for k in ('epoch','slot','symbol')) and pv['rb']<=dict(a.payload)['rb']<pv['rb']+12)
        left.commit(child);right.commit(child);assert parent not in right.menu();compare(left,right)
        checks.append(dict(root='forced_child_parent_and_representative_invalidation',passed=True));del left,right,menu;release()
        # Same-control reversed nonoverlap must stay legal. At a strictly later
        # control the same earlier-time proposal must be rejected by ordering.
        left=new(Base,'noSR401');right=new(New,'noSR401');menu=tuple(left.menu())
        pairs=[]
        for late in menu:
            if late.kind not in ('small','full') or late.ue_ids[0]<4:continue
            v=dict(late.payload)
            if v['slot']!=1:continue
            start,_=A.span(v['epoch'],v['slot'],v['symbol'])
            early=next((x for x in menu if x.kind in ('small','full') and x.ue_ids==late.ue_ids and dict(x.payload)['slot']==1 and A.span(dict(x.payload)['epoch'],1,dict(x.payload)['symbol'])[1]<=start),None)
            if early is not None:pairs=[late,early];break
        assert pairs,'ordering fixture unavailable'
        late,early=pairs
        for a in (left,right):a.commit(late)
        ev=dict(early.payload);ev.pop('mode');ev.pop('rv');ev['ue']=early.ue_ids[0];ev['pid']=left._inc_pid_choice(ev['ue'])[0];g=A.Grant(**ev)
        assert left._legal(g) and right._legal(g),'same control strict inequality'
        next_tick=left._next_control()
        # Diagnostic predicate needs no invented received feedback: only the
        # control fields of this proposal advance; current slot/area retained.
        occasion=A._occasion(next_tick);g2=A.Grant(g.grant_id,g.ue,g.epoch,g.slot,g.symbol,g.rb,g.width,g.pid,g.ndi,occasion[0],occasion[1],g.k2)
        assert not left._legal(g2) and not right._legal(g2),'strict earlier control prefix'
        checks.append(dict(root='same_vs_later_control_ordering',passed=True));del left,right,menu;release()
        runtimes=[F.FineRuntime(mode='IDEAL_STRUCTURE') for _ in range(2)];adapters=[Base(guard=guard),New(guard=guard)];cursors=[0,0];n=0
        for runtime in runtimes:
            for ue,cl,e in ((0,'A0',0),(1,'A1',1),(2,'B0',0),(3,'B1',2),(5,'E2',0)):runtime.inject_message(ue,cl,e*A.MS,'grouped-'+cl)
        for point in A.control_ticks(5*A.MS):
            for i,(r,a) in enumerate(zip(runtimes,adapters)):
                guard();r.advance(point);records=r.public_records(point);a.observe(point,records[cursors[i]:]);cursors[i]=len(records)
            while True:
                guard();action=adapters[0].rule_select();assert action==adapters[1].rule_select();n+=1;assert n<=135
                if action.kind=='advance':break
                for r,a in zip(runtimes,adapters):r.commit_action(action);a.commit(action)
                assert causal(adapters[0])==causal(adapters[1])
        for r in runtimes:r.advance(5*A.MS)
        assert runtimes[0].validation()==runtimes[1].validation() and runtimes[0].public_records()==runtimes[1].public_records()
        checks.append(dict(root='actual5messages5ms_across_observe',passed=True,selections=n));del runtimes,adapters;release();save()
        medians={};visits={}
        for name in p['roots']:
            for rep in range(3):
                row=dict(root=name,repetition=rep);actions0=state0=None
                variants=[('baseline',Base),('grouped',New)]
                if rep%2:variants.reverse()
                for label_,cls in variants:
                    start=time.perf_counter();a=new(cls,name);setup=time.perf_counter()-start
                    before=dict(getattr(a,'group_counts',{}));start=time.perf_counter();actions=sequence(a);seconds=time.perf_counter()-start
                    delta={k:v-before.get(k,0) for k,v in getattr(a,'group_counts',{}).items()}
                    if actions0 is None:actions0=actions;state0=causal(a)
                    else:assert actions==actions0 and causal(a)==state0
                    row[label_]=dict(seconds=seconds,setup_seconds=setup,commits=len(actions)-1,actions=[x.action_id for x in actions],group_work=delta)
                    del a;release()
                row['speedup']=row['baseline']['seconds']/row['grouped']['seconds'];bench.append(row);save()
            subset=[x for x in bench if x['root']==name]
            medians[name]={label_:statistics.median(x[label_]['seconds'] for x in subset) for label_ in ('baseline','grouped')}
        # Complete nonadvance row visits from original frozen diagnostic of the
        # very same sequence, not a cache-hit count.
        historical=read(PREV/'validation.json')['benchmark'];ref=next(x for x in historical if x['root']=='saved_conditional_next')
        full_rows=sum(ref['indexed']['index_count_delta'].get(k,0) for k in ('feature_evaluations','feature_reuses'))
        gwork=[x['grouped']['group_work'].get('rank_descriptors_visited',0) for x in bench if x['root']=='saved_conditional_next']
        ratio=statistics.median(gwork)/full_rows
        gain=medians['saved_conditional_next']['baseline']/medians['saved_conditional_next']['grouped']
        no_regression=all(v['grouped']<=1.1*v['baseline'] for v in medians.values())
        promote=gain>=3 and ratio<=.5 and no_regression
        result=dict(status='GROUPED_LOCAL_COMPLETE',complete=True,checks=checks,counts=dict(counts),benchmark=bench,medians=medians,
            promotion=dict(eligible=promote,real_history_speedup=gain,descriptor_fraction=ratio,old_full_rows=full_rows,no_material_other_regression=no_regression),
            full_cost_attempts=0,training_updates=0,peak_worker_RSS_bytes=peak)
    except BaseException as error:
        result=dict(status='GROUPED_LOCAL_INCOMPLETE',complete=False,reason=str(error),exception_type=type(error).__name__,traceback=traceback.format_exc(),checks=checks,benchmark=bench,counts=dict(counts),full_cost_attempts=0,training_updates=0)
    atomic(OUT/f'local_{attempt}.json',result);memory.close()

def freeze_full():
    p=verify();attempt=1 if (OUT/'local_1.json').exists() else 0;r=read(OUT/f'local_{attempt}.json')
    assert r['complete'] and r['promotion']['eligible'],'no evidence for full attempt'
    full=OUT/'full';full.mkdir(exist_ok=True)
    if (full/'launch.json').exists():raise FileExistsError('full already frozen')
    measured=max(v['grouped'] for v in r['medians'].values())
    planned=max(3600,60*math.ceil((2*2964*measured+120)/60))
    if planned>7200:raise RuntimeError('calibrated cost exceeds registered one-attempt investment ceiling')
    parent=read(SAVED/'protocol.json');inputs=dict(p['inputs'])
    if (OUT/'repair_binding.json').exists():inputs.update(read(OUT/'repair_binding.json')['new_sha256'])
    for f in OUT.iterdir():
        if f.is_file():inputs[f.relative_to(ROOT).as_posix()]=sha(f)
    fp=dict(id='KJ1_GROUPED_ACTIVE_FULL_COST_V1_20261029',authorization=p['authorization'],budget=dict(wall_seconds=planned,technical_seconds=120,aggregate_RSS_bytes=2*1024**3,checkpoint_bytes=512*1024**2,full_cost_attempts=1,worker_finish_margin_seconds=2),
        budget_basis=dict(measured_max_root_median=measured,flat_cost_management_scenario=2964*measured,margin_factor=2,overhead_allowance=120,not_a_mathematical_runtime_bound=True),
        data=parent['data'],trace=parent['trace'],inputs=inputs,
        checkpoint=parent['checkpoint'],inherited_lower=p['inherited_lower']+local_used(),inherited_upper=p['inherited_upper']+local_used(),
        full_environment_resume=False,training=False,NOMA=False,P2=False,VQ=False)
    atomic(full/'protocol.json',fp);atomic(full/'launch.json',dict(protocol_sha256=sha(full/'protocol.json'),registration_seconds=time.perf_counter()-ENTER))
    print(json.dumps(dict(status='FULL_FROZEN',wall_seconds=planned,measured_max_root_median=measured)),flush=True)

def full_worker(deadline):
    # Reuse frozen complete runner/evaluator with process-local dependency
    # substitution. No parent scientific source bytes are edited.
    from r20_6g_tsn.research import standard_nr_kj1_indexed_full_cost_v1 as B
    from r20_6g_tsn.research import standard_nr_kj1_indexed_adapter_v1 as I
    from r20_6g_tsn.research import standard_nr_kj1_performance_probe_v1 as P
    from r20_6g_tsn.research.standard_nr_kj1_grouped_active_adapter_v1 import GroupedActiveAdapter
    full=OUT/'full';captured={};oldProbe=P.MemoryProbe;oldTimings=P.Timings
    class CooperativeProbe(oldProbe):
        def rss(self,pid=None):
            if (OUT/'STOP_REQUEST.json').exists():raise RuntimeError('COOPERATIVE_MANUAL_STOP')
            return super().rss(pid)
    class WorkTimings(oldTimings):
        def call(self,name,fn,*args,**kwargs):
            value=super().call(name,fn,*args,**kwargs)
            if name=='environment_setup':captured['runner']=value
            return value
        def snapshot(self):
            value=super().snapshot()
            if 'runner' in captured:value['grouped_work']=dict(captured['runner'].public.group_counts)
            return value
    def verify_full():
        fp=read(full/'protocol.json');assert sha(full/'protocol.json')==read(full/'launch.json')['protocol_sha256']
        for name,digest in fp['inputs'].items():assert sha(ROOT/name)==digest,name
        return fp
    def export(adapter):
        excluded={'guard','_cached_menu','_action_class','_later_cache','_finish_cache','_negative_sr_cache','_class_tuple_cache'}
        return {k:v for k,v in adapter.__dict__.items() if k not in excluded and not k.startswith(('_inc_','_exact_','_idx_','_rank_'))}
    B.OUT=full;B.verify=verify_full;B.public_state=export;I.IndexedFineAdapter=GroupedActiveAdapter
    P.MemoryProbe=CooperativeProbe;P.Timings=WorkTimings
    B.worker(deadline)

def run(kind,attempt=0):
    p=verify();full=kind=='full';folder=OUT/'full' if full else OUT
    if full:
        fp=read(folder/'protocol.json');assert sha(folder/'protocol.json')==read(folder/'launch.json')['protocol_sha256']
        cap=fp['budget']['wall_seconds'];prior=read(folder/'launch.json')['registration_seconds'];label='full';lower=fp['inherited_lower'];upper=fp['inherited_upper']
    else:
        assert attempt in (0,1) and (attempt==0 or (OUT/'repair_binding.json').exists())
        cap=600-local_used();prior=0;label=f'local_{attempt}';lower=p['inherited_lower']+local_used();upper=p['inherited_upper']+local_used()
    if (folder/(label+'_started.json')).exists():raise FileExistsError('attempt already used')
    atomic(folder/(label+'_started.json'),dict(pid=os.getpid(),time=time.time(),cap=cap))
    from r20_6g_tsn.research.standard_nr_kj1_performance_probe_v1 import MemoryProbe
    memory=MemoryProbe();peak=0;stop=None;child=None;end=ENTER+cap-prior-1;worker_end=end-2
    env=dict(os.environ,PYTHONUTF8='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
    with (folder/(label+'_stdout.log')).open('xb') as stdout,(folder/(label+'_stderr.log')).open('xb') as stderr:
        try:
            args=[sys.executable,'-m',MODULE,'worker',kind,str(attempt),str(worker_end)]
            child=subprocess.Popen(args,cwd=ROOT,env=env,stdout=stdout,stderr=stderr)
            while child.poll() is None:
                if time.perf_counter()>=end:stop='EXTERNAL_WALL';child.kill();break
                if (OUT/'STOP_REQUEST.json').exists():
                    stop='COOPERATIVE_MANUAL_STOP'
                    try:child.wait(timeout=2)
                    except subprocess.TimeoutExpired:child.kill()
                    break
                try:peak=max(peak,memory.rss()+memory.rss(child.pid))
                except OSError:
                    if child.poll() is not None:break
                    raise
                if peak>2*1024**3:stop='EXTERNAL_2GIB_RSS';child.kill();break
                time.sleep(.1)
        except BaseException as error:stop='PARENT_EXCEPTION:'+type(error).__name__
        finally:
            if child is not None:
                if child.poll() is None:child.kill()
                child.wait(timeout=1)
            memory.close()
    elapsed=time.perf_counter()-ENTER+prior
    atomic(folder/(label+'_accounting.json'),dict(phase_charged_seconds=elapsed,cumulative_lower=lower+elapsed,cumulative_upper=upper+elapsed,inherited_exact_unknown=True,aggregate_RSS_peak_bytes=peak,external_stop=stop))
    result_path=folder/'worker_result.json' if full else OUT/f'local_{attempt}.json'
    result=read(result_path) if result_path.exists() else dict(complete=False,reason='missing worker result')
    if full:
        result.update(accounting=read(folder/(label+'_accounting.json')),protocol_sha256=sha(folder/'protocol.json'))
        if stop:result.update(complete=False,external_stop=stop)
        atomic(folder/'results.json',result)
    print(json.dumps(dict(phase=kind,attempt=attempt,complete=result.get('complete'),reason=result.get('reason'),phase_seconds=elapsed),ensure_ascii=False),flush=True)

if __name__=='__main__':
    command=sys.argv[1]
    if command=='freeze':freeze()
    elif command=='bind-repair':bind_repair()
    elif command=='freeze-full':freeze_full()
    elif command=='run':run(sys.argv[2],int(sys.argv[3]) if len(sys.argv)>3 else 0)
    elif command=='worker':full_worker(float(sys.argv[4])) if sys.argv[2]=='full' else local_worker(int(sys.argv[3]),float(sys.argv[4]))
