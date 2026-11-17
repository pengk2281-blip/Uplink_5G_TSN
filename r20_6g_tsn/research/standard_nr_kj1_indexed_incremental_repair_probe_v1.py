"""Profile saved public state, then verify one exact implementation repair."""
from __future__ import annotations
import time
ENTER=time.perf_counter()
from collections import Counter
import cProfile
import gc
import hashlib
import json
import os
from pathlib import Path
import pickle
import struct
import subprocess
import sys
import traceback

ROOT=Path(__file__).resolve().parents[2]
PREV=ROOT/'r20_6g_tsn/artifacts/standard_nr_kj1_indexed_full_cost_v1_20261029'
OUT=ROOT/'r20_6g_tsn/artifacts/standard_nr_kj1_indexed_incremental_repair_v1_20261029'
MODULE='r20_6g_tsn.research.standard_nr_kj1_indexed_incremental_repair_probe_v1'
CANDIDATE=Path(__file__).with_name('standard_nr_kj1_indexed_incremental_adapter_v1.py')
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def atomic(p,x):
    tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8');os.replace(tmp,p)

def freeze():
    if (OUT/'launch.json').exists():raise FileExistsError('already frozen')
    inputs=dict(read(PREV/'protocol.json')['inputs'])
    for path in PREV.rglob('*'):
        if path.is_file():inputs[path.relative_to(ROOT).as_posix()]=sha(path)
    for path in (Path(__file__),OUT/'PLAN.md'):inputs[path.relative_to(ROOT).as_posix()]=sha(path)
    assert all(sha(ROOT/n)==d for n,d in inputs.items())
    previous=read(PREV/'review.json')
    p=dict(id='KJ1_INDEXED_INCREMENTAL_REPAIR_V1_20261029',authorization='用户要求按分析修复并验证；真实公开根与固定夹具完整同刻序列，不跑全长/训练/调参',
        budget=dict(total_wall_seconds=600,diagnosis_seconds=120,aggregate_RSS_bytes=2*1024**3,phase_retries=0),
        inherited_cost_lower=previous['cumulative_charged_lower_bound_seconds'],
        inherited_cost_upper=previous['conservative_cost_ledger_upper_seconds'],inherited_exact_cost=None,
        inputs=inputs,root='saved28.2859375ms history -> next real control28.428645833ms, explicitly no newly supplied feedback; never reset8 usedDCI',
        roots=['saved_conditional_next','noSR401','mixed401'],cost_repetitions=3,
        implementation='one new overlay bound after diagnosis and before validation; no old source edits',
        sequence='until advance, max8 same-occasion commits plus close; full ordered menus/binary64/features/actions/public-state and actual ledger',
        full_cost_attempts=0,training=False,NOMA=False,P2=False,VQ=False)
    atomic(OUT/'protocol.json',p);atomic(OUT/'launch.json',dict(protocol_sha256=sha(OUT/'protocol.json'),registration_seconds=time.perf_counter()-ENTER,input_count=len(inputs)))
    print(json.dumps(dict(status='FROZEN',total_seconds=600,diagnosis_seconds=120)),flush=True)

def verify():
    p=read(OUT/'protocol.json');assert sha(OUT/'protocol.json')==read(OUT/'launch.json')['protocol_sha256']
    for name,digest in p['inputs'].items():
        if sha(ROOT/name)!=digest:raise RuntimeError(('frozen input changed',name))
    return p

def used_seconds():
    used=read(OUT/'launch.json')['registration_seconds']
    if (OUT/'implementation.json').exists():used+=read(OUT/'implementation.json')['registration_seconds']
    for name in ('diagnosis','validation'):
        path=OUT/(name+'_accounting.json')
        if path.exists():used+=read(path)['phase_charged_seconds']
    return used

def bind():
    verify();assert read(OUT/'diagnosis.json')['complete']
    if (OUT/'implementation.json').exists():raise FileExistsError('already bound')
    atomic(OUT/'implementation.json',dict(source=CANDIDATE.relative_to(ROOT).as_posix(),sha256=sha(CANDIDATE),
        diagnosis_sha256=sha(OUT/'diagnosis.json'),reason='restore per-cohort candidates and stable feature bases across commits; re-evaluate resource-dependent probe, preserve indexed SR and full permissions',registration_seconds=time.perf_counter()-ENTER))
    print(json.dumps(dict(status='IMPLEMENTATION_BOUND',remaining_seconds=600-used_seconds())),flush=True)

def worker(phase,deadline):
    from r20_6g_tsn.research.standard_nr_kj1_performance_probe_v1 import MemoryProbe
    memory=MemoryProbe();next_rss=0.;peak=0;checks=[];bench=[];counts=Counter()
    def guard():
        nonlocal next_rss,peak
        now=time.perf_counter()
        if now>=deadline:raise TimeoutError('registered phase/aggregate engineering wall')
        if now>=next_rss:
            if (OUT/'STOP_REQUEST.json').exists():raise RuntimeError('COOPERATIVE_MANUAL_STOP')
            peak=max(peak,memory.rss());next_rss=now+.1
            if peak>2*1024**3:raise MemoryError('worker RSS limit')
    def save():atomic(OUT/(phase+'_progress.json'),dict(checks=checks,benchmark=bench,counts=dict(counts),remaining_seconds=max(0,deadline-time.perf_counter()),peak_worker_RSS_bytes=peak))
    try:
        p=verify();guard()
        from r20_6g_tsn.research import standard_nr_kj1_causal_adapter_v1 as A
        from r20_6g_tsn.research import standard_nr_kj1_fine_dg_v1 as F
        from r20_6g_tsn.research import standard_nr_kj1_runtime_v1 as R
        from r20_6g_tsn.research import standard_nr_kj1_public_model_v1 as M
        from r20_6g_tsn.research.standard_nr_kj1_indexed_adapter_v1 import IndexedFineAdapter
        from r20_6g_tsn.research.standard_nr_kj1_shared_preflight_v1 import public_cost_root
        profile=read(R.PROFILE);assert sha(R.PARENT)==profile['bindings']['parent_design_sha256']
        R.load_profile=M.load_profile=lambda:json.loads(json.dumps(profile))
        saved=pickle.loads((PREV/'diagnostic_root.pkl').read_bytes())['public_state']
        saved_next=next(t for t in A.control_ticks() if t>saved['tick'])
        pending={r.get('grant_id') for ready,_,r in saved['_pending_records'] if ready<saved_next and r['kind']=='PUSCH'}
        missing=[g.grant_id for g in saved['_active'] if g.interval[1]+A.DECODE<saved_next and g.grant_id not in saved['_acknowledged'] and g.grant_id not in pending]
        assert not missing,('cannot invent required feedback',missing)
        def new(cls,name):
            a=cls(guard=guard)
            if name=='saved_conditional_next':
                a.__dict__.update(pickle.loads((PREV/'diagnostic_root.pkl').read_bytes())['public_state'])
                a.guard=guard;a.observe(saved_next)
            elif name=='mixed401':a.observe(*public_cost_root())
            elif name=='noSR401':a.observe(401*A.MS+A.EDGES[8])
            else:raise ValueError(name)
            return a
        def select(a):
            if isinstance(a,IndexedFineAdapter):return a.rule_select()
            menu=a.menu();considered=a.decision_menu(menu);return a.rule_select(considered,a.features(considered))
        fields=('_states','_entries','_grants','_by_ue','_by_pid','_active','_acknowledged','_tb_origins','_completed_protocols','_pending_records','_shadow_load','shadow_audit','_cleanup_SR','_cleanup_new','_cleanup_known','_cleanup_watermark','_untouched','_member_tuples','tick','used')
        def causal(a):return {key:getattr(a,key) for key in fields}
        def run_sequence(a,ledger=None):
            actions=[]
            for _ in range(9):
                guard();action=select(a);actions.append(action)
                if action.kind=='advance':return actions
                if ledger is not None:
                    values=dict(action.payload);values.pop('mode');values.pop('rv');values['ue']=action.ue_ids[0];ledger.admit(A.Grant(**values))
                a.commit(action)
            raise AssertionError('sequence exceeded8DCI plus close')
        def release():F.FinePolicyMixin._rows.cache_clear();A.CausalAdapter._rows.cache_clear();gc.collect();guard()
        if phase=='diagnosis':
            a=new(IndexedFineAdapter,'saved_conditional_next');initial_used=a.used
            profiler=cProfile.Profile();start=time.perf_counter();profiler.enable()
            try:actions=run_sequence(a)
            finally:profiler.disable()
            elapsed=time.perf_counter()-start;profiler.dump_stats(str(OUT/'baseline_sequence.prof'))
            items=[]
            for entry in profiler.getstats():
                code=entry.code
                if hasattr(code,'co_name'):label=f'{Path(code.co_filename).name}:{code.co_firstlineno}:{code.co_name}'
                else:label=str(code)
                items.append(dict(function=label,calls=entry.callcount,self_seconds=entry.inlinetime,cumulative_seconds=entry.totaltime))
            result=dict(status='DIAGNOSIS_COMPLETE',complete=True,source_tick=saved['tick'],source_used=saved['used'],derived_tick=saved_next,derived_used=initial_used,
                condition='no newly supplied feedback; no missing due PUSCH; not actual next-business-state certification',
                commits=len(actions)-1,actions=[a.action_id for a in actions],profiled_sequence_seconds=elapsed,
                top_self=sorted(items,key=lambda x:x['self_seconds'],reverse=True)[:25],top_cumulative=sorted(items,key=lambda x:x['cumulative_seconds'],reverse=True)[:20],
                profile_times_not_used_as_speedup_denominator=True,index_counts=dict(a.index_counts))
        else:
            binding=read(OUT/'implementation.json');assert sha(ROOT/binding['source'])==binding['sha256'];assert sha(OUT/'diagnosis.json')==binding['diagnosis_sha256']
            from r20_6g_tsn.research.standard_nr_kj1_indexed_incremental_adapter_v1 import IndexedIncrementalAdapter
            for name in p['roots']:
                left=new(F.FineAdapter,name);right=new(IndexedIncrementalAdapter,name);steps=[]
                ledger=F.FineLedger(left.parent,profile)
                for g,mode,rv,rnti in left._entries.values():ledger.admit(g)
                for step in range(9):
                    guard();lm=left.menu();rm=tuple(a for a in right.menu());assert tuple(lm)==rm,'ordered physical permissions'
                    lf,rf=left.features(lm),right.features(rm)
                    for x,y in zip(lf,rf):guard();assert struct.pack('<24d',*x)==struct.pack('<24d',*y),'binary64 features'
                    assert len(lf)==len(rf)==len(lm);counts['pairs']+=1;counts['feature_rows']+=len(lm)
                    chosen=select(left);assert chosen==right.rule_select(),'reference action';assert causal(left)==causal(right),'causal public state'
                    steps.append(dict(used=left.used,menu_rows=len(lm),action=chosen.action_id))
                    if chosen.kind=='advance':break
                    values=dict(chosen.payload);values.pop('mode');values.pop('rv');values['ue']=chosen.ue_ids[0];ledger.admit(A.Grant(**values))
                    left.commit(chosen);right.commit(chosen);assert causal(left)==causal(right),'postcommit state'
                else:raise AssertionError('sequence not closed')
                checks.append(dict(root=name,passed=True,steps=steps,actual_shared_ledger=True));del left,right,lm,rm,lf,rf;release();save()
            runtimes=[F.FineRuntime(mode='IDEAL_STRUCTURE') for _ in range(2)]
            adapters=[F.FineAdapter(guard=guard),IndexedIncrementalAdapter(guard=guard)];cursors=[0,0];selections=0
            for runtime in runtimes:
                for ue,cl,e in ((0,'A0',0),(1,'A1',1),(2,'B0',0),(3,'B1',2),(5,'E2',0)):runtime.inject_message(ue,cl,e*A.MS,'incremental-repair-'+cl)
            for point in A.control_ticks(5*A.MS):
                for i,(runtime,adapter) in enumerate(zip(runtimes,adapters)):
                    guard();runtime.advance(point);records=runtime.public_records(point);adapter.observe(point,records[cursors[i]:]);cursors[i]=len(records)
                while True:
                    guard();action=select(adapters[0]);assert action==adapters[1].rule_select();selections+=1;assert selections<=135
                    if action.kind=='advance':break
                    for runtime,adapter in zip(runtimes,adapters):runtime.commit_action(action);adapter.commit(action)
                    assert causal(adapters[0])==causal(adapters[1])
            for runtime in runtimes:runtime.advance(5*A.MS)
            assert runtimes[0].validation()==runtimes[1].validation() and runtimes[0].public_records()==runtimes[1].public_records()
            checks.append(dict(root='actual5messages5ms',passed=True,selections=selections,byte_feedback_costs_CQF_equal=True));del runtimes,adapters;release();save()
            for name in p['roots']:
                for repetition in range(3):
                    variants=[('indexed',IndexedFineAdapter),('eager_incremental',F.FineAdapter),('repaired',IndexedIncrementalAdapter)]
                    if repetition%2:variants.reverse()
                    row=dict(root=name,repetition=repetition);first_actions=first_state=None
                    for label,cls in variants:
                        start=time.perf_counter();adapter=new(cls,name);setup=time.perf_counter()-start
                        before=dict(getattr(adapter,'index_counts',{}));start=time.perf_counter();actions=run_sequence(adapter);elapsed=time.perf_counter()-start
                        after=dict(getattr(adapter,'index_counts',{}));sequence=[x.action_id for x in actions]
                        if first_actions is None:first_actions=sequence;first_state=causal(adapter)
                        else:assert sequence==first_actions and causal(adapter)==first_state
                        row[label]=dict(seconds=elapsed,setup_seconds=setup,commits=len(actions)-1,actions=sequence,
                            index_count_delta={k:after.get(k,0)-before.get(k,0) for k in after},
                            incremental_counts=dict(adapter._inc_counts))
                        del adapter;release()
                    row['speedup_vs_indexed']=row['indexed']['seconds']/row['repaired']['seconds']
                    row['speedup_vs_eager_incremental']=row['eager_incremental']['seconds']/row['repaired']['seconds']
                    bench.append(row);save()
            result=dict(status='REPAIR_EQUIVALENCE_AND_SEQUENCE_COST_COMPLETE',complete=True,checks=checks,counts=dict(counts),benchmark=bench,full_cost_seconds=None,business_metrics=None)
        result.update(phase=phase,peak_worker_RSS_bytes=peak,full_cost_attempts=0,training_updates=0,NOMA=False,P2=False,VQ=False)
    except BaseException as error:
        result=dict(status='INCOMPLETE_ENGINEERING_STOP',complete=False,phase=phase,reason=str(error),exception_type=type(error).__name__,traceback=traceback.format_exc(),checks=checks,benchmark=bench,counts=dict(counts),full_cost_attempts=0,training_updates=0)
    atomic(OUT/(phase+'.json'),result);memory.close()

def run_phase(phase):
    p=verify();used=used_seconds();remaining=600-used
    if phase=='validation':
        assert read(OUT/'diagnosis.json')['complete'];b=read(OUT/'implementation.json');assert sha(ROOT/b['source'])==b['sha256']
    if (OUT/(phase+'_started.json')).exists():raise FileExistsError('phase already attempted')
    atomic(OUT/(phase+'_started.json'),dict(pid=os.getpid(),time=time.time(),previous_new_charged_seconds=used))
    from r20_6g_tsn.research.standard_nr_kj1_performance_probe_v1 import MemoryProbe
    cap=min(remaining,120 if phase=='diagnosis' else remaining);parent_end=ENTER+cap-1;child_end=parent_end-1
    assert cap>2
    memory=MemoryProbe();peak=0;stop=None;child=None
    env=dict(os.environ,PYTHONUTF8='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
    with (OUT/(phase+'_stdout.log')).open('xb') as stdout,(OUT/(phase+'_stderr.log')).open('xb') as stderr:
        try:
            child=subprocess.Popen([sys.executable,'-m',MODULE,'worker',phase,str(child_end)],cwd=ROOT,env=env,stdout=stdout,stderr=stderr)
            while child.poll() is None:
                if time.perf_counter()>=parent_end:stop='EXTERNAL_PHASE_WALL';child.kill();break
                if (OUT/'STOP_REQUEST.json').exists():
                    stop='COOPERATIVE_MANUAL_STOP'
                    try:child.wait(timeout=1)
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
    elapsed=time.perf_counter()-ENTER
    atomic(OUT/(phase+'_accounting.json'),dict(phase_charged_seconds=elapsed,aggregate_new_charged_seconds=used+elapsed,
        inherited_cost_lower=p['inherited_cost_lower'],inherited_cost_upper=p['inherited_cost_upper'],
        cumulative_cost_lower=p['inherited_cost_lower']+used+elapsed,cumulative_cost_upper=p['inherited_cost_upper']+used+elapsed,
        inherited_exact_cost_unknown=True,aggregate_RSS_peak_bytes=peak,external_stop=stop))
    result=read(OUT/(phase+'.json')) if (OUT/(phase+'.json')).exists() else dict(complete=False,reason='missing worker result',external_stop=stop)
    print(json.dumps(dict(phase=phase,complete=result['complete'],reason=result.get('reason'),new_phase_seconds=elapsed,aggregate_new_seconds=used+elapsed),ensure_ascii=False),flush=True)

if __name__=='__main__':
    if sys.argv[1]=='freeze':freeze()
    elif sys.argv[1]=='bind':bind()
    elif sys.argv[1]=='run':run_phase(sys.argv[2])
    elif sys.argv[1]=='worker':worker(sys.argv[2],float(sys.argv[3]))
