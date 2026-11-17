"""Finite exactness and fixed-public-root cost checks. No full traffic run."""
from __future__ import annotations
import time
ENTER = time.perf_counter()
import gc
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import traceback

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/'r20_6g_tsn/artifacts/standard_nr_kj1_indexed_cost_v1_20261029'
PREV = ROOT/'r20_6g_tsn/artifacts/standard_nr_kj1_fine_late_dg_v1_20261029'
MODULE = 'r20_6g_tsn.research.standard_nr_kj1_indexed_cost_probe_v1'

def read(p): return json.loads(p.read_text(encoding='utf-8'))
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def atomic(p, data):
    tmp = p.with_suffix(p.suffix+'.tmp')
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    os.replace(tmp, p)

def freeze():
    if (OUT/'launch.json').exists(): raise FileExistsError('already frozen')
    bindings = dict(read(PREV/'protocol.json')['input_sha256'])
    for name in ('protocol.json','launch.json','results.json','progress.json','REPORT.md','review.json','fine_technical.json','technical.json'):
        p=PREV/name; bindings[p.relative_to(ROOT).as_posix()] = sha(p)
    for p in (Path(__file__), Path(__file__).with_name('standard_nr_kj1_indexed_adapter_v1.py'), OUT/'ANALYSIS.md'):
        bindings[p.relative_to(ROOT).as_posix()] = sha(p)
    assert all(sha(ROOT/k)==v for k,v in bindings.items())
    protocol = dict(id='KJ1_EXACT_INDEXED_PUBLIC_ROOT_COST_V1_20261029',
        authorization='用户按建议执行，并要求先分析成本、分析降本后再运行；本包只作定向等价与固定公开状态成本小测，不运行全长/训练/新业务比较',
        inherited_charged_seconds=read(PREV/'results.json')['cumulative_project_charged_seconds'],
        budget=dict(wall_seconds=600, aggregate_RSS_bytes=2*1024**3, sample_seconds=.1,
                    full_cost_attempts=0, repairs_or_retries_in_this_execution=0),
        budget_basis='previous full-menu finite tests ~19s; this package adds four fixed-root equivalence cases and9 paired one-decision microbenchmarks, capped600s, not a rollout time prediction',
        inputs=bindings, technical=dict(roots=['empty0','mixed401','terminal1004','SR1024'],
            same_root_commits_max=3, feature_comparison='all ordered rows binary64',
            actual_microtrajectory_ms=5, messages=5),
        benchmark=dict(roots=['mixed401','noSR401','SR4096'], paired_repetitions=3,
            ordering='eager-first on even repetition, indexed-first on odd',
            timed_scope='complete reference decision plus public commit; setup separately recorded',
            no_full_cost_extrapolation=True),
        stop='any equivalence mismatch or time/RSS limit: stop, no retry, no full cost',
        full_rollout_authorized=False, training=False, NOMA=False, P2=False, VQ=False)
    atomic(OUT/'protocol.json',protocol)
    atomic(OUT/'launch.json',dict(protocol_sha256=sha(OUT/'protocol.json'),
        registration_seconds=time.perf_counter()-ENTER, input_count=len(bindings)))
    print(json.dumps(dict(status='FROZEN',wall_seconds=600,full_cost_attempts=0)),flush=True)

def verify():
    p=read(OUT/'protocol.json')
    assert sha(OUT/'protocol.json') == read(OUT/'launch.json')['protocol_sha256']
    for name,digest in p['inputs'].items():
        if sha(ROOT/name)!=digest: raise RuntimeError(('frozen input changed',name))
    return p

def worker(deadline):
    from r20_6g_tsn.research.standard_nr_kj1_performance_probe_v1 import MemoryProbe
    memory=MemoryProbe();next_rss=0.;peak=0;phase='IMPORT';checks=[];bench=[];counts=dict(pairs=0,feature_rows=0)
    def guard():
        nonlocal next_rss,peak
        now=time.perf_counter()
        if now>=deadline: raise TimeoutError('600s aggregate engineering wall')
        if now>=next_rss:
            peak=max(peak,memory.rss());next_rss=now+.1
            if peak>2*1024**3: raise MemoryError('2GiB worker RSS')
    def save(): atomic(OUT/'progress.json',dict(phase=phase,checks=checks,benchmark=bench,
        counts=counts,remaining_seconds=max(0,deadline-time.perf_counter()),peak_worker_RSS_bytes=peak))
    try:
        protocol=verify();guard()
        from dataclasses import replace
        from r20_6g_tsn.research import standard_nr_kj1_causal_adapter_v1 as A
        from r20_6g_tsn.research import standard_nr_kj1_runtime_v1 as R
        from r20_6g_tsn.research import standard_nr_kj1_public_model_v1 as M
        from r20_6g_tsn.research import standard_nr_kj1_fine_dg_v1 as F
        from r20_6g_tsn.research.standard_nr_kj1_indexed_adapter_v1 import IndexedFineAdapter
        from r20_6g_tsn.research.standard_nr_kj1_shared_preflight_v1 import public_cost_root
        profile=read(R.PROFILE)
        assert sha(R.PARENT)==profile['bindings']['parent_design_sha256']
        R.load_profile=M.load_profile=lambda:json.loads(json.dumps(profile))
        geometry=A.CausalAdapter()._geometry
        def snapshot(name):
            if name=='empty0':return 0,(),()
            if name=='mixed401':return public_cost_root()
            if name=='terminal1004':return 1004*A.MS,(),()
            if name=='noSR401':return 401*A.MS+A.EDGES[8],(),()
            n=int(name[2:]);records=[]
            for ue in range(4,4+n):
                phase_,slot,symbol,_=geometry[ue];epoch=400+phase_
                ready=A.span(epoch,slot,symbol,1)[1]+A.DECODE
                records.append((ready,dict(ue=ue,kind='SR',epoch_observed=epoch)))
            return 402*A.MS+A.EDGES[8],tuple(sorted(records,key=lambda x:x[0])),()
        def new(cls,context):
            adapter=cls(guard=guard);adapter.observe(*context);return adapter
        def select_eager(adapter):
            menu=adapter.menu();considered=adapter.decision_menu(menu)
            return adapter.rule_select(considered,adapter.features(considered))
        def same_public(left,right):
            for field in ('_states','_grants','_entries','_active','_shadow_load','_acknowledged','_tb_origins'):
                assert getattr(left,field)==getattr(right,field),('public state',field)
            assert left.public_cleanup_state()==right.public_cleanup_state()
            assert left.cleanup_counts==right.cleanup_counts
        def compare(left,right):
            guard();lm=tuple(a for a in left.menu());rm=tuple(a for a in right.menu())
            assert lm==rm,'complete ordered physical menu'
            lf,rf=left.features(lm),right.features(rm)
            for x,y in zip(lf,rf):
                guard();assert struct.pack('<24d',*x)==struct.pack('<24d',*y),'feature binary64'
            assert len(lf)==len(rf)==len(lm)
            chosen=left.rule_select(lm,lf)
            assert chosen==select_eager(left)==right.rule_select(),'first reference action'
            same_public(left,right)
            for action in lm[:2]+lm[-1:]:assert action in right.menu()
            if len(lm)>1:
                assert replace(lm[0],action_id=lm[0].action_id+':invalid') not in right.menu()
            # No free choice of a noncanonical untouched member.
            c=next((c for c in right.classes() if len(c.ue_ids)>1),None)
            if c:
                candidate=next((a for a in lm if a.ue_ids==(c.ue_ids[0],)),None)
                if candidate:assert replace(candidate,ue_ids=(c.ue_ids[1],)) not in right.menu()
            counts['pairs']+=1;counts['feature_rows']+=len(lm)
            return chosen,len(lm)
        def release():
            F.FinePolicyMixin._rows.cache_clear();A.CausalAdapter._rows.cache_clear();gc.collect();guard()
        phase='ORDERED_MENU_FEATURE_EQUIVALENCE';save()
        for name in protocol['technical']['roots']:
            start=time.perf_counter();left=new(F.FineAdapter,snapshot(name));right=new(IndexedFineAdapter,snapshot(name));sizes=[]
            for _ in range(3):
                action,size=compare(left,right);sizes.append(size)
                if action.kind=='advance':break
                left.commit(action);right.commit(action)
            checks.append(dict(name=name,passed=True,menu_sizes=sizes,seconds=time.perf_counter()-start))
            del left,right;release();save()
        phase='ACTUAL_PAIRED_MICROTRAJECTORY';save()
        runtimes=[F.FineRuntime(mode='IDEAL_STRUCTURE') for _ in range(2)]
        adapters=[F.FineAdapter(guard=guard),IndexedFineAdapter(guard=guard)];cursors=[0,0];selections=0
        for runtime in runtimes:
            for ue,cl,e in ((0,'A0',0),(1,'A1',1),(2,'B0',0),(3,'B1',2),(5,'E2',0)):
                runtime.inject_message(ue,cl,e*A.MS,'indexed-fixture-'+cl)
        for point in A.control_ticks(5*A.MS):
            for i,(runtime,adapter) in enumerate(zip(runtimes,adapters)):
                guard();runtime.advance(point);records=runtime.public_records(point)
                adapter.observe(point,records[cursors[i]:]);cursors[i]=len(records)
            while True:
                guard();chosen=select_eager(adapters[0]);assert chosen==adapters[1].rule_select()
                selections+=1;assert selections<=135
                if chosen.kind=='advance':break
                for runtime,adapter in zip(runtimes,adapters):runtime.commit_action(chosen);adapter.commit(chosen)
                same_public(*adapters)
        for runtime in runtimes:runtime.advance(5*A.MS)
        assert runtimes[0].validation()==runtimes[1].validation()
        assert runtimes[0].public_records()==runtimes[1].public_records()
        checks.append(dict(name='five_actual_messages_5ms',passed=True,selections=selections,
                           byte_feedback_costs_CQF_equal=True))
        del runtimes,adapters;release();save()
        phase='FIXED_ROOT_PAIRED_COST';save()
        for name in protocol['benchmark']['roots']:
            for repetition in range(3):
                pair={}
                for kind in (('eager','indexed') if repetition%2==0 else ('indexed','eager')):
                    guard();setup=time.perf_counter();adapter=new(F.FineAdapter if kind=='eager' else IndexedFineAdapter,snapshot(name))
                    setup_seconds=time.perf_counter()-setup;start=time.perf_counter()
                    if kind=='eager':
                        menu=adapter.menu();physical_count=len(menu);considered=adapter.decision_menu(menu)
                        feature_count=len(considered);action=adapter.rule_select(considered,adapter.features(considered))
                    else:action=adapter.rule_select();physical_count=feature_count=None
                    if action.kind!='advance':adapter.commit(action)
                    seconds=time.perf_counter()-start
                    pair[kind]=dict(seconds=seconds,setup_seconds=setup_seconds,action=action,
                        physical_rows_materialized=physical_count,considered_features=feature_count,
                        index_counts=dict(getattr(adapter,'index_counts',{})),
                        public=repr((adapter._entries,adapter.public_cleanup_state())))
                    del adapter;release()
                assert pair['eager']['action']==pair['indexed']['action']
                assert pair['eager']['public']==pair['indexed']['public']
                row=dict(root=name,repetition=repetition,speedup=pair['eager']['seconds']/pair['indexed']['seconds'])
                for kind in ('eager','indexed'):
                    pair[kind]['action']=pair[kind]['action'].action_id;pair[kind].pop('public')
                row.update(pair);bench.append(row);save()
        result=dict(status='COMPLETE_FIXED_PUBLIC_ROOT_EQUIVALENCE_AND_COST',complete=True,
            checks=checks,counts=counts,benchmark=bench,peak_worker_RSS_bytes=peak,
            full_cost_attempts=0,full_cost_seconds=None,business_metrics=None,
            training_updates=0,NOMA=False,P2=False,VQ=False,
            scope='finite public roots and five hand messages; no full rollout or deployment proof')
    except BaseException as error:
        result=dict(status='INCOMPLETE_INDEXED_ENGINEERING_STOP',complete=False,phase=phase,
            reason=str(error),traceback=traceback.format_exc(),checks=checks,counts=counts,benchmark=bench,
            peak_worker_RSS_bytes=peak,full_cost_attempts=0,business_metrics=None,training_updates=0)
    atomic(OUT/'worker_result.json',result);memory.close()

def run():
    p=verify();launch=read(OUT/'launch.json')
    with (OUT/'started.json').open('x',encoding='utf-8') as f:json.dump(dict(pid=os.getpid(),time=time.time()),f)
    from r20_6g_tsn.research.standard_nr_kj1_performance_probe_v1 import MemoryProbe
    memory=MemoryProbe();deadline=ENTER+600-launch['registration_seconds']-1;peak=0;stop=None
    env=dict(os.environ,PYTHONUTF8='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
    with (OUT/'stdout.log').open('xb') as stdout,(OUT/'stderr.log').open('xb') as stderr:
        child=subprocess.Popen([sys.executable,'-m',MODULE,'worker',str(deadline)],cwd=ROOT,env=env,stdout=stdout,stderr=stderr)
        while child.poll() is None:
            if time.perf_counter()>=deadline:stop='EXTERNAL_600S_WALL';child.kill();break
            try:peak=max(peak,memory.rss()+memory.rss(child.pid))
            except OSError:
                if child.poll() is not None:break
                raise
            if peak>2*1024**3:stop='EXTERNAL_2GIB_RSS';child.kill();break
            time.sleep(.1)
        child.wait(timeout=1)
    memory.close()
    result=read(OUT/'worker_result.json') if (OUT/'worker_result.json').exists() else dict(
        status='INCOMPLETE_INDEXED_ENGINEERING_STOP',complete=False,reason=stop or 'no worker result')
    if stop:result.update(status='INCOMPLETE_INDEXED_ENGINEERING_STOP',complete=False,external_stop=stop)
    elapsed=time.perf_counter()-ENTER+launch['registration_seconds']
    result.update(new_engineering_charged_seconds=elapsed,inherited_charged_seconds=p['inherited_charged_seconds'],
        cumulative_project_charged_seconds=p['inherited_charged_seconds']+elapsed,
        aggregate_RSS_peak_bytes=peak,protocol_sha256=sha(OUT/'protocol.json'))
    atomic(OUT/'results.json',result)
    print(json.dumps({k:result.get(k) for k in ('status','complete','reason','new_engineering_charged_seconds','cumulative_project_charged_seconds')},ensure_ascii=False),flush=True)

if __name__=='__main__':
    if sys.argv[1]=='freeze':freeze()
    elif sys.argv[1]=='run':run()
    elif sys.argv[1]=='worker':worker(float(sys.argv[2]))
