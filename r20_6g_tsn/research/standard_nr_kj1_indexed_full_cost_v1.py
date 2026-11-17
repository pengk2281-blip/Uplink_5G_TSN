"""One full COST_0 trace with the frozen indexed controller. No learning."""
from __future__ import annotations
import time
ENTER = time.perf_counter()
from collections import Counter
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import pickle
import struct
import subprocess
import sys
import traceback

ROOT=Path(__file__).resolve().parents[2]
PREV=ROOT/'r20_6g_tsn/artifacts/standard_nr_kj1_indexed_cost_v1_20261029'
FINE=ROOT/'r20_6g_tsn/artifacts/standard_nr_kj1_fine_late_dg_v1_20261029'
OUT=ROOT/'r20_6g_tsn/artifacts/standard_nr_kj1_indexed_full_cost_v1_20261029'
MODULE='r20_6g_tsn.research.standard_nr_kj1_indexed_full_cost_v1'

def read(path):return json.loads(path.read_text(encoding='utf-8-sig'))
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def atomic(path,data):
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    os.replace(tmp,path)

def freeze():
    if (OUT/'launch.json').exists():raise FileExistsError('full indexed package already frozen')
    old=read(PREV/'protocol.json');bindings=dict(old['inputs'])
    for path in PREV.iterdir():
        if path.is_file():bindings[path.relative_to(ROOT).as_posix()]=sha(path)
    for path in (Path(__file__),OUT/'PLAN.md'):
        bindings[path.relative_to(ROOT).as_posix()]=sha(path)
    for name,digest in bindings.items():assert sha(ROOT/name)==digest,name
    parent=read(FINE/'protocol.json')
    p=dict(id='KJ1_INDEXED_FULL_TECHNICAL_COST_V1_20261029',
        authorization='用户按建议执行：已完成成本分析和索引内核固定根降本后，独立执行一次同带全长技术成本核查；保持业务/资源/期限/旧停止，不训练或调参',
        inherited_charged_seconds=read(PREV/'results.json')['cumulative_project_charged_seconds'],
        budget=dict(wall_seconds=3600,technical_seconds=120,aggregate_RSS_bytes=2*1024**3,
            checkpoint_bytes=512*1024**2,full_cost_attempts=1,repairs_or_retries=0,
            RSS_sample_seconds=.1,heartbeat_seconds=1.,worker_finish_margin_seconds=2.),
        budget_basis='same3600s/2GiB as stopped fine-DG full trace; measured exact indexed SR speedups justify one new attempt, but modest noSR gain and long histories prevent claiming full-time bound; no automatic extension',
        data=parent['data'],trace=parent['trace'],inputs=bindings,
        checkpoint=dict(fixed_epochs=[0,100,250,500,750,999],terminal_epoch=1005,
            rolling_wall_seconds=30,rolling_slots=2,
            scope='public controller state only, not full environment restart',
            exclude='guard and derived caches; no private source, runtime, UE queue or real CQF',
            checks='roundtrip indexed first action and selected row vs original24-feature formula; no full-menu materialization in production'),
        stop='mismatch, true SR exhaustion/other scope exit, wall/RSS/checkpoint limit -> stop unique trace, full business N/A; no retries/repair/parameter scan',
        user_progress_check_seconds=540,training=False,NOMA=False,P2=False,VQ=False,
        formal_E1_business_comparison=False)
    atomic(OUT/'protocol.json',p)
    atomic(OUT/'launch.json',dict(protocol_sha256=sha(OUT/'protocol.json'),
        registration_seconds=time.perf_counter()-ENTER,input_count=len(bindings)))
    print(json.dumps(dict(status='FROZEN',wall_seconds=3600,inherited_seconds=p['inherited_charged_seconds'])),flush=True)

def verify():
    p=read(OUT/'protocol.json')
    assert sha(OUT/'protocol.json')==read(OUT/'launch.json')['protocol_sha256']
    for name,digest in p['inputs'].items():
        if sha(ROOT/name)!=digest:raise RuntimeError(('frozen input changed',name))
    return p

def public_state(adapter):
    excluded={'guard','_cached_menu','_action_class','_later_cache','_finish_cache',
              '_negative_sr_cache','_class_tuple_cache'}
    return {key:value for key,value in adapter.__dict__.items()
            if key not in excluded and not key.startswith(('_inc_','_exact_'))}

def worker(deadline):
    from r20_6g_tsn.research.standard_nr_kj1_performance_probe_v1 import Timings,MemoryProbe
    timing=Timings();memory=MemoryProbe();p=verify();cap=p['budget']
    phase='TECHNICAL';technical_end=min(deadline,time.perf_counter()+cap['technical_seconds'])
    next_rss=next_heartbeat=0.;peak=0;guard_calls=0;runner=None;full_start=None
    checkpoints=[];source_rows=None;action_log=None;chain=hashlib.sha256();selection_count=grant_count=0
    root_folder=OUT/'public_roots';root_folder.mkdir(exist_ok=True)
    def guard():
        nonlocal next_rss,next_heartbeat,peak,guard_calls
        guard_calls+=1;now=time.perf_counter()
        if now>=deadline or (phase=='TECHNICAL' and now>=technical_end):raise TimeoutError('ENGINEERING_WALL_LIMIT')
        if now>=next_rss:
            peak=max(peak,memory.rss());next_rss=now+.1
            if peak>cap['aggregate_RSS_bytes']:raise MemoryError('ENGINEERING_RSS_LIMIT')
        if now>=next_heartbeat:
            atomic(OUT/'progress.json',dict(phase=phase,pid=os.getpid(),remaining_seconds=max(0,deadline-now),
                last_tick=getattr(getattr(runner,'runtime',None),'tick',None),
                full_cost_elapsed_seconds=None if full_start is None else now-full_start,
                selections=selection_count,grants=grant_count,peak_worker_RSS_bytes=peak,
                timings=timing.snapshot(),checkpoints=checkpoints,training_updates=0))
            next_heartbeat=now+1
    def restore(blob,cls):
        saved=pickle.loads(blob)
        if saved['protocol_sha256']!=sha(OUT/'protocol.json'):raise RuntimeError('checkpoint protocol identity')
        adapter=cls(guard=guard);adapter.__dict__.update(saved['public_state'])
        return adapter
    try:
        guard()
        from r20_6g_tsn.research import standard_nr_kj1_causal_adapter_v1 as A
        from r20_6g_tsn.research import standard_nr_kj1_runtime_v1 as R
        from r20_6g_tsn.research import standard_nr_kj1_public_model_v1 as M
        from r20_6g_tsn.research import standard_nr_kj1_sr_successor_v1 as S
        from r20_6g_tsn.research import standard_nr_kj1_fine_dg_v1 as F
        from r20_6g_tsn.research.standard_nr_kj1_indexed_adapter_v1 import IndexedFineAdapter
        from r20_6g_tsn.research import standard_nr_kj1_common_runner_v1 as C
        from r20_6g_tsn.research.standard_nr_kj1_shared_preflight_v1 import public_cost_root
        profile=read(R.PROFILE)
        assert sha(R.PARENT)==profile['bindings']['parent_design_sha256']
        R.load_profile=M.load_profile=lambda:json.loads(json.dumps(profile))
        S.FAULT_SINK=lambda snapshot:atomic(OUT/'private_fault_snapshot.json',snapshot)
        def payload(adapter):return dict(protocol_sha256=sha(OUT/'protocol.json'),public_state=public_state(adapter))
        def selected_check(adapter,blob):
            copied=restore(blob,IndexedFineAdapter)
            action=copied.rule_select();assert action==adapter.rule_select(),'roundtrip first action'
            # Raw frozen formula on just the chosen physical row. Full-feature
            # equality remains the previous finite fixture evidence.
            reference=restore(blob,F.FineReference)
            if action.kind!='advance':reference._action_class[action.action_id]=adapter._cohort(action.ue_ids[0])
            left=A.CausalAdapter.features(reference,(action,))[0];right=adapter.features((action,))[0]
            assert struct.pack('<24d',*left)==struct.pack('<24d',*right),'selected feature bits'
            return action.action_id
        def technical():
            a=IndexedFineAdapter(guard=guard);a.observe(*public_cost_root())
            state=public_state(a)
            assert 'guard' not in state and '_cached_menu' not in state
            assert not any(k in state for k in ('runtime','_messages','_source_rows','_ues','_cqf'))
            blob=pickle.dumps(payload(a),protocol=5);chosen=selected_check(a,blob)
            return dict(status='PASS',public_root_roundtrip=True,selected_feature_binary64=True,
                chosen=chosen,full_previous_tests_reused=True,checkpoint_schema_keys=sorted(state))
        atomic(OUT/'technical.json',timing.call('new_checkpoint_technical',technical));guard()
        F.FinePolicyMixin._rows.cache_clear();A.CausalAdapter._rows.cache_clear();gc.collect()
        phase='LOAD_FROZEN_COST_TAPE'
        def load_rows():
            raw=(ROOT/p['data']['path']/'private_tape.jsonl').read_bytes()
            assert hashlib.sha256(raw).hexdigest()==p['data']['tape_sha256']
            rows=tuple(json.loads(line) for line in raw.splitlines())
            assert Counter(x['class_id'] for x in rows)==Counter(p['trace']['class_counts'])
            assert sorted(x['ue'] for x in rows if x['class_id']=='E2')==list(range(10000))
            assert all(len(bytes.fromhex(x['application_hex']))==20 for x in rows)
            return rows
        source_rows=timing.call('data_load_and_validation',load_rows)
        class Runner:
            inject_sources=C.CommonRunner.inject_sources
            evaluate=C.CommonRunner.evaluate
            def __init__(self):
                self.runtime=F.FineRuntime(mode='IDEAL_STRUCTURE')
                self.public=IndexedFineAdapter(guard=guard)
                self._source_rows={};self.costs=Counter();self.cursor=0
            def advance(self,point):
                timing.call('environment_events',self.runtime.advance,point)
                additions=[];records=self.runtime._public
                while self.cursor<len(records) and records[self.cursor][0]<point:
                    additions.append(records[self.cursor]);self.cursor+=1
                timing.call('public_observation',self.public.observe,point,additions)
        phase='FULL_COST';full_start=time.perf_counter();runner=timing.call('environment_setup',Runner)
        timing.call('source_injection',runner.inject_sources,source_rows,guard)
        action_log=(OUT/'actions.jsonl').open('x',encoding='utf-8',buffering=65536)
        rolling_index=0;next_snapshot=time.perf_counter()+30
        def checkpoint(label,check=False):
            guard();start=time.perf_counter()
            blob=pickle.dumps(payload(runner.public),protocol=5)
            path=root_folder/(label+'.pkl');tmp=path.with_suffix('.pkl.tmp')
            occupied=sum(x.stat().st_size for x in root_folder.iterdir() if x.is_file())
            # Atomic replacement temporarily keeps both old and new bytes.
            if occupied+len(blob)>cap['checkpoint_bytes']:raise MemoryError('CHECKPOINT_DISK_LIMIT')
            tmp.write_bytes(blob);os.replace(tmp,path)
            digest=hashlib.sha256(blob).hexdigest()
            assert hashlib.sha256(path.read_bytes()).hexdigest()==digest
            selected=timing.call('checkpoint_selected_check',selected_check,runner.public,blob) if check else None
            action_log.flush()
            meta=dict(name=label,file=path.relative_to(OUT).as_posix(),sha256=digest,bytes=len(blob),
                tick=runner.public.tick,ms=runner.public.tick/A.MS,used=runner.public.used,
                public_cursor=runner.cursor,selections=selection_count,grants=grant_count,
                action_chain_sha256=chain.hexdigest(),selected_check_action=selected,
                full_cost_elapsed_seconds=time.perf_counter()-full_start,
                persistence_and_check_seconds=time.perf_counter()-start,
                timings=timing.snapshot(),scope='public root only; no environment resume')
            atomic(root_folder/(label+'.json'),meta)
            checkpoints[:]=[x for x in checkpoints if x['name']!=label]
            checkpoints.append({k:meta[k] for k in ('name','file','sha256','tick','full_cost_elapsed_seconds')})
            atomic(OUT/'checkpoint_index.json',dict(checkpoints=checkpoints))
            guard()
        for point in C.control_ticks():
            guard();runner.advance(point)
            if point%A.MS==0 and point//A.MS in p['checkpoint']['fixed_epochs']:
                timing.call('public_checkpoint',checkpoint,f'epoch_{point//A.MS}',True)
            while True:
                guard();action=timing.call('indexed_reference_selection',runner.public.rule_select)
                selection_count+=1
                if selection_count>26676:raise RuntimeError('original selection cap exceeded')
                entry=json.dumps(dict(tick=point,used=runner.public.used,action=action.action_id),separators=(',',':'))+'\n'
                encoded=entry.encode('utf-8');chain.update(encoded)
                timing.call('action_persistence',action_log.write,entry)
                if action.kind=='advance':break
                timing.call('environment_commit',runner.runtime.commit_action,action)
                timing.call('public_commit',runner.public.commit,action)
                grant_count+=1
                if grant_count>23712:raise RuntimeError('original DG cap exceeded')
            if time.perf_counter()>=next_snapshot:
                timing.call('public_checkpoint',checkpoint,f'rolling_{rolling_index%2}')
                rolling_index+=1;next_snapshot=time.perf_counter()+30
        runner.advance(C.CHARGED_END)
        timing.call('public_checkpoint',checkpoint,'epoch_1005')
        runner.costs.update(select_close_calls=selection_count,DG_commits=grant_count)
        evaluation=timing.call('offline_full_evaluation',runner.evaluate,guard)
        assert {c:x['generated'] for c,x in evaluation['classes'].items()}==p['trace']['class_counts']
        guard();cost=time.perf_counter()-full_start
        result=dict(status='COMPLETE_INDEXED_FULL_TECHNICAL_COST_TRACE',complete=True,
            full_cost_seconds=cost,evaluation=evaluation,
            future_E1=dict(measured_reference_rollout_B=cost,learning_interface_and_network_cost_bound=False,
                training_authorized=False,formal_business_PASS=False),index_counts=dict(runner.public.index_counts))
    except BaseException as error:
        result=dict(status='INCOMPLETE_INDEXED_FULL_COST_STOP',complete=False,phase=phase,
            reason=str(error),exception_type=type(error).__name__,traceback=traceback.format_exc(),
            last_tick=getattr(getattr(runner,'runtime',None),'tick',None),
            full_cost_prefix_seconds=None if full_start is None else time.perf_counter()-full_start,
            full_cost_seconds=None,business_metrics=None)
    finally:
        if action_log is not None:action_log.flush();action_log.close()
    if runner is not None:
        atomic(OUT/'public_cleanup_context.json',dict(tick=runner.public.tick,
            counts=dict(runner.public.cleanup_counts),state=runner.public.public_cleanup_state(),
            recent_commits=list(runner.public.cleanup_audit),index_counts=dict(runner.public.index_counts)))
    result.update(phase=phase,timings=timing.snapshot(),checkpoints=checkpoints,
        peak_worker_RSS_bytes=peak,guard_calls=guard_calls,selections=selection_count,grants=grant_count,
        action_chain_sha256=chain.hexdigest(),planned_denominators=p['trace']['class_counts'],
        full_cost_attempts=int(full_start is not None),training_updates=0,NOMA=False,P2=False,VQ=False)
    atomic(OUT/'worker_result.json',result);memory.close()

def run():
    p=verify();launch=read(OUT/'launch.json');cap=p['budget']
    with (OUT/'started.json').open('x',encoding='utf-8') as f:json.dump(dict(pid=os.getpid(),time=time.time()),f)
    from r20_6g_tsn.research.standard_nr_kj1_performance_probe_v1 import MemoryProbe
    memory=MemoryProbe();parent_end=ENTER+cap['wall_seconds']-launch['registration_seconds']-1
    worker_end=parent_end-cap['worker_finish_margin_seconds'];peak=0;stop=None
    env=dict(os.environ,PYTHONUTF8='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
    with (OUT/'stdout.log').open('xb') as stdout,(OUT/'stderr.log').open('xb') as stderr:
        child=subprocess.Popen([sys.executable,'-m',MODULE,'worker',str(worker_end)],cwd=ROOT,env=env,stdout=stdout,stderr=stderr)
        while child.poll() is None:
            if time.perf_counter()>=parent_end:stop='EXTERNAL_ENGINEERING_WALL_STOP';child.kill();break
            try:peak=max(peak,memory.rss()+memory.rss(child.pid))
            except OSError:
                if child.poll() is not None:break
                raise
            if peak>cap['aggregate_RSS_bytes']:stop='EXTERNAL_ENGINEERING_RSS_STOP';child.kill();break
            time.sleep(.1)
        child.wait(timeout=1)
    memory.close()
    result=read(OUT/'worker_result.json') if (OUT/'worker_result.json').exists() else dict(
        status='INCOMPLETE_INDEXED_FULL_COST_STOP',complete=False,reason=stop or 'worker exit without atomic result',business_metrics=None)
    if stop:result.update(status='INCOMPLETE_INDEXED_FULL_COST_STOP',complete=False,external_stop=stop)
    elapsed=time.perf_counter()-ENTER+launch['registration_seconds']
    result.update(new_engineering_charged_seconds=elapsed,inherited_charged_seconds=p['inherited_charged_seconds'],
        cumulative_project_charged_seconds=elapsed+p['inherited_charged_seconds'],
        aggregate_RSS_peak_bytes=peak,protocol_sha256=sha(OUT/'protocol.json'))
    atomic(OUT/'results.json',result)
    print(json.dumps({k:result.get(k) for k in ('status','complete','reason','full_cost_seconds','new_engineering_charged_seconds','cumulative_project_charged_seconds')},ensure_ascii=False),flush=True)

if __name__=='__main__':
    if sys.argv[1]=='freeze':freeze()
    elif sys.argv[1]=='run':run()
    elif sys.argv[1]=='worker':worker(float(sys.argv[2]))
