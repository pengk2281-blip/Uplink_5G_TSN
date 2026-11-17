"""Frozen exact menu/feature reuse validation and one full cost attempt."""
from __future__ import annotations
import time
PROCESS_ENTER = time.perf_counter()
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import sys
import traceback
from types import SimpleNamespace

from r20_6g_tsn.research import standard_nr_kj1_performance_probe_v1 as P

ROOT = Path(__file__).resolve().parents[2]
PREVIOUS = ROOT/'r20_6g_tsn/artifacts/standard_nr_kj1_paid_bsr_cleanup_v1_20261029/engineering_recovery_1'
OUT = ROOT/'r20_6g_tsn/artifacts/standard_nr_kj1_incremental_reuse_v1_20261029'
MODULE = 'r20_6g_tsn.research.standard_nr_kj1_incremental_probe_v1'
TECHNICAL_END = None
Timings, MemoryProbe, EngineeringStop = P.Timings, P.MemoryProbe, P.EngineeringStop
read, atomic, sha = P.read, P.atomic, P.sha


def freeze():
    OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/'launch.json').exists():raise FileExistsError('incremental envelope already frozen')
    protocol=read(PREVIOUS/'protocol.json')
    bindings=dict(protocol['input_sha256'])
    for folder in (PREVIOUS.parent,PREVIOUS):
        for path in folder.iterdir():
            if path.is_file():bindings[path.relative_to(ROOT).as_posix()]=sha(path)
    for path in (Path(__file__),Path(__file__).with_name('standard_nr_kj1_incremental_adapter_v1.py')):
        bindings[path.relative_to(ROOT).as_posix()]=sha(path)
    for path,digest in bindings.items():
        if sha(ROOT/path)!=digest:raise RuntimeError(('incremental frozen input changed',path))
    protocol.pop('engineering_recovery',None)
    protocol.update(id='KJ1_EXACT_INCREMENTAL_MENU_FEATURE_REUSE_V1_20261029',
        authorization='依据goals有界完整菜单与特征同语义增量复用；保留共同付费收尾/全部候选/概率/因果时序/规则选择；等价后一次全长成本；继承2852.79秒；10000UE/20B/期限/物理预算/旧停止保持，不训练/调参/NOMA/P2/VQ，未知不填，运行后每9分钟检查',
        inherited_charged_seconds=read(PREVIOUS/'results.json')['cumulative_project_charged_seconds'],
        budget={'new_engineering_wall_seconds':3600,'technical_wall_seconds':600,
            'aggregate_RSS_bytes':2*1024**3,'RSS_sample_seconds':.1,'heartbeat_seconds':1.,
            'full_cost_attempts':1,'guard_benchmark_calls':1000,
            'technical_implementation_repairs_before_cost_max':1},
        budget_rationale='prior1793.908s reached270ms; menu1068.736s plus features648.273s were95.7133percent. Within-root up-to8 commitments expose concrete repeated work. Independent3600s including600s equivalence is bounded engineering investment, no promised acceleration or linear full-episode estimate; previous cumulative2852.7898s preserved',
        scope='engineering reuse only; same restricted ideal-reception K-J1 runtime, exact common paid cleanup contract and original business rule; no source/capacity/readiness/calendar change',
        equivalence='complete ordered physical menu/payload/classes; bitwise binary64 all24 feature fields and probabilities; common forced action and final rule choice; strict feedback timing, ledger and actual fixture outputs',
        incremental_invariants={
            'root':'observe clears cohort/PID/feature/numerical caches before feedback; no cached score crosses public-clock roots',
            'commit':'selectedUE version increments; untouched cohorts reuse existing actions, then filter only rows blocked by original global reservation test; split membership/new PID/NDI/recovery rebuilt',
            'features':'same-action sameUE-version samecohort-size bases reused; remainingDCI always refreshed and report probe/efficiency recomputed against original current future-full test',
            'probabilities':'original exact interval and marginal formulas memoized; crossUE marginal sharing only for ordinaryUEs with no grant history, when original perUE loop is empty',
            'no_pruning':'all original classes/candidates and order materialized, no topK, quantization or posterior approximation'},
        technical_provenance='frozen paid cleanup cost worker reused with new adapter and previous paid adapter as reference; dense public roots and fixed actual microfixture before full cost; inherited raw bearer fixtures retained',
        targeted_tests=['dense10000 public roots at boundary/SSB/end with up-to8 legal common commitments',
            'frozen mixed periodic/fragment/SR root','strict release, HARQ and pending-grant cleanup cases',
            'identical actual hand-injected mixed-flow microtrajectory'],
        user_progress_check_seconds=540,
        monitoring_change='user-visible checks only every540s; internal0.1s hard budget/RSS supervision and1s atomic progress remain',
        stop='wall/RSS/scope/equivalence failure blocks or stops cost; at mostone full cost, never retry or reduce denominator; one pure implementation repair before cost may be separately registered with original evidence and elapsed budgets inherited',
        input_sha256=bindings)
    atomic(OUT/'protocol.json',protocol)
    atomic(OUT/'launch.json',dict(protocol_sha256=sha(OUT/'protocol.json'),
        registration_seconds=time.perf_counter()-PROCESS_ENTER,source_count=len(bindings)))
    print(json.dumps(dict(status='INCREMENTAL_FROZEN',wall_seconds=3600,technical_seconds=600,
        inherited_seconds=protocol['inherited_charged_seconds'],protocol_sha256=sha(OUT/'protocol.json'))),flush=True)


def verify():
    launch=read(OUT/'launch.json')
    if sha(OUT/'protocol.json')!=launch['protocol_sha256']:raise RuntimeError('incremental protocol changed')
    protocol=read(OUT/'protocol.json')
    for path,digest in protocol['input_sha256'].items():
        if sha(ROOT/path)!=digest:raise RuntimeError(('incremental source changed',path))
    if TECHNICAL_END is not None:
        protocol['budget']['technical_wall_seconds']=max(0,TECHNICAL_END-time.perf_counter())
    return protocol


def targeted(I,Q,S,R,A,guard):
    counts=Counter();checks=[]
    def pair(left,right):
        guard();lm,rm=left.menu(),right.menu()
        assert lm==rm and left.classes()==right.classes(),'complete_ordered_menu_changed'
        lf,rf=left.features(lm),right.features(rm)
        pack=lambda rows:b''.join(struct.pack('<'+'d'*len(row),*row) for row in rows)
        assert pack(lf)==pack(rf),'feature_binary64_changed'
        assert left.shared_menu(lm)==right.shared_menu(rm),'common_paid_cleanup_changed'
        assert left.rule_select(lm,lf)==right.rule_select(rm,rf),'rule_changed'
        assert left._cleanup_SR==right._cleanup_SR and left._cleanup_new==right._cleanup_new,'public_carry_changed'
        counts['public_pairs']+=1;counts['binary64_rows']+=len(lm)
        return lm,lf
    def case(name,fn):
        guard();start=time.perf_counter();detail=fn();guard()
        checks.append(dict(name=name,passed=True,seconds=time.perf_counter()-start,detail=detail))
        atomic(OUT/'incremental_technical_partial.json',dict(checks=checks,counts=dict(counts)))
    def dense():
        for epoch,symbol in ((0,0),(1,8),(19,12),(20,8),(21,0),(401,8),(998,12),(1004,0)):
            tick=epoch*R.MS+A.EDGES[symbol]
            left=Q.PaidCleanupAdapter(guard=guard);right=I.IncrementalAdapter(guard=guard)
            left.observe(tick);right.observe(tick)
            assert sum(len(c.ue_ids) for c in left.classes())==10000
            for _ in range(9):
                menu,rows=pair(left,right)
                choices=[x for x in left.shared_menu(menu) if x.kind!='advance']
                if not choices:break
                action=choices[0];left.commit(action);right.commit(action)
            counts['cohort_menu_reused']+=right._inc_counts['cohort_menu_reused']
            counts['feature_base_reused']+=right._inc_counts['feature_base_reused']
        assert counts['cohort_menu_reused']>0 and counts['feature_base_reused']>0,'incremental_reuse_not_exercised'
        return {'fixed_roots':8,'all10000_members_preserved':True,'SSB_disabled_and_end_covered':True}
    case('dense_public_root_commit_invalidation',dense)
    def mixed():
        from r20_6g_tsn.research.standard_nr_kj1_shared_preflight_v1 import public_cost_root
        tick,records,history=public_cost_root()
        left=Q.PaidCleanupAdapter(guard=guard);right=I.IncrementalAdapter(guard=guard)
        left.observe(tick,records,history);right.observe(tick,records,history)
        for _ in range(9):
            menu,_=pair(left,right);choices=[x for x in left.shared_menu(menu) if x.kind!='advance']
            if not choices:break
            left.commit(choices[0]);right.commit(choices[0])
        return {'mixed_LCG_fragment_SRs':True}
    case('mixed_public_root',mixed)
    def actual():
        from r20_6g_tsn.research.standard_nr_kj1_causal_adapter_v1 import control_ticks
        runtimes=[S.SrRuntime(mode='IDEAL_STRUCTURE') for _ in range(2)]
        adapters=[Q.PaidCleanupAdapter(guard=guard),I.IncrementalAdapter(guard=guard)]
        for runtime in runtimes:
            for ue,cls,epoch in ((0,'A0',0),(1,'A1',1),(2,'B0',0),(3,'B1',2),(5,'E2',0)):
                runtime.inject_message(ue,cls,epoch*R.MS,'inc-fixture-'+cls)
        cursors=[0,0]
        for tick in control_ticks(5*R.MS):
            for i,(runtime,adapter) in enumerate(zip(runtimes,adapters)):
                runtime.advance(tick);records=runtime.public_records(tick)
                adapter.observe(tick,records[cursors[i]:]);cursors[i]=len(records)
            while True:
                menu,rows=pair(*adapters);chosen=adapters[0].rule_select(menu,rows)
                if chosen.kind=='advance':break
                for runtime,adapter in zip(runtimes,adapters):runtime.commit_action(chosen);adapter.commit(chosen)
        for runtime in runtimes:runtime.advance(5*R.MS)
        assert runtimes[0].validation()==runtimes[1].validation(),'actual_byte_or_CQF_changed'
        assert runtimes[0].public_records()==runtimes[1].public_records(),'feedback_changed'
        assert runtimes[0].costs==runtimes[1].costs,'resource_cost_changed'
        return {'five_explicit_messages':'same outputs, not a business result','actual_resources_and_feedback_equal':True}
    case('actual_same_policy_microtrajectory',actual)
    return dict(status='PASS',checks=checks,counts=dict(counts),all_candidates_and_probabilities_preserved=True)


def configure():
    P.OUT=OUT;P.MODULE=MODULE;P.PROCESS_ENTER=PROCESS_ENTER;P.verify=verify


# Inherited cost worker: adapter substitution and common-menu equality only.
def cost_worker(deadline):
    protocol = verify()
    cap = protocol['budget']
    timing = Timings()
    memory = MemoryProbe()
    phase = 'TECHNICAL'
    technical_deadline = min(deadline, time.perf_counter()+cap['technical_wall_seconds'])
    next_rss = next_heartbeat = -math.inf
    guard_calls = rss_calls = peak = 0
    monitoring_seconds = 0.
    runner = None
    technical = None
    cost_started = None

    def guard():
        nonlocal next_rss, next_heartbeat, guard_calls, rss_calls, peak, monitoring_seconds
        now = time.perf_counter()
        guard_calls += 1
        if now >= deadline or (phase == 'TECHNICAL' and now >= technical_deadline):
            raise EngineeringStop('ENGINEERING_WALL_LIMIT')
        if now >= next_rss:
            start = time.perf_counter()
            value = memory.rss()
            monitoring_seconds += time.perf_counter()-start
            peak = max(peak, value)
            rss_calls += 1
            next_rss = now+cap['RSS_sample_seconds']
            if value > cap['aggregate_RSS_bytes']:
                raise EngineeringStop('ENGINEERING_RSS_LIMIT')
        if now >= next_heartbeat:
            atomic(OUT/'progress.json', {'phase': phase, 'pid': os.getpid(),
                'remaining_seconds': max(0, deadline-now),
                'current_tick': getattr(getattr(runner, 'runtime', None), 'tick', None),
                'full_cost_elapsed_seconds': None if cost_started is None else now-cost_started,
                'guard_calls': guard_calls, 'RSS_queries': rss_calls,
                'peak_worker_RSS_bytes': peak, 'timings': timing.snapshot(), 'training_updates': 0})
            next_heartbeat = now+cap['heartbeat_seconds']

    try:
        guard()
        from r20_6g_tsn.research import standard_nr_kj1_causal_adapter_v1 as A
        from r20_6g_tsn.research.standard_nr_kj1_performance_adapter_v1 import CachedCausalAdapter as RawCachedAdapter
        from r20_6g_tsn.research.standard_nr_kj1_paid_cleanup_v1 import PaidCleanupAdapter as ReferenceAdapter
        from r20_6g_tsn.research.standard_nr_kj1_incremental_adapter_v1 import IncrementalAdapter as CachedCausalAdapter
        from r20_6g_tsn.research import standard_nr_kj1_runtime_v1 as R
        from r20_6g_tsn.research import standard_nr_kj1_public_model_v1 as M
        from r20_6g_tsn.research import standard_nr_kj1_common_runner_v1 as C
        from r20_6g_tsn.research import standard_nr_kj1_rl_only_e1_v1 as H
        from r20_6g_tsn.research.standard_nr_kj1_shared_preflight_v1 import public_cost_root
        profile = read(R.PROFILE)
        if sha(R.PARENT) != profile['bindings']['parent_design_sha256']:
            raise RuntimeError('original parent hash mismatch')
        loader = lambda: json.loads(json.dumps(profile))
        R.load_profile = M.load_profile = loader

        checked = Counter()

        def compare(left, right):
            guard()
            lm, rm = left.menu(), right.menu()
            if lm != rm or left.classes() != right.classes():
                raise AssertionError('ordered complete menu or public classes changed')
            lf, rf = left.features(lm), right.features(rm)
            pack = lambda rows: b''.join(struct.pack('<'+'d'*len(row), *row) for row in rows)
            if pack(lf) != pack(rf):
                raise AssertionError('public binary64 feature changed')
            if hasattr(left, 'shared_menu') and left.shared_menu(lm) != right.shared_menu(rm):
                raise AssertionError('common paid cleanup applied menu changed')
            if left.rule_select(lm, lf) != right.rule_select(rm, rf):
                raise AssertionError('causal rule action changed')
            checked['public_state_pairs'] += 1
            checked['feature_rows_bitwise_compared'] += len(lf)
            return lm

        # Reference monitoring cost isolated from identical numerical fixtures.
        n = cap['guard_benchmark_calls']
        start = time.perf_counter()
        for _ in range(n):
            H.rss()
        old_monitor_seconds = time.perf_counter()-start
        guard()
        start = time.perf_counter()
        for _ in range(n):
            guard()
        new_monitor_seconds = time.perf_counter()-start
        tick, records, history = public_cost_root()
        left, right = ReferenceAdapter(guard=guard), CachedCausalAdapter(guard=guard)
        left.observe(tick, records, history); right.observe(tick, records, history)
        for _ in range(9):
            menu = compare(left, right)
            grants = [action for action in menu if action.kind != 'advance']
            if not grants:
                break
            action = left.cleanup_action(menu) or grants[0]
            left.commit(action); right.commit(action)
        # A failed/DTX outcome must release strictly after the equal tick.
        left, right = ReferenceAdapter(guard=guard), CachedCausalAdapter(guard=guard)
        left.observe(0); right.observe(0)
        action = next(x for x in compare(left, right) if x.kind == 'full' and x.ue_ids[0] >= 4)
        left.commit(action); right.commit(action)
        fields = dict(action.payload)
        receipt = R.span(fields['epoch'], fields['slot'], fields['symbol'])[1]+R.DECODE
        record = {'ue': action.ue_ids[0], 'kind': 'PUSCH', 'grant_id': fields['grant_id'],
                  'pid': fields['pid'], 'crc': 'FAIL_OR_DTX', 'bsr': (), 'rlc': (), 'complete_protocols': ()}
        for point, records in ((receipt, ((receipt, record),)), (receipt+1, ())):
            left.observe(point, records); right.observe(point, records); compare(left, right)
        point = next(t for t in C.control_ticks() if t > receipt)
        left.observe(point); right.observe(point)
        if not any(x.kind == 'recovery' for x in compare(left, right)):
            raise AssertionError('same TB recovery absent')

        # Matched actual byte/timing fixture; private truth used only by test.
        runtimes = [R.Kj1Runtime(mode='IDEAL_STRUCTURE') for _ in range(2)]
        adapters = [A.CausalAdapter(guard=guard), RawCachedAdapter(guard=guard)]
        for runtime in runtimes:
            for ue, cls, epoch in ((0,'A0',2),(1,'A1',3),(2,'B0',4),(3,'B1',2),(5,'E2',2)):
                runtime.inject_message(ue, cls, epoch*C.MS, 'fixture-'+cls)
        cursors = [0, 0]
        for point in (2*C.MS+A.EDGES[12], 3*C.MS, 3*C.MS+A.EDGES[8], 5*C.MS):
            for i, (runtime, adapter) in enumerate(zip(runtimes, adapters)):
                runtime.advance(point)
                records = runtime.public_records(point)
                adapter.observe(point, records[cursors[i]:])
                cursors[i] = len(records)
            menu = compare(*adapters)
            if point == 2*C.MS+A.EDGES[12]:
                action = next(x for x in menu if x.kind == 'full' and x.ue_ids == (5,)
                              and dict(x.payload)['epoch'] == 3 and dict(x.payload)['slot'] == 0)
                for runtime, adapter in zip(runtimes, adapters):
                    runtime.commit_action(action); adapter.commit(action)
        if runtimes[0].validation() != runtimes[1].validation() or len(runtimes[0].validation()['deliveries']) != 5:
            raise AssertionError('actual byte/CQF fixture changed')
        if runtimes[0].public_records() != runtimes[1].public_records():
            raise AssertionError('actual public report/release timing changed')
        reference_cases = A.technical_cases(guard=guard)
        technical = {'status': 'PASS', 'checks': dict(checked),
            'actual_five_class_byte_feedback_CQF_equal': True,
            'reference_cases': reference_cases,
            'guard_benchmark': {'calls_each': n, 'original_uncached_RSS_seconds': old_monitor_seconds,
                                'new_guard_seconds': new_monitor_seconds,
                                'scope': 'monitoring loop only, not full trajectory speedup'},
            'no_training_or_optimizer': True}
        atomic(OUT/'technical.json', technical)
        guard()
        phase = 'LOAD_FROZEN_COST_TAPE'
        data = ROOT/protocol['data']['path']

        def load_rows():
            raw = (data/'private_tape.jsonl').read_bytes()
            if hashlib.sha256(raw).hexdigest() != protocol['data']['tape_sha256']:
                raise RuntimeError('frozen COST tape changed')
            rows = tuple(json.loads(line) for line in raw.splitlines())
            if Counter(x['class_id'] for x in rows) != Counter(protocol['trace']['class_counts']):
                raise RuntimeError('five class denominator changed')
            if sorted(x['ue'] for x in rows if x['class_id']=='E2') != list(range(10000)):
                raise RuntimeError('10000 event population changed')
            return rows

        rows = timing.call('data_load_and_validation', load_rows)

        class Runner:
            inject_sources = C.CommonRunner.inject_sources
            evaluate = C.CommonRunner.evaluate

            def __init__(self):
                self.runtime = R.Kj1Runtime(mode='IDEAL_STRUCTURE')
                self.public = CachedCausalAdapter(guard=guard)
                self._source_rows = {}
                self.costs = Counter()
                self.cursor = 0

            def advance_public(self, point):
                timing.call('environment_events', self.runtime.advance, point)
                records = self.runtime._public
                additions = []
                while self.cursor < len(records) and records[self.cursor][0] < point:
                    additions.append(records[self.cursor]); self.cursor += 1
                timing.call('public_observation', self.public.observe, point, additions)

            def run(self, source):
                import copy
                timing.call('source_injection', self.inject_sources, source, guard)
                selections = grants = 0
                for point in C.control_ticks():
                    guard(); self.advance_public(point)
                    # Matched original methods on the same public-only snapshot;
                    # no second source trajectory and no private lookahead.
                    if point % C.MS == 0 and point//C.MS in (0,250,500,750,999):
                        def trace_check():
                            reference = ReferenceAdapter.__new__(ReferenceAdapter)
                            reference.__dict__ = copy.deepcopy({k:v for k,v in self.public.__dict__.items() if k!='guard' and not k.startswith('_inc_')})
                            reference.guard = guard
                            reference._cached_menu = None
                            compare(reference, self.public)
                        timing.call('in_trace_equivalence_checks', trace_check)
                    while True:
                        guard()
                        menu = timing.call('complete_menu', self.public.menu)
                        features = timing.call('public_features', self.public.features, menu)
                        action = timing.call('causal_rule', self.public.rule_select, menu, features)
                        selections += 1
                        if selections > 26676:
                            raise EngineeringStop('original_select_cap')
                        if action.kind == 'advance':
                            break
                        timing.call('environment_commit', self.runtime.commit_action, action)
                        timing.call('public_commit', self.public.commit, action)
                        grants += 1
                        if grants > 23712:
                            raise EngineeringStop('original_grant_cap')
                self.advance_public(C.CHARGED_END)
                self.costs.update(select_close_calls=selections, DG_commits=grants)
                return timing.call('offline_full_evaluation', self.evaluate, guard)

        phase = 'FULL_COST'
        cost_started = time.perf_counter()
        runner = timing.call('fresh_environment_setup', Runner)
        evaluation = runner.run(rows)
        cost_seconds = time.perf_counter()-cost_started
        if {c:v['generated'] for c,v in evaluation['classes'].items()} != protocol['trace']['class_counts']:
            raise RuntimeError('full episode denominator mismatch')
        result = {'status': 'COMPLETE_ENGINEERING_COST_TRACE', 'complete': True,
            'full_cost_seconds': cost_seconds, 'evaluation': evaluation,
            'cache_counts': runner.public.cache_counts, 'equivalence_counts': dict(checked),
            'future_E1_cost': {'measured_shared_rollout_seconds_B': cost_seconds,
                'five_B_reference_component_seconds': 5*cost_seconds,
                'five_B_is_not_training_runtime_bound': True,
                'network_forward_compression_and_two_PPO_updates_seconds': None,
                'new_total_E1_budget_authorized': False}}
    except BaseException as error:
        result = {'status': 'INCOMPLETE_ENGINEERING_STOP', 'complete': False,
            'reason': str(error), 'exception_type': type(error).__name__, 'traceback': traceback.format_exc(),
            'last_tick': getattr(getattr(runner, 'runtime', None), 'tick', None),
            'elapsed_full_cost_prefix_seconds': None if cost_started is None else time.perf_counter()-cost_started,
            'business_metrics': None, 'full_cost_seconds': None,
            'future_E1_budget_seconds': None}
    result.update(phase=phase, technical_passed=technical is not None,
        timings=timing.snapshot(), monitoring={'guard_calls':guard_calls,'RSS_queries':rss_calls,
            'RSS_query_seconds':monitoring_seconds,'peak_worker_RSS_bytes':peak},
        planned_denominators=protocol['trace']['class_counts'], full_cost_attempts=int(cost_started is not None),
        training_updates=0, optimizer_constructions=0, learner_imported=False, NOMA=False, P2=False, VQ=False)
    atomic(OUT/'worker_result.json', result)
    memory.close()
    print(json.dumps({k:result.get(k) for k in ('status','complete','phase','reason','full_cost_seconds')},ensure_ascii=False),flush=True)




def worker(deadline):
    global TECHNICAL_END
    protocol=verify();TECHNICAL_END=min(deadline,PROCESS_ENTER+protocol['budget']['technical_wall_seconds'])
    memory=MemoryProbe()
    next_rss=-math.inf
    def guard():
        nonlocal next_rss
        now=time.perf_counter()
        if now>=TECHNICAL_END:raise EngineeringStop('INCREMENTAL_EQUIVALENCE_WALL')
        if now>=next_rss:
            if memory.rss()>protocol['budget']['aggregate_RSS_bytes']:raise EngineeringStop('INCREMENTAL_EQUIVALENCE_RSS')
            next_rss=now+protocol['budget']['RSS_sample_seconds']
    try:
        from r20_6g_tsn.research import standard_nr_kj1_runtime_v1 as R
        from r20_6g_tsn.research import standard_nr_kj1_public_model_v1 as M
        from r20_6g_tsn.research import standard_nr_kj1_causal_adapter_v1 as A
        from r20_6g_tsn.research import standard_nr_kj1_sr_successor_v1 as S
        from r20_6g_tsn.research import standard_nr_kj1_paid_cleanup_v1 as Q
        from r20_6g_tsn.research import standard_nr_kj1_incremental_adapter_v1 as I
        from r20_6g_tsn.research import standard_nr_kj1_paid_cleanup_recovery_v1 as Old
        profile=read(R.PROFILE)
        if sha(R.PARENT)!=profile['bindings']['parent_design_sha256']:raise RuntimeError('parent mismatch')
        R.load_profile=M.load_profile=lambda:json.loads(json.dumps(profile))
        atomic(OUT/'incremental_technical.json',targeted(I,Q,S,R,A,guard))
        atomic(OUT/'cleanup_technical.json',Old.targeted(SimpleNamespace(PaidCleanupAdapter=I.IncrementalAdapter),S,R,A,guard))
        guard();memory.close()
        R.Kj1Runtime=S.SrRuntime
        S.FAULT_SINK=lambda snapshot:atomic(OUT/'private_fault_snapshot.json',snapshot)
        cost_worker(deadline)
        public=Q.LATEST_ADAPTER
        if public is not None and read(OUT/'worker_result.json').get('full_cost_attempts')==1:
            atomic(OUT/'public_cleanup_context.json',dict(tick=public.tick,counts=dict(public.cleanup_counts),
                outstanding_SR={str(k):list(v) for k,v in public._cleanup_SR.items()},
                pending_new={k:list(v) for k,v in public._cleanup_new.items()},recent_commits=list(public.cleanup_audit),
                incremental_counts=dict(getattr(public,'_inc_counts',{})),no_private_queue_or_deadline=True))
    except BaseException as error:
        atomic(OUT/'worker_result.json',dict(status='INCOMPLETE_INCREMENTAL_TECHNICAL_STOP',complete=False,
            reason=str(error),exception_type=type(error).__name__,traceback=traceback.format_exc(),
            training_updates=0,full_cost_attempts=0,business_metrics=None))
        memory.close()


if __name__=='__main__':
    configure()
    if sys.argv[1]=='freeze':freeze()
    elif sys.argv[1]=='run':P.coordinate()
    elif sys.argv[1]=='worker':worker(float(sys.argv[2]))
    else:raise ValueError('unknown incremental mode')
