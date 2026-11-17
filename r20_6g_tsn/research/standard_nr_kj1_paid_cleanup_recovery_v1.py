"""One frozen no-learning shared paid-BSR cleanup successor and cost attempt."""
from __future__ import annotations
import time
PROCESS_ENTER = time.perf_counter()

from collections import Counter
import hashlib
import math
import os
import struct
import json
from pathlib import Path
import sys
import traceback

from r20_6g_tsn.research import standard_nr_kj1_performance_probe_v1 as P

ROOT = Path(__file__).resolve().parents[2]
PREVIOUS = ROOT/'r20_6g_tsn/artifacts/standard_nr_kj1_paid_bsr_cleanup_v1_20261029'
OUT = PREVIOUS/'engineering_recovery_1'
MODULE = 'r20_6g_tsn.research.standard_nr_kj1_paid_cleanup_recovery_v1'
TECHNICAL_END = None
Timings, MemoryProbe, EngineeringStop = P.Timings, P.MemoryProbe, P.EngineeringStop
read, atomic, sha = P.read, P.atomic, P.sha


def freeze():
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT/'launch.json').exists():
        raise FileExistsError('paid cleanup already frozen')
    protocol = P.read(PREVIOUS/'protocol.json')
    bindings = dict(protocol['input_sha256'])
    for path in PREVIOUS.iterdir():
        if path.is_file(): bindings[path.relative_to(ROOT).as_posix()] = P.sha(path)
    for path in (Path(__file__), Path(__file__).with_name('standard_nr_kj1_paid_cleanup_v1.py')):
        bindings[path.relative_to(ROOT).as_posix()] = P.sha(path)
    for path, digest in bindings.items():
        if P.sha(ROOT/path) != digest: raise RuntimeError(('cleanup input changed', path))
    protocol.update(id='KJ1_SHARED_PAID_SMALL_DG_BSR_CLEANUP_ENGINEERING_RECOVERY1_20261029',
        authorization='同权有成本小DG/BSR收尾后继；只用公开SR及未决授权；定向通过后一次全长成本；继承1053.71秒；10000UE/20B/期限/物理预算/旧停止保持，真实SR耗尽仍退出，无免费恢复/训练/调参/NOMA/P2/VQ，未知不填',
        inherited_charged_seconds=P.read(PREVIOUS/'results.json')['cumulative_project_charged_seconds'],
        scope='one common deterministic paid cleanup contract before the original business rule; same physical menu and SR runtime successor; ideal reception and old discrete readiness/calendar remain restricted research conditions',
        equivalence='original physical menu and features unchanged; cached and uncached COMMON cleanup selectors agree; old business rule used only when no forced cleanup applies; no equality claim against old no-cleanup rule',
        input_sha256=bindings,
        cleanup_contract={
            'source':'TS38.321 V19.4.0 R19 5.4.4 SR cancellation, 5.4.5 BSR on new UL resources; FIFO gNB priority is a declared scheduling convention, not a standard default',
            'information':'strictly released positive SR receipt tick/UE and public committed new/retx grant identity/timing only; no actual expiry, private queue/HARQ, CRC or BSR contents used in cleanup selection',
            'priority':'oldest uncovered public SR, then UE id; earliest legal small NEW DG from complete physical menu, then menu order; no tunable urgency threshold',
            'pending':'a concrete future new-data 5B/32B grant suppresses duplicate cleanup; cached HARQ retransmission never counts as new reporting capacity',
            'settlement':'after scheduled new-PDU TX-start/assembly retire older public attempt obligations only; this does not mutate or prove actual UE SR cancellation when assembly skips; later released SR reopens duty; no reception-success claim; late pre-TX SR reports may require another paid cleanup',
            'fairness':'shared_menu/apply_shared/commit enforce same forced action for any policy; physical menu unchanged; future learners must use actual applied actions and account all forced costs',
            'cost':'same max8 DCI per occasion, AL2, existing PRB/TBS/calendar and UE limits; cleanup 5B grants reserve2CCE and4PRB-symbol and may displace business service',
            'failure':'no legal small candidate leaves obligation unresolved; true SR4 still exits with private runtime and separate public cleanup context; no RA or quota invented'},
        budget_rationale='independent1800s engineering envelope reuses prior cap; previous sole prefix293.061s reached87.929ms and complete B is unknown; enough to distinguish old scope obstruction and expose actual next cost/scope; no linear full-trace promise, no budget extension/retry',
        technical_provenance='reuse frozen performance cost worker with explicit cached/uncached common cleanup selectors and valid common fixture commits; five-message raw byte fixture and original physical-menu tests remain isolated from the new priority contract',
        targeted_tests=['strict public release/no private fields','same forced action for distinct policy proposals',
            'same-capacity earliest FIFO cleanup and actual paid zero BSR','pending new grant suppresses duplicate but retx does not',
            'pending crosses public roots and transmit-clock settlement','all8 DCI consumed, no extra cleanup capacity',
            'CRC failure does not undo local SR cancellation','newer SR is not settled by an older transmission'])
    previous_result=P.read(PREVIOUS/'results.json')
    spent=previous_result['new_engineering_charged_seconds']
    assert previous_result['full_cost_attempts']==0
    protocol['engineering_recovery']={
        'reason':'correct fixture assumption that a new small grant must coexist with occupying HARQ retry; preserve pending duty and verify after real capacity release; algorithm and gates unchanged',
        'original_failure_preserved':True,'previous_new_seconds':spent,
        'combined_new_wall_cap_seconds':1800,'full_cost_attempts_consumed':0,
        'permission_basis':'necessary test-fixture implementation correction under current user implementation request and AGENTS minimal repair; explicit successor supersedes initial self-imposed zero technical-repair allowance only; not a scientific retry or old stop reversal'}
    protocol['budget']['new_engineering_wall_seconds']-=spent
    protocol['budget']['technical_wall_seconds']-=spent
    protocol['trace']['policy'] = 'common paid cleanup contract plus original one-step causal business rule'
    protocol['budget']['technical_implementation_repairs_before_cost_max'] = 0
    P.atomic(OUT/'protocol.json', protocol)
    P.atomic(OUT/'launch.json', dict(protocol_sha256=P.sha(OUT/'protocol.json'),
        registration_seconds=time.perf_counter()-PROCESS_ENTER, source_count=len(bindings)))
    print(json.dumps(dict(status='PAID_CLEANUP_FROZEN', wall_seconds=protocol['budget']['new_engineering_wall_seconds'],
        inherited_seconds=protocol['inherited_charged_seconds'], protocol_sha256=P.sha(OUT/'protocol.json'))), flush=True)


def verify():
    launch = P.read(OUT/'launch.json')
    if P.sha(OUT/'protocol.json') != launch['protocol_sha256']: raise RuntimeError('cleanup protocol changed')
    protocol = P.read(OUT/'protocol.json')
    for path, digest in protocol['input_sha256'].items():
        if P.sha(ROOT/path) != digest: raise RuntimeError(('cleanup source changed', path))
    if TECHNICAL_END is not None:
        protocol['budget']['technical_wall_seconds'] = max(0, TECHNICAL_END-time.perf_counter())
    return protocol


def targeted(Q, S, R, A, guard):
    checks = []
    def case(name, fn):
        guard(); started=time.perf_counter(); detail=fn(); guard()
        checks.append(dict(name=name, passed=True, seconds=time.perf_counter()-started, detail=detail))
    def sr(ue, epoch):
        # Public synthetic records test input isolation; actual integration below
        # uses the shared runtime's exact SR timing.
        return {'ue':ue, 'kind':'SR', 'epoch_observed':epoch}
    def adapter(): return Q.PaidCleanupAdapter(guard=guard)
    def first(a, ue=5):
        return next(x for x in a.menu() if x.kind=='small' and x.ue_ids==(ue,))

    def strict():
        a=adapter(); a.observe(0, ((0,sr(5,0)),)); assert not a._cleanup_SR
        point=A.EDGES[8]; a.observe(point); assert a._cleanup_SR[5][0]==0
        try:a.observe(point, ((point,dict(sr(5,0),deadline_tick=123)),))
        except A.CausalScopeExit:pass
        else:raise AssertionError('private expiry accepted')
        return {'strict_less_than':True,'private_expiry_rejected':True}
    case('strict_release_and_private_rejection', strict)

    def fairness():
        a=adapter();a.observe(R.MS, ((0,sr(5,0)),))
        menu=a.menu();forced=a.cleanup_action(menu);assert forced and forced.kind=='small'
        proposals=(menu[-1],next(x for x in menu if x.kind=='full'))
        assert all(a.apply_shared(x,menu)==forced for x in proposals)
        assert a.shared_menu(menu)==(forced,)
        try:a.commit(proposals[0])
        except A.CausalScopeExit:pass
        else:raise AssertionError('shared contract bypassed')
        assert a.rule_select(menu,a.features(menu))==forced
        return {'rule_and_arbitrary_actor_same_applied_action':True,'bypass_rejected':True}
    case('same_authority_shared_selector', fairness)

    def integration():
        r=S.SrRuntime(mode='IDEAL_STRUCTURE');r.inject_message(5,'E2',0,'expired-cleanup')
        a=adapter();point=2*R.MS;r.advance(point)
        a.observe(point,tuple(x for x in r.public_records(point) if x[0]<point))
        assert r._ue(5).sr_pending and not any(r._ue(5).buffer_bytes().values())
        chosen=a.cleanup_action(a.menu());assert chosen and chosen.ue_ids==(5,)
        options=[x for x in a.menu() if x.kind=='small' and x.ue_ids==(5,)]
        interval=lambda x:R.span(dict(x.payload)['epoch'],dict(x.payload)['slot'],dict(x.payload)['symbol'])
        assert interval(chosen)==min(map(interval,options))
        before=dict(r.costs);r.commit_action(chosen);a.commit(chosen)
        assert r.costs['CCE']-before.get('CCE',0)==2 and r.costs['DG_reserved_PRB_symbols']-before.get('DG_reserved_PRB_symbols',0)==4
        assert a.cleanup_action(a.menu()) is None
        r.advance(interval(chosen)[1]+R.DECODE+1)
        rec=next(x for _,x in r.public_records() if x.get('grant_id')==dict(chosen.payload)['grant_id'])
        assert any(b['lower_bytes']==0 for b in rec['bsr']) and not r._ue(5).sr_pending
        assert not r.validation()['deliveries']
        # A second UE with a newer SR cannot outrank the older first UE.
        b=adapter();b.observe(2*R.MS, ((0,sr(7,0)),(1,sr(5,0))))
        assert b.cleanup_action(b.menu()).ue_ids==(7,)
        return {'actual_paid_zero_BSR':True,'no_fake_application_delivery':True,'earliest_and_FIFO':True}
    case('actual_paid_cleanup_and_fifo', integration)

    def pending():
        a=adapter();a.observe(0);x=first(a);g=R.Grant(ue=5,**{k:v for k,v in dict(x.payload).items() if k not in ('mode','rv')})
        a.observe(1, ((0,sr(5,0)),), ((g,'new',0,'C'),))
        a.observe(A.EDGES[8]);assert a.cleanup_action(a.menu()) is None
        b=adapter();b.observe(0,(),((g,'new',0,'C'),))
        # Build a public old-TB recovery after its actual feedback release.
        ready=g.interval[1]+R.DECODE
        fail=dict(ue=5,kind='PUSCH',grant_id=g.grant_id,pid=g.pid,crc='FAIL_OR_DTX',bsr=(),rlc=(),complete_protocols=())
        b.observe(ready+1,((ready,fail),))
        point=next(t for t in A.control_ticks() if t>ready+1);b.observe(point,((ready+1,sr(5,point//R.MS)),))
        recovery=next(x for x in b.menu() if x.kind=='recovery' and x.ue_ids==(5,))
        fields=dict(recovery.payload);fields.pop('mode');fields.pop('rv');fields['ue']=5
        h=R.Grant(**fields);b._register(point,((h,'retx',0,'C'),));b._cached_menu=None
        assert h.grant_id not in b._cleanup_new
        assert b._cleanup_SR[5] and not b._cleanup_new
        # The retry may occupy every currently legal small row. Preserve the
        # duty without inventing capacity, then test a later released root.
        ready=h.interval[1]+R.DECODE
        fail=dict(ue=5,kind='PUSCH',grant_id=h.grant_id,pid=h.pid,crc='FAIL_OR_DTX',bsr=(),rlc=(),complete_protocols=())
        b.observe(ready+1,((ready,fail),))
        point=next(t for t in A.control_ticks() if t>ready+1);b.observe(point)
        assert b.cleanup_action(b.menu()) is not None
        return {'pending_new_suppresses_duplicate':True,'retx_not_new_reporting_capacity':True,'later_capacity_release_checked':True}
    case('pending_new_vs_old_HARQ',pending)

    def cross_root():
        a=adapter();a.observe(R.MS,((0,sr(5,0)),));x=a.cleanup_action(a.menu());a.commit(x)
        start=R.span(dict(x.payload)['epoch'],dict(x.payload)['slot'],dict(x.payload)['symbol'])[0]
        a.observe(start);assert a._cleanup_SR and a.cleanup_action(a.menu()) is None
        a.observe(start+1);assert not a._cleanup_SR
        a.observe(start+2,((start+1,sr(5,1)),));assert a._cleanup_SR[5][0]==start+1
        return {'strict_TX_clock_settlement':True,'new_SR_not_erased_by_older_TX':True}
    case('cross_root_and_new_request',cross_root)

    def capacity():
        a=adapter();a.observe(0)
        for _ in range(8):
            x=next(x for x in a.menu() if x.kind!='advance');a.commit(x)
        assert a.used==8 and all(x.kind=='advance' for x in a.menu())
        a._cleanup_SR[9999].append(0)
        assert a.cleanup_action(a.menu()) is None and a.used==8
        return {'eight_DCI_cap_retained':True,'no_extra_cleanup_capacity':True}
    case('same_control_capacity',capacity)

    def failure():
        r=S.SrRuntime(mode='EXPLICIT_TECHNICAL',outcomes={'paid-fail':False})
        r.inject_message(5,'E2',0,'failed-report');r.advance(2*R.MS)
        g=R.Grant('paid-fail',5,3,0,3,36,2,1,0,2,'late',2);r.issue(g)
        r.advance(g.interval[1]+R.DECODE+1)
        assert not r._ue(5).sr_pending and r.costs['CCE']==2 and r.costs['DG_reserved_PRB_symbols']==4
        assert next(x for _,x in r.public_records() if x.get('grant_id')=='paid-fail')['crc']!='OK'
        return {'local_cancel_not_CRC_success':True,'failed_report_still_charged':True}
    case('CRC_failure_still_local_procedure',failure)
    return dict(status='PASS',checks=checks,physical_menu_and_budgets_unchanged=True,
                cleanup_information='released_SR_and_committed_grants_only')


def configure():
    P.OUT=OUT;P.MODULE=MODULE;P.PROCESS_ENTER=PROCESS_ENTER;P.verify=verify


# Cost worker inherited from frozen performance probe with explicit common
# selectors; raw five-message byte fixture and physical-menu cases stay isolated.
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
        from r20_6g_tsn.research.standard_nr_kj1_paid_cleanup_v1 import (
            PaidCleanupAdapter as CachedCausalAdapter, PaidCleanupReference as ReferenceAdapter)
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
                            reference.__dict__ = copy.deepcopy({k:v for k,v in self.public.__dict__.items() if k!='guard'})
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
    memory=P.MemoryProbe()
    def guard():
        if time.perf_counter()>=TECHNICAL_END:raise P.EngineeringStop('CLEANUP_TARGETED_TECHNICAL_WALL')
        if memory.rss()>protocol['budget']['aggregate_RSS_bytes']:raise P.EngineeringStop('CLEANUP_TARGETED_RSS')
    try:
        from r20_6g_tsn.research import standard_nr_kj1_runtime_v1 as R
        from r20_6g_tsn.research import standard_nr_kj1_public_model_v1 as M
        from r20_6g_tsn.research import standard_nr_kj1_causal_adapter_v1 as A
        from r20_6g_tsn.research import standard_nr_kj1_performance_adapter_v1 as Cache
        from r20_6g_tsn.research import standard_nr_kj1_sr_successor_v1 as S
        from r20_6g_tsn.research import standard_nr_kj1_sr_probe_v1 as Old
        from r20_6g_tsn.research import standard_nr_kj1_paid_cleanup_v1 as Q
        profile=P.read(R.PROFILE)
        if P.sha(R.PARENT)!=profile['bindings']['parent_design_sha256']:raise RuntimeError('parent mismatch')
        R.load_profile=M.load_profile=lambda:json.loads(json.dumps(profile))
        P.atomic(OUT/'sr_technical.json',Old.targeted(S,R,guard))
        P.atomic(OUT/'cleanup_technical.json',targeted(Q,S,R,A,guard))
        guard();memory.close()
        R.Kj1Runtime=S.SrRuntime
        S.FAULT_SINK=lambda snapshot:P.atomic(OUT/'private_fault_snapshot.json',snapshot)
        cost_worker(deadline)
        public=Q.LATEST_ADAPTER
        if public is not None:
            P.atomic(OUT/'public_cleanup_context.json',dict(tick=public.tick,counts=dict(public.cleanup_counts),
                outstanding_SR={str(k):list(v) for k,v in public._cleanup_SR.items()},
                pending_new={k:list(v) for k,v in public._cleanup_new.items()},recent_commits=list(public.cleanup_audit),
                no_private_queue_or_deadline=True))
    except BaseException as error:
        P.atomic(OUT/'worker_result.json',dict(status='INCOMPLETE_CLEANUP_TECHNICAL_STOP',complete=False,
            reason=str(error),exception_type=type(error).__name__,traceback=traceback.format_exc(),
            training_updates=0,full_cost_attempts=0,business_metrics=None))
        memory.close()


if __name__=='__main__':
    configure()
    if sys.argv[1]=='freeze':freeze()
    elif sys.argv[1]=='run':P.coordinate()
    elif sys.argv[1]=='worker':worker(float(sys.argv[2]))
    else:raise ValueError('unknown cleanup mode')
