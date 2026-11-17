"""One bounded fine late-DG overlay validation and full structural cost trace."""
from __future__ import annotations
import time
PROCESS_ENTER=time.perf_counter()
from collections import Counter
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import sys
import traceback
from r20_6g_tsn.research import standard_nr_kj1_performance_probe_v1 as P

ROOT=Path(__file__).resolve().parents[2]
PREVIOUS=ROOT/'r20_6g_tsn/artifacts/standard_nr_kj1_joint_cleanup_capacity_v1_20261029'
OUT=ROOT/'r20_6g_tsn/artifacts/standard_nr_kj1_fine_late_dg_v1_20261029'
MODULE='r20_6g_tsn.research.standard_nr_kj1_fine_dg_probe_v1'
TECHNICAL_END=None
Timings,MemoryProbe,EngineeringStop=P.Timings,P.MemoryProbe,P.EngineeringStop
read,atomic,sha=P.read,P.atomic,P.sha


def freeze():
    OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/'launch.json').exists():raise FileExistsError('fine DG already frozen')
    prior=read(PREVIOUS/'protocol.json');bindings=dict(prior['input_sha256'])
    for path in PREVIOUS.iterdir():
        if path.is_file():bindings[path.relative_to(ROOT).as_posix()]=sha(path)
    for path in (Path(__file__),Path(__file__).with_name('standard_nr_kj1_fine_dg_v1.py')):
        bindings[path.relative_to(ROOT).as_posix()]=sha(path)
    for name,digest in bindings.items():
        if sha(ROOT/name)!=digest:raise RuntimeError(('fine DG input changed',name))
    protocol=dict(id='KJ1_FINE_LATE_DG_STRUCTURAL_SUCCESSOR_V1_20261029',
        authorization='用户按建议推进：晚窗细粒度授权最小后继，同步公开菜单和实际账本，保留417SR/CG/10000UE/20B/期限/物理总账及旧停止；小DG及直接完整DG同权，定向后一次全长成本，不训练/调参/NOMA/P2/VQ，未知不填，每9分钟查看',
        inherited_charged_seconds=read(PREVIOUS/'results.json')['cumulative_project_charged_seconds'],
        budget={'new_engineering_wall_seconds':3600,'technical_wall_seconds':600,
            'aggregate_RSS_bytes':2*1024**3,'RSS_sample_seconds':.1,'heartbeat_seconds':1.,
            'full_cost_attempts':1,'guard_benchmark_calls':1000,'technical_implementation_repairs_before_cost_max':1},
        budget_rationale='reuse prior3600s/600s envelope. Prior incremental trace660.773s reached283.964ms before scope exit; new rows enlarge raw menus, while reference-only feature consideration avoids computing unused policy rows. Full cost unknown; no claimed acceleration or automatic extension',
        data=prior['data'],trace=dict(prior['trace'],policy='reference FIFO public SR duties; existing business score chooses small/full, ties earliest TX then area; otherwise original causal business rule'),
        input_sha256=bindings,
        scope='standard-supported frequency allocation overlay in existing ideal-reception/fixed-processing structural proxy; not full radio/receiver deployment qualification',
        overlay={'new_rows':'each originally available12PRB late2symbol block additionally offers six2PRB children at same start/end/K2; full and children share exact occupied cells',
            'source':'TS38.214 V19.5.0 R19 6.1.2.2.2 type1 startRB/contiguous length; parent PHY MCS8 Qm2 R602/1024, single layer,6DMRS_RE/PRB,18dataRE/PRB inherited',
            'TBS':'existing discrete calculation:2PRB/36RE->40bit/5B;12PRB/216RE->256bit/32B, actual byte proxy unchanged',
            'CG':'reject partial as well as full overlaps with active periodic CG; no private empty-CG reclaim',
            'CG_attempt_bookkeeping':'only after existing public CG PUSCH record is strictly released, credit its known scheduled TX-start as paid attempt watermark; do not use CRC/data, future CG credit or refund',
            'SR':'same417PRB-symbol union,2ms parity calendar,1ms prohibit,n4,actual cancel and scope exit; no SR pooling or early refund',
            'cost':'same16CCE/8DCI per occasion, SSB removal, perUE capability/ordering/PID/NDI; each DG reserves2*width PRB-symbol and one PUSCH receive candidate even when skipped',
            'receiver_limit':'same fixed DECODE structural abstraction; receive-candidate count reported and bounded by unchanged23712 gross DG control cap over1005ms. No new hardware decoder throughput/parallelism value or deployment evidence inferred'},
        same_authority={'shared_menu':'complete physical menu for all policies, including both small and full. No FIFO or small-first mandatory permission mask',
            'reference_policy':'FIFO only identifies reference-policy UE when public uncovered SR exists; original one-step efficiency/completion score chooses width/time, ties earliest TX then smallest area',
            'features':'all24 physical-action feature formulas and exact incremental cache retained; reference computes only its considered rows after complete menu materialization, and tests equality with full-row evaluation',
            'public_metadata':'public_cleanup_state exposes same released SR and pending grants to any future learner; old24-feature learner has not been integrated and is not certified equal-information',
            'training':'none; future applied-action/observation and learning budget need independent registration'},
        targeted_tests=['new row partitions/RE/TBS/N2/SR disjointness and ledger admission','full-child mutual exclusion and partialCG guard',
            '8DCI cap and19distinctUE paid reservations in one ordinary ms','preSR full data and paid late zeroBSR incl CRC failure',
            'all-policy physical permissions and exact reference considered-menu optimization','simple/incremental equality all physical candidates plus legacy subset','actual paired mixed-flow microtrajectory','true SR4 still exits'],
        full_trace_checks='epochs0/250/500/750/999: full ordered physical menus and reference considered-row binary64 features/actions from same public state; fixed fixtures cover all physical feature rows, not universal whole-state proof',
        stop='any validity mismatch blocks cost; budget/scope exits stop unique cost; no full-cost retry. At mostone pure implementation repair before cost, preserved failure/source and elapsed budgets; no configuration/priority scan',
        user_progress_check_seconds=540,learning={'training':False,'optimizer':False,'learner_import':False,'NOMA':False,'P2':False,'VQ':False})
    atomic(OUT/'protocol.json',protocol)
    atomic(OUT/'launch.json',dict(protocol_sha256=sha(OUT/'protocol.json'),registration_seconds=time.perf_counter()-PROCESS_ENTER,source_count=len(bindings)))
    print(json.dumps(dict(status='FINE_DG_FROZEN',wall_seconds=3600,technical_seconds=600,
        inherited_seconds=protocol['inherited_charged_seconds'],protocol_sha256=sha(OUT/'protocol.json'))),flush=True)


def verify():
    p=read(OUT/'protocol.json')
    if sha(OUT/'protocol.json')!=read(OUT/'launch.json')['protocol_sha256']:raise RuntimeError('fine DG protocol changed')
    for name,digest in p['input_sha256'].items():
        if sha(ROOT/name)!=digest:raise RuntimeError(('fine DG frozen source changed',name))
    if TECHNICAL_END is not None:p['budget']['technical_wall_seconds']=max(0,TECHNICAL_END-time.perf_counter())
    return p


def targeted(F,R,A,Q,guard):
    checks=[];counts=Counter()
    def case(name,fn):
        guard();start=time.perf_counter();detail=fn();guard()
        checks.append(dict(name=name,passed=True,seconds=time.perf_counter()-start,detail=detail))
        atomic(OUT/'fine_technical_partial.json',dict(checks=checks,counts=dict(counts)))
    def reject(fn):
        try:fn()
        except (R.NotQualified,R.RuntimeScopeExit) as e:return str(e)
        raise AssertionError('illegal fine DG accepted')
    def grant(name,ue,epoch,symbol,rb,width=2,occasion='first'):
        return R.Grant(name,ue,epoch,1,symbol,rb,width,0,0,epoch,occasion,1)
    def layout():
        a=F.FineAdapter(guard=guard);a.observe(0)
        rows=a._rows(0,'first',2*R.MS);n=0
        sr={(x['slot'],s,r) for x in a.parent['SR']['ranges'] for s in x['symbols'] for r in range(x['PRB_inclusive'][0],x['PRB_inclusive'][1]+1)}
        for i,row in enumerate(rows):
            te,sl,sy,rb,w,k2,start,end=row
            assert not sr & {(sl,s,r) for s in range(sy,sy+2) for r in range(rb,rb+w)}
            g=R.Grant('row'+str(i),4001,te,sl,sy,rb,w,0,0,0,'first',k2)
            assert g.tbs==(5 if w==2 else 32)
            r=F.FineRuntime(mode='IDEAL_STRUCTURE');r.issue(g);n+=1
        return dict(all_root_rows_admitted=n,small_TBS_bits=40,full_TBS_bits=256,SR_union_preserved=417)
    case('row_PHY_and_actual_ledger',layout)
    def exclusivity():
        r=F.FineRuntime(mode='IDEAL_STRUCTURE');r.issue(grant('whole',4001,0,4,0,12))
        reject(lambda:r.issue(grant('overlap-child',4002,0,4,2)))
        r=F.FineRuntime(mode='IDEAL_STRUCTURE')
        for i,rb in enumerate(range(0,12,2)):r.issue(grant('child'+str(i),4001+i,0,4,rb))
        assert r.costs['DG_reserved_PRB_symbols']==24 and r.costs['CCE']==12 and r.costs['PUSCH_receive_candidates']==6
        reject(lambda:r.issue(grant('overlap-parent',4010,0,4,0,12)))
        for epoch,rb in ((0,0),(0,12),(1,0)):
            q=F.FineRuntime(mode='IDEAL_STRUCTURE');q.advance(epoch*R.MS)
            assert 'CG_reserved' in reject(lambda:q.issue(grant('cg',4001,epoch,2,rb)))
        q=F.FineRuntime(mode='IDEAL_STRUCTURE');q.advance(R.MS);q.issue(grant('odd-free-B',4001,1,2,12))
        return {'mutual_exclusion':True,'six_children_same_area_six_controls':True,'partialCG_rejected':True,'odd_unused_B_public_reuse':True}
    case('partitions_and_CG_protection',exclusivity)
    def nineteen():
        r=F.FineRuntime(mode='IDEAL_STRUCTURE');r.advance(R.MS)
        groups=[('first',[(2,x) for x in range(12,24,2)]+[(4,0),(4,2)]),
                ('middle',[(4,x) for x in (4,6,8,10)]+[(6,x) for x in (0,2,4,6)]),
                ('late',[(7,x) for x in (36,38,40)])]
        n=0
        for occasion,positions in groups:
            r.advance(R.MS+A.EDGES[{'first':0,'middle':8,'late':12}[occasion]])
            for sy,rb in positions:
                r.issue(grant('nineteen'+str(n),4000+n,1,sy,rb,occasion=occasion));n+=1
            if occasion=='first':
                assert 'CCE_exhausted' in reject(lambda:r.issue(grant('ninth',4099,1,4,4,occasion=occasion)))
        assert n==19 and r.costs['DCI']==19 and r.costs['CCE']==38 and r.costs['DG_reserved_PRB_symbols']==76 and r.costs['PUSCH_receive_candidates']==19
        r.advance(2*R.MS)
        return {'ordinary_ms_legal_reservations':19,'per_occasion':[8,8,3],'no_extra_CCE_or_receive_capacity_free':True,'not_business_delivery':True}
    case('old18_bound_removed_without_budget_increase',nineteen)
    def data_and_zero():
        r=F.FineRuntime(mode='IDEAL_STRUCTURE');r.inject_message(5,'E2',0,'direct20B');r.issue(grant('direct-full',5,0,4,0,12));r.advance(2*R.MS)
        assert len(r.validation()['deliveries'])==1 and r.costs['DCI']==1
        q=F.FineRuntime(mode='EXPLICIT_TECHNICAL',outcomes={'late-zero':False});q.inject_message(5,'E2',0,'expired');q.advance(2*R.MS)
        assert q._ue(5).sr_pending and not any(q._ue(5).buffer_bytes().values())
        g=grant('late-zero',5,2,9,36);q.issue(g);q.advance(g.interval[1]+R.DECODE+1)
        assert not q._ue(5).sr_pending and q.costs['CCE']==2 and q.costs['DG_reserved_PRB_symbols']==4 and not q.validation()['deliveries']
        rec=next(x for _,x in q.public_records() if x.get('grant_id')=='late-zero');assert rec['crc']!='OK'
        return {'direct_full_before_firstSR_complete':True,'same_epoch_paid_zero_BSR_CRC_failure_local_cancel':True}
    case('actual_data_and_late_report_bearer',data_and_zero)
    def public_CG():
        r=F.FineRuntime(mode='IDEAL_STRUCTURE');r.inject_message(0,'A0',0,'CG-source');r.advance(3*R.MS//4)
        a=F.FineAdapter(guard=guard);a.observe(3*R.MS//4,r.public_records(3*R.MS//4))
        assert not a._cleanup_SR.get(0) and r.costs['CG_reserved_PRB_symbols']==48
        assert a._cleanup_watermark[0]==R.span(0,1,2)[0]
        return {'existing_public_CG_attempt_covers_prior_SR_duty':True,'no_future_CG_or_private_queue_credit':True,'CG_cost_kept':True}
    case('mixed_public_CG_attempt_bookkeeping',public_CG)
    def compare(left,right):
        guard();lm,rm=left.menu(),right.menu();assert lm==rm and left.classes()==right.classes(),'physical_menu_changed'
        lf,rf=left.features(lm),right.features(rm)
        pack=lambda rows:b''.join(struct.pack('<'+'d'*len(row),*row) for row in rows)
        assert pack(lf)==pack(rf),'feature_bits_changed'
        ld,rd=left.decision_menu(lm),right.decision_menu(rm);assert ld==rd
        assert left.shared_menu(lm)==lm and right.shared_menu(rm)==rm,'FIFO_not_physical_permission'
        chosen=left.rule_select(lm,lf)
        assert chosen==right.rule_select(rd,right.features(rd)),'reference_considered_optimization_changed_action'
        assert left.public_cleanup_state()==right.public_cleanup_state()
        counts['pairs']+=1;counts['binary64_rows']+=len(lm)
        return lm,chosen
    def equality():
        from r20_6g_tsn.research.standard_nr_kj1_shared_preflight_v1 import public_cost_root
        for tick,records,history in [(0,(),()),(R.MS+A.EDGES[8],(),()),public_cost_root(),(1004*R.MS,(),())]:
            left=F.FineReference(guard=guard);right=F.FineAdapter(guard=guard)
            left.observe(tick,records,history);right.observe(tick,records,history)
            for _ in range(9):
                menu,_=compare(left,right)
                old=Q.PaidCleanupAdapter.__new__(Q.PaidCleanupAdapter)
                old.__dict__=copy.deepcopy({k:v for k,v in left.__dict__.items() if k!='guard'});old.guard=guard;old._cached_menu=None
                old_menu=old.menu();new_byid={x.action_id:x for x in menu}
                assert all(new_byid.get(x.action_id)==x for x in old_menu),'legacy_candidate_lost'
                left_byid={x.action_id:row for x,row in zip(menu,left.features(menu))}
                assert pack_rows(tuple(left_byid[x.action_id] for x in old_menu))==pack_rows(old.features(old_menu)),'legacy_probability_changed'
                available=[x for x in left.decision_menu(menu) if x.kind!='advance']
                if not available:break
                left.commit(available[0]);right.commit(available[0])
        return {'all_old_candidates_and_probability_rows_preserved':True,'full_physical_permissions_equal':True}
    def pack_rows(rows):return b''.join(struct.pack('<'+'d'*len(row),*row) for row in rows)
    case('complete_menu_incremental_and_legacy_subset',equality)
    def actual_pair():
        runtimes=[F.FineRuntime(mode='IDEAL_STRUCTURE') for _ in range(2)];adapters=[F.FineReference(guard=guard),F.FineAdapter(guard=guard)];cursors=[0,0]
        for r in runtimes:
            for ue,cl,e in ((0,'A0',0),(1,'A1',1),(2,'B0',0),(3,'B1',2),(5,'E2',0)):r.inject_message(ue,cl,e*R.MS,'fine-fixture-'+cl)
        for point in A.control_ticks(5*R.MS):
            for i,(r,a) in enumerate(zip(runtimes,adapters)):
                r.advance(point);records=r.public_records(point);a.observe(point,records[cursors[i]:]);cursors[i]=len(records)
            while True:
                _,chosen=compare(*adapters)
                if chosen.kind=='advance':break
                for r,a in zip(runtimes,adapters):r.commit_action(chosen);a.commit(chosen)
        for r in runtimes:r.advance(5*R.MS)
        assert runtimes[0].validation()==runtimes[1].validation() and runtimes[0].public_records()==runtimes[1].public_records()
        return {'actual_bytes_feedback_CQF_and_costs_equal':True,'five_hand_injected_messages_only':True}
    case('actual_paired_microtrajectory',actual_pair)
    def exhaustion():
        r=F.FineRuntime(mode='IDEAL_STRUCTURE');r.inject_message(5,'E2',0,'no-grant')
        try:r.advance(10*R.MS)
        except Exception as e:
            from r20_6g_tsn.research.standard_nr_kj1_sr_successor_v1 import SrScopeExit
            assert isinstance(e,SrScopeExit) and e.snapshot['SR_counter']==4
        else:raise AssertionError('true SR4 silently continued')
        return {'real_SR_exhaustion_not_free_recovery':True}
    case('SR_scope_exit_retained',exhaustion)
    return dict(status='PASS',checks=checks,counts=dict(counts),expanded_standard_supported_rows=True,full_business_feasibility_proven=False)


def configure():
    P.OUT=OUT;P.MODULE=MODULE;P.PROCESS_ENTER=PROCESS_ENTER;P.verify=verify


# Inherit bounded cost runner; new overlay/runtime and explicit reference-only
# considered-feature optimization, with full physical menus still materialized.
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
        from r20_6g_tsn.research.standard_nr_kj1_fine_dg_v1 import FineReference as ReferenceAdapter
        from r20_6g_tsn.research.standard_nr_kj1_fine_dg_v1 import FineAdapter as CachedCausalAdapter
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

        def compare(left, right, considered_only=False):
            guard()
            lm, rm = left.menu(), right.menu()
            if lm != rm or left.classes() != right.classes():
                raise AssertionError('ordered complete menu or public classes changed')
            selected_left = left.decision_menu(lm) if considered_only else lm
            selected_right = right.decision_menu(rm) if considered_only else rm
            if selected_left != selected_right:
                raise AssertionError('reference considered menu changed')
            lf, rf = left.features(selected_left), right.features(selected_right)
            pack = lambda rows: b''.join(struct.pack('<'+'d'*len(row), *row) for row in rows)
            if pack(lf) != pack(rf):
                raise AssertionError('public binary64 feature changed')
            if hasattr(left, 'shared_menu') and left.shared_menu(lm) != right.shared_menu(rm):
                raise AssertionError('common paid cleanup applied menu changed')
            if left.rule_select(selected_left, lf) != right.rule_select(selected_right, rf):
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
                            compare(reference, self.public, considered_only=True)
                        timing.call('in_trace_equivalence_checks', trace_check)
                    while True:
                        guard()
                        menu = timing.call('complete_menu', self.public.menu)
                        menu = timing.call('reference_considered_menu', self.public.decision_menu, menu)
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
    p=verify();TECHNICAL_END=min(deadline,PROCESS_ENTER+p['budget']['technical_wall_seconds']);memory=MemoryProbe();next_rss=-math.inf
    def guard():
        nonlocal next_rss
        now=time.perf_counter()
        if now>=TECHNICAL_END:raise EngineeringStop('FINE_DG_TECHNICAL_WALL')
        if now>=next_rss:
            if memory.rss()>p['budget']['aggregate_RSS_bytes']:raise EngineeringStop('FINE_DG_TECHNICAL_RSS')
            next_rss=now+.1
    try:
        from r20_6g_tsn.research import standard_nr_kj1_runtime_v1 as R
        from r20_6g_tsn.research import standard_nr_kj1_public_model_v1 as M
        from r20_6g_tsn.research import standard_nr_kj1_causal_adapter_v1 as A
        from r20_6g_tsn.research import standard_nr_kj1_paid_cleanup_v1 as Q
        from r20_6g_tsn.research import standard_nr_kj1_sr_successor_v1 as S
        from r20_6g_tsn.research import standard_nr_kj1_fine_dg_v1 as F
        profile=read(R.PROFILE)
        if sha(R.PARENT)!=profile['bindings']['parent_design_sha256']:raise RuntimeError('parent binding mismatch')
        R.load_profile=M.load_profile=lambda:json.loads(json.dumps(profile))
        atomic(OUT/'fine_technical.json',targeted(F,R,A,Q,guard));guard();memory.close()
        R.Kj1Runtime=F.FineRuntime
        S.FAULT_SINK=lambda snapshot:atomic(OUT/'private_fault_snapshot.json',snapshot)
        cost_worker(deadline)
        a=Q.LATEST_ADAPTER
        if a is not None and read(OUT/'worker_result.json').get('full_cost_attempts')==1:
            atomic(OUT/'public_cleanup_context.json',dict(tick=a.tick,counts=dict(a.cleanup_counts),
                state=a.public_cleanup_state(),recent_commits=list(a.cleanup_audit),incremental_counts=dict(getattr(a,'_inc_counts',{}))))
    except BaseException as e:
        atomic(OUT/'worker_result.json',dict(status='INCOMPLETE_FINE_DG_TECHNICAL_STOP',complete=False,
            reason=str(e),exception_type=type(e).__name__,traceback=traceback.format_exc(),full_cost_attempts=0,
            training_updates=0,business_metrics=None));memory.close()


if __name__=='__main__':
    configure()
    if sys.argv[1]=='freeze':freeze()
    elif sys.argv[1]=='run':P.coordinate()
    elif sys.argv[1]=='worker':worker(float(sys.argv[2]))
    else:raise ValueError('unknown fine DG mode')
