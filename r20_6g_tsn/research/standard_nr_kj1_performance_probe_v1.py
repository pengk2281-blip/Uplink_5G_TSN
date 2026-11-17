"""One bounded no-learning performance successor, with exact reference checks.

Freeze metadata before any dynamic validation; all runs/failed checks are billed.
This is not a continuation of the stopped RL diagnostic and creates no learner.
"""
from __future__ import annotations
import time
PROCESS_ENTER = time.perf_counter()

from collections import Counter, defaultdict
import ctypes
from ctypes import wintypes
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import subprocess
import sys
import traceback

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'r20_6g_tsn/artifacts/standard_nr_kj1_performance_probe_v1_20261029'
OLD = ROOT / 'r20_6g_tsn/artifacts/standard_nr_kj1_rl_only_e1_v1_20261029'
RECOVERY = OLD / 'engineering_recovery_1'
MODULE = 'r20_6g_tsn.research.standard_nr_kj1_performance_probe_v1'


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def atomic(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    temporary.replace(path)


class EngineeringStop(RuntimeError):
    pass


class MemoryCounters(ctypes.Structure):
    _fields_ = [('cb', wintypes.DWORD), ('PageFaultCount', wintypes.DWORD)] + [
        (name, ctypes.c_size_t) for name in ('PeakWorkingSetSize', 'WorkingSetSize',
        'QuotaPeakPagedPoolUsage', 'QuotaPagedPoolUsage', 'QuotaPeakNonPagedPoolUsage',
        'QuotaNonPagedPoolUsage', 'PagefileUsage', 'PeakPagefileUsage')]


class MemoryProbe:
    """Persistent native function bindings and handles; same RSS measurement."""
    def __init__(self):
        self.kernel = ctypes.WinDLL('kernel32', use_last_error=True)
        self.open = self.kernel.OpenProcess
        self.open.restype = wintypes.HANDLE
        self.open.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
        self.close_handle = self.kernel.CloseHandle
        self.close_handle.argtypes = (wintypes.HANDLE,)
        self.api = ctypes.WinDLL('psapi', use_last_error=True).GetProcessMemoryInfo
        self.api.argtypes = (wintypes.HANDLE, ctypes.POINTER(MemoryCounters), wintypes.DWORD)
        self.handles = {}

    def rss(self, pid=None):
        pid = os.getpid() if pid is None else pid
        if pid not in self.handles:
            handle = self.open(0x0400 | 0x0010, False, pid)
            if not handle:
                raise OSError(ctypes.get_last_error(), 'memory process handle')
            self.handles[pid] = handle
        memory = MemoryCounters()
        memory.cb = ctypes.sizeof(memory)
        if not self.api(self.handles[pid], ctypes.byref(memory), memory.cb):
            raise OSError(ctypes.get_last_error(), 'memory measurement')
        return memory.WorkingSetSize

    def close(self):
        for handle in self.handles.values():
            self.close_handle(handle)
        self.handles.clear()


class Timings:
    def __init__(self):
        self.seconds = defaultdict(float)
        self.calls = Counter()

    def call(self, name, fn, *args, **kwargs):
        start = time.perf_counter()
        try:
            return fn(*args, **kwargs)
        finally:
            self.seconds[name] += time.perf_counter()-start
            self.calls[name] += 1

    def snapshot(self):
        return {'seconds': dict(self.seconds), 'calls': dict(self.calls),
                'section_times_inclusive_of_nested_guard': True,
                'monitor_RSS_time_is_crosscutting_do_not_add_twice': True}


def freeze():
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT/'launch.json').exists():
        raise FileExistsError('engineering envelope already frozen')
    old_protocol = read(OLD/'protocol.json')
    old_recovery = read(RECOVERY/'launch.json')
    bindings = dict(old_protocol['input_sha256'])
    driver = 'r20_6g_tsn/research/standard_nr_kj1_rl_only_e1_v1.py'
    bindings[driver] = old_recovery['repaired_driver_sha256']
    for folder in (OLD, RECOVERY):
        for path in folder.iterdir():
            if path.is_file():
                bindings[path.relative_to(ROOT).as_posix()] = sha(path)
    for path in (Path(__file__), Path(__file__).with_name('standard_nr_kj1_performance_adapter_v1.py'),
                 RECOVERY/'data/COST_0/private_tape.jsonl', RECOVERY/'data/COST_0/manifest.json'):
        bindings[path.relative_to(ROOT).as_posix()] = sha(path)
    for path, digest in bindings.items():
        if sha(ROOT/path) != digest:
            raise RuntimeError(('protected source mismatch before freeze', path))
    protocol = {
        'id': 'KJ1_SEMANTIC_PERFORMANCE_ENGINEERING_V1_20261029',
        'authorization': '依据goals.md有界同语义性能修复与成本实测，冻结工程预算，低开销分项计时，优化监控和重复公共计算，核对菜单/特征/规则/时序等价后完成一条全长成本轨迹，据实提出新E1预算；10000UE/20B/期限/资源/旧停止及已用469.39秒保持，无NOMA/P2/VQ/训练/调参，未知不填',
        'budget': {'new_engineering_wall_seconds': 1800, 'technical_wall_seconds': 300,
                   'aggregate_RSS_bytes': 2*1024**3, 'RSS_sample_seconds': .1,
                   'heartbeat_seconds': 1., 'full_cost_attempts': 1,
                   'guard_benchmark_calls': 1000, 'technical_implementation_repairs_before_cost_max': 1},
        'inherited_charged_seconds': read(RECOVERY/'results.json')['total_charged_wall_seconds'],
        'scope': 'engineering caches/monitoring only; original reference methods and actual environment unchanged',
        'monitoring_change': 'wall checked on every guard, cached native RSS sampled at0.1s plus independent aggregate supervisor at0.1s',
        'cache_invariants': ['classes membership changes only on first touch',
            'shadow finish depends on exact load and tx_finish; invalidate on observe/book',
            'negative SR bound depends only on tick/parity/SR geometry'],
        'equivalence': 'exact menu order/payload; bitwise binary64 features; same deterministic rule; same explicit byte/public/timing trajectory',
        'fixtures': ['fixed public epoch401 root with mixed fragments and24SR, up to8 same-occasion commitments',
                     'strict equal-time failed/DTX receipt and same-TB recovery',
                     'five explicit actual messages A0/A1/B0/B1/E2 over epochs2..5'],
        'full_trace_checks': 'at first control of epochs0,250,500,750,999 compare inherited uncached methods on a public-only copy',
        'data': {'path': (RECOVERY/'data/COST_0').relative_to(ROOT).as_posix(),
                 'tape_sha256': read(RECOVERY/'data/COST_0/manifest.json')['sha256'],
                 'reuse_frozen_cost_tape_only': True},
        'trace': {'population': 10000, 'payload': 20, 'source_ms': 1000, 'charged_ms': 1005,
                  'class_counts': {'A0': 500, 'A1': 500, 'B0': 250, 'B1': 250, 'E2': 10000},
                  'policy': 'exact original causal rule, no training or parameter change'},
        'stop': 'wall/RSS/scope exit stops; never retry full cost; equivalence mismatch blocks cost; no prefix business result',
        'learning': {'training': False, 'optimizer': False, 'learner_import': False, 'VQ': False, 'P2': False},
        'future_budget': 'report measured shared rollout component; network/updates remain unknown, no invented overall E1 time or authorization',
        'input_sha256': bindings,
    }
    atomic(OUT/'protocol.json', protocol)
    atomic(OUT/'launch.json', {'protocol_sha256': sha(OUT/'protocol.json'),
        'registration_seconds': time.perf_counter()-PROCESS_ENTER, 'source_count': len(bindings)})
    print(json.dumps({'status': 'FROZEN', 'protocol_sha256': sha(OUT/'protocol.json'),
        'new_wall_seconds': 1800, 'inherited_seconds': protocol['inherited_charged_seconds']}), flush=True)


def verify():
    launch = read(OUT/'launch.json')
    if sha(OUT/'protocol.json') != launch['protocol_sha256']:
        raise RuntimeError('engineering protocol modified')
    protocol = read(OUT/'protocol.json')
    for path, digest in protocol['input_sha256'].items():
        if sha(ROOT/path) != digest:
            raise RuntimeError(('engineering input changed', path))
    return protocol


def worker(deadline):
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
        from r20_6g_tsn.research.standard_nr_kj1_performance_adapter_v1 import CachedCausalAdapter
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
        left, right = A.CausalAdapter(guard=guard), CachedCausalAdapter(guard=guard)
        left.observe(tick, records, history); right.observe(tick, records, history)
        for _ in range(9):
            menu = compare(left, right)
            grants = [action for action in menu if action.kind != 'advance']
            if not grants:
                break
            action = grants[0]
            left.commit(action); right.commit(action)
        # A failed/DTX outcome must release strictly after the equal tick.
        left, right = A.CausalAdapter(guard=guard), CachedCausalAdapter(guard=guard)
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
        adapters = [A.CausalAdapter(guard=guard), CachedCausalAdapter(guard=guard)]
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
                            reference = A.CausalAdapter.__new__(A.CausalAdapter)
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


def coordinate():
    protocol = verify()
    launch = read(OUT/'launch.json')
    with (OUT/'started.json').open('x',encoding='utf-8') as stream:
        json.dump({'pid':os.getpid(),'time':time.time(),'full_cost_attempts_max':1},stream)
    cap = protocol['budget']
    deadline = PROCESS_ENTER+cap['new_engineering_wall_seconds']-launch['registration_seconds']-1
    monitor = MemoryProbe()
    peak = 0
    stop = None
    environment = dict(os.environ,PYTHONUTF8='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
    with (OUT/'stdout.log').open('xb') as stdout,(OUT/'stderr.log').open('xb') as stderr:
        child = subprocess.Popen([sys.executable,'-m',MODULE,'worker',repr(deadline)],cwd=ROOT,
                                 env=environment,stdout=stdout,stderr=stderr)
        try:
            while child.poll() is None:
                if time.perf_counter() >= deadline:
                    stop='EXTERNAL_ENGINEERING_WALL_STOP'; child.kill(); break
                try:
                    peak=max(peak,monitor.rss()+monitor.rss(child.pid))
                except OSError:
                    if child.poll() is not None:
                        break
                    raise
                if peak>cap['aggregate_RSS_bytes']:
                    stop='EXTERNAL_ENGINEERING_RSS_STOP'; child.kill(); break
                time.sleep(cap['RSS_sample_seconds'])
        finally:
            if child.poll() is None:
                child.kill()
            child.wait(timeout=.5)
            monitor.close()
    result=read(OUT/'worker_result.json') if (OUT/'worker_result.json').exists() else {
        'status':'INCOMPLETE_ENGINEERING_STOP','complete':False,
        'reason':stop or 'worker_exit_without_atomic_result','business_metrics':None,'training_updates':0}
    if stop:
        result.update(status='INCOMPLETE_ENGINEERING_STOP',complete=False,external_stop=stop)
    elapsed=time.perf_counter()-PROCESS_ENTER+launch['registration_seconds']
    result.update(new_engineering_charged_seconds=elapsed,
        inherited_charged_seconds=protocol['inherited_charged_seconds'],
        cumulative_project_charged_seconds=elapsed+protocol['inherited_charged_seconds'],
        aggregate_RSS_peak_bytes=peak,protocol_sha256=sha(OUT/'protocol.json'))
    atomic(OUT/'results.json',result)
    print(json.dumps({k:result.get(k) for k in ('status','complete','reason','full_cost_seconds','new_engineering_charged_seconds','cumulative_project_charged_seconds')},ensure_ascii=False),flush=True)


if __name__=='__main__':
    mode=sys.argv[1]
    if mode=='freeze': freeze()
    elif mode=='run': coordinate()
    elif mode=='worker': worker(float(sys.argv[2]))
    else: raise ValueError('unknown mode')
