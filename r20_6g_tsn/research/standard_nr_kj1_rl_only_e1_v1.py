"""One independent, prospective, hard-stopped restricted K-J1 RL diagnostic.

No work on import. Freeze metadata before the unique supervised execution.
The worker never resumes old policies; a failure consumes this one package.
"""
from __future__ import annotations

import time
PROCESS_ENTER = time.perf_counter()

import ctypes
from ctypes import wintypes
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import traceback

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'r20_6g_tsn/artifacts/standard_nr_kj1_rl_only_e1_v1_20261029'
ORIGINAL_OUT = OUT
RECOVERY_OUT = ORIGINAL_OUT / 'engineering_recovery_1'
DRIVER_RELATIVE = Path(__file__).relative_to(ROOT).as_posix()
MODULE = 'r20_6g_tsn.research.standard_nr_kj1_rl_only_e1_v1'
OLD = ROOT / 'r20_6g_tsn/artifacts/standard_nr_kj1_rule_analytic_structural_attempt_v1_20261028/launch.json'
COUNTS = dict(zip(('A0', 'A1', 'B0', 'B1', 'E2'), (500, 500, 250, 250, 10000)))


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def atomic(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    tmp.replace(path)


class PackageStop(RuntimeError):
    pass


class MemoryCounters(ctypes.Structure):
    _fields_ = [('cb', wintypes.DWORD), ('PageFaultCount', wintypes.DWORD)] + [
        (name, ctypes.c_size_t) for name in ('PeakWorkingSetSize', 'WorkingSetSize',
        'QuotaPeakPagedPoolUsage', 'QuotaPagedPoolUsage', 'QuotaPeakNonPagedPoolUsage',
        'QuotaNonPagedPoolUsage', 'PagefileUsage', 'PeakPagefileUsage')]


def rss(pid=None):
    """Actual Windows working set including native/PyTorch allocations."""
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    kernel.OpenProcess.restype = wintypes.HANDLE
    kernel.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
    kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
    handle = kernel.OpenProcess(0x0400 | 0x0010, False, pid or os.getpid())
    if not handle:
        raise OSError(ctypes.get_last_error(), 'OpenProcess for memory accounting')
    try:
        memory = MemoryCounters()
        memory.cb = ctypes.sizeof(memory)
        api = ctypes.WinDLL('psapi', use_last_error=True).GetProcessMemoryInfo
        api.argtypes = (wintypes.HANDLE, ctypes.POINTER(MemoryCounters), wintypes.DWORD)
        if not api(handle, ctypes.byref(memory), memory.cb):
            raise OSError(ctypes.get_last_error(), 'GetProcessMemoryInfo')
        return memory.WorkingSetSize
    finally:
        kernel.CloseHandle(handle)


def freeze():
    started = PROCESS_ENTER
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT / 'launch.json').exists() or (OUT / 'started.json').exists():
        raise FileExistsError('one prospective registration only')
    sources = {k: v for k, v in read(OLD)['input_sha256'].items() if k != 'goals.md'}
    for name, digest in sources.items():
        if sha(ROOT / name) != digest:
            raise RuntimeError(('old scientific source changed', name))
    names = ['goals.md', 'r20_6g_tsn/configs/stage6_ppo.json',
             'r20_6g_tsn/configs/stage8c3c.json', 'r20_6g_tsn/configs/thesis_message_service_v1.json',
             'r20_6g_tsn/rl/interfaces.py']
    names += [f'r20_6g_tsn/research/standard_nr_kj1_{part}_v1.py'
              for part in ('causal_adapter', 'rl_learner', 'rl_only_e1')]
    names += [(OUT / 'PROTOCOL.md').relative_to(ROOT).as_posix()]
    sources.update({name: sha(ROOT / name) for name in names})
    protocol = {
        'id': 'KJ1_RESTRICTED_RL_ONLY_E1_V1_20261029', 'attempts': 1,
        'scope': 'defined legacy integer-arrival/preparation/ideal-reception reference only',
        'user_authorization': '实施一次独立RL-only E1诊断包，先完整轨迹成本门，通过再训练评价；新增运行总墙钟≤1800秒，触限或范围退出即停；10000UE、20B、期限、物理预算和旧停止保持，不使用NOMA/P2/VQ/扫描调参，未知不填',
        'budget': {'total_wall_seconds': 1800, 'aggregate_process_RSS_bytes': 2 * 1024**3,
                   'replay_bytes': 256 * 1024**2, 'cost_gate_remaining_multiple': 8,
                   'cost_gate_overhead_seconds': 120, 'max_complete_policy_episodes': 5,
                   'max_select_calls_per_episode': 26676, 'max_grants_per_episode': 23712,
                   'training_episodes': 2, 'evaluation_tapes': 1, 'seed': 42},
        'cost_gate': 'remaining >= 8*measured_complete_rule_episode_seconds + 120; conservative investment screen, not completion proof',
        'namespaces': {role: f'KJ1_RL_ONLY_E1_V1_20261029/{role}'
                       for role in ('COST/0', 'TRAIN/0', 'TRAIN/1', 'EVAL/0')},
        'order': ['COST_RULE', 'TRAIN_0', 'TRAIN_1', 'EVAL_RULE', 'EVAL_FINAL_RL'],
        'learning': {'hidden_dims': [32, 16], 'learning_rate': .0003, 'adam_eps': 1e-8,
                     'gamma': 1., 'gae_lambda': 1., 'clip_epsilon': .2, 'entropy_coef': 0.,
                     'value_coef': .5, 'max_grad_norm': .5, 'minibatch_size': 32, 'update_epochs': 4},
        'recipe_provenance': {'PPO': 'thesis_message_service_v1.future_learning_NOT_AUTHORIZED.PPO, numeric reuse only',
                              'encoder': 'stage8c3c.actor.hidden_dims and Tanh encoder; public features newly isolated',
                              'eps_and_minibatch': 'stage6_ppo',
                              'float32_and_episode_counts': 'explicit bounded diagnostic engineering choices, not standards/defaults or tuned values'},
        'reward': 'terminal actual complete timely count /11500, training only; no reward fed to actor',
        'batch': 'one complete drained episode; four PPO epochs; last checkpoint only',
        'replay_storage': 'zlib level1 lossless complete float32 features and bool mask; compressed payload cap, native/transient memory in process RSS',
        'evaluation': 'deterministic argmax final actor, frozen parameters, one held-apart tape also run by causal rule',
        'data': 'original SHA64 + inherited binary64 Beta(3,4)1000-grid mapping, new role namespaces, identical periodic sources',
        'legal_menu': 'all physical rows in fixed directory, exact public exchangeability quotient only; no topK/population cut; probability over quotient rows',
        'primary': 'paired five-class and total complete timely CQF delivery; class losses separately reported',
        'rho': None, 'delta': None, 'epsilon': None, 'formal_PASS': False,
        'promotion': 'at most E2 consideration if positive total paired effect with no class deterioration in this one diagnostic; not statistical or SLA certification',
        'on_any_failure': 'stop whole package; incomplete is not a business negative; no retry/repair/rerun/extension',
        'NOMA': False, 'VQ': False, 'P2': False,
        'input_sha256': sources,
    }
    atomic(OUT / 'protocol.json', protocol)
    atomic(OUT / 'launch.json', {'protocol_sha256': sha(OUT / 'protocol.json'),
        'registration_seconds': time.perf_counter() - started, 'input_count': len(sources),
        'old_scientific_bindings_preserved': 175, 'executions_started': 0})
    print(json.dumps({'state': 'FROZEN_NOT_STARTED', 'protocol_sha256': sha(OUT / 'protocol.json')}), flush=True)


def verify():
    launch = read(OUT / 'launch.json')
    if sha(OUT / 'protocol.json') != launch['protocol_sha256']:
        raise RuntimeError('protocol changed')
    protocol = read(OUT / 'protocol.json')
    if OUT == RECOVERY_OUT:
        if sha(__file__) != launch['repaired_driver_sha256']:
            raise RuntimeError('registered recovery driver changed')
        if sha(OUT / 'driver.before.py') != protocol['input_sha256'][DRIVER_RELATIVE]:
            raise RuntimeError('original driver snapshot not equal to frozen input')
        for name, digest in launch['original_evidence_sha256'].items():
            if sha(ORIGINAL_OUT / name) != digest:
                raise RuntimeError(('original failure evidence changed', name))
    for name, digest in protocol['input_sha256'].items():
        if OUT == RECOVERY_OUT and name == DRIVER_RELATIVE:
            continue  # Original bytes verified above, repaired bytes bound separately.
        if sha(ROOT / name) != digest:
            raise RuntimeError(('input changed', name))
    return protocol


def register_recovery():
    """One explicitly authorized engineering recovery; no scientific reset."""
    started = PROCESS_ENTER
    protocol = read(RECOVERY_OUT / 'protocol.json')
    original_launch = read(ORIGINAL_OUT / 'launch.json')
    original_result = read(ORIGINAL_OUT / 'results.json')
    if (RECOVERY_OUT / 'launch.json').exists() or (RECOVERY_OUT / 'started.json').exists():
        raise FileExistsError('the single engineering recovery was already registered')
    if sha(RECOVERY_OUT / 'protocol.json') != original_launch['protocol_sha256']:
        raise RuntimeError('recovery must preserve exact scientific protocol')
    if sha(RECOVERY_OUT / 'driver.before.py') != protocol['input_sha256'][DRIVER_RELATIVE]:
        raise RuntimeError('unqualified pre-repair driver snapshot')
    if (original_result.get('exception_type') != 'AssertionError' or
            original_result.get('last_phase') != 'IMPORT_AND_TECHNICAL' or
            original_result.get('completed_episodes') != 0 or
            original_result.get('optimizer_updates') != 0):
        raise RuntimeError('this recovery is only for the registered pre-trajectory initialization error')
    inherited = original_result['total_charged_wall_seconds']
    if not 0 <= inherited < protocol['budget']['total_wall_seconds']:
        raise RuntimeError('original budget exhausted or invalid')
    for name, digest in protocol['input_sha256'].items():
        if name != DRIVER_RELATIVE and sha(ROOT / name) != digest:
            raise RuntimeError(('non-driver input changed', name))
    evidence = {path.name: sha(path) for path in ORIGINAL_OUT.iterdir() if path.is_file()}
    launch = {
        'id': 'KJ1_RL_ONLY_E1_ENGINEERING_RECOVERY_1',
        'human_authorization': '依据goals.md修复配置加载引用遗漏，保留原失败凭证，明确登记一次工程恢复并继承已用成本，在累计≤1800秒内继续原RL-only E1包；只修新驱动，不改旧科研源码；原业务、期限、预算及旧停止保持，无NOMA/P2/VQ/扫描调参，未知不填',
        'protocol_sha256': original_launch['protocol_sha256'],
        'original_evidence_sha256': evidence,
        'original_driver_sha256': sha(RECOVERY_OUT / 'driver.before.py'),
        'repaired_driver_sha256': sha(__file__),
        'inherited_charged_seconds': inherited,
        'registration_seconds': time.perf_counter() - started,
        'recovery_attempts': 1,
        'scope': 'rebind the same verified profile loader for runtime and captured public-model alias; recovery output/accounting only',
        'original_failed_stop_exception': 'explicit latest user authorization permits this one engineering recovery; subsequent failure/budget/scope still stops',
        'scientific_protocol_modified': False,
        'scientific_parameters_or_methods_modified': False,
        'new_scientific_episodes_added': 0,
    }
    atomic(RECOVERY_OUT / 'launch.json', launch)
    print(json.dumps({'state': 'ONE_ENGINEERING_RECOVERY_REGISTERED',
        'inherited_charged_seconds': inherited,
        'registration_seconds': launch['registration_seconds'],
        'repaired_driver_sha256': launch['repaired_driver_sha256']}, ensure_ascii=False), flush=True)


def worker(deadline):
    """All numerical validation and scientific work are inside this deadline."""
    protocol = verify()
    cap = protocol['budget']
    peak = 0
    phase = 'IMPORT_AND_TECHNICAL'
    episodes = []
    updates = []
    last_heartbeat = -math.inf
    current_runner = None
    learner = None

    def guard():
        nonlocal peak, last_heartbeat
        now = time.perf_counter()
        if now >= deadline:
            raise PackageStop('TOTAL_PACKAGE_WALL_LIMIT')
        memory = rss()
        peak = max(peak, memory)
        if memory > cap['aggregate_process_RSS_bytes']:
            raise PackageStop('PROCESS_RSS_LIMIT')
        if now - last_heartbeat >= 1:
            atomic(OUT / 'progress.json', {'phase': phase, 'worker_pid': os.getpid(),
                'remaining_seconds': max(0, deadline-now), 'completed_episodes': len(episodes),
                'current_tick': getattr(getattr(current_runner, 'runtime', None), 'tick', None),
                'optimizer_updates': getattr(learner, 'updates', 0), 'peak_worker_RSS_bytes': peak})
            last_heartbeat = now

    try:
        guard()
        from r20_6g_tsn.research import standard_nr_kj1_runtime_v1 as R
        from r20_6g_tsn.research import standard_nr_kj1_common_runner_v1 as C
        from r20_6g_tsn.research import standard_nr_kj1_development_tape_v1 as D
        from r20_6g_tsn.research import standard_nr_kj1_causal_adapter_v1 as A
        from r20_6g_tsn.research import standard_nr_kj1_public_model_v1 as M
        # Only the historical goals binding is superseded. Parent/profile bytes
        # and all old scientific sources are verified, current goals bound anew.
        profile = read(R.PROFILE)
        if sha(R.PARENT) != profile['bindings']['parent_design_sha256']:
            raise RuntimeError('parent profile mismatch')
        verified_profile_loader = lambda: json.loads(json.dumps(profile))
        R.load_profile = verified_profile_loader
        M.load_profile = verified_profile_loader  # Its from-import captured the old callable.

        class Runner:
            evaluate = C.CommonRunner.evaluate
            inject_sources = C.CommonRunner.inject_sources

            def __init__(self):
                self.runtime = R.Kj1Runtime(mode='IDEAL_STRUCTURE')
                self.public = A.CausalAdapter(charged_end_tick=C.CHARGED_END, guard=guard)
                self._source_rows = {}
                self.costs = C.Counter()
                self.cursor = 0

            def run(self, rows, policy=None, training=False):
                self.inject_sources(rows, guard)
                selections = grants = 0
                for tick in C.control_ticks():
                    guard()
                    self.runtime.advance(tick)
                    records = self.runtime._public  # public append-only tape, strict cutoff in adapter
                    additions = []
                    while self.cursor < len(records) and records[self.cursor][0] < tick:
                        additions.append(records[self.cursor]); self.cursor += 1
                    self.public.observe(tick, additions)
                    while True:
                        guard()
                        actions = self.public.menu()
                        if not actions:
                            raise RuntimeError('empty legal menu')
                        selections += 1
                        if selections > cap['max_select_calls_per_episode']:
                            raise PackageStop('SELECT_CALL_CAP')
                        if policy is None:
                            action = self.public.rule_select(actions)
                        else:
                            index, _, _ = policy.select(self.public.features(actions),
                                deterministic=not training, record=training)
                            action = actions[index]
                        if action not in actions:
                            raise RuntimeError('selected action outside full common menu')
                        if action.kind in ('advance', 'wait', 'idle', 'close'):
                            break
                        self.runtime.commit_action(action)
                        self.public.commit(action)
                        grants += 1
                        if grants > cap['max_grants_per_episode']:
                            raise PackageStop('DG_GRANT_CAP')
                self.runtime.advance(C.CHARGED_END)
                records = self.runtime._public
                final_records = []
                while self.cursor < len(records) and records[self.cursor][0] < C.CHARGED_END:
                    final_records.append(records[self.cursor]); self.cursor += 1
                self.public.observe(C.CHARGED_END, final_records)
                self.costs.update(select_close_calls=selections, DG_commits=grants)
                answer = self.evaluate(guard)
                if {c: x['generated'] for c, x in answer['classes'].items()} != COUNTS:
                    raise RuntimeError('full denominator mismatch')
                return answer

        def materialize(role):
            """Private role-bound wrapper, original source law and rounding unchanged."""
            namespace = protocol['namespaces'][role]
            folder = OUT / 'data' / role.replace('/', '_')
            folder.mkdir(parents=True, exist_ok=False)
            rows = []
            for ue in range(10000):
                if ue % 256 == 0:
                    guard()
                word = int.from_bytes(hashlib.sha256((namespace+'/'+str(ue)).encode()).digest()[:8], 'big')
                u = word / 2**64
                if u == 1:
                    u = math.nextafter(1., 0.)
                epoch, _ = D._inverse_uniform(u, *D._law())
                rows.append(D._row(ue, 'E2', epoch, f'E2:{ue:05d}'))
            for cls, (ue, period, offset) in D.PERIODIC.items():
                for n, epoch in enumerate(range(offset, 1000, period)):
                    rows.append(D._row(ue, cls, epoch, f'{cls}:{n:04d}'))
            rows = tuple(sorted(rows, key=D._order))
            if C.Counter(row['class_id'] for row in rows) != C.Counter(COUNTS):
                raise RuntimeError('source counts changed')
            raw = b''.join(D._canonical(row)+b'\n' for row in rows)
            (folder / 'private_tape.jsonl').write_bytes(raw)
            atomic(folder / 'manifest.json', {'namespace': namespace, 'sha256': hashlib.sha256(raw).hexdigest(),
                'class_counts': COUNTS, 'total': len(rows), 'law_sha256': hashlib.sha256(D._canonical([p.hex() for p in D._law()[0]])).hexdigest(),
                'private_not_actor_input': True})
            return rows

        # Complete menu/causality checks; no business trajectory or optimizer.
        technical = A.technical_cases(guard=guard)
        technical['runtime_and_reference_share_verified_profile_loader'] = R.load_profile is M.load_profile
        from r20_6g_tsn.research.standard_nr_kj1_shared_preflight_v1 import public_cost_root
        from r20_6g_tsn.research import standard_nr_kj1_public_model_v1 as M
        tick, records, history = public_cost_root()
        check_adapter = A.CausalAdapter(guard=guard)
        check_adapter.observe(tick, records, history)
        actual_menu = check_adapter.menu()
        expected_menu = M.Kj1PublicModel().actions(M.snapshot_from_public(tick, records, history), tick+2*C.MS)
        if set(actual_menu) != set(expected_menu):
            raise RuntimeError('canonical_root_complete_menu_not_equal_to_frozen_menu')
        technical['root_complete_action_set_equal_to_frozen_menu'] = True
        technical['runtime_bearer_cqf_cases'] = R.technical_cases()
        guard()
        atomic(OUT / 'technical.json', technical)

        def episode(name, rows, policy=None, training=False):
            nonlocal phase, current_runner
            phase = name
            started = time.perf_counter()
            current_runner = Runner()
            result = current_runner.run(rows, policy, training)
            record = {'name': name, 'complete': True, 'elapsed_seconds': time.perf_counter()-started,
                      'evaluation': result}
            atomic(OUT / (name+'.json'), record)
            episodes.append(record)
            current_runner = None
            return record

        phase = 'DATA_COST'
        cost_rows = materialize('COST/0')
        cost = episode('COST_RULE', cost_rows)
        needed = 8 * cost['elapsed_seconds'] + 120
        remaining = deadline-time.perf_counter()
        decision = {'cost_gate_passed': remaining >= needed, 'measured_episode_seconds': cost['elapsed_seconds'],
                    'remaining_seconds': remaining, 'required_seconds': needed, 'formula_frozen': True}
        atomic(OUT / 'cost_gate.json', decision)
        if not decision['cost_gate_passed']:
            raise PackageStop('FULL_EPISODE_COST_GATE_NOT_PASSED__NO_TRAINING')
        phase = 'LEARNER_INITIALIZATION'
        from r20_6g_tsn.research.standard_nr_kj1_rl_learner_v1 import CandidatePPO, replay_roundtrip_case
        atomic(OUT / 'replay_roundtrip.json', replay_roundtrip_case())
        learner = CandidatePPO(protocol['learning'], seed=cap['seed'],
            feature_names=A.FEATURE_NAMES, max_buffer_bytes=cap['replay_bytes'], guard=guard)
        initial_digest = learner.parameter_digest()
        guard()
        for index in range(cap['training_episodes']):
            rows = materialize(f'TRAIN/{index}')
            result = episode(f'TRAIN_{index}', rows, learner, True)
            learner.finish_episode(result['evaluation']['timely']/11500, complete=True)
            phase = f'UPDATE_{index}'
            log = learner.update(guard=guard)
            atomic(OUT / f'UPDATE_{index}.json', log)
            updates.append({'episode': index, 'minibatches': len(log)})
            guard()
        learner.freeze()
        final_digest = learner.parameter_digest()
        checkpoint_hash = learner.save(OUT / 'final.pt', bindings={'protocol_sha256': sha(OUT / 'protocol.json')})
        phase = 'DATA_EVAL'
        evaluation_rows = materialize('EVAL/0')
        rule = episode('EVAL_RULE', evaluation_rows)
        learned = episode('EVAL_FINAL_RL', evaluation_rows, learner)
        if learner.parameter_digest() != final_digest:
            raise RuntimeError('evaluation changed policy')
        deltas = {c: learned['evaluation']['classes'][c]['timely']-rule['evaluation']['classes'][c]['timely'] for c in COUNTS}
        signal = sum(deltas.values()) > 0 and all(value >= 0 for value in deltas.values())
        result = {'status': 'COMPLETE_BOUNDED_RL_ONLY_DIAGNOSTIC', 'complete': True,
            'paired_timely_count_delta': deltas, 'total_timely_count_delta': sum(deltas.values()),
            'limited_E2_consideration_signal': signal, 'formal_PASS': False,
            'parameter_changed': initial_digest != final_digest, 'checkpoint_sha256': checkpoint_hash}
    except BaseException as error:
        result = {'status': 'INCOMPLETE_STOPPED', 'complete': False,
            'reason': str(error), 'exception_type': type(error).__name__, 'traceback': traceback.format_exc(),
            'incomplete_business_metrics': None, 'formal_PASS': False}
    result.update({'last_phase': phase, 'episodes': episodes, 'completed_episodes': len(episodes),
        'training_episode_updates': updates, 'optimizer_updates': getattr(learner, 'updates', 0),
        'planned_denominators': COUNTS, 'peak_worker_RSS_bytes': peak,
        'no_incomplete_prefix_as_business_result': True, 'NOMA': False, 'VQ': False, 'P2': False})
    atomic(OUT / 'worker_result.json', result)
    print(json.dumps({k: result[k] for k in ('status', 'complete', 'last_phase', 'completed_episodes', 'optimizer_updates')}, ensure_ascii=False), flush=True)


def coordinate():
    start = PROCESS_ENTER
    launch = read(OUT / 'launch.json')
    with (OUT / 'started.json').open('x', encoding='utf-8') as stream:
        json.dump({'pid': os.getpid(), 'attempt': 1, 'started_wall_unix': time.time()}, stream)
    protocol = verify()
    cap = protocol['budget']
    inherited = launch.get('inherited_charged_seconds', 0.)
    hard_deadline = start + cap['total_wall_seconds'] - inherited - launch['registration_seconds']
    # Reserve final atomic bookkeeping inside the same 1800s total ceiling.
    worker_deadline = hard_deadline - 1
    environment = dict(os.environ, PYTHONUTF8='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
    aggregate_peak = 0
    stop = None
    with (OUT / 'stdout.log').open('xb') as stdout, (OUT / 'stderr.log').open('xb') as stderr:
        worker_mode = 'recovery-worker' if OUT == RECOVERY_OUT else 'worker'
        child = subprocess.Popen([sys.executable, '-m', MODULE, worker_mode, repr(worker_deadline)],
                                 cwd=ROOT, env=environment, stdout=stdout, stderr=stderr)
        try:
            while child.poll() is None:
                if time.perf_counter() >= worker_deadline:
                    stop = 'EXTERNAL_TOTAL_WALL_HARD_STOP'; child.kill(); break
                try:
                    memory = rss() + rss(child.pid)
                except OSError:
                    if child.poll() is not None:
                        break
                    raise
                aggregate_peak = max(aggregate_peak, memory)
                if memory > cap['aggregate_process_RSS_bytes']:
                    stop = 'EXTERNAL_AGGREGATE_PROCESS_RSS_HARD_STOP'; child.kill(); break
                time.sleep(.1)
        finally:
            if child.poll() is None:
                child.kill()
            child.wait(timeout=.5)
    result = read(OUT / 'worker_result.json') if (OUT / 'worker_result.json').exists() else {
        'status': 'INCOMPLETE_STOPPED', 'complete': False, 'reason': stop or 'WORKER_EXIT_WITHOUT_ATOMIC_RESULT',
        'worker_exit_code': child.returncode, 'planned_denominators': COUNTS, 'incomplete_business_metrics': None}
    if stop:
        result.update(status='INCOMPLETE_STOPPED', complete=False, external_stop=stop)
    result.update(total_charged_wall_seconds=inherited+time.perf_counter()-start+launch['registration_seconds'],
                  inherited_charged_seconds=inherited,
                  aggregate_process_RSS_peak_bytes=aggregate_peak, protocol_sha256=sha(OUT / 'protocol.json'))
    atomic(OUT / 'results.json', result)
    print(json.dumps({k: result.get(k) for k in ('status', 'complete', 'reason', 'last_phase', 'completed_episodes', 'optimizer_updates', 'total_charged_wall_seconds')}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    mode = sys.argv[1]
    if mode in ('recovery-run', 'recovery-worker'):
        OUT = RECOVERY_OUT
    if mode == 'freeze':
        freeze()
    elif mode == 'recovery-register':
        register_recovery()
    elif mode == 'recovery-run':
        coordinate()
    elif mode == 'recovery-worker':
        worker(float(sys.argv[2]))
    elif mode == 'run':
        coordinate()
    elif mode == 'worker':
        worker(float(sys.argv[2]))
    else:
        raise ValueError('unknown mode')
