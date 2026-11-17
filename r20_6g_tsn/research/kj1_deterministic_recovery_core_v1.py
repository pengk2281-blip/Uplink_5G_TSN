"""Exact action replay and complete, private checkpoint transport.

No policy change, training, source generation or implicit resume authorization.
The only pickle adaptation replaces the SR audit lambda by the same named
deque factory and rebinds process-local guards. All other state is retained.
"""
from collections import Counter, defaultdict, deque
import contextlib
import dataclasses
import gzip
import hashlib
import io
import json
import os
import pickle
import time
from pathlib import Path

from r20_6g_tsn.research import standard_nr_kj1_causal_adapter_v1 as A
from r20_6g_tsn.research import standard_nr_kj1_common_runner_v1 as C
from r20_6g_tsn.research import standard_nr_kj1_empty_menu_shortcut_v1 as H
from r20_6g_tsn.research import standard_nr_kj1_fine_dg_v1 as F
from r20_6g_tsn.research import standard_nr_kj1_runtime_v1 as R
from r20_6g_tsn.research import standard_nr_kj1_public_model_v1 as M
from r20_6g_tsn.research import standard_nr_kj1_sr_successor_v1 as S
from r20_6g_tsn.research.kj1_durable_meter_v1 import atomic, read, sha


def require(value, reason):
    if not value:
        raise ValueError(reason)


def bind_profile():
    profile = read(R.PROFILE)
    require(sha(R.PARENT) == profile['bindings']['parent_design_sha256'], 'parent profile binding')
    # Same explicitly verified path-rename compatibility as the predecessor.
    R.load_profile = M.load_profile = lambda: json.loads(json.dumps(profile))


class Runner:
    inject_sources = C.CommonRunner.inject_sources
    evaluate = C.CommonRunner.evaluate

    def __init__(self, guard):
        self.runtime = F.FineRuntime(mode='IDEAL_STRUCTURE')
        self.public = H.FactorizedAdapter()
        self._source_rows = {}
        self.cursor = 0
        self.costs, self.timings = Counter(), Counter()
        self.stable = True
        self._critical = 0
        self.bind(guard)

    def bind(self, guard):
        self.guard = guard
        self.public.guard = self.check
        require(all(local.owner is self.runtime for local in self.runtime._ues.values()), 'UE owner identity')
        return self

    def check(self):
        if not self._critical and self.guard is not None:
            self.guard()

    @contextlib.contextmanager
    def transition(self):
        self.check()
        self.stable = False
        self._critical += 1
        try:
            yield
        except BaseException:
            raise  # Never label a half-commit / half-observe as resumable.
        else:
            self.stable = True
        finally:
            self._critical -= 1

    def timed(self, name, fn, *args):
        start = time.perf_counter()
        try:
            return fn(*args)
        finally:
            self.timings[name] += time.perf_counter() - start

    def advance(self, point):
        with self.transition():
            self.timed('environment_events', self.runtime.advance, point)
            records = []
            while self.cursor < len(self.runtime._public) and self.runtime._public[self.cursor][0] < point:
                records.append(self.runtime._public[self.cursor])
                self.cursor += 1
            self.timed('public_observation', self.public.observe, point, records)

    def check_action(self, action, *, common=True):
        require(action in self.public.menu(), 'recorded action outside full physical menu')
        if common:
            _, options = H.maintenance_options(self.public)
            require(not options or action in options, 'recorded action bypasses common maintenance')

    def commit(self, action):
        self.check_action(action, common=False)
        with self.transition():
            self.timed('environment_commit', self.runtime.commit_action, action)
            self.timed('public_commit', self.public.commit, action)


def audit_factory():
    return deque(maxlen=32)


def blank(cls):
    return cls.__new__(cls)


class CompletePickler(pickle.Pickler):
    def reducer_override(self, obj):
        if isinstance(obj, (Runner, A.CausalAdapter, S.SrRuntime)):
            state = dict(obj.__dict__)
            if isinstance(obj, (Runner, A.CausalAdapter)):
                state['guard'] = None
            if isinstance(obj, S.SrRuntime):
                state['_sr_audit'] = defaultdict(audit_factory, state['_sr_audit'])
            return blank, (type(obj),), state
        return NotImplemented


def clone(value):
    stream = io.BytesIO()
    CompletePickler(stream, protocol=5).dump(value)
    return pickle.loads(stream.getvalue())


def state_hash(value):
    """Structural content digest; mapping key types and sequence order retained.

    The sole omitted cycle is the UE's owner pointer, checked separately by
    Runner.bind. No private timers, event ordering, costs or queue fields drop.
    """
    digest = hashlib.sha256()
    stack = set()

    def token(x):
        b = x.encode('utf-8')
        digest.update(str(len(b)).encode() + b':' + b)

    def visit(v):
        token(type(v).__module__ + '.' + type(v).__qualname__)
        if v is None or type(v) in (str, int, float, bool, bytes):
            token(repr(v)); return
        require(id(v) not in stack, 'unexpected cycle in semantic state')
        stack.add(id(v))
        try:
            if isinstance(v, dict):
                for key in sorted(v, key=lambda k: (type(k).__name__, repr(k))):
                    visit(key); visit(v[key])
            elif isinstance(v, (tuple, list, deque)):
                if isinstance(v, deque): visit(v.maxlen)
                for item in v: visit(item)
            elif isinstance(v, (set, frozenset)):
                for item in sorted(v, key=lambda k: (type(k).__name__, repr(k))): visit(item)
            elif dataclasses.is_dataclass(v):
                for field in dataclasses.fields(v):
                    token(field.name); visit(getattr(v, field.name))
            elif hasattr(v, '__dict__'):
                state = dict(v.__dict__)
                if isinstance(v, S.SrBearer): state.pop('owner')
                visit(state)
            else:
                raise TypeError('unregistered semantic state type: ' + str(type(v)))
        finally:
            stack.remove(id(v))
        token('END')

    visit(value)
    return digest.hexdigest()


PUBLIC_CORE = ('_geometry', '_groups', '_untouched', '_states', '_grants', '_entries',
    '_tb_origins', '_by_ue', '_by_pid', '_active', '_acknowledged', '_completed_protocols',
    '_pending_records', '_sequence', '_shadow_load', 'shadow_audit', 'tick', 'used',
    '_cleanup_SR', '_cleanup_new', '_cleanup_known', '_cleanup_watermark',
    'cleanup_counts', 'cleanup_audit', '_source_cdf', '_inc_versions')


def signatures(runner):
    require(runner.stable and runner._critical == 0, 'unstable transition')
    require(all(v.owner is runner.runtime for v in runner.runtime._ues.values()), 'owner cycle changed')
    return dict(private=state_hash(runner.runtime),
        public=state_hash({key: getattr(runner.public, key) for key in PUBLIC_CORE}),
        sources=state_hash(runner._source_rows), cursor=runner.cursor,
        tick=runner.runtime.tick, used=runner.public.used)


def action_row(runner, action):
    return dict(tick=runner.runtime.tick, used=runner.public.used, kind=action.kind,
        ue_ids=list(action.ue_ids), action_id=action.action_id, action_payload=dict(action.payload))


def decode(row):
    return A.Action(row['action_id'], row['kind'], tuple(row['ue_ids']), tuple(row['action_payload'].items()))


def replay(runner, rows, loop, guard, *, on_row=None):
    ticks = tuple(C.control_ticks())
    for row in rows:
        guard()
        if not loop['open']:
            require(loop['control_index'] < len(ticks), 'extra recorded control')
            point = ticks[loop['control_index']]
            require(row['tick'] == point, 'missing/reordered control occasion')
            runner.advance(point)
            loop['open'] = True
        require(row['tick'] == runner.runtime.tick and row['used'] == runner.public.used, 'tick/DCI journal mismatch')
        action = decode(row)
        runner.check_action(action)
        if action.kind == 'advance':
            loop['open'] = False
            loop['control_index'] += 1
        else:
            runner.commit(action)
            loop['grants'] += 1
        loop['journal_rows'] += 1
        if on_row is not None: on_row(runner, loop)
    return loop


def save_checkpoint(folder, name, bundle, binding, accounting):
    folder = Path(folder)
    runner = bundle['runner']
    require(runner.stable and not runner._critical, 'cannot checkpoint partial transition')
    require(runner.public.tick == runner.runtime.tick, 'checkpoint public clock mismatch')
    path = folder/(name+'.pkl.gz')
    temporary = folder/(name+'.pkl.gz.tmp')
    bundle = dict(bundle, format='KJ1_COMPLETE_RECONSTRUCTED_ENVIRONMENT_V1',
        binding=binding, accounting=accounting, private_not_actor_input=True)
    with temporary.open('wb') as raw:
        with gzip.GzipFile(fileobj=raw, mode='wb', compresslevel=1, mtime=0) as compressed:
            CompletePickler(compressed, protocol=5).dump(bundle)
        raw.flush(); os.fsync(raw.fileno())
    os.replace(temporary, path)
    receipt = dict(file=path.name, sha256=sha(path), bytes=path.stat().st_size,
        binding=binding, loop=bundle['loop'], tick=runner.runtime.tick, used=runner.public.used,
        accounting=accounting, completed_commit_boundary=True, private_not_actor_input=True,
        automatic_resume_authorized=False)
    atomic(folder/(name+'.json'), receipt)
    atomic(folder/'latest_checkpoint.json', receipt)
    return receipt


def load_checkpoint(folder, receipt, binding, guard):
    folder = Path(folder)
    require(receipt['binding'] == binding and receipt['completed_commit_boundary'], 'checkpoint contract mismatch')
    path = folder/receipt['file']
    require(path.resolve().parent == folder.resolve(), 'checkpoint escaped output')
    require(sha(path) == receipt['sha256'], 'checkpoint content hash mismatch')
    with gzip.open(path, 'rb') as source:
        value = pickle.load(source)  # Own hash-bound local artifact only.
    require(value['format'] == 'KJ1_COMPLETE_RECONSTRUCTED_ENVIRONMENT_V1' and value['binding'] == binding,
            'checkpoint payload identity')
    require(value['loop'] == receipt['loop'], 'checkpoint loop mismatch')
    runner = value['runner'].bind(guard)
    require(runner.stable and not runner._critical, 'unstable checkpoint')
    require((runner.runtime.tick, runner.public.used) == (receipt['tick'], receipt['used']), 'checkpoint clock/DCI mismatch')
    return value
