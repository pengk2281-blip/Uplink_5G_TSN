"""Causal TB/fragment/reassembly and EDF-CQF event kernel; no learner."""
from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations, permutations, product
from pathlib import Path
import hashlib
import heapq
import json
import math
import time

ROOT = Path(__file__).resolve().parents[2]
SPEC = json.loads((ROOT/'configs/thesis_message_service_v1.json').read_text(encoding='utf-8'))
C, R, W = SPEC['clock'], SPEC['radio'], SPEC['wire']
MS, T, H = C['ticks_per_ms'], W['cycle'], C['generation_horizon']
ART = ROOT/'artifacts/thesis_message_service_v1'


def quantile(*keys):
    raw = hashlib.sha256(repr(('message-service-v1', keys)).encode()).digest()
    return ((int.from_bytes(raw[:8], 'big') >> 11)+.5)/(2**53)


def window(index):
    start, end = C['windows'][index % 2]
    return start+index//2*MS, end+index//2*MS


def decision(index):
    return window(index)[0]-C['prepare']


@dataclass(frozen=True, order=True)
class Message:
    mid: str
    flow: str
    ue: str
    generation: int
    deadline: int
    size: int


@dataclass(frozen=True, order=True)
class Part:
    mid: str
    offset: int
    size: int


@dataclass(frozen=True, order=True)
class Command:
    ue: str
    tbid: str
    parts: tuple


@dataclass(frozen=True)
class TB:
    tbid: str
    ue: str
    parts: tuple
    ends: tuple
    outcomes: tuple


@dataclass(frozen=True)
class Report:
    mid: str
    release: int
    timely: bool
    completion: object


@dataclass(frozen=True)
class Observation:
    tick: int
    index: int
    messages: tuple
    tbs: tuple
    reports: tuple


class Budget:
    """Persistent charge across failed runs; no reset/resume with fresh credit."""
    def __init__(self):
        self.path = ART/'budget.json'
        self.data = json.loads(self.path.read_text(encoding='utf-8'))
        self.started = time.perf_counter()
        self.base_seconds = self.data['compute_seconds']
        self.data['run_count'] += 1
        self.records = []

    def check(self):
        if self.base_seconds+time.perf_counter()-self.started >= SPEC['technical']['compute_seconds_cap']:
            raise RuntimeError('technical compute time cap')

    def save(self):
        self.data['compute_seconds'] = self.base_seconds+time.perf_counter()-self.started
        self.path.write_text(json.dumps(self.data, indent=2), encoding='utf-8')

    def start(self, name):
        self.check()
        if self.data['starts'] >= SPEC['technical']['start_cap']:
            raise RuntimeError('technical starts cap')
        self.data['starts'] += 1
        record = {'start': self.data['starts'], 'name': name, 'status': 'running'}
        self.records.append(record)
        self.save()
        return record

    def close(self, record, error=None):
        key = 'failed' if error else 'completed'
        self.data[key] += 1
        record.update(status=key, error=error)
        with (ART/'starts.jsonl').open('a', encoding='utf-8') as out:
            out.write(json.dumps(record, ensure_ascii=False)+'\n')
        self.save()

    def node(self, kind, n=1):
        self.check()
        key, cap = (('projection_branches', 'projection_branch_cap') if kind == 'projection'
                    else ('model_transitions', 'model_transition_cap'))
        if self.data[key]+n > SPEC['technical'][cap]:
            raise RuntimeError(cap)
        self.data[key] += n


BUDGET = None


def charge(kind, n=1):
    if BUDGET is not None:
        BUDGET.node(kind, n)


def flow_ids():
    return tuple(f'g{g}/{kind}' for g in range(2) for kind in ('A0','A1','B0','B1','E1'))


def periodic_messages():
    out = []
    for g in range(2):
        for kind, period, phase in SPEC['business']['periodic']:
            for i, tick in enumerate(range(phase, H, period)):
                flow = f'g{g}/{kind}'
                out.append(Message(f'{flow}:{i:04d}', flow, flow, tick, tick+MS, 20))
    return tuple(sorted(out, key=lambda m: (m.generation, m.mid)))


def fixture():
    out = list(periodic_messages())
    for g, times in enumerate(SPEC['technical']['fixture_event_ms']):
        for i, (tick_ms, size) in enumerate(zip(times, (100,150,200))):
            flow = f'g{g}/E1'
            tick = round(tick_ms*MS)
            out.append(Message(f'{flow}:tech{i}', flow, f'g{g}/A1', tick, tick+6*MS, size))
    return tuple(sorted(out, key=lambda m: (m.generation, m.mid)))


def event_interval(u):
    if not 0 < u < 1:
        raise ValueError('renewal quantile must be in (0,1)')
    return 10*MS+math.ceil(-math.log1p(-u)*10*MS)


def input_messages(namespace, seed):
    """Future runner interface; technical verification does not open these sets."""
    if namespace not in ('train','development','confirmation'):
        raise ValueError('explicit isolated namespace required')
    out = list(periodic_messages())
    for g in range(2):
        tick, i = 0,0
        while True:
            tick += event_interval(quantile('input',namespace,seed,g,i,'interval'))
            if tick >= H:
                break
            size = (100,150,200)[min(2,int(3*quantile('input',namespace,seed,g,i,'size')))]
            flow = f'g{g}/E1'
            out.append(Message(f'{flow}:{i:04d}',flow,f'g{g}/A1',tick,tick+6*MS,size))
            i += 1
    return tuple(sorted(out,key=lambda m:(m.generation,m.mid)))


@lru_cache(maxsize=128)
def knowledge(obs):
    """Only released ACKs, own immutable allocations and visible source records."""
    if any(m.generation > obs.tick for m in obs.messages):
        raise ValueError('future source message')
    if any(r.release > obs.tick for r in obs.reports):
        raise ValueError('unreleased report')
    allocated = {m.mid: set() for m in obs.messages}
    confirmed = {m.mid: set() for m in obs.messages}
    decoded_at, fatal = {}, set()
    for tb in obs.tbs:
        if len(tb.ends) != len(tb.outcomes) or len(tb.ends) > 2:
            raise ValueError('TB attempt ledger')
        for p in tb.parts:
            if p.mid not in allocated:
                raise ValueError('unknown TB constituent')
            allocated[p.mid].update(range(p.offset, p.offset+p.size))
        for i, (end, success) in enumerate(zip(tb.ends, tb.outcomes)):
            if end+C['decode']+C['feedback'] > obs.tick:
                if success is not None:
                    raise ValueError('unreleased decode outcome')
                continue
            if success:
                for p in tb.parts:
                    confirmed[p.mid].update(range(p.offset,p.offset+p.size))
                    # Disjoint immutable allocations; a released successful TB
                    # is never retried. Only the last needed decode is needed.
                    decoded_at[p.mid] = max(decoded_at.get(p.mid,0),end+C['decode'])
            elif success is False and i == 1:
                fatal.update(p.mid for p in tb.parts)
    live = {m.mid for m in obs.messages if m.deadline > obs.tick and m.mid not in fatal
            and len(confirmed[m.mid]) < m.size}
    return allocated, confirmed, decoded_at, frozenset(fatal), frozenset(live)


def pack(messages, allocated):
    left, parts = R['capacity_bytes'], []
    for m in messages:
        missing = [b for b in range(m.size) if b not in allocated[m.mid]]
        if not missing or left <= R['fragment_header_bytes']:
            continue
        start = missing[0]
        n = min(len(missing), left-R['fragment_header_bytes'])
        if missing[:n] != list(range(start, start+n)):
            raise ValueError('noncontiguous unallocated prefix')
        parts.append(Part(m.mid, start, n))
        left -= R['fragment_header_bytes']+n
    return tuple(parts)


def tb_id(parts):
    return 'TB/'+hashlib.sha256(repr(parts).encode()).hexdigest()[:24]


@lru_cache(maxsize=128)
def legal_actions(obs):
    allocated, confirmed, _, fatal, live = knowledge(obs)
    by_ue = {}
    lookup = {m.mid: m for m in obs.messages}
    for ue in sorted({m.ue for m in obs.messages}):
        options = set()
        outstanding = [tb for tb in obs.tbs if tb.ue == ue and not any(x is True for x in tb.outcomes)
                       and len(tb.ends) < 2 and any(p.mid in live for p in tb.parts)]
        for tb in outstanding:
            if tb.outcomes and tb.outcomes[-1] is False:
                options.add(Command(ue, tb.tbid, tb.parts))
        fresh = [m for m in obs.messages if m.ue == ue and m.mid in live and len(allocated[m.mid]) < m.size]
        if len(fresh) > 2:
            raise ValueError('declared per-UE active-message bound exceeded')
        if len(outstanding) < R['TB_process_slots_per_UE']:
            for order in permutations(fresh):
                parts = pack(order, allocated)
                if parts:
                    options.add(Command(ue, tb_id(parts), parts))
        if options:
            by_ue[ue] = tuple(sorted(options))
    actions = []
    for n in range(min(R['lanes'], len(by_ue))+1):
        for ues in combinations(sorted(by_ue), n):
            for chosen in product(*(by_ue[u] for u in ues)):
                actions.append(chosen)
                if len(actions) > R['action_cap']:
                    raise RuntimeError('action cap; no truncation')
    return tuple(actions)


PRIORITY = {'deliver':0,'generate':1,'decode':2,'ack':3,'entry':4,'cqf':5,
            'report_due':6,'report':7,'decision':8,'tx':9}


class Environment:
    def __init__(self, messages, key='technical', forced=None):
        self.inputs = tuple(sorted(messages, key=lambda m: (m.generation, m.mid)))
        if len({m.mid for m in messages}) != len(messages):
            raise ValueError('duplicate message ID')
        if any(m.size < 1 or m.size > 200 or m.deadline <= m.generation for m in messages):
            raise ValueError('message contract')
        self.key, self.forced = key, forced or {}
        self.heap, self.seq, self.tick, self.index = [], 0, 0, -1
        self.visible, self.tbs, self.reports = {}, {}, []
        self.rx, self.rx_complete, self.completed, self.fatal = {}, {}, {}, set()
        self.stage, self.inflight, self.log, self.commands = [], {}, [], []
        self.report_ready, self.attempts, self.wasted_bytes = 0, 0, 0
        self.done, self.observation, self.gateway_drops = False, None, 0
        last = max((m.deadline for m in messages), default=0)
        for m in self.inputs:
            self.schedule(m.generation, 'generate', m)
            self.schedule(m.deadline+W['report_delay'], 'report_due', m.mid)
        for q in range(0, last+3*T, T):
            self.schedule(q, 'cqf', None)
        for i in range(2*(last//MS+2)):
            if decision(i) <= last:
                self.schedule(decision(i), 'decision', i)
        self._advance()

    def schedule(self, tick, kind, payload):
        heapq.heappush(self.heap, (tick, PRIORITY[kind], self.seq, kind, payload))
        self.seq += 1

    def observe(self):
        tbs = []
        for name, tb in sorted(self.tbs.items()):
            outcomes = tuple(x if end+C['decode']+C['feedback'] <= self.tick else None
                             for end, x in zip(tb['ends'], tb['outcomes']))
            tbs.append(TB(name, tb['ue'], tb['parts'], tuple(tb['ends']), outcomes))
        return Observation(self.tick, self.index, tuple(sorted(self.visible.values())), tuple(tbs), tuple(self.reports))

    def _advance(self):
        while self.heap:
            if BUDGET is not None:
                BUDGET.check()
            tick, _, _, kind, payload = heapq.heappop(self.heap)
            self.tick = tick
            if kind == 'decision':
                self.index = payload
                self.observation = self.observe()
                return self.observation
            self.log.append((tick, kind, getattr(payload, 'mid', payload) if kind in ('generate','entry') else payload))
            if kind == 'generate':
                self.visible[payload.mid] = payload
                self.rx[payload.mid] = set()
            elif kind == 'tx':
                command, index = payload
                start, end = window(index)
                tb = self.tbs[command.tbid]
                tb['ends'].append(end)
                tb['outcomes'].append(None)
                attempt = len(tb['ends'])
                if attempt > 2:
                    raise ValueError('third attempt')
                success = self.forced.get((index, command.ue), quantile('radio', self.key, index, command.ue) < .9)
                self.attempts += 1
                self.wasted_bytes += sum(p.size for p in command.parts
                                         if p.mid in self.fatal or self.visible[p.mid].deadline <= start)
                self.schedule(end+C['decode'], 'decode', (command.tbid, attempt, bool(success)))
                self.schedule(end+C['decode']+C['feedback'], 'ack', (command.tbid, attempt))
            elif kind == 'decode':
                name, attempt, success = payload
                tb = self.tbs[name]
                tb['outcomes'][attempt-1] = success
                if success:
                    for p in tb['parts']:
                        if p.mid in self.fatal:
                            continue
                        self.rx[p.mid].update(range(p.offset, p.offset+p.size))
                        m = self.visible[p.mid]
                        if len(self.rx[p.mid]) == m.size and p.mid not in self.rx_complete:
                            self.rx_complete[p.mid] = tick
                            self.schedule(tick+C['forward'], 'entry', m)
                elif attempt == 2:
                    self.fatal.update(p.mid for p in tb['parts'])
            elif kind == 'entry':
                group = [payload]
                while self.heap and self.heap[0][0] == tick and self.heap[0][3] == 'entry':
                    group.append(heapq.heappop(self.heap)[4])
                next_q = (tick//T+1)*T
                old_q = ((tick+T-1)//T)*T
                self.stage = [(arrival,m) for arrival,m in self.stage if old_q+T <= m.deadline]
                for m in sorted(group, key=lambda m: (m.deadline,m.generation,m.mid)):
                    if next_q+T > m.deadline:
                        continue
                    if len(self.stage) == W['staging_frames']:
                        self.gateway_drops += 1
                    else:
                        self.stage.append((tick,m))
            elif kind == 'cqf':
                self.stage = [(a,m) for a,m in self.stage if tick+T <= m.deadline]
                chosen, bits = [], 0
                for arrival,m in sorted(self.stage, key=lambda x:(x[1].deadline,x[1].generation,x[1].mid)):
                    b = (m.size+W['frame_overhead'])*8
                    if arrival < tick and len(chosen) < W['quota'] and bits+b <= W['cycle_bits']:
                        chosen.append(m.mid)
                        bits += b
                        self.inflight[m.mid] = tick+T
                        self.schedule(tick+T, 'deliver', m.mid)
                self.stage = [(a,m) for a,m in self.stage if m.mid not in chosen]
                self.log.append((tick,'gate',(tuple(chosen),bits,len(self.stage),len(self.inflight))))
                if len(self.inflight) > 2 or len(self.stage) > 8:
                    raise ValueError('CQF buffer bound')
            elif kind == 'deliver':
                self.inflight.pop(payload, None)
                if tick <= self.visible[payload].deadline:
                    if payload in self.completed:
                        raise ValueError('double message delivery')
                    self.completed[payload] = tick
            elif kind == 'report_due':
                self.report_ready = max(tick,self.report_ready)+W['report_ticks']
                self.schedule(self.report_ready,'report',Report(payload,self.report_ready,payload in self.completed,self.completed.get(payload)))
            elif kind == 'report':
                self.reports.append(payload)
        self.done, self.observation = True, None
        return None

    def step(self, action):
        if self.done:
            raise ValueError('step after terminal')
        obs = self.observation
        if action not in legal_actions(obs):
            raise ValueError('illegal/noncanonical action; no repair')
        self.commands.append((obs.tick,obs.index,action))
        for command in action:
            if command.tbid not in self.tbs:
                self.tbs[command.tbid] = dict(ue=command.ue,parts=command.parts,ends=[],outcomes=[])
            else:
                tb = self.tbs[command.tbid]
                if tb['parts'] != command.parts or tb['ue'] != command.ue:
                    raise ValueError('TB identity changed')
            self.schedule(window(obs.index)[0], 'tx', (command,obs.index))
        return self._advance()

    def metrics(self):
        if not self.done or len(self.reports) != len(self.inputs):
            raise ValueError('full terminal reports required')
        per_flow = {}
        for flow in flow_ids():
            rows = [m for m in self.inputs if m.flow == flow]
            per_flow[flow] = (sum(m.mid in self.completed for m in rows)/len(rows)) if rows else None
        return dict(N=len(self.inputs),D=len(self.completed),P_s=len(self.completed)/len(self.inputs) if self.inputs else 0,
                    per_flow=per_flow,timely_byte_ratio=sum(m.size for m in self.inputs if m.mid in self.completed)/sum(m.size for m in self.inputs) if self.inputs else 0,
                    attempts=self.attempts,RB_symbols=self.attempts*24,wasted_bytes=self.wasted_bytes,
                    report_bytes=24*len(self.reports),report_wait_ticks=sum(r.release-self.visible[r.mid].deadline for r in self.reports),
                    gateway_drops=self.gateway_drops,tail_end_tick=self.tick)
