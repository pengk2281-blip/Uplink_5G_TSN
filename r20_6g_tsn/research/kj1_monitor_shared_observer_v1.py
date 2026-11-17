"""Finite, causal monitor observer and three non-learning rules.

Independent successor: existing baseline files are imported, never mutated.
Policies receive immutable public views, not the executor or source generator.
See kj1_monitor_shared_observer_pair_v1_20261104/protocol.json.
"""
from __future__ import annotations
from collections import Counter, defaultdict
from dataclasses import dataclass, field, asdict
import hashlib
import heapq
import json
import random
from types import SimpleNamespace

from r20_6g_tsn.research import kj1_scenario_common_e1_v1 as M
from r20_6g_tsn.research import kj1_scenario_learning_efficiency_v2 as E
from r20_6g_tsn.research import standard_nr_kj1_padding_bsr_v1 as W

S, C, R, B = M.S, M.C, M.R, M.B
MS = R.MS
IDENTITY = 'KJ1_MONITOR_SHARED_OBSERVER_PAIR_V1_20261104'
SOURCE_END, CONTROL_END, HORIZON = 6000, 6050, 6051
LOW, HIGH, DEADLINE, SURVIVAL = 751, 1249, 50, 3000
POLICIES = ('OLDEST', 'SURVIVAL', 'DEBT')


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


@dataclass(frozen=True)
class Source:
    ue: int
    class_id: str
    generation_tick: int
    sequence: int
    token: str
    application: bytes = bytes(range(20))

    @property
    def deadline_tick(self):
        return self.generation_tick + (DEADLINE if self.class_id == 'E2' else 1)*MS

    @property
    def protocol_key(self):
        return self.ue, (4 if self.class_id == 'E2' else 3), self.sequence


def generate_source(family, end=SOURCE_END, control_end=CONTROL_END):
    assert family in ('IID_INTERVAL', 'COMMON_INTERVAL')
    def stream(label):
        seed = hashlib.sha256((IDENTITY+'|'+family+'|'+label).encode()).digest()
        return random.Random(int.from_bytes(seed, 'big'))
    common = stream('common')
    intervals = [common.randrange(LOW, HIGH+1) for _ in range(end//LOW+2)]
    sources = []
    for ue in range(10000):
        rng, g, k = stream('UE:'+str(ue)), ue//10, 0
        while g < end:
            sources.append(Source(ue, 'E2', g*MS, k, f'M:{ue}:{k}'))
            g += intervals[k] if family == 'COMMON_INTERVAL' else rng.randrange(LOW, HIGH+1)
            k += 1
    for cls, (ue, period, phase) in C.PERIODIC.items():
        sources.extend(Source(ue, cls, g*MS, k, f'{cls}:{g}')
                       for k,g in enumerate(range(phase, control_end, period)))
    return tuple(sorted(sources, key=lambda s:(s.generation_tick,s.ue,s.class_id)))


class BoundedNoWrapWindow(S.PdcpOutOfOrderWindow):
    """TS38.3235.2.2.1 HFN=0 branch only; reject ambiguity/wrap explicitly."""
    def receive(self, sn, now):
        R.require(type(sn) is int and 0 <= sn < 4096, 'finite_no_wrap_SN_scope')
        self.advance(now)
        R.require(0 <= self.rx_deliv < 4096 and
                  self.rx_deliv-2048 <= sn < self.rx_deliv+2048,
                  'no_wrap_HFN_inference_not_zero')
        if sn < self.rx_deliv or sn in self.received:
            self.discarded += 1
            return False
        self.received.add(sn)
        self.rx_next = max(self.rx_next, sn+1)
        if sn == self.rx_deliv:
            self._contiguous()
        if self.timer_running and self.rx_deliv >= self.rx_reord:
            self.timer_deadline, self.timer_running = None, False
        self._start_if_gap(now)
        self.advance(now)
        return True


class BoundedRx(M.ActiveTimerRx):
    def receive(self, *args, **kwargs):
        ue = args[0] if args else kwargs['ue']
        for lcid in (3,4):
            if (ue,lcid) not in self.pdcp_windows:
                self.pdcp_windows[ue,lcid] = BoundedNoWrapWindow(self.pdcp_duration)
        return super().receive(*args, **kwargs)


class Runtime(W.RuntimeMixin, E.IndexedScenarioRuntime):
    def __init__(self, *, extended=True, **kwargs):
        super().__init__(**kwargs)
        self._sr_occasion_ues = defaultdict(list)
        W.bind_profile(self)
        self._rx = (BoundedRx if extended else M.ActiveTimerRx).promote(self._rx)
        self._sr_audit = defaultdict(M.audit_deque)

    def register_monitor_sources(self, sources):
        self._ensure_live()
        R.require(not self._started and not self._messages, 'fresh_source_batch')
        histories, keys, tokens = defaultdict(list), set(), set()
        for s in sources:
            R.require(isinstance(s, Source), 'typed_source')
            C.SourceMessage(s.ue,s.class_id,s.generation_tick,s.token,s.application)
            R.require(s.token not in tokens and s.protocol_key not in keys, 'duplicate_source_identity')
            R.require(s.deadline_tick <= self.horizon_end_tick, 'unsettled_original_deadline')
            histories[s.ue,s.class_id].append(s)
            keys.add(s.protocol_key); tokens.add(s.token)
        for (ue,cls), group in histories.items():
            R.require(len(group) <= 4096, 'finite_no_wrap_source_count')
            R.require([s.sequence for s in group] == list(range(len(group))), 'continuous_source_sequence')
            if cls == 'E2':
                R.require(group[0].generation_tick == ue//10*MS, 'public_initial_phase')
                R.require(all(LOW*MS <= b.generation_tick-a.generation_tick <= HIGH*MS
                              for a,b in zip(group,group[1:])), 'source_interval_support')
        for s in sources:
            available = self.law.availability(s.class_id,s.generation_tick)
            message = R.spec(s.token,s.generation_tick,s.deadline_tick,s.class_id)
            self._messages[s.token], self._availability[s.token] = message, available
            self._source_meta[s.ue].append(dict(token=s.token,class_id=s.class_id,
                generation_tick=s.generation_tick,deadline_tick=s.deadline_tick))
            self._push(s.generation_tick,0,'application',(s.ue,s.token))
            self._push(available.tick,1,'available',(s.ue,s.class_id,s.token,s.application,message))
        self._bearer_source_counts = Counter({k:len(v) for k,v in histories.items()})
        self._source_receipt = dict(identity=IDENTITY,registered=len(sources),
            by_class=dict(Counter(s.class_id for s in sources)),source_end_ms=SOURCE_END,
            finite_SN_domain='no wrap; guarded HFN0; <=4096 messages/bearer')


def make_runtime(phase=0, horizon=HORIZON, *, extended=True):
    law, endpoint = M.binding(phase, scope='technical_subset')
    return Runtime(law=law,endpoints=endpoint,horizon_end_tick=horizon*MS,
                   gateway_policy='causal_fifo',mode='IDEAL_STRUCTURE',extended=extended)


class BirthIntervals:
    """Outer intervals for an indefinitely extended latent renewal sequence.

    Never assumes every latent generation occurs before the finite source end.
    An observed identifier, rather than the private source count, proves existence.
    """
    def __init__(self, phase):
        self.lo, self.hi = [phase], [phase]

    def ensure(self, sn):
        while len(self.lo) <= sn:
            self.lo.append(self.lo[-1]+LOW)
            self.hi.append(self.hi[-1]+HIGH)

    def tighten(self, sn, lo, hi):
        self.ensure(sn)
        self.lo[sn] = max(self.lo[sn],lo)
        self.hi[sn] = min(self.hi[sn],hi)
        for _ in range(2*len(self.lo)+1):
            previous = tuple(self.lo),tuple(self.hi)
            for i in range(1,len(self.lo)):
                self.lo[i] = max(self.lo[i],self.lo[i-1]+LOW)
                self.hi[i] = min(self.hi[i],self.hi[i-1]+HIGH)
            for i in range(len(self.lo)-2,-1,-1):
                self.lo[i] = max(self.lo[i],self.lo[i+1]-HIGH)
                self.hi[i] = min(self.hi[i],self.hi[i+1]-LOW)
            assert all(a <= b for a,b in zip(self.lo,self.hi)), 'empty_public_birth_interval'
            if previous == (tuple(self.lo),tuple(self.hi)):
                return
        raise AssertionError('interval_propagation_not_converged')

    def get(self, sn):
        self.ensure(sn)
        return self.lo[sn],self.hi[sn]


def timely_status(lo,hi,finish):
    assert lo <= hi
    if finish <= (lo+DEADLINE)*MS:
        return 'DEFINITELY_TIMELY'
    if finish > (hi+DEADLINE)*MS:
        return 'DEFINITELY_LATE'
    return 'UNKNOWN'


@dataclass
class ServiceEnvelope:
    activation: int
    tick: int = field(init=False)
    certified_expiry: int = field(init=False)
    possible_expiry: int = field(init=False)
    zlo: int = 0  # exact numerator10000*Z, ticks
    zhi: int = 0
    down_lo: int = 0
    down_hi: int = 0
    last_receipt: int | None = None

    def __post_init__(self):
        self.tick = self.certified_expiry = self.possible_expiry = self.activation

    @staticmethod
    def charge(z,left,right,expiry):
        up = max(0,min(right,expiry)-left)
        z = max(0,z-up)
        down = right-left-up
        return z+9999*down,down

    def advance(self, now):
        now = max(self.activation,now)
        assert now >= self.tick, 'service_accounting_time_reversal'
        self.zlo, dl = self.charge(self.zlo,self.tick,now,self.possible_expiry)
        self.zhi, dh = self.charge(self.zhi,self.tick,now,self.certified_expiry)
        self.down_lo += dl; self.down_hi += dh
        self.tick = now
        assert self.zlo <= self.zhi

    def complete(self, finish, lo, hi):
        self.advance(finish)
        label = timely_status(lo,hi,finish)
        self.last_receipt = finish
        if label == 'DEFINITELY_TIMELY':
            self.certified_expiry = max(self.certified_expiry,(lo+LOW+DEADLINE+SURVIVAL)*MS)
        if label != 'DEFINITELY_LATE':
            self.possible_expiry = max(self.possible_expiry,(hi+HIGH+DEADLINE+SURVIVAL)*MS)
        assert self.certified_expiry <= self.possible_expiry
        return label


@dataclass
class Demand:
    requests: tuple = ()
    positive: bool = False
    fragment: bool = False
    touched: bool = False
    served_cutoff: int = -1
    last_sr_epoch: int = -100
    last_grant_end: int = -1
    first_sr: int = -1

    @property
    def active(self):
        return bool(self.requests or self.positive or self.fragment)


@dataclass(frozen=True)
class View:
    ue: int
    age: int
    remaining_survival: int
    debt_lower: int
    debt_upper: int
    state: str
    receipt: int | None
    requests: int
    first_sr: int
    service_candidate: bool


def rank_key(policy, view):
    assert isinstance(view,View)
    if policy == 'OLDEST':
        return -view.age,view.ue
    if policy == 'SURVIVAL':
        return view.remaining_survival,-view.age,view.ue
    if policy == 'DEBT':
        return -view.debt_upper,view.remaining_survival,-view.age,view.ue
    raise ValueError(policy)


class PublicState(M.PublicState):
    """Only public detached records enter; no executor/source references."""
    def __init__(self,law,endpoint,horizon=HORIZON*MS, source_end=SOURCE_END):
        super().__init__(law,endpoint,horizon)
        del self.debt  # Do not use the old single-event debt lifecycle.
        self.source_end = source_end
        self.births, self.services = {}, {}
        self.completed_monitor = defaultdict(set)
        self._candidate_ues = set()
        self._service_cursor = 0
        self._settlements = []
        self.completion_log = []
        self.tightening_log = []

    def ue(self, u):
        return self.ues.setdefault(u,Demand())

    def birth(self,u):
        if u not in self.births:
            self.births[u] = BirthIntervals(u//10)
        return self.births[u]

    def service(self,u):
        if u not in self.services:
            self.services[u] = ServiceEnvelope(u//10*MS)
        return self.services[u]

    def tighten(self,u,sn,lo,hi,reason,ready):
        self.birth(u).tighten(sn,lo,hi)
        self.tightening_log.append((ready,u,sn,*self.birth(u).get(sn),reason))

    def observe(self,tick,records):
        assert tick >= self.tick
        assert all(ready < tick for ready,_ in records), 'noncausal_feedback'
        self.tick = tick
        self.ledger.retire(tick)
        self.active = [g for g in self.active if g.interval[1]+R.DECODE >= tick]
        for ready,row in records:
            u = row['ue']; d = self.ue(u)
            if row['kind'] == 'SR':
                sl,sy = self._cells[(u//2)//12]
                epoch = row['epoch_observed']
                sent = R.span(epoch,sl,sy,1)[0]
                previous = R.span(epoch-2,sl,sy,1)[0] if epoch >= 2 else -1
                clean = (u >= 4 and not d.active and d.last_sr_epoch != epoch-2 and
                         d.last_grant_end+R.DECODE < previous)
                if clean:
                    lo,hi = max(0,previous//MS+1), sent//MS
                    b = self.birth(u)
                    b.ensure(max(0,(hi-u//10)//LOW+1))
                    plausible = [i for i,(a,z) in enumerate(zip(b.lo,b.hi))
                        if i not in self.completed_monitor[u] and max(lo,a) <= min(hi,z)]
                    if len(plausible) == 1:
                        self.tighten(u,plausible[0],lo,hi,'clean_first_SR',ready)
                if sent > d.served_cutoff:
                    if not d.requests: d.first_sr = ready
                    d.requests += (sent,)
                d.last_sr_epoch = epoch
            elif row['kind'] == 'PUSCH':
                gid = row['grant_id']; grant = self.grants.get(gid)
                if grant is not None:
                    cutoff = self.law.assembly(grant.interval[0]).tick
                else:
                    assert gid.startswith('CG:')
                    cutoff = self.law.assembly(R.span(int(gid.split(':')[1]),1,2)[0]).tick
                d.served_cutoff = max(d.served_cutoff,cutoff)
                d.requests = tuple(t for t in d.requests if t > cutoff)
                if row['crc'] == 'FAIL_OR_DTX':
                    # Explicit ideal-reception scope: an empty attempt, not
                    # an inference that a real-world CRC error means no data.
                    d.positive = False
                event_bsr = None
                for part in row.get('bsr',()):
                    if part['lcg'] == 1:
                        event_bsr = part['lower_bytes'] > 0
                        d.positive = event_bsr
                        if part['upper_bytes'] == 0: d.fragment = False
                if any(h['lcid'] == 4 and h['si'] in (1,3) for h in row.get('rlc',())):
                    d.positive = d.fragment = True
                for lcid,sn in row.get('complete_protocols',()):
                    key = u,lcid,sn
                    assert key not in self.protocol_seen
                    self.protocol_seen.add(key)
                    if lcid == 4:
                        fresh = any(h['lcid'] == 4 and h['si'] == 0 for h in row.get('rlc',()))
                        lo = max(0,(cutoff-DEADLINE*MS)//MS+1) if fresh else 0
                        hi = min(self.source_end-1,cutoff//MS)
                        self.tighten(u,sn,lo,hi,'fresh_complete' if fresh else 'fragment_complete',ready)
                        self.completed_monitor[u].add(sn)
                        d.fragment = False
                        d.positive = bool(event_bsr)
                    heapq.heappush(self.arrivals,(ready+R.FORWARD,key))
            else:
                raise ValueError('unknown_public_record')
            if d.active: self._candidate_ues.add(u)
            else: self._candidate_ues.discard(u)
            self.metrics['public_records'] += 1
        while self.arrivals and self.arrivals[0][0] < tick:
            at,key = heapq.heappop(self.arrivals)
            token = repr(key)
            self.shadow.bind_decoded(token,key,20)
            self.shadow.add(SimpleNamespace(message_id=token),at)
        # FIFO scheduling is public prediction; future finishes stay unpaid.
        self.shadow.advance_to(max(0,tick-1))
        for key,boundary,finish in self.shadow.service_log[self._service_cursor:]:
            heapq.heappush(self._settlements,(finish,key))
        self._service_cursor = len(self.shadow.service_log)
        while self._settlements and self._settlements[0][0] < tick:
            finish,(u,lcid,sn) = heapq.heappop(self._settlements)
            if lcid != 4: continue
            lo,hi = self.birth(u).get(sn)
            s = self.service(u)
            if finish < SOURCE_END*MS:
                label = s.complete(finish,lo,hi)
            else:
                # Tail packets remain in the endpoint denominator, but must
                # not create extra contracted time or rewrite past service.
                label = timely_status(lo,hi,finish)
                s.last_receipt = finish
            self.completion_log.append((tick,u,sn,lo,hi,finish,label))

    def commit(self,grant):
        super().commit(grant)
        self.ue(grant.ue).last_grant_end = max(self.ue(grant.ue).last_grant_end,grant.interval[1])

    def views(self):
        pending = {g.ue for g in self.active}
        views = []
        for u in sorted(self._candidate_ues-pending):
            d,s = self.ue(u),self.service(u)
            # All strictly past completions were processed before this watermark.
            s.advance(min(self.tick,SOURCE_END*MS))
            age = max(0,self.tick-(s.last_receipt if s.last_receipt is not None else s.activation))
            state = ('DEFINITELY_UP' if self.tick < s.certified_expiry else
                     'DEFINITELY_DOWN' if self.tick >= s.possible_expiry else 'UNKNOWN')
            views.append(View(u,age,max(0,s.certified_expiry-self.tick),s.zlo,s.zhi,state,
                s.last_receipt,len(d.requests),d.first_sr,u >= 4 or d.positive or d.fragment))
        return tuple(views)


def choose(public,policy):
    assert policy in POLICIES
    views = public.views()
    if not views:
        return None,None
    # Geometry depends only on the current occasion and immutable contracts;
    # every candidate still receives a fresh state-dependent legality check.
    if getattr(public,'_menu_tick',None) != public.tick:
        public._menu_tick,public._menu_rows = public.tick,public.rows()
    rows = public._menu_rows
    urgent = [v for v in views if v.requests >= 3]
    service = [v for v in views if v.service_candidate]
    forced = bool(urgent)
    if urgent:
        ordered = sorted(urgent,key=lambda v:(v.first_sr,v.ue)); width = None
    elif service:
        ordered = sorted(service,key=lambda v:rank_key(policy,v)); width = 12
    else:
        ordered = sorted(views,key=lambda v:(v.first_sr,v.ue)); width = 2
        forced = True
    winners = {p:(min(service,key=lambda v:rank_key(p,v)).ue if service else None) for p in POLICIES}
    for v in ordered:
        widths = (12,2) if width is None and v.service_candidate else ((2,) if width is None else (width,))
        eligible = [r for w in widths for r in rows if r[4] == w]
        for row in eligible:
            grant = public.grant(v.ue,row)
            if public.legal(grant):
                metadata = dict(tick=public.tick,selected=asdict(v),forced_maintenance=forced,
                    width=grant.width,candidates=len(views),public_views_sha256=digest([
                        (x.ue,x.age,x.remaining_survival,x.debt_lower,x.debt_upper,x.state,
                         x.receipt,x.requests,x.first_sr,x.service_candidate) for x in views]),
                    same_views_winners=winners)
                return grant,metadata
    return None,None


def actual_service(messages,deliveries,end):
    """Evaluator-only original first-missed-deadline semantics; no policy use."""
    activation = messages[0].generation_tick
    events = []
    for s in messages:
        f = deliveries.get(s.token)
        events.append((f,0,'success') if f is not None and f <= s.deadline_tick
                      else (s.deadline_tick,1,'miss'))
    up, previous, expiry, first = False,activation,None,None
    intervals = []
    for at,_,kind in sorted(events)+[(end,2,'end')]:
        if at > end: continue
        if expiry is not None and expiry < at:
            if up: previous,up = max(previous,expiry),False
            expiry = None
        if not up and at > previous: intervals.append((previous,at))
        previous = at
        if kind == 'success':
            up,expiry = True,None
            if first is None: first=at
        elif kind == 'miss' and up and expiry is None:
            expiry = at+SURVIVAL*MS
    down = sum(b-a for a,b in intervals)
    z,previous = 0,activation
    for a,b in intervals:
        z=max(0,z-(a-previous))+9999*(b-a)
        previous=b
    z=max(0,z-(end-previous))
    startup = (first if first is not None else end)-activation
    return dict(activation=activation,end=end,down_ticks=down,startup_ticks=startup,
        post_start_down_ticks=down-startup,debt_numerator=z,down_intervals=intervals,
        availability=1-down/(end-activation),target_pass=10000*down <= end-activation)
