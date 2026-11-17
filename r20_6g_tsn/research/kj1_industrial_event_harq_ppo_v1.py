"""Autonomous full-menu HARQ actor and auditable, public window obligations."""
from dataclasses import dataclass
from functools import lru_cache
import hashlib

import numpy as np
import torch

from r20_6g_tsn.research import kj1_industrial_autonomous_ppo_v1 as ppo
from r20_6g_tsn.research import kj1_industrial_event_harq_v1 as harq

air = harq.air
STOP = 48
RAW = 48
COMMON = 9
VQ = 20


def code(g):
    return STOP if g is None else 4 * (g.ue - 12) + 2 * int(g.retry) + g.slot % 2


def features(req):
    return None if req is None else [req.first_us, req.low_us, req.high_us]


@lru_cache(maxsize=512)
def window_ends(batch):
    return tuple((air.wire_finish((batch + i//2 + 1)*air.CYCLE + i%2*air.SLOT,
                                  False) + air.US-1)//air.US for i in range(4))


@dataclass(frozen=True)
class Undecoded:
    grant: harq.Grant
    request: air.Request
    ready_ns: int

    def estimate(self, rate, ends):
        low, high = self.request.low_us, self.request.high_us
        live_low = max(low, self.grant.interval[0]//air.US - 20000 + 1)
        live_count = max(0, high-live_low+1)
        live = live_count/(high-low+1)
        denom = 1-live+rate*live
        weight = rate*live/denom if denom > 0 else 0.
        values = (0.,)*4
        if live_count:
            req = air.Request(self.request.first_us, live_low, high)
            values = tuple(weight*q for q in ppo.opportunity_values(req, ends))
        return live, weight, values


class Public(harq.State):
    """Listen to the same strict-before port; the policy has no UE/evaluator."""
    def __init__(self, profile, clock):
        super().__init__(profile, clock)
        self.undecoded = {}
        self.retry_inflight = {}
        self.last_feedback = {}
        self.audit = False
        self.entries = []

    def note(self, when, kind, u, item, g=None):
        if self.audit:
            self.entries.append((when, self.tick, kind, u, item.grant.slot, features(item.request),
                                 item.ready_ns, None if g is None else g.slot))

    def observe(self, tick, records):
        self.tick = tick
        for ready, (kind, data) in records:
            if kind != 'radio' or data[0] not in air.EVENT_UES:
                continue
            ue, _, ok = data
            g, req = self.committed[ue]
            self.last_feedback[ue] = (ready, ok, g.retry)
            if g.retry:
                item = self.retry_inflight.pop(ue)
                self.note(ready, 'retry_ok' if ok else 'retry_undecoded', ue, item, g)
            elif not ok:
                item = Undecoded(g, req, ready)
                self.undecoded[ue] = item
                self.note(ready, 'undecoded', ue, item)
        super().observe(tick, records)
        for ue in self.undecoded.keys() - self.retry_requests.keys():
            self.note(tick-self.clock.freeze_us*air.US, 'no_timely_slot', ue, self.undecoded.pop(ue))
        if self.undecoded.keys() != self.retry_requests.keys():
            raise ValueError('ledger and public HARQ state disagree')

    def commit(self, g):
        item = self.undecoded.get(g.ue)
        super().commit(g)
        if item is not None:
            del self.undecoded[g.ue]
            if g.retry:
                self.retry_inflight[g.ue] = item
            self.note(self.tick-self.clock.freeze_us*air.US,
                      'retry_issued' if g.retry else 'superseded', g.ue, item, g)


class Episode(harq.Episode):
    state_type = Public

    def step(self):
        super().step()
        if self.complete:
            for ue, item in self.public.undecoded.items():
                self.public.note(self.runtime.tick, 'source_closed', ue, item)
            self.public.undecoded.clear()
            if self.public.retry_inflight:
                raise ValueError('unclosed regrant at terminal settlement')


def encode(state, menu, rate, *, detail=False):
    batch = state.tick // air.CYCLE
    ends = window_ends(batch)
    cutoff = state.tick // air.US - state.clock.freeze_us
    raw = np.zeros((STOP+1, RAW), dtype=np.float32)
    q = np.zeros((STOP+1, VQ), dtype=np.float32)
    mask = np.zeros(STOP+1, dtype=bool)
    mask[list(menu)] = True
    mask[STOP] = True
    remaining = tuple(1-n for n in state.used)
    record = {}
    ordinary = np.zeros(4, dtype=np.float64)
    negative = np.zeros(4, dtype=np.float64)
    new_inflight = sum(not g.retry for g, _ in state.committed.values())
    old_inflight = sum(x.estimate(rate, ends)[1] for x in state.retry_inflight.values())
    global_raw = (*remaining, len(state.pending)/12, len(state.committed)/12,
                  len(state.retry_requests)/12, len(state.periodic_inflight_at_start)/6,
                  batch % 2, min(1.,cutoff/1000000), rate, state.clock.notify_us/500)

    def age(t):
        return -1. if t is None else (cutoff-t)/40000

    def bounds(req):
        return (-1.,-1.,-1.) if req is None else (age(req.first_us),age(req.low_us),age(req.high_us))

    for ue in air.EVENT_UES:
        fresh = state.pending.get(ue)
        retry = state.retry_requests.get(ue)
        inflight = state.committed.get(ue)
        item = state.undecoded.get(ue) or state.retry_inflight.get(ue)
        live, weight, weighted = item.estimate(rate, ends) if item else (0., 0., (0.,)*4)
        a = ppo.opportunity_values(fresh, ends) if fresh else (0.,)*4
        b = ppo.opportunity_values(retry, ends) if retry else (0.,)*4
        available = fresh is not None and not inflight
        if available:
            ordinary += a
        if retry:
            # A UE has one PID: overlapping new/retry choices cannot both
            # use the same position. Add only pressure beyond the fresh head.
            negative += np.maximum(0., np.subtract(weighted, a if available else 0.))
        previous = state.last_birth_bound.get(ue,(None,None))
        ready, success, was_retry = state.last_feedback.get(ue,(None,False,False))
        history = (fresh is not None, retry is not None, inflight is not None, ue in state.issued,
                   *bounds(fresh), *bounds(retry), *bounds(inflight[1] if inflight else None),
                   *bounds(item.request if item else None), age(item.grant.interval[0]//air.US if item else None),
                   age(item.ready_ns//air.US if item else None), age(state.last_issue_us.get(ue)),
                   age(state.last_rx.get(ue)), age(state.silent_at.get(ue)), age(previous[0]), age(previous[1]),
                   age(ready//air.US if ready is not None else None), success, was_retry,
                   inflight[0].retry if inflight else 0, inflight[0].slot%2 if inflight else 0,
                   state.ndi.get(ue,1))
        for typ, timely in enumerate((a,b)):
            for pos in range(2):
                i = (ue-12)*4+2*typ+pos
                raw[i] = (0,(ue-12)/11,typ,pos,mask[i], *history,*timely,*global_raw)
                af = a if available and not typ else (0.,)*4
                q[i,:4] = (af[pos], af[pos]-af[2], af[0]-af[1],
                             float(bool(inflight) and not inflight[0].retry))
                if typ and item:
                    q[i,COMMON:COMMON+6] = (weight, weighted[pos], weighted[pos]-weighted[2],
                                             weighted[0]-weighted[1], weighted[2],
                                             weight if ue in state.retry_inflight else 0.)
        if detail and item:
            record[ue] = [item.grant.slot, features(item.request), item.ready_ns, live, weight,
                          list(weighted), 'inflight' if ue in state.retry_inflight else 'waiting']
    raw[STOP,0] = raw[STOP,4] = 1
    raw[STOP,-10:] = global_raw
    q[:,4:COMMON] = (ordinary[0]/3, (ordinary[0]-ordinary[1])/3,
                      (ordinary[0]-ordinary[2])/3, max(0.,ordinary[0]-ordinary[2]-sum(remaining))/3,
                      new_inflight/2)
    q[:,COMMON+6:] = (negative[0]/3,(negative[0]-negative[1])/3,(negative[0]-negative[2])/3,
                       negative[2]/3,old_inflight/2)
    return raw,q,mask,record


def masked_queues(queues, mode):
    if mode == 'vq':
        return queues
    if mode == 'no_vq':
        return np.zeros_like(queues)
    if mode != 'no_undecoded':
        raise ValueError(mode)
    result = queues.copy()
    result[:,COMMON:] = 0
    return result


class Policy:
    def __init__(self, model, mode, rate, *, draw=None, inspect=False, override=None):
        self.model, self.mode, self.rate = model, mode, float(rate)
        self.draw, self.inspect, self.override = draw, inspect, override
        self.decisions = []
        self.choices = []
        self.changes = {}
        self.mix_batches = 0
        self.batch, self.micro = -1,-1
        self.teacher_plan = ()

    def choose(self, state):
        batch = state.tick//air.CYCLE
        self.micro = self.micro+1 if batch == self.batch else 0
        self.batch = batch
        menu = {code(g):g for g in state.legal_actions()}
        if not self.micro and state.retry_requests and any(not g.retry for g in menu.values()):
            self.mix_batches += 1
        raw,q,mask,ledger = encode(state, menu, self.rate, detail=self.inspect)
        logp = value = 0.
        other = [None,None]
        if self.model is None:
            if not self.micro:
                self.teacher_plan = list(harq.plan(state, 'lookahead'))
            chosen = code(self.teacher_plan.pop(0)) if self.teacher_plan else STOP
        elif not menu and self.draw is None:
            chosen = STOP
            if self.inspect:
                other = [STOP,STOP]
        else:
            inputs = [masked_queues(q, self.mode)]
            if self.inspect:
                inputs.extend((masked_queues(q,'no_vq'), masked_queues(q,'no_undecoded')))
            with torch.inference_mode():
                scores,values = self.model(torch.from_numpy(np.stack([raw]*len(inputs))),
                                           torch.from_numpy(np.stack(inputs)),
                                           torch.from_numpy(np.stack([mask]*len(inputs))))
                value = float(values[0])
                if self.draw is None:
                    chosen = int(scores[0].argmax())
                else:
                    seed = f'{self.draw}/{batch}/{self.micro}'.encode()
                    u = int.from_bytes(hashlib.sha256(seed).digest()[:8],'big')/2**64
                    ids = np.flatnonzero(mask)
                    cdf = scores[0].softmax(0).numpy()[ids].astype(np.float64).cumsum()
                    chosen = int(ids[min(cdf.searchsorted(u*cdf[-1]),len(ids)-1)])
                    logp = float(scores[0].log_softmax(0)[chosen])
                if self.inspect:
                    other = scores[1:].argmax(1).tolist()
        pos = (batch,self.micro)
        if self.override and pos == self.override[:2]:
            chosen = self.override[2]
        if not mask[chosen]:
            raise ValueError('actor selected an illegal grant')
        self.decisions.append(ppo.Decision(batch,self.micro,raw,q,mask,chosen,logp,value,None))
        self.choices.append([batch,self.micro,chosen,*other,state.history_digest.hex()])
        if self.inspect and (ledger or any(i!=chosen for i in other)):
            self.changes[pos] = dict(ledger=ledger, menu=list(menu), scores=None if not menu else
                                     [[float(s[i]) for i in [*menu,STOP]] for s in scores],
                                     picked=[chosen,*other], common=q[STOP,:COMMON].tolist(),
                                     uncertain=q[STOP,COMMON:].tolist(),
                                     fresh={u:features(r) for u,r in state.pending.items()},
                                     unresolved={u:features(r) for u,r in state.retry_requests.items()},
                                     commitments={u:[g.slot,int(g.retry),features(r)]
                                                  for u,(g,r) in state.committed.items()},
                                     by_action={i:q[i].tolist() for i in {*other,chosen}})
        return menu.get(chosen)
