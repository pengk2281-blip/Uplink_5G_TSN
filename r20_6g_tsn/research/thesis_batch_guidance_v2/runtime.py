"""Unique physical batch decisions over unchanged event/resource/report kernels."""
from dataclasses import fields, replace
from fractions import Fraction as F
from itertools import combinations
from functools import lru_cache
from pathlib import Path
import hashlib
import json

from ...model.config import ModelConfig, load_model_config
from ...model.resources import ResourceBook
from ...model.traffic import PacketSpec
from ...model.event_engine import EventType as E, Simulator
from ..thesis_batch_service_v1.runtime import (
    BatchSimulator as PriorSimulator, PublicPacket, Sent, Ack, Report,
    Observation, eligible, project, terminal_reward)

ROOT = Path(__file__).resolve().parents[2]
SPEC_PATH = ROOT/'configs/thesis_batch_guidance_v2.json'


@lru_cache(maxsize=1)
def spec():
    return json.loads(SPEC_PATH.read_text(encoding='utf-8'))


def flows(cohorts=2):
    base = json.loads((ROOT/'configs/thesis_batch_service_v1.json').read_text(encoding='utf-8'))
    return tuple({**f, 'id': f'g{g}/{f["id"]}', 'ue': f'g{g}/{f["ue"]}', 'cohort': g,
                  'kind_id': f['id']} for g in range(cohorts) for f in base['flows'])


class ScaledConfig(ModelConfig):
    def __post_init__(self):
        data = {f.name: getattr(self, f.name) for f in fields(ModelConfig)}
        data.update(cqf_buffer_packets=1, cqf_gate_packets=1)
        ModelConfig(**data)
        if self.cqf_buffer_packets != self.cqf_gate_packets or self.cqf_gate_packets not in (1, 2, 4):
            raise ValueError('undeclared CQF quota')
        if self.cqf_gate_packets*self.wire_bits(20) > self.cqf_cycle_bits:
            raise ValueError('quota exceeds physical link capacity')


def make_config(profile='main'):
    cfg = spec()
    for path, key in ((ROOT/'configs/study_profile.json', 'base_profile_sha256'),
                      (ROOT/'configs/thesis_batch_service_v1.json', 'base_spec_sha256')):
        if hashlib.sha256(path.read_bytes()).hexdigest() != cfg[key]:
            raise ValueError('frozen dependency changed')
    p = cfg['profiles'][profile]
    base = load_model_config(require_verified_gates=False)
    windows = tuple(replace(w, opportunity_id=f'{w.opportunity_id}.{lane}',
                            rb_indices=tuple(range(12*lane, 12*(lane+1))))
                    for w in base.windows for lane in range(p['lanes']))
    data = {f.name: getattr(base, f.name) for f in fields(ModelConfig)}
    data.update(windows=windows, cqf_buffer_packets=p['cqf_quota'], cqf_gate_packets=p['cqf_quota'])
    return ScaledConfig(**data)


@lru_cache(maxsize=128)
def legal_actions(obs, config):
    """One representative per physical set, valid only for symmetric lanes."""
    ops = obs.opportunities
    if not ops:
        return ((),)
    first = ops[0]
    if any((o.start_tick, o.end_tick, o.symbols, o.budget_bits) !=
           (first.start_tick, first.end_tick, first.symbols, first.budget_bits) for o in ops):
        raise ValueError('canonical subset requires symmetric lanes')
    ready = tuple(sorted((p for p in eligible(obs, config)
                          if config.optimistic_delivery(first.end_tick) <= p.deadline),
                         key=lambda p: p.packet_id))
    result = []
    for size in range(min(len(ops), len(ready))+1):
        for group in combinations(ready, size):
            if len({p.ue_id for p in group}) != size:
                continue
            book = ResourceBook()
            if any(book.admit(o, p.packet_id, p.ue_id, config.pdu_bits(p.payload))
                   for o, p in zip(ops, group)):
                continue
            result.append(tuple(p.packet_id for p in group)+(None,)*(len(ops)-size))
            if len(result) > spec()['integration']['action_limit']:
                raise ValueError('action limit, no truncation')
    return tuple(result)


def edf(obs, actions, max_count=None):
    order = {p.packet_id: i for i, p in enumerate(sorted(obs.packets, key=lambda p: (p.deadline, p.packet_id)))}
    candidates = actions if max_count is None else tuple(a for a in actions if sum(x is not None for x in a) <= max_count)
    return min(candidates, key=lambda a: (-sum(x is not None for x in a),
                                        tuple(sorted(order[x] for x in a if x is not None))))


class BatchSimulator(PriorSimulator):
    # Public observation and serial terminal reports retain the frozen timing.
    def _handle(self, event):
        if event.kind != E.UL_OPPORTUNITY:
            return Simulator._handle(self, event)
        if event.tick in self.processed_starts:
            return
        self.processed_starts.add(event.tick)
        c = self.config
        ops = tuple(o for o in c.opportunities(event.tick) if o.start_tick == event.tick)
        obs = self.public_observation(event.tick, ops)
        actions = legal_actions(obs, c)
        action = tuple(self.policy(obs, actions))
        if action not in actions:
            raise ValueError('illegal or noncanonical batch; no repair')
        scratch = ResourceBook()
        scratch.reservations = list(self.resources.reservations)
        packets = {p.packet_id: p for p in obs.packets}
        for op, pid in zip(ops, action):
            if pid is not None:
                p = packets[pid]
                reason = scratch.admit(op, pid, p.ue_id, c.pdu_bits(p.payload))
                if reason:
                    raise ValueError(reason)
        self.resources = scratch
        for op, pid in zip(ops, action):
            if pid is not None:
                attempt = 1+sum(s.packet_id == pid for s in self.sent_public)
                self.sent_public.append(Sent(pid, attempt, event.tick, op.end_tick, op.opportunity_id))
                self._admission_pending.add(pid)
                self.queue.schedule(event.tick, E.TX_START, pid, end_tick=op.end_tick,
                                    opportunity_id=op.opportunity_id, attempt=attempt)
        self.decisions.append({'tick': event.tick, 'observation': obs, 'actions': actions, 'chosen': action})
        self.log.append({'packet_id': None, 'tick': event.tick, 'event': 'public_batch_decision',
                         'priority': event.priority, 'detail': {'action': action, 'legal_count': len(actions)}})


class ServiceVQ:
    """Exact prefix-count expectation, with no realized future outcomes."""
    def __init__(self, config):
        self.config = config

    def jobs(self, obs, action=None):
        c = self.config
        known = {p.packet_id: p for p in obs.packets}
        if any(p.generation > obs.tick or p.payload != 20 for p in obs.packets):
            raise ValueError('future packet or unsupported heterogeneous frame')
        if any(a.tick > obs.tick for a in obs.acks) or any(r.release > obs.tick for r in obs.reports):
            raise ValueError('unreleased feedback')
        acks = {(a.packet_id, a.attempt): a for a in obs.acks}
        seen, jobs = set(), []
        for s in obs.sent:
            if s.start > obs.tick or s.packet_id not in known:
                raise ValueError('future/unidentified send')
            a = acks.get((s.packet_id, s.attempt))
            if a is not None and not a.success:
                continue
            if s.packet_id in seen:
                raise ValueError('duplicate successful/pending packet')
            seen.add(s.packet_id)
            p = known[s.packet_id]
            jobs.append(((p.packet_id, s.end+c.decode_ticks+c.forwarding_ticks, p.deadline,
                          c.wire_bits(p.payload)), F(1) if a else 1-c.tb_failure_probability))
        if action is not None:
            if action not in legal_actions(obs, c):
                raise ValueError('noncanonical candidate')
            for o, pid in zip(obs.opportunities, action):
                if pid is not None:
                    if pid in seen:
                        raise ValueError('duplicate candidate')
                    p = known[pid]
                    jobs.append(((pid, o.end_tick+c.decode_ticks+c.forwarding_ticks,
                                  p.deadline, c.wire_bits(p.payload)), 1-c.tb_failure_probability))
        return tuple(jobs)

    def _expectation(self, obs, jobs):
        c = self.config
        lookup = {p.packet_id: p.flow_id for p in obs.packets}
        result = {f: F(0) for f in lookup.values()}
        groups = {}
        for job, probability in jobs:
            groups.setdefault(c.cqf_boundary(job[1]), []).append((job, probability))
        k = c.cqf_gate_packets
        for boundary, group in groups.items():
            distribution = [F(1)]+[F(0)]*k
            for (pid, entry, deadline, bits), probability in sorted(group, key=lambda x: (x[0][1], x[0][0], x[0][2], x[0][3])):
                if bits != c.wire_bits(20):
                    raise ValueError('prefix DP requires equal frame lengths')
                if boundary+c.cqf_cycle_ticks <= deadline:
                    result[lookup[pid]] += probability*sum(distribution[:k])
                updated = [F(0)]*(k+1)
                for n, mass in enumerate(distribution):
                    updated[n] += mass*(1-probability)
                    updated[min(k, n+1)] += mass*probability
                distribution = updated
        return result

    def vector(self, obs, action=None):
        return self._expectation(obs, self.jobs(obs, action))

    def value(self, obs, action=None):
        return sum(self.vector(obs, action).values(), F(0))

    def marginal_table(self, obs, actions):
        if tuple(actions) != legal_actions(obs, self.config):
            raise ValueError('full common physical action table required')
        c = self.config
        boundary = c.cqf_boundary(obs.opportunities[0].end_tick+c.decode_ticks+c.forwarding_ticks)
        jobs = tuple((j, p) for j, p in self.jobs(obs) if c.cqf_boundary(j[1]) == boundary)
        base = self._expectation(obs, jobs)
        known = {p.packet_id: p for p in obs.packets}
        result = []
        for action in actions:
            extra = tuple(((pid, op.end_tick+c.decode_ticks+c.forwarding_ticks,
                            known[pid].deadline, c.wire_bits(known[pid].payload)),
                           1-c.tb_failure_probability)
                          for op, pid in zip(obs.opportunities, action) if pid is not None)
            value = self._expectation(obs, jobs+extra)
            result.append({f: value[f]-base[f] for f in value})
        return tuple(result)


def fixture(cohorts=2):
    result = []
    for f in flows(cohorts):
        ticks = (spec()['integration']['fixed_event_ticks_by_cohort'][f['cohort']]
                 if f['kind_id'] == 'E1' else range(f['phase'], 1966080, f['period']))
        for i, tick in enumerate(ticks):
            result.append(PacketSpec(f'{f["id"]}:{i:04d}', tick, f['deadline'], f['payload'], f['id'], f['ue']))
    return tuple(sorted(result, key=lambda p: (p.generation_tick, p.packet_id)))


class BatchEnvironment:
    def __init__(self, config, packets, outcomes, factory=BatchSimulator):
        self.config, self.packets, self.outcomes, self.factory = config, tuple(packets), outcomes, factory
        self.sim = None

    def reset(self):
        if self.sim is not None:
            raise ValueError('each reset requires a new charged environment')
        self.requested = None
        self.sim = self.factory(self.config, self.outcomes, lambda obs, actions: self.requested)
        self.sim.add_trace(self.packets)
        self.sim.run(until_tick=0)
        self.done = False
        self._advance()
        return self.obs, self.actions

    def _advance(self):
        sim = self.sim
        while sim.queue:
            upcoming = sim.queue._heap[0]
            if upcoming.kind == E.UL_OPPORTUNITY and upcoming.tick not in sim.processed_starts:
                sim.now = upcoming.tick
                ops = tuple(o for o in self.config.opportunities(sim.now) if o.start_tick == sim.now)
                self.obs = sim.public_observation(sim.now, ops)
                self.actions = legal_actions(self.obs, self.config)
                return
            event = sim.queue.pop()
            sim.now = event.tick
            sim._handle(event)
        self.obs, self.raw_terminal_reward = sim.finish_reports()
        self.actions, self.done = (), True

    def step(self, action):
        if self.done or tuple(action) not in self.actions:
            raise ValueError('active common physical action required')
        self.requested = tuple(action)
        event = self.sim.queue.pop()
        self.sim.now = event.tick
        self.sim._handle(event)
        self._advance()
        reward = self.raw_terminal_reward if self.done else F(0)
        return self.obs, reward, self.done, {'actions': self.actions, 'raw_reward': reward, 'shaping': F(0)}
