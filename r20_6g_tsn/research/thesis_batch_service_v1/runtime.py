"""Common causal batch interface over the existing physical event kernel.

Policies receive immutable public objects, never Simulator/Packet instances.
The independently scoped config does not claim legacy G2/G3 certification.
"""
from dataclasses import dataclass, fields, replace
from fractions import Fraction as F
from itertools import product
from pathlib import Path
import hashlib
import json

from ...model.config import ModelConfig, load_model_config
from ...model.event_engine import Simulator, EventType as E
from ...model.resources import ResourceBook
from ...model.traffic import PacketSpec

ROOT = Path(__file__).resolve().parents[2]
SPEC_PATH = ROOT / 'configs/thesis_batch_service_v1.json'


def settings():
    return json.loads(SPEC_PATH.read_text(encoding='utf-8'))


@dataclass(frozen=True)
class BatchConfig(ModelConfig):
    def __post_init__(self):
        # Validate all unchanged clock/probability fields with the original type.
        data = {f.name: getattr(self, f.name) for f in fields(ModelConfig)}
        data.update(cqf_buffer_packets=1, cqf_gate_packets=1)
        ModelConfig(**data)
        if self.cqf_buffer_packets != self.cqf_gate_packets or self.cqf_gate_packets not in (1, 2):
            raise ValueError('only predeclared equal buffer/gate quotas 1 and 2')
        if self.cqf_gate_packets * self.wire_bits(self.payload_bytes) > self.cqf_cycle_bits:
            raise ValueError('class quota exceeds physical cycle budget')


def make_config(quota=1):
    spec = settings()
    raw = (ROOT / 'configs/study_profile.json').read_bytes()
    if hashlib.sha256(raw).hexdigest() != spec['base_sha256']:
        raise ValueError('frozen base profile changed')
    base = load_model_config(require_verified_gates=False)
    windows = tuple(replace(w, opportunity_id=f'{w.opportunity_id}.{lane}',
                            rb_indices=tuple(range(12 * lane, 12 * (lane + 1))))
                    for w in base.windows for lane in range(2))
    data = {f.name: getattr(base, f.name) for f in fields(ModelConfig)}
    data.update(windows=windows, cqf_buffer_packets=quota, cqf_gate_packets=quota)
    return BatchConfig(**data)


@dataclass(frozen=True)
class PublicPacket:
    packet_id: str
    flow_id: str
    ue_id: str
    generation: int
    deadline: int
    payload: int


@dataclass(frozen=True)
class Sent:
    packet_id: str
    attempt: int
    start: int
    end: int
    opportunity_id: str


@dataclass(frozen=True)
class Ack:
    packet_id: str
    attempt: int
    tick: int
    success: bool


@dataclass(frozen=True)
class Report:
    packet_id: str
    flow_id: str
    generation: int
    deadline: int
    release: int
    on_time: bool
    delivery: int | None


@dataclass(frozen=True)
class Observation:
    tick: int
    packets: tuple
    sent: tuple
    acks: tuple
    reports: tuple
    opportunities: tuple


def eligible(obs, config):
    last = {s.packet_id: s for s in obs.sent}
    acks = {(a.packet_id, a.attempt): a for a in obs.acks}
    ready = []
    for p in obs.packets:
        if p.generation > obs.tick or p.deadline < obs.tick:
            continue
        s = last.get(p.packet_id)
        if s is None:
            available = p.generation + config.preparation_ticks
        else:
            a = acks.get((p.packet_id, s.attempt))
            if a is None or a.success or s.attempt >= config.max_attempts:
                continue
            available = a.tick + config.preparation_ticks
        if available <= obs.tick:
            ready.append(p)
    return tuple(sorted(ready, key=lambda p: (p.deadline, p.packet_id)))


def legal_actions(obs, config):
    """One shared physical set, including every partial/idle assignment."""
    ready = eligible(obs, config)
    packets = {p.packet_id: p for p in ready}
    if (len(ready) + 1) ** len(obs.opportunities) > settings()['integration_budget']['action_enumeration_limit']:
        raise ValueError('action enumeration cap; no candidate truncation')
    result = []
    for action in product((None,) + tuple(packets), repeat=len(obs.opportunities)):
        chosen = [packets[pid] for pid in action if pid is not None]
        if len({p.packet_id for p in chosen}) != len(chosen) or len({p.ue_id for p in chosen}) != len(chosen):
            continue
        book = ResourceBook()
        ok = True
        for op, pid in zip(obs.opportunities, action):
            if pid is None:
                continue
            p = packets[pid]
            if (op.start_tick != obs.tick or config.optimistic_delivery(op.end_tick) > p.deadline
                    or book.admit(op, pid, p.ue_id, config.pdu_bits(p.payload))):
                ok = False
                break
        if ok:
            result.append(action)
    return tuple(result)


def edf(obs, actions):
    order = {p.packet_id: i for i, p in enumerate(sorted(obs.packets, key=lambda p: (p.deadline, p.packet_id)))}
    return min(actions, key=lambda a: (-sum(x is not None for x in a),
                                      tuple(order[x] if x is not None else 10**9 for x in a)))


def paced_edf(obs, actions):
    return edf(obs, tuple(a for a in actions if sum(x is not None for x in a) <= 1))


class BatchSimulator(Simulator):
    """Only the batch admission handler differs; physical events are inherited."""
    def __init__(self, config, outcomes, policy=edf):
        super().__init__(config, outcomes)
        self.policy = policy
        self.sent_public = []
        self.decisions = []
        self.processed_starts = set()

    def public_observation(self, tick, opportunities=()):
        if tick != self.now:
            raise ValueError('observe only current clock; no retrospective/future state query')
        # The packet population consists ONLY of executed GENERATE events.
        packets = tuple(PublicPacket(p.packet_id, p.flow_id, p.spec.ue_id, p.generation_tick,
                                     p.deadline_tick, p.spec.payload_bytes)
                        for p in sorted(self.packets.values(), key=lambda p: p.packet_id))
        acks = tuple(Ack(e['packet_id'], e['detail']['attempt'], e['tick'], e['detail']['success'])
                     for e in self.log if e['event'] == E.FEEDBACK.value
                     and not e['detail'].get('ignored') and e['tick'] <= tick)
        # Receiver-side reporting adapter: a dedicated serial reverse link.
        cfg = settings()['feedback']
        available, reports = 0, []
        for p in sorted(packets, key=lambda p: (p.deadline, p.packet_id)):
            available = max(available, p.deadline + cfg['terminal_report_delay_ticks']) + cfg['reverse_serialization_ticks']
            if available <= tick:
                physical = self.packets[p.packet_id]
                on_time = physical.delivery_tick is not None and physical.delivery_tick <= p.deadline
                reports.append(Report(p.packet_id, p.flow_id, p.generation, p.deadline, available,
                                      on_time, physical.delivery_tick if on_time else None))
        return Observation(tick, packets, tuple(self.sent_public), acks, tuple(reports), tuple(opportunities))

    def _handle(self, event):
        if event.kind != E.UL_OPPORTUNITY:
            return super()._handle(event)
        if event.tick in self.processed_starts:
            return
        self.processed_starts.add(event.tick)
        c = self.config
        ops = tuple(o for o in c.opportunities(event.tick) if o.start_tick == event.tick)
        obs = self.public_observation(event.tick, ops)
        actions = legal_actions(obs, c)
        action = tuple(self.policy(obs, actions))
        if action not in actions:
            raise ValueError('illegal joint action; no repair/fallback')
        # Validate every reservation in a scratch book, then commit atomically.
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
                attempt = 1 + sum(s.packet_id == pid for s in self.sent_public)
                self.sent_public.append(Sent(pid, attempt, event.tick, op.end_tick, op.opportunity_id))
                self._admission_pending.add(pid)
                self.queue.schedule(event.tick, E.TX_START, pid, end_tick=op.end_tick,
                                    opportunity_id=op.opportunity_id, attempt=attempt)
        self.decisions.append({'tick': event.tick, 'observation': obs, 'actions': actions, 'chosen': action})
        self.log.append({'packet_id': None, 'tick': event.tick, 'event': 'public_batch_decision',
                         'priority': event.priority, 'detail': {'action': action, 'legal_count': len(actions)}})

    def finish_reports(self, generation_horizon=None):
        self.run()
        cfg = settings()
        horizon = cfg['generation_horizon_ticks'] if generation_horizon is None else generation_horizon
        if any(p.generation_tick >= horizon for p in self.packets.values()):
            raise ValueError('trace outside declared generation window')
        serial_end = 0
        for p in sorted(self.packets.values(), key=lambda p: (p.deadline_tick, p.packet_id)):
            serial_end = max(serial_end, p.deadline_tick + cfg['feedback']['terminal_report_delay_ticks']) + cfg['feedback']['reverse_serialization_ticks']
        self.run(until_tick=max(self.now, horizon, serial_end))
        obs = self.public_observation(self.now)
        reward = terminal_reward(obs, horizon)
        return obs, reward


def terminal_reward(obs, generation_horizon):
    if obs.tick < generation_horizon or len(obs.reports) != len(obs.packets):
        raise ValueError('terminal reward not yet public/complete')
    if not obs.packets:
        raise ValueError('empty session has undefined P_s')
    return F(sum(r.on_time for r in obs.reports), len(obs.packets))


def project(config, jobs):
    """Independent discrete batch projection, no event objects or queue reads."""
    groups = {}
    for pid, entry, deadline, bits in jobs:
        boundary = config.cqf_boundary(entry)
        groups.setdefault(boundary, []).append((entry, pid, deadline, bits))
    delivered, dropped, late = [], [], []
    for boundary, group in sorted(groups.items()):
        accepted, used = 0, 0
        for entry, pid, deadline, bits in sorted(group):
            if accepted >= config.cqf_buffer_packets or used + bits > config.cqf_cycle_bits:
                dropped.append(pid)
            else:
                accepted += 1
                used += bits
                (delivered if boundary + config.cqf_cycle_ticks <= deadline else late).append(pid)
    return {'delivered': tuple(delivered), 'dropped': tuple(dropped), 'late': tuple(late)}


class ServiceVQ:
    def __init__(self, config):
        self.config = config

    def jobs(self, obs, action=None):
        c = self.config
        known = {p.packet_id: p for p in obs.packets}
        if any(p.generation > obs.tick for p in obs.packets):
            raise ValueError('future generation in VQ')
        if any(a.tick > obs.tick for a in obs.acks) or any(r.release > obs.tick for r in obs.reports):
            raise ValueError('future feedback in VQ')
        acks = {(a.packet_id, a.attempt): a for a in obs.acks}
        jobs = []
        seen = set()
        for s in obs.sent:
            if s.start > obs.tick or s.packet_id not in known:
                raise ValueError('future/unidentified local send')
            a = acks.get((s.packet_id, s.attempt))
            if a is not None and not a.success:
                continue
            if s.packet_id in seen:
                raise ValueError('duplicate success/pending job')
            seen.add(s.packet_id)
            p = known[s.packet_id]
            jobs.append(((p.packet_id, s.end + c.decode_ticks + c.forwarding_ticks,
                          p.deadline, c.wire_bits(p.payload)), F(1) if a else 1 - c.tb_failure_probability))
        if action is not None:
            if action not in legal_actions(obs, c):
                raise ValueError('VQ accepts only common legal actions')
            for op, pid in zip(obs.opportunities, action):
                if pid is not None:
                    if pid in seen:
                        raise ValueError('candidate duplicates pending/confirmed packet')
                    p = known[pid]
                    jobs.append(((pid, op.end_tick + c.decode_ticks + c.forwarding_ticks,
                                  p.deadline, c.wire_bits(p.payload)), 1 - c.tb_failure_probability))
        return jobs

    def value(self, obs, action=None):
        jobs = self.jobs(obs, action)
        fixed = [j for j, p in jobs if p == 1]
        uncertain = [(j, p) for j, p in jobs if p != 1]
        if 2 ** len(uncertain) > settings()['integration_budget']['probability_branch_limit']:
            raise ValueError('joint probability cap; no unknown-branch truncation')
        mean = F(0)
        for mask in product((False, True), repeat=len(uncertain)):
            weight, branch = F(1), list(fixed)
            for yes, (job, probability) in zip(mask, uncertain):
                weight *= probability if yes else 1 - probability
                if yes:
                    branch.append(job)
            mean += weight * len(project(self.config, branch)['delivered'])
        return mean

    def windows(self, obs):
        c = self.config
        ready = {p.packet_id for p in eligible(obs, c)}
        rows = []
        for p in obs.packets:
            options = [o for o in c.opportunities(p.deadline) if o.start_tick >= obs.tick
                       and o.start_tick >= p.generation + c.preparation_ticks
                       and c.optimistic_delivery(o.end_tick) <= p.deadline]
            # Local ACK eligibility is explicit; future readiness is not asserted.
            rows.append({'packet_id': p.packet_id, 'eligible_now': p.packet_id in ready,
                         'first_optimistic_service': min((c.cqf_boundary(o.end_tick+c.decode_ticks+c.forwarding_ticks) for o in options), default=None),
                         'last_service_boundary': p.deadline - c.cqf_cycle_ticks,
                         'opportunity_ids': tuple(o.opportunity_id for o in options)})
        return tuple(rows)

    def potential(self, obs, terminal=False):
        return F(0) if terminal else self.value(obs) / settings()['shaping']['normalizer']


def value_greedy(config):
    vq = ServiceVQ(config)
    def choose(obs, actions):
        best = max(vq.value(obs, action) for action in actions)
        return edf(obs, tuple(a for a in actions if vq.value(obs, a) == best))
    return choose


def periodic_fixture(horizon=None, event_ticks=()):
    cfg = settings()
    horizon = cfg['generation_horizon_ticks'] if horizon is None else horizon
    result = []
    for flow in cfg['flows']:
        arrivals = event_ticks if flow['kind'] == 'independent_process_event' else range(flow['phase'], horizon, flow['period'])
        for i, tick in enumerate(arrivals):
            if not 0 <= tick < horizon:
                raise ValueError('fixture generation outside horizon')
            result.append(PacketSpec(f"{flow['id']}:{i:04d}", tick, flow['deadline'], flow['payload'], flow['id'], flow['ue']))
    if any(b-a < cfg['flows'][-1]['minimum_interval'] for a,b in zip(event_ticks, event_ticks[1:])):
        raise ValueError('fixture violates event arrival envelope')
    return tuple(sorted(result, key=lambda p: (p.generation_tick, p.packet_id)))


class BatchEnvironment:
    """Actual reset/step interface; the learner never receives the physical core."""
    def __init__(self, config, specs, outcomes, *, guided=True, simulator_factory=BatchSimulator):
        self.config, self.specs, self.outcomes = config, tuple(specs), outcomes
        self.guided, self.factory = guided, simulator_factory
        self.sim = None

    def reset(self):
        if self.sim is not None:
            raise ValueError('one reset per instance; new reset is a charged new execution')
        self.requested = None
        self.sim = self.factory(self.config, self.outcomes, lambda obs, actions: self.requested)
        self.sim.add_trace(self.specs)
        self.sim.run(until_tick=0)
        self.done = False
        self.vq = ServiceVQ(self.config)
        self._advance()
        self.previous_potential = self.vq.potential(self.obs) if self.guided and not self.done else F(0)
        self.initial_potential = self.previous_potential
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
            raise ValueError('step requires a common legal action in an active environment')
        self.requested = tuple(action)
        event = self.sim.queue.pop()
        self.sim.now = event.tick
        self.sim._handle(event)
        self._advance()
        phi = self.vq.potential(self.obs, terminal=self.done) if self.guided else F(0)
        shaping = phi - self.previous_potential
        self.previous_potential = phi
        raw = self.raw_terminal_reward if self.done else F(0)
        return self.obs, raw + shaping, self.done, {'raw_reward': raw, 'shaping': shaping, 'actions': self.actions}


def select_action(actions, scores, *, greedy, uniform=F(0)):
    """Shared action IDs for greedy logits and categorical sampling weights.

    Scores are nonnegative weights (a caller can supply softmax outputs).
    The integration verifier supplies fixed quantiles, not random trajectories.
    """
    weights = tuple(F(s) for s in scores)
    if len(actions) != len(weights) or not actions or min(weights) < 0 or sum(weights) <= 0:
        raise ValueError('positive finite categorical mass required')
    if greedy:
        return actions[max(range(len(actions)), key=lambda i: weights[i])]
    if not 0 <= uniform < 1:
        raise ValueError('quantile outside [0,1)')
    threshold, cumulative = uniform * sum(weights), F(0)
    for action, weight in zip(actions, weights):
        cumulative += weight
        if threshold < cumulative:
            return action
    raise RuntimeError('categorical mass invariant')
