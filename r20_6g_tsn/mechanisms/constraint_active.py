"""Causal per-flow deadline constraints; frozen event physics and H unchanged.

Only returned ACKs and generated local packets enter the ledger. The simple
ACK label is exact only under the explicitly checked radio-only CQF spacing
conditions. Actual deliveries are evaluator/training reward labels, not state.
"""
from collections import defaultdict
from fractions import Fraction
import heapq
from ..env import R20Environment
from ..rl.interfaces import Observation
from .virtual_service import local_snapshot
from .retry_reserve import reserve_profile

ARMS = ('L0', 'L1', 'L2_Z', 'L2_E', 'L2_C')
GUIDED = ARMS[2:]


def label_conditions(c):
    starts = sorted(w.start_tick for w in c.windows)
    gaps = [b-a for a,b in zip(starts, starts[1:])] + [c.calendar_period_ticks+starts[0]-starts[-1]]
    # Equal durations, constant decoding/forwarding imply same enqueue spacing.
    return (len({w.end_tick-w.start_tick for w in c.windows}) == 1
            and min(gaps) > 2*c.cqf_cycle_ticks
            and c.feedback_ticks <= c.forwarding_ticks+c.cqf_cycle_ticks
            and c.wire_bits(c.payload_bytes) <= c.cqf_cycle_bits)


class DeadlineLedger:
    def __init__(self, c, targets):
        if not label_conditions(c):
            raise ValueError('ACK-only labels require certified CQF spacing/feedback conditions')
        self.c = c
        self.targets = {f:Fraction(str(e)) for f,e in targets.items()}
        if any(not 0 < e < 1 for e in self.targets.values()):
            raise ValueError('flow SLA must lie strictly between zero and one')
        self.known = {}; self.pending = []; self.acks = {}; self.feedback = {}
        self.Z = defaultdict(Fraction); self.E = defaultdict(Fraction)
        self.N = defaultdict(int); self.M = defaultdict(int)
        self.rows = []; self.clock = 0

    def epsilon(self, f):
        # Formal83 successor evaluation retains its historical .1 target.
        return self.targets.get(f, Fraction(1,10))

    def weight(self, f, arm):
        if arm == 'L2_Z': return self.Z[f]
        if arm == 'L2_E': return max(Fraction(0), self.E[f]-self.epsilon(f))
        if arm == 'L2_C': return max(Fraction(0), Fraction(self.M[f],self.N[f])-self.epsilon(f)) if self.N[f] else Fraction(0)
        return Fraction(0)

    def advance(self, snapshot):
        if type(snapshot.tick) is not int or snapshot.tick < self.clock:
            raise ValueError('nondecreasing integer clock required')
        for p in snapshot.packets:
            if p.generation_tick > snapshot.tick or p.deadline_tick <= p.generation_tick:
                raise ValueError('future or invalid local packet')
            if p.packet_id not in self.known:
                self.known[p.packet_id] = p
                heapq.heappush(self.pending,(p.deadline_tick,p.flow_id,p.packet_id))
            elif self.known[p.packet_id] != p: raise ValueError('packet identity changed')
        for r in snapshot.feedback:
            if r.tick > snapshot.tick or r.packet_id not in self.known:
                raise ValueError('future/unidentified feedback')
            key = (r.packet_id,r.attempt)
            if key in self.feedback and self.feedback[key] != r: raise ValueError('feedback changed')
            self.feedback[key] = r
            if r.success:
                prior = self.acks.get(r.packet_id)
                if prior is None or r.tick < prior.tick: self.acks[r.packet_id] = r
        start = len(self.rows)
        while self.pending and self.pending[0][0] <= snapshot.tick:
            deadline,flow,pid = heapq.heappop(self.pending); ids = [pid]
            while self.pending and self.pending[0][:2] == (deadline,flow):
                ids.append(heapq.heappop(self.pending)[2])
            misses = []
            for pid in ids:
                ack = self.acks.get(pid)
                entry = ack.tick-self.c.feedback_ticks+self.c.forwarding_ticks if ack else None
                delivery = self.c.cqf_boundary(entry)+self.c.cqf_cycle_ticks if ack else None
                if ack is None or ack.tick > deadline or delivery > deadline: misses.append(pid)
            n,m = len(ids),len(misses); e = self.epsilon(flow)
            before = self.Z[flow]; g = Fraction(m)-e*n
            self.Z[flow] = max(Fraction(0),before+g)
            self.E[flow] += (1-Fraction(3,4)**n)*(Fraction(m,n)-self.E[flow])
            self.N[flow] += n; self.M[flow] += m
            self.rows.append(dict(deadline_tick=deadline,reported_at_tick=snapshot.tick,flow_id=flow,
                packet_ids=ids,proxy_miss_ids=misses,N=n,M=m,epsilon=str(e),g=str(g),
                Z_before=str(before),Z_after=str(self.Z[flow]),EWMA_after=str(self.E[flow]),
                cumulative_after=str(Fraction(self.M[flow],self.N[flow]))))
        self.clock = snapshot.tick
        return self.rows[start:]


class ActiveEnvironment:
    def __init__(self,c,arm,targets):
        if arm not in ARMS: raise ValueError('unregistered arm')
        self.c,self.arm,self.targets = c,arm,targets
        self.base = R20Environment(c)

    def _observe(self,original):
        self.ledger.advance(local_snapshot(self.base))
        context = self.base._context; candidates = []; mask = list(original.action_mask)
        if context:
            for j,p in enumerate(context.candidates):
                h = reserve_profile(p,context,self.c)
                tier = 0 if h['last_nominal_success'] else 1 if h['last_retry_preserving_start'] else 2
                candidates.append(dict(action=j+1,packet_id=p.packet_id,flow_id=p.flow_id,tier=tier,
                    ready_tick=p.ready_tick,deadline_tick=p.deadline_tick,attempt_count=p.attempt_count,pdu_bits=p.pdu_bits,
                    weight=str(self.ledger.weight(p.flow_id,self.arm)),epsilon=str(self.ledger.epsilon(p.flow_id)),**h))
        if self.arm != 'L0' and candidates:
            tier = min(r['tier'] for r in candidates)
            mask[0] = tier == 2
            for r in candidates: mask[r['action']] = r['tier'] == tier
        history = [float(Fraction(r['weight'])/(1+Fraction(r['weight']))) for r in candidates]
        eps = [float(Fraction(r['epsilon'])) for r in candidates]
        history += [0.]*(4-len(history)); eps += [0.]*(4-len(eps))
        obs = Observation(original.tick,original.features+tuple(history+eps),tuple(mask),
                          original.candidate_ids,original.opportunity_id)
        flows = sorted(set(self.targets)|set(self.ledger.N)|{r['flow_id'] for r in candidates})
        weights = {f:str(self.ledger.weight(f,self.arm)) for f in flows}
        self.records.append(dict(tick=obs.tick,features=list(obs.features),original_mask=list(original.action_mask),
            mask=mask,candidates=candidates,weights=weights,settlement_end=len(self.ledger.rows)))
        self.observation = obs
        return obs

    def reset(self,scenario,*,seed=0):
        if not self.base.terminated: raise ValueError('complete drain before reset')
        self.ledger = DeadlineLedger(self.c,self.targets)
        self.records = []; self.cost_steps = []
        original,info = self.base.reset(scenario,seed=seed)
        return self._observe(original),info

    def step(self,action):
        o = self.observation
        if type(action) is not int or not 0 <= action < len(o.action_mask) or not o.action_mask[action]:
            raise ValueError('illegal action rejected; no silent repair')
        before = self.records[-1]; start = len(self.ledger.rows)
        original,reward,done,truncated,info = self.base.step(action)
        obs = self._observe(original)
        increments = defaultdict(Fraction)
        for r in self.ledger.rows[start:]: increments[r['flow_id']] += Fraction(r['g'])
        row = dict(tick=o.tick,next_tick=obs.tick,action=action,reward=reward,
            weights=before['weights'],increments={f:str(g) for f,g in increments.items()},
            settlement_start=start,settlement_end=len(self.ledger.rows),terminated=done)
        self.cost_steps.append(row)
        return obs,reward,done,truncated,dict(info,constraint_increments={f:float(g) for f,g in increments.items()},
            decision_multipliers={f:float(Fraction(g)) for f,g in before['weights'].items()})

    def report(self):
        report = self.base.report()
        report.update(active_arm=self.arm,active_targets={f:str(e) for f,e in self.ledger.targets.items()},
            active_observations=self.records,active_cost_steps=self.cost_steps,proxy_settlements=self.ledger.rows,
            final_debt={f:str(z) for f,z in self.ledger.Z.items()},
            scope='causal ACK labels under checked spacing; no future outcomes/state; no shadow')
        return report
