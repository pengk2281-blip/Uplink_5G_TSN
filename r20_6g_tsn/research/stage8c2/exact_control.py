"""Small nonanticipating control problems; independent of all RL/G2 helpers.

Exact Fraction arithmetic. Only currently generated packets are in the window.
The state branches on an outcome only after its feedback is known. We reject
windows too close for this simplified observed-state DP instead of making an
oracle decision. No background CQF arrivals, as in the frozen study profile.
"""
from dataclasses import dataclass, replace
from fractions import Fraction as F
from functools import lru_cache
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Timing:
    resolution: int
    windows: tuple
    calendar_period: int
    preparation: int
    decode: int
    feedback: int
    forwarding: int
    cqf_cycle: int
    cqf_phase: int
    capacity: int
    overhead_bytes: int
    max_attempts: int
    failure: F

    def delivery(self, start, duration):
        entry = start + duration + self.decode + self.forwarding
        return self.cqf_phase + ((entry-self.cqf_phase)//self.cqf_cycle+2)*self.cqf_cycle

    def opportunities(self, end):
        return tuple((s+k*self.calendar_period, d) for k in range(end//self.calendar_period+1)
                     for s,d in self.windows if s+k*self.calendar_period <= end)


def frozen_inputs():
    raw = json.loads((ROOT/'configs/study_profile.json').read_text(encoding='utf-8'))
    p = {k: r['value'] for k,r in raw['parameters'].items()}
    res = p['timebase_ticks_per_ms']
    # Convert recorded decimal ms once, then integer-only arithmetic.
    def tick(v):
        x = F(str(v))*res
        return (x.numerator*2+x.denominator)//(2*x.denominator)
    w = tuple((tick(x['start_ms']), tick(x['end_ms'])-tick(x['start_ms'])) for x in p['ul_resource_calendar'])
    budgets = []
    for x in p['ul_resource_calendar']:
        re = len(x['rb_indices'])*(x['symbols']*p['subcarriers_per_rb']-p['overhead_re_per_rb'])
        information = re*p['modulation_order']*F(str(p['target_code_rate']))
        budgets.append(information.numerator//information.denominator-p['tb_crc_bits'])
    if len(set(budgets)) != 1:
        raise ValueError('this small solver requires equal opportunity budgets')
    return Timing(res, w, tick(p['ul_calendar_period_ms']), tick(p['ue_preparation_ms']),
                  tick(p['decode_delay_ms']), tick(p['ack_delay_ms']), tick(p['forwarding_delay_ms']),
                  tick(p['cqf_cycle_ms']), tick(p['cqf_phase_ms']), budgets[0], p['l2_overhead_bytes'],
                  p['max_attempts'], F(str(p['tb_error_probability'])))


@dataclass(frozen=True)
class Packet:
    packet_id: str
    flow: int
    generation: int = 0
    deadline: int = 30720
    payload: int = 20
    ready: int = 7124
    attempts: int = 0
    success: bool = False


class ExactWindow:
    """Enumerate every causal deterministic policy's expected service vector.

    A stochastic branch represents future *model probability*, not an observed
    trace. Terminal success is deadline delivery, including CQF quantization.
    Packet identities, eligibility and payoff ordering are identical for every
    controller. Finite policies may be randomized by convex combinations.
    """
    def __init__(self, timing, packets, opportunities):
        self.timing, self.packets, self.ops = timing, tuple(packets), tuple(opportunities)
        if not self.ops or any(p.generation > self.ops[0][0] for p in self.packets):
            raise ValueError('no future arrivals may enter this known-packet window')
        if len({p.packet_id for p in packets}) != len(packets):
            raise ValueError('unique packet ids required')
        for (s,d),(s2,_) in zip(self.ops, self.ops[1:]):
            if s+d+timing.decode+timing.feedback > s2:
                raise ValueError('pending unobserved outcome requires a belief-state solver')
            if d+timing.decode+timing.forwarding+2*timing.cqf_cycle > s2-s:
                raise ValueError('CQF contention requires explicit queue-state enumeration')
        self.flows = max(p.flow for p in packets)+1
        self.initial = tuple((p.attempts, p.ready, p.success) for p in self.packets)
        self.counts = tuple(sum(p.flow == i for p in packets) for i in range(self.flows))
        self.frontier_states = 0
        self.dp_states = 0

    def legal(self, k, state):
        s,d = self.ops[k]
        return tuple(j for j,(p,(a,r,ok)) in enumerate(zip(self.packets,state))
                     if not ok and a < self.timing.max_attempts and r <= s
                     and (p.payload+self.timing.overhead_bytes)*8 <= self.timing.capacity
                     and self.timing.delivery(s,d) <= p.deadline)

    def branch(self, k, state, action, success):
        if action is None:
            return state
        s,d = self.ops[k]
        a,_,_ = state[action]
        next_ready = s+d+self.timing.decode+self.timing.feedback+self.timing.preparation
        new = list(state)
        new[action] = (a+1, next_ready, bool(success))
        return tuple(new)

    def service(self, state):
        return tuple(F(sum(ok and p.flow == i for p,(_,_,ok) in zip(self.packets,state)))
                     for i in range(self.flows))

    def vectors(self):
        p = self.timing.failure
        @lru_cache(None)
        def visit(k, state):
            self.frontier_states += 1
            if k == len(self.ops):
                return frozenset((self.service(state),))
            result = set(visit(k+1, state))  # idle remains admissible
            for a in self.legal(k,state):
                good = visit(k+1, self.branch(k,state,a,True))
                bad = visit(k+1, self.branch(k,state,a,False))
                for x in good:
                    for y in bad:
                        result.add(tuple((1-p)*u+p*v for u,v in zip(x,y)))
            return frozenset(result)
        return visit(0,self.initial)

    def solve(self, payoff):
        """Exact Bellman recursion for any terminal payoff, returning first action.

        Tie-break: smaller packet index, then idle; no history heuristic added.
        payoff takes terminal realized packet states, so reflected debt/burst
        objectives can be evaluated without confusing E[clip] with clip(E[]).
        """
        p = self.timing.failure
        @lru_cache(None)
        def visit(k,state):
            self.dp_states += 1
            if k == len(self.ops):
                return F(payoff(state)), None
            options = []
            for a in (*self.legal(k,state),None):
                if a is None:
                    score = visit(k+1,state)[0]
                else:
                    score = ((1-p)*visit(k+1,self.branch(k,state,a,True))[0]
                             +p*visit(k+1,self.branch(k,state,a,False))[0])
                options.append((score,a))
            best = max(x[0] for x in options)
            return next(x for x in options if x[0] == best)
        value,action = visit(0,self.initial)
        return dict(value=str(value), first_action=None if action is None else self.packets[action].packet_id,
                    memo_states=self.dp_states)

    def best_first_action_values(self, payoff):
        # Solve separately for each root action; child remains causal/adaptive.
        p = self.timing.failure
        @lru_cache(None)
        def visit(k,state):
            if k == len(self.ops):
                return F(payoff(state))
            vals = [visit(k+1,state)]
            for a in self.legal(k,state):
                vals.append((1-p)*visit(k+1,self.branch(k,state,a,True))+p*visit(k+1,self.branch(k,state,a,False)))
            return max(vals)
        result = {'idle': str(visit(1,self.initial))}
        for a in self.legal(0,self.initial):
            result[self.packets[a].packet_id] = str((1-p)*visit(1,self.branch(0,self.initial,a,True))
                                                   +p*visit(1,self.branch(0,self.initial,a,False)))
        return result


def terminal_history(window, state, z, b, y, epsilon, K, eta):
    z, b, y = list(z), list(b), list(y)
    overruns = [0]*window.flows
    for j in sorted(range(len(window.packets)), key=lambda j: (window.packets[j].generation,window.packets[j].packet_id)):
        i = window.packets[j].flow
        miss = int(not state[j][2])
        z[i] = max(F(0), z[i]+miss-epsilon[i])
        b[i] = b[i]+1 if miss else 0
        e = int(b[i] > K[i])
        y[i] = max(F(0), y[i]+e-eta[i])
        overruns[i] += e
    return tuple(z),tuple(b),tuple(y),tuple(overruns)


def history(bits, epsilon=F(1,10), K=1, eta=F(1,10)):
    z,ewma,y,b,e = F(0),F(0),F(0),0,0
    for m in bits:
        z=max(F(0),z+m-epsilon)
        ewma=(ewma+m)/2
        b=b+1 if m else 0
        over=int(b>K)
        y=max(F(0),y+over-eta)
        e+=over
    return dict(Z=z, EWMA=ewma, cumulative=F(sum(bits),len(bits)), b=b, Y=y, overruns=e)


def dominates_randomized_pair(a,b,target):
    """Find rational alpha with alpha*a+(1-alpha)*b >= target (2-D examples).
    Coordinates are *signed* net constraint surpluses. No positive-part trick.
    """
    lo,hi=F(0),F(1)
    for u,v,t in zip(a,b,target):
        if u==v:
            if v<t:return None
        elif u>v:lo=max(lo,(t-v)/(u-v))
        else:hi=min(hi,(t-v)/(u-v))
    return lo if lo<=hi else None
