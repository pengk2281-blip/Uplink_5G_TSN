"""Public-only contract scores; no environment instance or actual future input."""
from collections import Counter
from fractions import Fraction
from functools import lru_cache
from itertools import product
import math
import numpy as np
import torch
from torch import nn
from ..thesis_message_service_v1 import engine as E, controls as C, interfaces as F, projection as V

FLOWS = E.flow_ids()
PRESENCE = {f: -math.expm1(-(E.H-10*E.MS-1)/(10*E.MS)) if f.endswith('/E1') else 1. for f in FLOWS}
BUDGET = None


def check():
    if BUDGET is not None: BUDGET.check()


def count(kind, n=1):
    if BUDGET is not None: BUDGET.cost[kind] = BUDGET.cost.get(kind, 0)+n


def clear():
    for f in (E.knowledge, E.legal_actions, V.state_projection, V.action_projection, futures, weights, slots):
        f.cache_clear()


@lru_cache(maxsize=8192)
def probability(budgets, available):
    distribution = {0: Fraction(1)}
    for allowed in budgets:
        nxt = {}
        for used, mass in distribution.items():
            for attempts in range(1, allowed+1):
                if used+attempts <= available:
                    t = used+attempts
                    nxt[t] = nxt.get(t, Fraction(0))+mass*Fraction(1, 10)**(attempts-1)*Fraction(9, 10)
        distribution = nxt
    return sum(distribution.values(), Fraction(0))


@lru_cache(maxsize=4096)
def futures(tick, messages):
    # Original forecast reads only tick/messages; no actual Environment is passed.
    public = E.Observation(tick, 0, messages, (), ())
    future = tuple(V.planning_future(public, s) for s in range(4))
    known = Counter(m.flow for m in messages)
    totals = []
    for seq in future:
        c = known+Counter(m.flow for m in seq)
        totals.append(tuple(c[f] for f in FLOWS))
    return future, tuple(totals)


@lru_cache(maxsize=8192)
def weights(tick, messages, z):
    _, totals = futures(tick, messages)
    raw = sum(1/sum(v) for v in totals)/4
    by_flow = tuple(raw+z[j]/PRESENCE[f]*sum(1/v[j] if v[j] else 0. for v in totals)/4
                    for j, f in enumerate(FLOWS))
    return raw, by_flow


@lru_cache(maxsize=8192)
def slots(index, deadline):
    return sum(C.wire_finish(i) <= deadline for i in range(index, index+16))


def conflict(obs, actions):
    messages = {m.mid: m for m in obs.messages}
    flags = {}
    for action in actions:
        for cmd in action:
            if cmd.ue not in ('g0/A1', 'g1/A1'): continue
            mark = flags.setdefault(cmd.ue, set())
            for p in cmd.parts:
                m = messages[p.mid]
                if m.flow.endswith('/E1'): mark.add('E')
                elif m.flow == cmd.ue: mark.add('P')
    return any(mark == {'E', 'P'} for mark in flags.values())


def context(obs):
    allocated, confirmed, decoded, fatal, live = E.knowledge(obs)
    pending = {m.mid: {} for m in obs.messages}
    existing = {tb.tbid: tb for tb in obs.tbs}
    for tb in obs.tbs:
        if any(x is True for x in tb.outcomes): continue
        for p in tb.parts: pending[p.mid][tb.tbid] = 2-len(tb.ends)
    reports = {r.mid: r.timely for r in obs.reports}
    return {m.mid: (m, len(allocated[m.mid]), len(confirmed[m.mid]), decoded.get(m.mid),
                    m.mid in fatal, pending[m.mid], reports.get(m.mid)) for m in obs.messages}, existing


def p_after(item, index, command=None, success=None, existing=None):
    m, allocated, confirmed, decoded, fatal, pending0, reported = item
    if reported is not None: return Fraction(int(reported))
    pending = pending0
    if command is not None:
        parts = [p for p in command.parts if p.mid == m.mid]
        if parts:
            pending = dict(pending0)
            old = existing.get(command.tbid)
            if old is None: allocated += sum(p.size for p in parts)
            if success:
                confirmed += sum(p.size for p in parts)
                decoded = max(decoded or 0, E.window(index)[1]+E.C['decode'])
                pending.pop(command.tbid, None)
            else:
                attempts = (len(old.ends) if old else 0)+1
                pending[command.tbid] = 2-attempts
                fatal = fatal or attempts == 2
    if confirmed == m.size:
        return Fraction(int(((decoded+E.C['forward'])//E.T+1)*E.T+E.T <= m.deadline))
    if fatal or m.deadline <= E.decision(index+1): return Fraction(0)
    budgets = tuple(pending.values())+(2,)*math.ceil((m.size-allocated)/31)
    return probability(budgets, slots(index+1, m.deadline))


def d_scores(obs, actions, z):
    """Exact rational 0.9 model, additive UE marginal; both scoring channels."""
    check()
    ctx, existing = context(obs)
    raw, wf = weights(obs.tick, obs.messages, tuple(z))
    coeff = {f: Fraction.from_float(wf[j]) for j, f in enumerate(FLOWS)}
    cr = Fraction.from_float(raw)
    cmds = {c for a in actions for c in a}
    increments = {}
    # Only selected constituents can change relative to the common idle successor.
    for cmd in cmds:
        dz, d0 = Fraction(0), Fraction(0)
        for mid in {p.mid for p in cmd.parts}:
            item = ctx[mid]
            old = p_after(item, obs.index)
            new = (Fraction(1,10)*p_after(item, obs.index, cmd, False, existing)
                   +Fraction(9,10)*p_after(item, obs.index, cmd, True, existing))
            delta = new-old
            dz += coeff[item[0].flow]*delta
            d0 += cr*delta
        increments[cmd] = dz, d0
    count('analytic_command_outcomes', 2*len(cmds))
    exact_z = [sum((increments[c][0] for c in a), Fraction(0)) for a in actions]
    exact_0 = [sum((increments[c][1] for c in a), Fraction(0)) for a in actions]
    chosen = max(range(len(actions)), key=lambda j: (exact_z[j], len(actions[j]), sum(p.size for c in actions[j] for p in c.parts)))
    return np.array([float(x) for x in exact_z]), np.array([float(x) for x in exact_0]), chosen


def audit_d(obs, actions, z, scores):
    """Independent joint branch enumeration using the frozen original formula."""
    raw, wf = weights(obs.tick, obs.messages, tuple(z))
    co = dict(zip(FLOWS, wf))
    reported = {r.mid: r.timely for r in obs.reports}
    def value(state):
        ps = [(m.flow, float(reported[m.mid]) if m.mid in reported else C.completion_probability(state,m)) for m in state.messages]
        return sum(co[f]*p for f,p in ps), raw*sum(p for f,p in ps)
    idle = value(V.transition(obs, (), ()))
    independent = []
    for action in actions:
        check(); a = b = 0.
        for bits in product((False,True), repeat=len(action)):
            mass = math.prod(.9 if bit else .1 for bit in bits)
            x, y = value(V.transition(obs, action, bits))
            a += mass*x; b += mass*y
        independent.append((a-idle[0], b-idle[1]))
    err = max(abs(independent[i][j]-scores[j][i]) for i in range(len(actions)) for j in (0,1))
    tol = 1e-10*max(1,len(obs.messages))
    if err > tol: raise RuntimeError('weighted decomposition / joint successor mismatch')
    chosen = scores[2]
    regret = max(a for a,b in independent)-independent[chosen][0]
    if regret > 2*tol: raise RuntimeError('D selected a nonmaximal weighted joint score')
    return {'max_score_error':err, 'tolerance':tol, 'selected_score_regret':regret, 'actions':len(actions)}


def tail_counts(state):
    projected = V.state_projection(state)['delivered']
    reports = {r.mid:r.timely for r in state.reports}
    counts = Counter(m.flow for m in state.messages if reports.get(m.mid, m.mid in projected))
    return tuple(counts[f] for f in FLOWS)


def p_scores(obs, actions, z):
    check(); future, totals = futures(obs.tick, obs.messages)
    qz, q0 = np.zeros(len(actions)), np.zeros(len(actions))
    for i, root in enumerate(actions):
        for s in range(4):
            check(); state, action = obs, root
            for depth in range(12):
                bits = V.forecast_radio_bits(obs.tick, s, depth, action)
                state = V.transition(state, action, bits, future[s])
                if depth < 11:
                    aa = E.legal_actions(state)
                    action = aa[d_scores(state, aa, z)[2]]
            d = tail_counts(state); n = totals[s]
            raw = sum(d)/sum(n)
            # Omitted future numerator and boundary terms are root-action constants.
            weighted = raw+sum(z[j]*d[j]/(PRESENCE[f]*n[j]) for j,f in enumerate(FLOWS) if n[j])
            q0[i] += raw/4; qz[i] += weighted/4
    chosen = max(range(len(actions)), key=lambda j:(qz[j],len(actions[j]),sum(p.size for c in actions[j] for p in c.parts)))
    count('planner_roots', 1); count('planner_root_actions',len(actions))
    return qz, q0, chosen


def scores(obs, actions, z, method):
    g = conflict(obs,actions)
    planned = method == 'P' or (method == 'H' and g)
    value = p_scores(obs,actions,z) if planned else d_scores(obs,actions,z)
    return value, g, planned


def rank_weights(q):
    q = np.asarray(q)
    delta = q[:,None]-q[None,:]
    weights = np.where(delta>1e-10,delta,0.)
    return weights/weights.sum() if weights.sum() else weights


def rank_loss(logits, q):
    delta = q[:,None]-q[None,:]; mask = delta>1e-10
    if not mask.any(): return logits.sum()*0
    return (delta[mask]*torch.nn.functional.softplus(-(logits[:,None]-logits[None,:])[mask])).sum()/delta[mask].sum()


def features(obs, actions, z):
    data = F.features(obs,actions,'history')
    return (data[0],torch.cat((data[1],torch.tensor([v/(1+v) for v in z],dtype=torch.float64))),data[2],data[3])


class Policy(F.Policy):
    def __init__(self,seed):
        super().__init__(seed)
        self.actor[0] = nn.Linear(70,32,dtype=torch.float64)
        self.critic[0] = nn.Linear(42,32,dtype=torch.float64)


def terminal(env, ref, z):
    sig = F.terminal_signals(env,ref,{})
    obs = env.observe(); msgs = {m.mid:m for m in obs.messages}; reports = {r.mid:r for r in obs.reports}
    if set(msgs)!=set(reports): raise RuntimeError('incomplete terminal report ledger')
    g = {}
    for f in FLOWS:
        rr = [r for mid,r in reports.items() if msgs[mid].flow == f]
        g[f] = ((ref[f]-.01)-sum(r.timely for r in rr)/len(rr))/PRESENCE[f] if rr else 0.
        if abs(g[f]+sig['constraints'][f])>1e-14: raise RuntimeError('normalized contract differs from original acceptance')
    value = sig['raw']-sum(z[j]*g[f] for j,f in enumerate(FLOWS))
    return {**sig,'g':g,'U_Z':value}


def dual(z, signals):
    return [max(0.,z[j]+sum(s['g'][f] for s in signals)/len(signals)) for j,f in enumerate(FLOWS)]
