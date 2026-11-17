"""Five controls on the exact same service/action/public-information interface."""
import math
from itertools import product
from .engine import SPEC,MS,T,C,knowledge,legal_actions,window,decision
from .projection import (state_projection,action_projection,transition,planning_future,forecast_radio_bits)


def wire_finish(index):
    arrival = window(index)[1]+C['decode']+C['forward']
    return (arrival//T+1)*T+T


def remaining_attempt_budgets(obs, m):
    allocated,confirmed,_,_,_ = knowledge(obs)
    pending = [2-len(tb.ends) for tb in obs.tbs
               if any(p.mid == m.mid for p in tb.parts) and not any(s is True for s in tb.outcomes)]
    return tuple(pending)+(2,)*math.ceil((m.size-len(allocated[m.mid]))/31)


def probability_by_slots(attempt_budgets, slots):
    """Convolution of completion time, excluding the failed-mandatory-TB mass."""
    distribution = {0:1.}
    for allowed in attempt_budgets:
        nxt = {}
        for used,mass in distribution.items():
            for attempts in range(1,allowed+1):
                if used+attempts <= slots:
                    nxt[used+attempts] = nxt.get(used+attempts,0.)+mass*(.1**(attempts-1))*.9
        distribution = nxt
    return sum(distribution.values())


def completion_probability(obs,m):
    allocated,confirmed,decoded,fatal,live = knowledge(obs)
    if len(confirmed[m.mid]) == m.size:
        return float(((decoded[m.mid]+C['forward'])//T+1)*T+T <= m.deadline)
    if m.mid not in live:
        return 0.
    slots = sum(wire_finish(i)<=m.deadline for i in range(obs.index,obs.index+16))
    return probability_by_slots(remaining_attempt_budgets(obs,m),slots)


def ranks(obs, kind):
    allocated, confirmed, _, fatal, live = knowledge(obs)
    result = {}
    for m in obs.messages:
        if m.mid not in live:
            continue
        work = len(remaining_attempt_budgets(obs,m))
        # Source-deadline slack in physical opportunities, not fragment reward.
        slots = sum(wire_finish(i)<=m.deadline for i in range(obs.index,obs.index+16))
        if kind == 'fixed_priority':
            rank = (m.flow.endswith('/E1'),m.deadline,m.generation,m.mid)
        else:
            rank = (slots-work,m.deadline,work,m.mid)
        result[m.mid] = rank
    return result


def simple_control(obs, actions, kind='window_work'):
    rank = ranks(obs,kind)
    order = {mid:i for i,mid in enumerate(sorted(rank,key=rank.get))}
    def key(action):
        served = sorted({p.mid for c in action for p in c.parts if p.mid in order},key=order.get)
        # Lexicographic priority over served live messages; then work conserving.
        mask = tuple(-int(mid in served) for mid in sorted(order,key=order.get))
        return mask+(-len(action),-sum(p.size for c in action for p in c.parts),repr(action))
    return min(actions,key=key)


def completion_marginal(obs, actions):
    def score(action):
        value = 0.
        for bits in product((False,True),repeat=len(action)):
            weight = math.prod(.9 if b else .1 for b in bits)
            state = transition(obs,action,bits)
            value += weight*sum(completion_probability(state,m) for m in state.messages)
        return (value,len(action),sum(p.size for c in action for p in c.parts))
    return max(actions,key=score)


def vq_control(obs, actions):
    def key(a):
        v,_ = action_projection(obs,a)
        return (v[0],v[3],-v[2],len(a))
    return max(actions,key=key)


def short_planner(obs, actions):
    future = [planning_future(obs,s) for s in range(SPEC['controls']['planner_scenarios'])]
    def score(root_action):
        total = 0.
        for s in range(SPEC['controls']['planner_scenarios']):
            state, a = obs, root_action
            for depth in range(SPEC['controls']['planner_groups']):
                bits = forecast_radio_bits(obs.tick,s,depth,a)
                state = transition(state,a,bits,future[s])
                if depth+1 < SPEC['controls']['planner_groups']:
                    a = simple_control(state,legal_actions(state),'window_work')
            # Same public optimistic whole-message tail, not successful fragments.
            projected = state_projection(state)
            total += len(projected['delivered'])
        return (total/SPEC['controls']['planner_scenarios'],len(root_action))
    return max(actions,key=score)


CONTROLS = {
    'fixed_priority':lambda o,a:simple_control(o,a,'fixed_priority'),
    'window_work':lambda o,a:simple_control(o,a,'window_work'),
    'completion_marginal':completion_marginal,
    'VQ_rule':vq_control,
    'short_planner':short_planner,
}
