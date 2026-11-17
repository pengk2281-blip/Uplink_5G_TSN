"""Equal-size forward-only policy interface; no optimizer or update runner."""
import math
import numpy as np
import torch
from torch import nn

from .engine import SPEC,C,MS,H,T,flow_ids,knowledge,legal_actions,window,decision,periodic_messages
from .projection import state_projection,action_projection
from .controls import wire_finish,remaining_attempt_budgets


def sample_index(logits, u):
    if not 0 <= u < 1:
        raise ValueError('categorical key outside [0,1)')
    x = np.asarray(logits,dtype=float)
    if x.ndim != 1 or not len(x) or not np.isfinite(x).all():
        raise ValueError('finite logits required')
    p = np.exp(x-x.max())
    p /= p.sum()
    return min(int(np.searchsorted(np.cumsum(p),u,side='right')),len(x)-1)


def features(obs, actions, arm):
    if arm not in SPEC['policy']['arms'] or tuple(actions) != legal_actions(obs):
        raise ValueError('common action/arm interface')
    allocated, confirmed, _, fatal, live = knowledge(obs)
    released = {r.mid for r in obs.reports}
    messages = tuple(m for m in obs.messages if m.deadline > obs.tick or m.mid not in released)
    projected = state_projection(obs) if arm != 'history' else None
    rows = []
    for m in messages:
        pending = sum(any(p.mid == m.mid for p in tb.parts) and not any(s is True for s in tb.outcomes) for tb in obs.tbs)
        common = ((obs.tick-m.generation)/(6*MS),(m.deadline-obs.tick)/(6*MS),m.size/200,
                  len(confirmed[m.mid])/m.size,len(allocated[m.mid])/m.size,pending/8)
        identity = tuple(float(m.flow == f) for f in flow_ids())
        if arm == 'history':
            remaining = len(remaining_attempt_budgets(obs,m))
            slots = sum(wire_finish(i)<=m.deadline for i in range(obs.index,obs.index+16))
            associated = [tb for tb in obs.tbs if any(p.mid == m.mid for p in tb.parts)]
            failures = sum(s is False for tb in associated for s in tb.outcomes)
            sends = [end for tb in associated for end in tb.ends]
            extra = (remaining/8,(slots-remaining)/12,failures/8,
                     (obs.tick-max(sends))/MS if sends else 0.)
        else:
            e,slack,density,feasible = projected['per_message'][m.mid]
            extra = (e/6,slack/6,density,feasible)
        rows.append(common+identity+extra)
    if not rows:
        rows = [(0.,)*20]
    lookup = {m.mid:i for i,m in enumerate(messages)}
    selection, action_rows = [], []
    for action in actions:
        mids = {p.mid for cmd in action for p in cmd.parts}
        selection.append(tuple(float(m.mid in mids) for m in messages) if messages else (0.,))
        retry = sum(any(tb.tbid == cmd.tbid for tb in obs.tbs) for cmd in action)
        nbytes = sum(p.size for cmd in action for p in cmd.parts)
        urgent = sum(m.mid in mids and m.deadline <= obs.tick+MS for m in messages)
        common = (len(action)/4,nbytes/124,retry/4,len(mids)/8,
                  sum((m.deadline-obs.tick)/MS for m in messages if m.mid in mids)/24,
                  max((m.size for m in messages if m.mid in mids),default=0)/200,
                  urgent/4,(43*len(action)-nbytes-12*sum(len(c.parts) for c in action))/172)
        if arm == 'VQ_guided':
            v,_ = action_projection(obs,action)
            base = projected['vector']
            extra = (v[0]-base[0],v[1]-base[1],v[2],v[3]-base[3])
        else:
            selected = [m for m in messages if m.mid in mids]
            extra = (sum(m.size for m in selected)/1600,
                     sum(len(confirmed[m.mid]) for m in selected)/1600,
                     sum(m.deadline <= obs.tick+MS for m in selected)/8,
                     nbytes/max(1,sum(m.size for m in obs.messages)))
        action_rows.append(common+extra)
    next_tick = decision(obs.index+1)
    registered = [m for m in periodic_messages() if obs.tick < m.generation <= next_tick]
    future_counts = [sum(m.flow.endswith('/'+k) for m in registered)/2 for k in ('A0','A1','B0','B1')]
    hazards = []
    for g in range(2):
        last = max((m.generation for m in obs.messages if m.flow == f'g{g}/E1'),default=0)
        exposure = max(0,next_tick-max(obs.tick,last+10*MS))
        hazards.append(-math.expm1(-exposure/(10*MS)))
    mlookup = {m.mid:m for m in obs.messages}
    report_rates = []
    for kinds in (('A0','A1'),('B0','B1'),('E1',)):
        reports = [r for r in obs.reports if mlookup[r.mid].flow.split('/')[-1] in kinds]
        report_rates.append(sum(r.timely for r in reports)/len(reports) if reports else 0.)
    global_x = (obs.tick/H,(obs.tick%(4*MS))/(4*MS),(obs.tick%T)/T,*future_counts,*hazards,
                sum(r.timely for r in obs.reports)/len(obs.reports) if obs.reports else 0.,
                len(live)/10,len(obs.tbs)/400,len(obs.reports)/200,*report_rates)
    if len(global_x) != 16:
        raise ValueError('feature dimension')
    return tuple(torch.tensor(np.clip(x,-6,6),dtype=torch.float64)
                 for x in (rows,global_x,selection,action_rows))


class Policy(nn.Module):
    def __init__(self, seed):
        super().__init__()
        torch.manual_seed(seed)
        self.encoder = nn.Sequential(nn.Linear(20,32),nn.Tanh(),nn.Linear(32,16),nn.Tanh())
        self.actor = nn.Sequential(nn.Linear(60,32),nn.Tanh(),nn.Linear(32,1))
        self.critic = nn.Sequential(nn.Linear(32,32),nn.Tanh(),nn.Linear(32,1))
        self.double()
        nn.init.normal_(self.actor[-1].weight,mean=0.,std=.01)
        nn.init.zeros_(self.actor[-1].bias)

    def forward(self,data):
        x,g,selection,a = data
        embedding = self.encoder(x)
        context = torch.cat((embedding.mean(0),g))
        selected = selection@embedding
        logits = self.actor(torch.cat((selected,context.expand(len(a),-1),a),1)).flatten()
        return logits,self.critic(context).squeeze()


def choose(model,obs,actions,arm,u):
    with torch.no_grad():
        logits,value = model(features(obs,actions,arm))
    return actions[sample_index(logits.cpu().numpy(),u)]


def constraint_component(value, reference, presence=1.):
    # Use precisely the same floating boundary as deployment qualification.
    return (value-(reference-.01))/presence


def terminal_signals(env, reference, multipliers):
    """Full-tail objective and individual constraints from released reports only."""
    if not env.done:
        raise ValueError('terminal feedback not fully released')
    obs = env.observe()
    messages = {m.mid:m for m in obs.messages}
    reports = {r.mid:r for r in obs.reports}
    if set(messages) != set(reports):
        raise ValueError('terminal source/report ledger incomplete')
    raw = sum(r.timely for r in reports.values())/len(messages) if messages else 0.
    per_flow, constraints = {}, {}
    event_presence = -math.expm1(-(H-10*MS-1)/(10*MS))
    for f in flow_ids():
        rows = [r for mid,r in reports.items() if messages[mid].flow == f]
        per_flow[f] = sum(r.timely for r in rows)/len(rows) if rows else None
        presence = event_presence if f.endswith('/E1') else 1.
        constraints[f] = constraint_component(per_flow[f],reference[f],presence) if rows else 0.
    return {'raw':raw,'per_flow':per_flow,'constraints':constraints,
            'lagrangian':raw+sum(multipliers.get(f,0.)*constraints[f] for f in flow_ids())}


def multiplier_update(old, flow_batch_means, reference):
    return {f:max(0.,old.get(f,0.)+.05*(reference[f]-.01-flow_batch_means[f]))
            if flow_batch_means.get(f) is not None else old.get(f,0.) for f in flow_ids()}
