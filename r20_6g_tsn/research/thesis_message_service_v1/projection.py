"""Public-history optimistic message projection; independent wire ledger."""
from collections import Counter
from dataclasses import replace
from functools import lru_cache
from itertools import product
import math

from .engine import (C,R,W,MS,T,H,SPEC,Message,TB,Observation,knowledge,window,
                     decision,charge,periodic_messages,quantile)


def wire_reference(jobs):
    """Independent chronological frame ledger, not the Environment event heap."""
    if not jobs:
        return {}, (), 0
    arrivals = {}
    for m, tick in jobs:
        arrivals.setdefault(tick, []).append(m)
    last = max(m.deadline for m,_ in jobs)
    times = sorted(set(arrivals) | set(range(0,last+2*T,T)))
    stage, delivered, gates, drops = [], {}, [], 0
    for tick in times:
        if tick in arrivals:
            old_q, new_q = ((tick+T-1)//T)*T, (tick//T+1)*T
            stage = [(a,m) for a,m in stage if old_q+T <= m.deadline]
            for m in sorted(arrivals[tick],key=lambda m:(m.deadline,m.generation,m.mid)):
                if new_q+T > m.deadline:
                    continue
                if len(stage) >= W['staging_frames']:
                    drops += 1
                else:
                    stage.append((tick,m))
        if tick % T == 0:
            stage = [(a,m) for a,m in stage if tick+T <= m.deadline]
            sent, bits = [], 0
            for arrival,m in sorted(stage,key=lambda x:(x[1].deadline,x[1].generation,x[1].mid)):
                needed = (m.size+W['frame_overhead'])*8
                if arrival < tick and len(sent) < W['quota'] and bits+needed <= W['cycle_bits']:
                    sent.append(m.mid)
                    bits += needed
                    delivered[m.mid] = tick+T
            stage = [(a,m) for a,m in stage if m.mid not in sent]
            gates.append((tick,tuple(sent),bits,len(stage)))
    return delivered, tuple(gates), drops


@lru_cache(maxsize=256)
def state_projection(obs):
    allocated, confirmed, decoded, fatal, live = knowledge(obs)
    jobs, earliest = [], {}
    for m in obs.messages:
        if len(confirmed[m.mid]) == m.size:
            end = decoded[m.mid]
        elif m.mid in live:
            pending = sum(1 for tb in obs.tbs if any(p.mid == m.mid for p in tb.parts)
                          and not any(x is True for x in tb.outcomes))
            k = pending+math.ceil((m.size-len(allocated[m.mid]))/31)
            if k < 1:
                raise ValueError('missing work but zero remaining TBs')
            end = window(obs.index+k-1)[1]+C['decode']
        else:
            earliest[m.mid] = None
            continue
        arrival = end+C['forward']
        jobs.append((m,arrival))
        earliest[m.mid] = end
    delivered, gates, drops = wire_reference(jobs)
    density = Counter((arrival//T+1)*T for m,arrival in jobs)
    per_message = {}
    for m in obs.messages:
        e = earliest.get(m.mid)
        last_q = ((m.deadline-T)//T)*T
        arrival = e+C['forward'] if e is not None else None
        per_message[m.mid] = ((e-obs.tick)/MS if e is not None else -1.,
                              (last_q-arrival)/MS if arrival is not None else -6.,
                              density[(arrival//T+1)*T]/8 if arrival is not None else 0.,
                              float(m.mid in delivered))
    n, total_bytes = max(1,len(obs.messages)), max(1,sum(m.size for m in obs.messages))
    vector = (len(delivered)/n,(len(obs.messages)-len(delivered))/n,
              max(density.values(),default=0)/8,
              sum(m.size for m in obs.messages if m.mid in delivered)/total_bytes)
    return {'vector':vector,'per_message':per_message,'delivered':delivered,'jobs':tuple(jobs),
            'gates':gates,'drops':drops,'density':dict(density)}


def transition(obs, action, outcomes, future=(), count_model=True):
    """Counterfactual public successor, never an actual hidden Environment copy."""
    if count_model:
        charge('model')
    if len(action) != len(outcomes):
        raise ValueError('one outcome per TB')
    _, end = window(obs.index)
    next_index = obs.index+1
    tick = decision(next_index)
    if end+C['decode']+C['feedback'] > tick:
        raise ValueError('forecast exposes ACK before release')
    tbs = {tb.tbid:tb for tb in obs.tbs}
    for cmd, success in zip(action,outcomes):
        old = tbs.get(cmd.tbid,TB(cmd.tbid,cmd.ue,cmd.parts,(),()))
        if len(old.ends) >= 2 or old.parts != cmd.parts:
            raise ValueError('forecast retry identity')
        tbs[cmd.tbid] = replace(old,ends=old.ends+(end,),outcomes=old.outcomes+(bool(success),))
    known = {m.mid:m for m in obs.messages}
    known.update((m.mid,m) for m in future if obs.tick < m.generation <= tick)
    return Observation(tick,next_index,tuple(sorted(known.values())),tuple(tbs[k] for k in sorted(tbs)),obs.reports)


@lru_cache(maxsize=256)
def action_projection(obs, action):
    accum, mass, detail = [0.]*4, 0., []
    for bits in product((False,True),repeat=len(action)):
        charge('projection')
        weight = math.prod(.9 if b else .1 for b in bits)
        successor = transition(obs,action,bits,count_model=False)
        value = state_projection(successor)['vector']
        mass += weight
        accum = [x+weight*y for x,y in zip(accum,value)]
        detail.append((bits,weight,value))
    if len(detail) > SPEC['projection']['branch_cap'] or abs(mass-1) > 1e-12:
        raise ValueError('joint outcome probability ledger')
    return tuple(accum),tuple(detail)


def planning_future(obs, scenario):
    """Registered periods and conditionally sampled unseen E, independent domain."""
    future = [m for m in periodic_messages() if m.generation > obs.tick]
    for g in range(2):
        flow = f'g{g}/E1'
        last = max((m.generation for m in obs.messages if m.flow == flow),default=0)
        base, i = max(obs.tick,last+10*MS), 0
        while base < H:
            u = quantile('planning-event',obs.tick,scenario,g,i)
            arrival = base+math.ceil(-math.log1p(-u)*10*MS)
            if arrival >= H:
                break
            z = min(2,int(3*quantile('planning-size',obs.tick,scenario,g,i)))
            future.append(Message(f'{flow}:model:{scenario}:{arrival}',flow,f'g{g}/A1',arrival,arrival+6*MS,(100,150,200)[z]))
            base, i = arrival+10*MS, i+1
    return tuple(future)


def forecast_radio_bits(root_tick, scenario, depth, action):
    return tuple(quantile('planning-radio',root_tick,scenario,depth,c.ue)<.9 for c in action)
