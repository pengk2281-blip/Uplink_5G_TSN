"""Paired offline G4 interventions; private future data never reach observers."""
from collections import Counter
from fractions import Fraction as F
from itertools import combinations
import hashlib
from math import ceil
from rl_training.stage8c4_runtime import torch
from r20_6g_tsn.model.config import load_model_config
from r20_6g_tsn.research.stage8c4.common import simulate, metrics
from r20_6g_tsn.research.stage8c4_analysis.exact import Window
from r20_6g_tsn.research.stage8c4_analysis.run import load
from .common import *

def future_tape(scenario, prefix, replica):
    """Packet/attempt keyed CRN. All observations preceding intervention fixed."""
    s=dict(scenario); counts=Counter(a for a in prefix.values() if a!='idle')
    outcomes={p:list(v) for p,v in scenario['private_TB_outcomes'].items()}
    if replica:
        for pid,vs in outcomes.items():
            for j in range(counts[pid],len(vs)):
                key=f'8C4E-v1|{scenario["id"]}|{replica}|{pid}|{j}'
                draw=int.from_bytes(hashlib.sha256(key.encode()).digest()[:8],'big')/2**64
                vs[j]=draw>=.1
    s['private_TB_outcomes']=outcomes
    return s

def unavailable_segments(sim, fid, horizon):
    c=sim.observer.contracts[fid]
    if not c.has_time:return []
    events=[]
    for p in sim.packets.values():
        if p.flow_id!=fid:continue
        if p.on_time:events.append((p.delivery_tick,0))
        events.append((p.deadline_tick,1 if not p.on_time else 2))
    first=None;cursor=0;segments=[]
    for t,kind in (*sorted(e for e in events if e[0]<=horizon),(horizon,2)):
        if first is not None:
            start=max(cursor,first+c.survival_ticks+1)
            if start<t:segments.append((start,t))
        cursor=t
        if kind==0:first=None
        elif kind==1 and first is None:first=t
    return segments

def U_between(segments, left, right):
    return sum(max(0,min(b,right)-max(a,left)) for a,b in segments)

def objective(sim, end, segments):
    rows=[]
    for fid,c in sorted(sim.observer.contracts.items()):
        pp=[p for p in sim.packets.values() if p.flow_id==fid and p.deadline_tick<=end]
        n=len(pp);m=sum(not p.on_time for p in pp);u=U_between(segments[fid],0,end)
        margin=float(c.epsilon)-m/n if n else None
        rows.append(dict(flow=fid,N=n,M=m,U=u,margin=margin,
            avg_excess=max(0,-margin) if n else None,
            avg_sat=margin>=0 if n else None,
            time_excess=max(0,u/end-float(c.eta_time)) if c.has_time else None))
    active=[r for r in rows if r['N']];timed=[r for r in rows if r['time_excess'] is not None]
    return dict(OT=sum(r['N']-r['M'] for r in rows),
        excess=sum(r['avg_excess'] for r in active)/len(active) if active else 0,
        sat=sum(r['avg_sat'] for r in active),
        avail=sum(r['time_excess'] for r in timed)/len(timed) if timed else 0,
        flows=rows)

def extract(sim, tick, cut, horizon):
    segments={f:unavailable_segments(sim,f,max(horizon,sim.tail_accounting_tick)) for f in sim.observer.contracts}
    # Independent half-open timer integration must reproduce actual FLUSH U.
    if any(U_between(segments[f],0,sim.tail_accounting_tick)!=sim.observer._flows[f]['U']
           for f,c in sim.observer.contracts.items() if c.has_time):
        raise ValueError('receiver availability integration mismatch')
    costs={}
    for name,end in (('short',cut),('long',horizon)):
        z=[];y=[]
        for fid,c in sorted(sim.observer.contracts.items()):
            pp=[p for p in sim.packets.values() if p.flow_id==fid and tick<p.deadline_tick<=end]
            z.append(F(sum(not p.on_time for p in pp))-c.epsilon*len(pp))
            y.append((F(U_between(segments[fid],tick,end))-c.eta_time*(end-tick))/c.period_ticks if c.has_time else None)
        costs[name]=dict(Z=z,Y=y)
    return dict(costs=costs,short=objective(sim,cut,segments),long=objective(sim,horizon,segments),
        unavailable_segments=segments,official_FLUSH=metrics(sim))

class Continuation:
    def __init__(self, kind, actor, model):self.kind,self.actor,self.model=kind,actor,model
    def __call__(self,obs,O,ctx):
        self.obs,self.O,self.ctx=obs,O,ctx
        return self.actor(obs,O,ctx)
    def action(self,out,O,greedy=False):
        if self.kind=='P2_A1':return self.actor.action(out,O,greedy=True)
        if self.kind=='P1_rule':
            return O.action_ids[int(out['guidance'].masked_fill(~out['action_mask'],-torch.inf).argmax())]
        if sum(O.legal_mask)==1:return next(a for a,k in zip(O.action_ids,O.legal_mask) if k)
        q=Window(self.model,self.obs,self.ctx,O).root_q('drift')
        if set(q)!=set(a for a,k in zip(O.action_ids,O.legal_mask) if k):raise ValueError('DP H mismatch')
        return max(q,key=q.get)

def public_margin(flow):
    if not flow.N:return dict(margin=None,category='unknown',one_packet=None)
    m=flow.contract.epsilon-F(flow.M,flow.N);step=F(1,flow.N)
    cat='safe' if m>step else 'near_boundary' if abs(m)<=step else 'violating' if m>=-2*step else 'severe_violating'
    return dict(margin=m,category=cat,one_packet=step)

def main():
    torch.set_num_threads(1)
    if changes():raise ValueError('historical identity')
    model=load_model_config(require_verified_gates=False);a5,c=load('A5',42);a1,_=load('A1',42)
    controllers={k:Continuation(k,a1 if k=='P2_A1' else a5,model) for k in ('P1_rule','P2_A1','P3_DP_drift')}
    roots=[];pair_rows=[];total=0
    for s in read(DEV):
        old=read(PRE/f'forward/42/{s["id"]}.json')['rule']
        horizon=ceil(max(p['generation_tick']+p['deadline_duration_ticks'] for p in s['packets'])/3840)*3840
        trace_results=[]
        for root_index,row in enumerate(old):
            obs,ctx,O=restore(row);allowed=[a for a,k in zip(O.action_ids,O.legal_mask) if k]
            if len(allowed)<2:continue
            w=Window(model,obs,ctx,O);cut=min(horizon,w.end);fnum=len(obs.flows);mom=w.moments()
            qo={a:dict(Z=mom[a][0][2*fnum:3*fnum],
                Y=tuple(mom[a][0][3*fnum+j] if O.time_masks[j] else None for j in range(fnum))) for a in allowed}
            if cut<w.end:
                # Match the diagnostic episode-lifetime endpoint, while the
                # actor continues to use the unchanged full-window O.
                for j,v in enumerate(obs.flows):
                    if not O.time_masks[j]:continue
                    q=w.expected_target(lambda state:w.unavailable_interval(state,v.contract.flow_id,ctx.tick,cut))
                    for a in allowed:
                        ys=list(qo[a]['Y']);ys[j]=q[a]-v.contract.eta_time*(cut-ctx.tick)/v.contract.period
                        qo[a]['Y']=tuple(ys)
            prefix={r['tick']:r['action'] for r in old[:root_index]}
            info=dict(trace=s['id'],tick=ctx.tick,root_index=root_index,cut=cut,horizon=horizon,
                observation=row['observation'],context=row['context'],O=row['O'],rule_action=row['action'],
                margins=[dict(flow=v.contract.flow_id,Z=v.Z,Y=v.Y,**public_margin(v)) for v in obs.flows],QO=qo,
                exact_O_original_end=w.end,QO_reference_end=cut)
            outcomes=[]
            for replica in range(4):
                tape=future_tape(s,prefix,replica)
                for kind,actor in controllers.items():
                    fork={}
                    for action in allowed:
                        sim,records,cpu=simulate(tape,actor,c,greedy=True,forced={**prefix,ctx.tick:action})
                        current=next(r for r in records if r['context'].tick==ctx.tick)
                        if canonical(current['obs'])!=canonical(obs) or canonical(current['context'])!=canonical(ctx):
                            raise ValueError('CRN root observation differs')
                        if any(not r['O'].legal_mask[r['action_index']] for r in records):raise ValueError('illegal action')
                        result=extract(sim,ctx.tick,cut,horizon);fork[action]=result;total+=1
                        outcomes.append(dict(replica=replica,continuation=kind,action=action,cpu_ns=cpu,**result))
                    for a,b in combinations(allowed,2):
                        ar,br=fork[a],fork[b];cost_delta={};model_delta={};beyond={};mismatch={}
                        for ch in ('Z','Y'):
                            short=[];long=[];q=[];tail=[];gap=[]
                            for j in range(fnum):
                                sa,sb=ar['costs']['short'][ch][j],br['costs']['short'][ch][j]
                                la,lb=ar['costs']['long'][ch][j],br['costs']['long'][ch][j]
                                oq=qo[a][ch][j]-qo[b][ch][j] if qo[a][ch][j] is not None else None
                                sd=sa-sb if sa is not None else None;ld=la-lb if la is not None else None
                                short.append(sd);long.append(ld);q.append(oq);tail.append(ld-sd if ld is not None else None)
                                gap.append(sd-oq if oq is not None else None)
                            cost_delta[ch]=dict(short=short,long=long);model_delta[ch]=q;beyond[ch]=tail;mismatch[ch]=gap
                        delta={k:ar['long'][k]-br['long'][k] for k in ('OT','excess','sat','avail')}
                        sd={k:ar['short'][k]-br['short'][k] for k in delta}
                        cross=[]
                        for af,bf in zip(ar['long']['flows'],br['long']['flows']):
                            cross.append(dict(flow=af['flow'],margin_a=af['margin'],margin_b=bf['margin'],
                                satisfaction_delta=int(af['avg_sat'])-int(bf['avg_sat'])))
                        pr=dict(trace=s['id'],tick=ctx.tick,replica=replica,continuation=kind,actions=[a,b],
                            long_delta=delta,short_delta=sd,objective_after_cut={k:delta[k]-sd[k] for k in delta},
                            cost_delta=cost_delta,QO_delta=model_delta,after_cut=beyond,short_model_mismatch=mismatch,
                            boundary_crossing=cross)
                        pair_rows.append(pr)
            roots.append(info);trace_results.append(dict(root=info,outcomes=outcomes))
            print(s['id'],ctx.tick,'paired executor replays',total,flush=True)
        write(f'replays/{s["id"]}.json',trace_results)
    write('roots.json',roots);write('paired_labels.json',pair_rows)
    write('replay_receipt.json',dict(roots=len(roots),multi_windows=len(roots),original_windows=180,
        executor_replays=total,policy_updates=0,additional_training_episodes=0,offline_tapes=4,
        root_equality_checks=total,H_valid=True,certification_semantic_access=False,
        continuation_kinds=list(controllers),actor_checkpoint_hashes_unchanged=not changes()))
    print('Paired labels complete',len(pair_rows),flush=True)

if __name__=='__main__':main()
