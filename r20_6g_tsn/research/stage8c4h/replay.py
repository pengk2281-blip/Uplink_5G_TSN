"""Offline private CRN labels. No policy updates or future actor inputs."""
import copy
import gzip
import hashlib
import pickle
from time import perf_counter_ns
from fractions import Fraction as F
from .common import *
from .runtime import guidance, metrics
from ..stage8c4g.exact import calendar_after
from ...baselines.base_scheduler import choose


def unavailable_segments(sim,fid,horizon):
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


def between(segments,left,right):
    return sum(max(0,min(b,right)-max(a,left)) for a,b in segments)


def public_features(obs,O,ctx):
    """Fixed aggregates, no future N/outcomes; permutation-invariant sums/max."""
    fs=obs.flows;pp=obs.packets
    def moments(xs):
        xs=list(xs)
        return [sum(xs),max(xs,default=0),min(xs,default=0)]
    out=[ctx.tick/(30720*1280),len(fs),len(pp),len(ctx.candidates),sum(O.legal_mask),
         (ctx.tick%30720)/30720,ctx.local_queue_packets]
    out+=moments(float(v.Z) for v in fs)
    out+=moments(float(v.Y/v.contract.period) for v in fs if v.Y is not None)
    out+=moments(float(v.contract.epsilon-F(v.M,v.N)) for v in fs if v.N)
    out+=moments(v.N/640 for v in fs)
    out+=moments(v.pending_intervals for v in fs)
    out+=moments((p.deadline-ctx.tick)/30720 for p in pp)
    out+=moments(p.attempts for p in pp)
    out+=moments(n-sk for n,sk in O.H)
    out+=moments(float(x) for row in O.delta_X for x in row)
    out+=moments(float(u)/61440 for row in O.delta_U for u in row)
    return out


def action_features(obs,O,ctx,action):
    j=O.action_ids.index(action);p=next((p for p in obs.packets if p.packet_id==action),None)
    v=next((v for v in obs.flows if p and v.contract.flow_id==p.flow_id),None)
    out=[int(action=='idle'),int(v is not None and v.contract.has_time),
         float(v.Z) if v else 0,float(v.Y/v.contract.period) if v and v.Y is not None else 0,
         float(v.contract.epsilon-F(v.M,v.N)) if v and v.N else 0,
         (p.deadline-ctx.tick)/30720 if p else 0,p.attempts if p else 0,*O.H[j]]
    out += [float(sum(O.delta_X[j])),float(sum(O.delta_U[j]))/61440,float(guidance(obs,O)[j])]
    return out


def short_end(sim,obs,ctx,O):
    pp=[p for p in obs.packets if not p.feedback_pending and p.route=='radio']
    maxD=max(ctx.tick,max((p.deadline for p in pp),default=ctx.tick))
    ops=tuple(calendar_after(sim.config,ctx.tick,max(maxD,ctx.tick+2*sim.config.calendar_period_ticks)))[:O.depth]
    return max(max(sim.config.optimistic_delivery(q.end_tick) for q in ops),
               min(maxD,ops[-1].start_tick+sim.config.calendar_period_ticks))


def tape(sim,replica):
    out=copy.deepcopy(sim.outcomes._outcomes)
    if replica:
        for pid,vs in out.items():
            values=list(vs)
            # Preserve every begun attempt, including an in-flight decode.
            begun=sim.packets[pid].attempt_count if pid in sim.packets else 0
            for index in range(begun,len(values)):
                key=f'4H-crn-v1|{sim.scenario_id}|{pid}|{index}'
                values[index]=int.from_bytes(hashlib.sha256(key.encode()).digest()[:8],'big')>=2**64//10
            out[pid]=tuple(values)
    for pid,n in sim.outcomes.consumed.items():
        assert out[pid][:n]==sim.outcomes._outcomes[pid][:n]
    return out


def extract(sim,obs,cut):
    met=metrics(sim);flows=[];known={p.packet_id for p in obs.packets if not p.feedback_pending}
    for v in obs.flows:
        fid=v.contract.flow_id;sg=unavailable_segments(sim,fid,sim.tail_accounting_tick)
        if v.contract.has_time:
            assert between(sg,0,sim.tail_accounting_tick)==sim.observer._flows[fid]['U'],'independent U integral mismatch'
        cohort=[p for p in sim.packets.values() if p.packet_id in known and p.flow_id==fid]
        suffix=[p for p in sim.packets.values() if p.flow_id==fid and p.deadline_tick>obs.tick]
        flows.append(dict(flow=fid,remaining_Z=F(sum(not p.on_time for p in suffix))-v.contract.epsilon*len(suffix),
            remaining_Y=(F(between(sg,obs.tick,sim.tail_accounting_tick))-v.contract.eta_time*(sim.tail_accounting_tick-obs.tick))/v.contract.period if v.contract.has_time else None,
            short_known_misses=sum(not p.on_time for p in cohort),
            short_U=between(sg,obs.tick,cut),long_U=between(sg,obs.tick,sim.tail_accounting_tick),
            long_misses=sum(not p.on_time for p in suffix)))
    return dict(metrics=met,flows=flows)


def main():
    if changes():raise ValueError('historical hashes changed')
    allrows=[];total_ns=0
    for path in sorted((OUT/'private_roots').glob('*.pkl.gz')):
        destination=OUT/'pairs'/path.name.replace('.pkl.gz','.json')
        if destination.exists():allrows.extend(read(destination));continue
        with gzip.open(path,'rb') as f:root,event,ctx,rejected,last,original=pickle.load(f)
        obs,O,check=last;assert check==ctx
        allowed=[a for a,ok in zip(O.action_ids,O.legal_mask) if ok];g=dict(zip(O.action_ids,guidance(obs,O)))
        deadline=lambda a:next((p.deadline_tick for p in ctx.candidates if p.packet_id==a),10**30)
        ranking=sorted(allowed,key=lambda a:(-g[a],deadline(a),a));a,b=ranking[:2]
        assert (original.packet_ids[0] if original.packet_ids else 'idle')==a
        cut=short_end(root,obs,ctx,O);feature=public_features(obs,O,ctx)
        af,bf=action_features(obs,O,ctx,a),action_features(obs,O,ctx,b);rows=[]
        for replica in (0,1):
            outcomes=tape(root,replica);results=[];durations=[]
            for action in (a,b):
                sim=copy.deepcopy(root);sim.outcomes._outcomes=outcomes.copy();sim.root_targets=[]
                sim.scheduler.last=None;start=perf_counter_ns()
                decision=choose(ctx,next((p for p in ctx.candidates if p.packet_id==action),None),'offline root intervention')
                sim.apply_UL(event,ctx,rejected,decision);sim.run();elapsed=perf_counter_ns()-start;total_ns+=elapsed
                results.append(extract(sim,obs,cut));durations.append(elapsed)
            A,B=results;ia,ib=O.action_ids.index(a),O.action_ids.index(b)
            dx=tuple(x-y for x,y in zip(O.X[ia],O.X[ib]));du=tuple(x-y for x,y in zip(O.U[ia],O.U[ib]))
            deltaM=tuple(x['long_misses']-y['long_misses'] for x,y in zip(A['flows'],B['flows']))
            deltaU=tuple(x['long_U']-y['long_U'] for x,y in zip(A['flows'],B['flows']))
            # long - expectation includes short stochastic noise; tail-only is separate.
            realizedM=tuple(x['short_known_misses']-y['short_known_misses'] for x,y in zip(A['flows'],B['flows']))
            realizedU=tuple(x['short_U']-y['short_U'] for x,y in zip(A['flows'],B['flows']))
            delta={k:A['metrics'][k]-B['metrics'][k] for k in ('on_time','on_time_ratio','average_excess','satisfied_ratio','time_excess','worst_flow_miss')}
            beneficial=any(delta[k]>0 for k in ('average_excess','time_excess','worst_flow_miss')) or delta['satisfied_ratio']<0
            # B (runner-up) minus A: a positive cost delta above means B improves.
            harmful_OT=delta['on_time_ratio']>F(1,100)
            rows.append(dict(root=path.stem,scenario=root.scenario_id,tick=ctx.tick,replica=replica,
                action_A=a,action_B=b,legal_actions=allowed,short_end=cut,
                public_state_features=feature,action_A_features=af,action_B_features=bf,
                pair_features=feature+[x-y for x,y in zip(af,bf)],
                root_debts=[dict(flow=v.contract.flow_id,Z=v.Z,Y=v.Y,N=v.N,M=v.M,margin=v.contract.epsilon-F(v.M,v.N) if v.N else None) for v in obs.flows],
                delta_long=delta,deltaM=deltaM,deltaU=deltaU,delta_O_M=tuple(-x for x in dx),delta_O_U=du,
                residual_M=tuple(x+y for x,y in zip(deltaM,dx)),residual_U=tuple(x-y for x,y in zip(deltaU,du)),
                tail_only_M=tuple(x-y for x,y in zip(deltaM,realizedM)),tail_only_U=tuple(x-y for x,y in zip(deltaU,realizedU)),
                B_beneficial_primary=beneficial and not harmful_OT,branches=results,cpu_ns=durations,
                prefix_consumption_preserved=True,only_root_action_changed=True,continuation='frozen B4'))
            print(path.name,'replica',replica,'delta_OT',delta['on_time'],'delta_excess',float(delta['average_excess']),flush=True)
        write('pairs/'+destination.name,rows);allrows.extend(rows)
    write('paired_summary.json',dict(rows=allrows,roots=len(allrows)//2,suffix_runs=len(allrows)*2,
        CRN_replicas=2,total_suffix_ns=total_ns,policy_updates=0,held_out_access=False,
        caveat='Two tapes diagnose direction; they do not establish expected infinite-horizon causality or statistical significance.'))

if __name__=='__main__':main()
