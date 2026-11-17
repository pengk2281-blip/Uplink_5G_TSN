"""Perfect-continuation terminal upper bounds; private CRN executor, no predictor/policy."""
import copy, gzip, pickle
from time import perf_counter_ns
from fractions import Fraction as F
from .common import *
from ..stage8c4h.runtime import RuleScheduler, guidance, metrics
from ..stage8c4h.replay import tape, unavailable_segments, between
from ..stage8c4g.exact import calendar_after, ExactOpportunity
from ...baselines.base_scheduler import choose
from .horizons import diagnose

class TerminalCapture(RuleScheduler):
    def __init__(self,observer,model,cut):
        super().__init__(observer,model,'B4');self.cut=cut;self.endpoint=None
    def select(self,ctx):
        decision=super().select(ctx)
        if self.endpoint is None and ctx.tick>=self.cut:
            obs,O,_=self.last
            self.endpoint=dict(tick=ctx.tick,public_observation=encode(obs),H=O.H,
                pending_packet_ids=O.pending_packet_ids,resource=dict(budget=ctx.budget_bits,end=ctx.end_tick),
                actor_visible_only=True,measurement_watermarks=[v.watermark for v in obs.flows])
        return decision

def vector_metrics(flows,horizon):
    n=sum(v['N'] for v in flows);miss=sum(v['M'] for v in flows)
    e=sum(max(F(0),F(v['M'],v['N'])-F(v['epsilon'])) for v in flows)/len(flows)
    tf=[v for v in flows if v['U_ticks'] is not None]
    te=sum(max(F(0),F(v['U_ticks'])/horizon-F(v['eta'])) for v in tf)/len(tf)
    sat=sum(F(v['M'])/v['N']<=F(v['epsilon']) and
            (v['U_ticks'] is None or F(v['U_ticks'])/horizon<=F(v['eta'])) for v in flows)
    return dict(on_time_ratio=1-F(miss)/n,on_time=F(n)-miss,average_excess=e,time_excess=te,
        satisfied_ratio=F(sat,len(flows)),worst_flow_miss=max(F(v['M'])/v['N'] for v in flows))

def run_root(path):
    with gzip.open(path,'rb') as f:root,event,ctx,rejected,last,original=pickle.load(f)
    obs,O,_=last;allowed=[a for a,ok in zip(O.action_ids,O.legal_mask) if ok]
    g=dict(zip(O.action_ids,guidance(obs,O)));short=original.packet_ids[0] if original.packet_ids else 'idle'
    horizons=diagnose(root.config,obs,ctx,O)
    ops=tuple(calendar_after(root.config,ctx.tick,ctx.tick+3*root.config.calendar_period_ticks))
    cut=ops[4].start_tick
    matched_O=ExactOpportunity(root.config).calculate(obs,ctx,end_override=cut)
    rows=[]
    for replica in (0,1):
        outcomes=tape(root,replica);branches=[]
        for action in allowed:
            sim=copy.deepcopy(root);sim.outcomes._outcomes=outcomes.copy();sim.root_targets=[]
            sim.scheduler=TerminalCapture(sim.observer,sim.config,cut)
            start=perf_counter_ns();sim.apply_UL(event,ctx,rejected,
                choose(ctx,next((p for p in ctx.candidates if p.packet_id==action),None),'4I offline root intervention'))
            sim.run();elapsed=perf_counter_ns()-start;met=metrics(sim);endpoint=sim.scheduler.endpoint
            assert endpoint and endpoint['tick']==cut
            known={p.packet_id for p in obs.packets if not p.feedback_pending and p.route=='radio'}
            vector=[];hybrid=[];j=O.action_ids.index(action)
            for i,v in enumerate(obs.flows):
                fid=v.contract.flow_id;c=v.contract;ff=next(f for f in met['flows'] if f['flow']==fid)
                sg=unavailable_segments(sim,fid,met['accounting_tick']) if c.has_time else []
                short_packets=[p for p in sim.packets.values() if p.flow_id==fid and obs.tick<p.deadline_tick<=cut]
                future=[p for p in sim.packets.values() if p.flow_id==fid and p.deadline_tick>cut]
                sk=[p for p in short_packets if p.packet_id in known]
                sm=sum(not p.on_time for p in short_packets);sn=len(short_packets)
                fm=sum(not p.on_time for p in future);fn=len(future)
                su=between(sg,obs.tick,cut);fu=between(sg,cut,met['accounting_tick'])
                vector.append(dict(flow=fid,short_Z=F(sm)-c.epsilon*sn,future_Z=F(fm)-c.epsilon*fn,
                    short_Y=(F(su)-c.eta_time*(cut-obs.tick))/c.period if c.has_time else None,
                    future_Y=(F(fu)-c.eta_time*(met['accounting_tick']-cut))/c.period if c.has_time else None,
                    future_reward=sum(p.on_time for p in future),short_reward=sum(p.on_time for p in short_packets),
                    short_new_unmodelled_packets=sn-len(sk),remaining_miss=sm+fm,remaining_U=su+fu,
                    sum_Z_verified=F(sm+fm)-c.epsilon*(sn+fn)==F(sm)-c.epsilon*sn+F(fm)-c.epsilon*fn))
                # Mixed expected known-cohort short term + realized remainder. Explicitly diagnostic only.
                hm=F(ff['M'])-sum(not p.on_time for p in sk)+len(sk)-O.X[j][i]
                hu=F(ff['U_ticks'])-su+matched_O.U[j][i] if c.has_time and O.time_masks[i] else F(ff['U_ticks']) if c.has_time else None
                hybrid.append(dict(flow=fid,N=ff['N'],M=hm,epsilon=c.epsilon,U_ticks=hu,eta=c.eta_time))
            hmet=vector_metrics(hybrid,met['accounting_tick'])
            if replica==0 and action==short:
                old=read(PRE/'rules'/f"{root.scenario_id.split('/')[-1]}_B4.json")['metrics']
                assert all(met[k]==(F(old[k]) if isinstance(old[k],str) else old[k]) for k in
                    ('on_time','average_excess','time_excess','satisfied_ratio','worst_flow_miss'))
            branches.append(dict(action=action,short_G=g[action],metrics=met,perfect_tail=vector,short_U_accounting_end=cut,
                terminal=endpoint,hybrid_known_O_plus_realized_remainder=hmet,
                unsafe_time_coordinates=sum(v.contract.has_time and not ok for v,ok in zip(obs.flows,O.time_masks)),cpu_ns=elapsed))
        rows.append(dict(root=path.stem,scenario=root.scenario_id,tick=ctx.tick,cut=cut,replica=replica,
            short_action=short,legal_actions=allowed,short_gap=sorted((g[a] for a in allowed),reverse=True)[0]-sorted((g[a] for a in allowed),reverse=True)[1],
            branches=branches,continuation='frozen B4 for every alternative, including short segment',
            horizon_natural_actions=[v['natural_action'] for v in horizons['rows']],
            horizon_common_actions=[v['common_end_action'] for v in horizons['rows']],
            perfect_terminal_type='realized matched short + realized perfect B4 tail; finite-tape upper bound',
            hybrid_caveat='O-known expectation plus realized unmodelled short arrivals and tail; not a deployable terminal policy'))
        print(path.name,'tape',replica,'all legal actions',len(allowed),flush=True)
    return rows

def main():
    if changes():raise ValueError('history changed')
    allrows=[]
    for path in sorted((PRE/'private_roots').glob('*.pkl.gz')):
        name=path.name.replace('.pkl.gz','.json');destination=OUT/'terminals'/name
        if destination.exists():allrows.extend(read(destination));continue
        rows=run_root(path);write('terminals/'+name,rows);allrows.extend(rows)
    write('terminal_summary.json',dict(rows=allrows,roots=len(allrows)//2,
        suffix_runs=sum(len(r['branches']) for r in allrows),policy_updates=0,certification_access=False,
        all_H_legal_actions_enumerated=True,terminal_predictor_trained=False))

if __name__=='__main__':main()
