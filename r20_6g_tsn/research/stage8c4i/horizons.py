"""All multi-action development windows, fixed B4 actions, isolated horizon probes."""
from copy import deepcopy
from fractions import Fraction as F
from collections import Counter
from time import perf_counter_ns
from .common import *
from ..stage8c4h.runtime import LeanReportedSimulator, RuleScheduler, rule_action, metrics, guidance
from ..stage8c4h.run_rules import sha_bytes
from ..stage8c4.common import public_scenario
from ..stage8c4g.exact import ExactOpportunity, calendar_after, identical
from ...model.config import load_model_config
from ...structured_rl.contracts import load_settings

def diagnose(model,obs,ctx,official):
    ops=tuple(calendar_after(model,ctx.tick,ctx.tick+5*model.calendar_period_ticks))[:8]
    pp=[p for p in obs.packets if not p.feedback_pending and p.route=='radio']
    maxD=max(ctx.tick,max((p.deadline for p in pp),default=ctx.tick))
    end=max(max(model.optimistic_delivery(q.end_tick) for q in ops),min(maxD,ops[-1].start_tick+model.calendar_period_ticks))
    result=[]
    for depth in (2,4,6,8):
        settings=deepcopy(load_settings());settings['opportunity']['depth']=depth
        probe=ExactOpportunity(model,settings)
        normal=probe.calculate(obs,ctx,window_override=ops)
        common=probe.calculate(obs,ctx,window_override=ops,end_override=end)
        assert normal.legal_mask==official.legal_mask and normal.H==official.H,'H changed in isolated diagnostic'
        if depth==4:assert identical(normal,official),'official four-O coordinates changed'
        result.append(dict(depth=depth,natural_action=rule_action('B4',obs,normal,ctx),
            common_end_action=rule_action('B4',obs,common,ctx),
            natural_G=guidance(obs,normal),common_end_G=guidance(obs,common),
            X=normal.X,U=normal.U,common_end_U=common.U,
            nodes=normal.nodes,branches=normal.branches,ns=normal.elapsed_ns,common_ns=common.elapsed_ns))
    return dict(tick=ctx.tick,actions=official.action_ids,mask=official.legal_mask,H=official.H,
        official_action=rule_action('B4',obs,official,ctx),
        known_packets=len(obs.packets),Z=[v.Z for v in obs.flows],Y=[v.Y for v in obs.flows],
        common_accounting_end=end,rows=result)

class DiagnosticScheduler(RuleScheduler):
    def __init__(self,observer,model):
        super().__init__(observer,model,'B4');self.diagnostic=[];self.diagnostic_ns=0
    def select(self,ctx):
        decision=super().select(ctx);obs,O,_=self.last
        if sum(O.legal_mask)>=2:
            start=perf_counter_ns();self.diagnostic.append(diagnose(self.observer.model,obs,ctx,O))
            self.diagnostic_ns+=perf_counter_ns()-start
        return decision

def main():
    if changes():raise ValueError('history changed')
    model=load_model_config(require_verified_gates=False);summary=[]
    for s in read(PRE/'development_V2_traces.json'):
        name=s['id'].split('/')[-1];dest=OUT/'horizons'/f'{name}.json'
        if dest.exists():summary.append(read(dest));continue
        cc,pp=public_scenario(s);sim=LeanReportedSimulator(model,cc,s['private_TB_outcomes'],horizon=s['horizon_ticks'])
        sim.scenario_id=s['id'];sim.scheduler=DiagnosticScheduler(sim.observer,model)
        sim.add_trace(pp);start=perf_counter_ns();sim.run();runtime=perf_counter_ns()-start
        original=read(PRE/'rules'/f'{name}_B4.json')
        ah=sha_bytes(canonical([(a['tick'],a['action']) for a in sim.scheduler.audit]));eh=sha_bytes(canonical(sim.log))
        assert ah==original['action_hash'] and eh==original['event_hash'],'diagnostic changed G4/policy'
        met=metrics(sim);assert canonical(met)==canonical(original['metrics'])
        rr=sim.scheduler.diagnostic
        natural=[tuple(v['natural_action'] for v in r['rows']) for r in rr]
        shared=[tuple(v['common_end_action'] for v in r['rows']) for r in rr]
        result=dict(scenario=s['id'],states=rr,multi_states=len(rr),all_decisions=len(sim.scheduler.audit),
            natural_disagreement=sum(len(set(a))>1 for a in natural),
            common_end_disagreement=sum(len(set(a))>1 for a in shared),
            natural_patterns=dict(Counter(''.join('S' if x==a[1] else 'D' for x in a) for a in natural)),
            natural_4_vs_8=sum(a[1]!=a[3] for a in natural),common_4_vs_8=sum(a[1]!=a[3] for a in shared),
            service_vector_changes=sum(any(r['rows'][0]['X']!=v['X'] for v in r['rows'][1:]) for r in rr),
            H_and_four_O_exact=True,actions_identical=True,G4_events_identical=True,metrics_identical=True,
            runtime_ns=runtime,isolated_diagnostic_ns=sim.scheduler.diagnostic_ns,known_future_arrivals_added=0,
            policy_updates=0,certification_access=False)
        write('horizons/'+dest.name,result);summary.append(result)
        print(name,'multi',len(rr),'natural disagreements',result['natural_disagreement'],
            'common-end',result['common_end_disagreement'],'seconds',round(runtime/1e9,2),flush=True)
    write('horizon_summary.json',dict(scenarios=[{k:v for k,v in r.items() if k!='states'} for r in summary],
        states=sum(r['multi_states'] for r in summary),all_decisions=sum(r['all_decisions'] for r in summary),
        natural_disagreement=sum(r['natural_disagreement'] for r in summary),
        common_end_disagreement=sum(r['common_end_disagreement'] for r in summary),
        depths=[2,4,6,8],policy_updates=0))

if __name__=='__main__':main()
