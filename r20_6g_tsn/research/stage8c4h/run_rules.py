from time import perf_counter_ns
from .common import *
from .runtime import LeanReportedSimulator, rule_action, metrics
from ...model.config import load_model_config
from ..stage8c4.common import public_scenario
from ...structured_rl.adapter import ReportedSimulator


def verify_projection():
    model=load_model_config(require_verified_gates=False);results=[]
    class RuleActor:
        def __call__(self,obs,O,context):return dict(selected=rule_action('B4',obs,O,context),logits=[0.0]*len(O.action_ids))
        def action(self,out,O,greedy=False):return out['selected']
    for s in read(DEV):
        cc,pp=public_scenario(s)
        ref=ReportedSimulator(model,cc,RuleActor(),s['private_TB_outcomes'],greedy=True)
        ref.add_trace(pp);ref.run()
        sim=LeanReportedSimulator(model,cc,s['private_TB_outcomes'],mirror=True)
        sim.add_trace(pp);sim.run()
        assert ref.log==sim.log,'G4 event trace changed'
        assert ref.observer._flows==sim.observer._flows,'business VQ changed'
        assert ref.tail_accounting_tick==sim.tail_accounting_tick
        assert [a['action'] for a in ref.scheduler.audit]==[a['action'] for a in sim.scheduler.audit]
        results.append(dict(scenario=s['id'],DTO_checks=sim.scheduler.mirror_checks,events=len(sim.log),
            event_trace_equal=True,VQ_equal=True,actions_equal=True))
    write('projection_equivalence.json',results);print('Projection/kernel equivalence:',results,flush=True)


def main():
    if changes():raise ValueError('historical hashes changed')
    verify_projection();model=load_model_config(require_verified_gates=False)
    summary=[]
    for s in read(OUT/'development_V2_traces.json'):
        for kind in ('B0','B1','B2','B3','B4'):
            path=OUT/'rules'/f"{s['id'].split('/')[-1]}_{kind}.json"
            if path.exists():
                summary.append(read(path));continue
            cc,pp=public_scenario(s);targets=[x*30720 for x in (64,256,448,640,832,1088)]
            roots=list(zip(targets,targets[1:]+[s['horizon_ticks']])) if kind=='B4' else []
            sim=LeanReportedSimulator(model,cc,s['private_TB_outcomes'],kind,horizon=s['horizon_ticks'],roots=roots)
            sim.scenario_id=s['id'];sim.add_trace(pp);start=perf_counter_ns();sim.run();elapsed=perf_counter_ns()-start
            met=metrics(sim);audit=sim.scheduler.audit
            result=dict(scenario=s['id'],rule=kind,metrics=met,collection_ns=elapsed,
                O_ns=sum(a['O_ns'] for a in audit),roots=sim.captured,
                outcome_hash=sha_bytes(canonical(s['private_TB_outcomes'])),trace_hash=sha_bytes(canonical(s)),
                action_hash=sha_bytes(canonical([(a['tick'],a['action']) for a in audit])),
                event_hash=sha_bytes(canonical(sim.log)),event_count=len(sim.log),
                future_policy_updates=0,certification_access=False)
            write('rules/'+path.name,result);write('audits/'+path.name,audit);summary.append(result)
            print(s['id'],kind,'OT',met['on_time'],'/',met['generated'],'seconds',round(elapsed/1e9,3),'roots',len(sim.captured),flush=True)
    write('rule_summary.json',summary)


def sha_bytes(b):
    import hashlib
    return hashlib.sha256(b).hexdigest()

if __name__=='__main__':main()
