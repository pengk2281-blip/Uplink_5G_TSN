"""Full structural census, separate from the frozen tied-G causal sample.
Scalar guidance ordering does not imply vector opportunity dominance.
This adds no counterfactual samples and makes no new causal claims.
"""
from concurrent.futures import ProcessPoolExecutor,as_completed
from hashlib import sha256
from .common import *
from .grid import outcomes
from .runtime import Executor,metrics
from .pairs import dominates
from ...model.config import load_model_config
from ...model.event_engine import EventType
from ..stage8c4.common import public_scenario

class CensusExecutor(Executor):
    def __init__(self,*args,**kwargs):super().__init__(*args,**kwargs);self.freedom=[]
    def _handle(self,event):
        super()._handle(event)
        if event.kind!=EventType.UL_OPPORTUNITY:return
        obs,O,ctx=self.scheduler.last;ix=[i for i,ok in enumerate(O.legal_mask) if ok]
        if len(ix)<2:return
        dominant=any(all(i==j or dominates(O,i,j) for j in ix) for i in ix)
        views={v.contract.flow_id:v for v in obs.flows};pp={p.packet_id:p for p in obs.packets}
        cls={views[pp[O.action_ids[i]].flow_id].contract.traffic_class for i in ix if O.action_ids[i]!='idle'}
        self.freedom.append(dict(tick=event.tick,candidates=len(ix),strict_vector_dominance=dominant,
            G_top_tie=self.scheduler.audit[-1]['gap']==0,
            debt_conflict=len({v.Z for v in obs.flows})>1,class_conflict=len(cls)>1))

def run(s):
    dest=OUT/'freedom'/f"{s['id']}.json"
    if dest.exists():return read(dest)
    base=read(OUT/'rules'/f"{s['id']}_B4_r0.json")
    cc,pp=public_scenario(s);sim=CensusExecutor(load_model_config(require_verified_gates=False),cc,outcomes(s,0),'B4',horizon=s['horizon_ticks'])
    sim.add_trace(pp);sim.run();audit=sim.scheduler.audit
    ah=sha256(canonical([(v['tick'],v['action']) for v in audit])).hexdigest();eh=sha256(canonical(sim.log)).hexdigest()
    assert ah==base['action_hash'] and eh==base['event_hash'] and canonical(metrics(sim))==canonical(base['metrics'])
    r=dict(scenario=s['id'],region=base['region'],decisions=len(audit),multi_H=len(sim.freedom),
        no_vector_dominance=sum(not v['strict_vector_dominance'] for v in sim.freedom),
        scalar_tied=sum(v['G_top_tie'] for v in sim.freedom),
        non_dominant_strict_G=sum(not v['strict_vector_dominance'] and not v['G_top_tie'] for v in sim.freedom),
        class_conflict=sum(not v['strict_vector_dominance'] and v['class_conflict'] for v in sim.freedom),
        rows=sim.freedom,endpoint_and_G4_exact=True)
    write('freedom/'+dest.name,r);return r

def main():
    rows=[]
    with ProcessPoolExecutor(max_workers=4) as pool:
        for future in as_completed([pool.submit(run,s) for s in read(OUT/'grid.json')]):
            r=future.result();rows.append(r);print(r['scenario'],'non-dominated',r['no_vector_dominance'],flush=True)
    write('freedom_summary.json',dict(rows=rows,scope='full B4 tape0 structural census; not all-window causal labels',
        policy_updates=0,certification_access=False,protocol_not_modified=True,
        explanation='registered tied-G label sample is narrower than vector-nondominant freedom; no result-based resampling'))

if __name__=='__main__':main()
