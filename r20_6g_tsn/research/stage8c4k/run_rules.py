from concurrent.futures import ProcessPoolExecutor,as_completed
from time import perf_counter_ns
from hashlib import sha256
from .common import *
from .runtime import Executor,metrics
from ..stage8c4j.grid import outcomes
from ..stage8c4.common import public_scenario
from ...model.config import load_model_config

def run(job):
    s,kind,tape=job;name=f"{s['id']}_{kind}_r{tape}.json";p=OUT/'rules'/name
    if p.exists():return read(p)
    cc,pp=public_scenario(s);tt=outcomes(s,tape)
    sim=Executor(load_model_config(require_verified_gates=False),cc,tt,kind,horizon=s['horizon_ticks'],census=kind=='B4')
    sim.scenario_id=s['id'];sim.add_trace(pp);start=perf_counter_ns();sim.run();audit=sim.scheduler.audit
    r=dict(scenario=s['id'],rule=kind,tape=tape,metrics=metrics(sim),runtime_ns=perf_counter_ns()-start,
        trace_hash=sha256(canonical(s)).hexdigest(),outcome_hash=sha256(canonical(tt)).hexdigest(),
        action_hash=sha256(canonical([(v['tick'],v['action']) for v in audit])).hexdigest(),
        event_hash=sha256(canonical(sim.log)).hexdigest(),roots=sim.captured,frame=sim.frame,
        multi=sum(v['legal']>=2 for v in audit),H_illegal_idle=sum(v['action']=='idle' and not v['mask'][-1] for v in audit),
        policy_updates=0,certification_access=False)
    if kind=='B4':
        old=read(PRE/'rules'/name)
        assert all(encode(r[k])==old[k] for k in ('metrics','action_hash','event_hash','trace_hash','outcome_hash')),'unchanged B4 must exactly reproduce 4J'
    write('rules/'+name,r);write('audits/'+name,audit);return r

def main():
    if changes():raise ValueError('history changed')
    jobs=[(s,'B4',0) for s in strict_configs()]+[(s,'B6',t) for s in strict_configs() for t in range(3)]
    with ProcessPoolExecutor(max_workers=8) as pool:
        for f in as_completed([pool.submit(run,j) for j in jobs]):
            r=f.result();print(r['scenario'],r['rule'],r['tape'],'OT',r['metrics']['on_time'],'sat',r['metrics']['satisfied_ratio'],
                'roots',len(r['roots']),flush=True)
    rows=[read(OUT/'rules'/f"{s['id']}_{k}_r{t}.json") for s,k,t in jobs]
    write('rule_summary.json',dict(rows=rows,configs=7,new_full_replays=28,
        roots=sum(len(r['roots']) for r in rows),multi=sum(r['multi'] for r in rows if r['rule']=='B4')))
if __name__=='__main__':main()
