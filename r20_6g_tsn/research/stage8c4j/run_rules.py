from concurrent.futures import ProcessPoolExecutor, as_completed
from time import perf_counter_ns
from hashlib import sha256
from .common import *
from .grid import outcomes
from .runtime import Executor, metrics
from ...model.config import load_model_config
from ..stage8c4.common import public_scenario

def run(job):
    s,kind,tape,region=job;name=f"{s['id']}_{kind}_r{tape}.json";dest=OUT/'rules'/name
    if dest.exists():return read(dest)
    cc,pp=public_scenario(s);tt=outcomes(s,tape)
    sim=Executor(load_model_config(require_verified_gates=False),cc,tt,kind,horizon=s['horizon_ticks'],
        sample=region!='I' and kind=='B4' and tape==0)
    sim.scenario_id=s['id'];sim.add_trace(pp);start=perf_counter_ns();sim.run();ns=perf_counter_ns()-start
    audit=sim.scheduler.audit
    r=dict(scenario=s['id'],rule=kind,tape=tape,region=region,metrics=metrics(sim),runtime_ns=ns,
        O_ns=sum(v['O_ns'] for v in audit),roots=sim.captured,sample_frame=sim.sample_frame,
        outcome_hash=sha256(canonical(tt)).hexdigest(),trace_hash=sha256(canonical(s)).hexdigest(),
        action_hash=sha256(canonical([(v['tick'],v['action']) for v in audit])).hexdigest(),
        event_hash=sha256(canonical(sim.log)).hexdigest(),event_count=len(sim.log),
        DFR_count=sum(v['reasonable']>1 for v in audit),multi_H=sum(v['legal']>=2 for v in audit),
        tied_O=sum(v['legal']>=2 and v['gap']==0 for v in audit),
        O_changes=sum(v['O_change'] for v in audit),Z_tags=sum(v['Z_tag'] for v in audit),Y_tags=sum(v['Y_tag'] for v in audit),
        physical_illegal_idle=sum(v['action']=='idle' and v['legal'] and not v['mask'][-1] for v in audit),
        policy_updates=0,certification_access=False)
    write('rules/'+name,r);write('audits/'+name,audit)
    return r

def main(simple=False):
    if changes():raise ValueError('protected history changed')
    grid=read(OUT/'grid.json');ff={v['id']:v for v in read(OUT/'feasibility.json')['rows']};jobs=[]
    if simple:
        assert read(OUT/'rule_analysis.json')['released_margin_trigger'],'predeclared counterexample trigger not met'
    for s in grid:
        region=ff[s['id']]['region'];assert region in ('F','B','I')
        if simple:
            if region!='I':jobs += [(s,'B5',t,region) for t in range(3)]
        elif region=='I':jobs.append((s,'B4',0,region))
        else:jobs += [(s,k,t,region) for k in ('B0','B1','B2','B3','B4') for t in range(3)]
    with ProcessPoolExecutor(max_workers=8) as pool:
        for future in as_completed([pool.submit(run,j) for j in jobs]):
            r=future.result();m=r['metrics']
            print(r['scenario'],r['rule'],r['tape'],'OT',m['on_time'],'sat',m['satisfied_ratio'],'roots',len(r['roots']),flush=True)
    write('simple_summary.json' if simple else 'rule_summary.json',[read(OUT/'rules'/f"{s['id']}_{k}_r{t}.json") for s,k,t,_ in jobs])

if __name__=='__main__':
    import sys
    main('--simple' in sys.argv)
