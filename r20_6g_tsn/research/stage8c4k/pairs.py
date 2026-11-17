"""Offline paired counterfactual labels; all public legal actions, three CRN."""
import copy,gzip,pickle
from concurrent.futures import ProcessPoolExecutor,as_completed
from time import perf_counter_ns
from .common import *
from .runtime import metrics,guidance
from .sensitivity import feature_rows,sensitivity_action
from ..stage8c4j.grid import outcomes
from ..stage8c4j.runtime import margin_action
from ...baselines.base_scheduler import choose

def run(path):
    dest=OUT/'pairs'/path.name.replace('.pkl.gz','.json')
    if dest.exists():return read(dest)
    with gzip.open(path,'rb') as stream:root,event,ctx,rejected,last,original=pickle.load(stream)
    obs,O,_=last;legal=[a for a,ok in zip(O.action_ids,O.legal_mask) if ok]
    a0=original.packet_ids[0] if original.packet_ids else 'idle';assert a0 in legal and len(legal)>=2
    spec=dict(id=root.scenario_id,packets=[dict(packet_id=p.packet_id) for p in root._specs.values()])
    branch=[];start=perf_counter_ns()
    for tape in range(3):
        tt=outcomes(spec,tape)
        for pid,values in tt.items():
            begun=root.packets[pid].attempt_count if pid in root.packets else 0
            tt[pid]=root.outcomes._outcomes[pid][:begun]+values[begun:]
        for pid,n in root.outcomes.consumed.items():assert tt[pid][:n]==root.outcomes._outcomes[pid][:n]
        for a in legal:
            sim=copy.deepcopy(root);sim.sample=False;sim.census=False;sim.root_targets=[]
            sim.outcomes._outcomes=tt.copy();sim.scheduler.last=None
            d=choose(ctx,next((p for p in ctx.candidates if p.packet_id==a),None),'4K offline one-root intervention')
            sim.apply_UL(event,ctx,rejected,d);sim.run();m=metrics(sim)
            if tape==0 and a==a0:
                expected=read(PRE/'rules'/f'{root.scenario_id}_B4_r0.json')['metrics']
                assert all(encode(m[k])==expected[k] for k in m if k!='decisions'),'original business endpoint differs'
            branch.append(dict(tape=tape,action=a,metrics=m))
    features=feature_rows(obs,O,ctx,guidance(obs,O))
    r=dict(scenario=root.scenario_id,root=path.name,tick=ctx.tick,original=a0,legal=legal,
        features=features,branches=branch,margin_action=margin_action(obs,O,ctx),
        sensitivity_action=sensitivity_action(obs,O,ctx),G_gap=sorted((v['G'] for v in features),reverse=True)[0]-sorted((v['G'] for v in features),reverse=True)[1],
        prefix_preserved=True,continuation='frozen B4',actor_future_access=False,runtime_ns=perf_counter_ns()-start)
    write('pairs/'+dest.name,r);return r

def main():
    if changes():raise ValueError('history changed')
    summary=read(OUT/'rule_summary.json');paths=sorted((OUT/'private_roots').glob('*.pkl.gz'))
    assert len(paths)==summary['roots'];rows=[]
    with ProcessPoolExecutor(max_workers=8) as pool:
        for future in as_completed([pool.submit(run,p) for p in paths]):
            r=future.result();rows.append(r)
            print('paired',len(rows),'/',len(paths),r['scenario'],r['tick'],len(r['branches']),flush=True)
    write('paired_summary.json',dict(rows=sorted(rows,key=lambda r:(r['scenario'],r['tick'])),roots=len(rows),
        suffix_runs=sum(len(r['branches']) for r in rows),CRN=[0,1,2],policy_updates=0,certification_access=False))
if __name__=='__main__':main()
