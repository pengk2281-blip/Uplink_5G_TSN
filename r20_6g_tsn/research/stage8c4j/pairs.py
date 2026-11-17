"""Probability sample of natural tied windows; complete three-CRN suffix replay."""
import copy,gzip,pickle
from concurrent.futures import ProcessPoolExecutor,as_completed
from fractions import Fraction as F
from time import perf_counter_ns
from .common import *
from .grid import outcomes
from .runtime import metrics, guidance
from ...baselines.base_scheduler import choose

def dominates(O,a,b):
    at=a!=b and all(x>=y for x,y in zip(O.X[a],O.X[b])) and all(x<=y for x,y in zip(O.U[a],O.U[b]))
    strict=any(x>y for x,y in zip(O.X[a],O.X[b])) or any(x<y for x,y in zip(O.U[a],O.U[b]))
    return at and strict

def run(path):
    dest=OUT/'pairs'/path.name.replace('.pkl.gz','.json')
    if dest.exists():return read(dest)
    with gzip.open(path,'rb') as stream:root,event,ctx,rejected,last,original=pickle.load(stream)
    obs,O,_=last;legal=[a for a,ok in zip(O.action_ids,O.legal_mask) if ok]
    action0=original.packet_ids[0] if original.packet_ids else 'idle';assert action0 in legal
    indices=[O.action_ids.index(a) for a in legal]
    strictdominance=any(all(i==j or dominates(O,i,j) for j in indices) for i in indices)
    # Predeclared frame is a top-1/top-2 tie, not an all-actions tie.
    # A third legal packet may have lower G and must still be enumerated.
    values=sorted((guidance(obs,O)[j] for j in indices),reverse=True)
    assert len(legal)>=2 and values[0]==values[1]
    spec=dict(id=root.scenario_id,packets=list(root._specs.values()))
    # Future tape generation reads private executor specs ONLY for offline labels.
    spec['packets']=[dict(packet_id=p.packet_id) for p in spec['packets']]
    branch=[];t0=perf_counter_ns()
    for replica in range(3):
        tt=outcomes(spec,replica)
        for pid,values in tt.items():
            begun=root.packets[pid].attempt_count if pid in root.packets else 0
            tt[pid]=root.outcomes._outcomes[pid][:begun]+values[begun:]
        for pid,n in root.outcomes.consumed.items():assert tt[pid][:n]==root.outcomes._outcomes[pid][:n]
        for a in legal:
            sim=copy.deepcopy(root);sim.sample=False;sim.outcomes._outcomes=tt.copy();sim.scheduler.last=None
            d=choose(ctx,next((p for p in ctx.candidates if p.packet_id==a),None),'4J offline paired intervention')
            sim.apply_UL(event,ctx,rejected,d);sim.run()
            branch.append(dict(tape=replica,action=a,metrics=metrics(sim)))
    features=[]
    pp={p.packet_id:p for p in obs.packets};views={v.contract.flow_id:v for v in obs.flows}
    for a in legal:
        p=pp.get(a);v=views.get(p.flow_id) if p else None;j=O.action_ids.index(a)
        features.append(dict(action=a,flow=p.flow_id if p else None,traffic_class=v.contract.traffic_class if v else None,
            Z=v.Z if v else 0,Y=v.Y/v.contract.period if v and v.Y is not None else None,
            margin=v.contract.epsilon-F(v.M,v.N) if v and v.N else None,N=v.N if v else 0,
            retry=p.attempts if p else 0,H=O.H[j],slack=p.deadline-ctx.tick if p else None,
            O_X=O.X[j],O_U=O.U[j],G=guidance(obs,O)[j]))
    r=dict(scenario=root.scenario_id,root=path.name,tick=ctx.tick,original=action0,legal=legal,
        features=features,branches=branch,strict_O_dominance=strictdominance,
        prefix_preserved=True,continuation='frozen B4',actor_future_access=False,runtime_ns=perf_counter_ns()-t0)
    write('pairs/'+dest.name,r);return r

def main():
    if changes():raise ValueError('history changed')
    roots=sorted((OUT/'private_roots').glob('*.pkl.gz'));rows=[]
    expected=sum(len(r['roots']) for r in read(OUT/'rule_summary.json'))
    assert len(roots)==expected,'sample must match complete predeclared frame'
    with ProcessPoolExecutor(max_workers=8) as pool:
        for fut in as_completed([pool.submit(run,p) for p in roots]):
            r=fut.result();rows.append(r);print(r['root'],'branches',len(r['branches']),flush=True)
    write('paired_summary.json',dict(rows=sorted(rows,key=lambda r:(r['scenario'],r['tick'])),roots=len(rows),
        suffix_runs=sum(len(r['branches']) for r in rows),CRN=[0,1,2],policy_updates=0,certification_access=False))

if __name__=='__main__':main()
