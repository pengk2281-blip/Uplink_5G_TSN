"""Post-hoc diagnostic only; no policy, simulator, torch or checkpoint."""
import numpy as np
from r20_6g_tsn.research.stage8c4m.common import read,OUT,write,sha,ROOT
from r20_6g_tsn.research.stage8c4m.analyze import numbers

def moments(xs):
    xs=[float(x) for x in xs if x is not None]
    return [min(xs,default=0),sum(xs)/len(xs) if xs else 0,max(xs,default=0)]
def feature(r):
    out=[len(r['flow_ids']),r['legal'],sum(ok and a!='idle' for a,ok in zip(r['actions'],r['mask']))]
    out+=moments(r['Z']);out+=moments(y/61440 if y is not None else None for y in r['Y'])
    out+=moments(m/n if n else 0 for m,n in zip(r['M'],r['N']))
    out+=moments(r['N']);out+=moments(x-y for x,y in r['H'])
    out+=moments(g for g,ok in zip(r['g'],r['mask']) if ok)
    return out
def score(X,y,train,test):
    mu=X[train].mean(0);sigma=X[train].std(0);sigma[sigma<1e-12]=1
    x=(X-mu)/sigma;x=np.column_stack((np.ones(len(x)),x));reg=np.eye(x.shape[1]);reg[0,0]=0
    w=np.linalg.solve(x[train].T@x[train]+reg,x[train].T@y[train]);pred=x[test]@w;true=y[test]
    levels=np.asarray([.05,.1,.2]);cl=levels[np.abs(pred[:,None]-levels).argmin(1)]
    v=true.var()
    return dict(n=len(true),MAE=float(np.abs(pred-true).mean()),classification_accuracy=float((cl==true).mean()),
        EV=float(1-(true-pred).var()/v) if v>1e-12 else None)
def main():
    ff=[];hist=[];y=[];parents=[];factors=[];traces=[]
    for s in read(OUT/'grid.json'):
        if s['factor'].startswith('traffic'):continue
        for t in (0,1,2):
            r=numbers(read(OUT/f"runs/{s['id']}_C0_{t}.json"))
            for row in r['audit'][::16]:
                x=feature(row);ff.append(x);hist.append(x+[float(row['p_window']),float(row['p_ewma'])])
                y.append(float(row['p_true']));parents.append(s['parent']);factors.append(s['factor']);traces.append(s['id'])
    X=np.asarray(ff);HX=np.asarray(hist);Y=np.asarray(y);P=np.asarray(parents);C=np.asarray(factors)
    splits=[('parent',p,P!=p,P==p) for p in sorted(set(parents))]
    splits += [('transition',f,C!=f,C==f) for f in ('low-high-low','high-low-high')]
    rows=[]
    for kind,g,tr,te in splits:
        rows.append(dict(split=kind,group=g,instantaneous=score(X,Y,tr,te),history=score(HX,Y,tr,te),
            trace_disjoint=not (set(np.asarray(traces)[tr])&set(np.asarray(traces)[te]))))
    write('history_probe.json',dict(rows=rows,samples=len(Y),input_dim=X.shape[1],history_dim=HX.shape[1],
        protocol_sha=sha(ROOT/'docs/STAGE8C4M_HISTORY_PROBE_PROTOCOL.md'),posthoc_diagnostic=True,
        target='current hidden p, offline only',policy_updates=0,policy_checkpoints=0,held_out_access=False,
        absolute_clock_input=False,regime_ID_input=False,adaptive_action_target_probe=False))
    print(rows,flush=True)
if __name__=='__main__':main()
