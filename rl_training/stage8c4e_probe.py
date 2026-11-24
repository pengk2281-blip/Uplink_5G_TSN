"""Fixed offline diagnostic estimators. No policy, critic, optimizer or deployment."""
import numpy as np
from time import perf_counter_ns
from dataclasses import replace
from rl_training.stage8c4_diagnostic_probe import current_features, cross_validate

def causal_features(obs,O,ctx):
    # Deliberately strip all exact opportunity targets. H/masks are public inputs.
    z=tuple(tuple(0 for _ in obs.flows) for _ in O.action_ids)
    safe=replace(O,X=z,U=z,delta_X=z,delta_U=z)
    raw=current_features(obs,safe,ctx)
    x=raw[:256]
    for j in range(9):x+=raw[256+24*j:256+24*j+4]
    return x

def residual_features(obs,O,ctx):
    x=current_features(obs,O,ctx)
    for j in range(5):
        if j>=len(obs.flows):x += [0.,0.,0.];continue
        v=obs.flows[j];m=float(v.contract.epsilon)-v.M/v.N if v.N else 0.
        x += [float(v.N>0),m,1/v.N if v.N else 0.]
    return x

def action_features(obs,O,action):
    j=O.action_ids.index(action);p=next((p for p in obs.packets if p.packet_id==action),None)
    fid=p.flow_id if p else None
    x=[float(action=='idle'),*map(float,O.H[j])]
    for k in range(5):
        if k>=len(obs.flows):x += [0.,0.,0.];continue
        v=obs.flows[k]
        x += [float(v.contract.flow_id==fid),float(O.delta_X[j][k]),float(O.delta_U[j][k]/v.contract.period)]
    return x

def ridge_cv(x,y,groups):
    x=np.asarray(x,float);y=np.asarray(y,float);groups=np.asarray(groups);one=y.ndim==1
    if one:y=y[:,None]
    pred=np.zeros_like(y);folds=[]
    for g in sorted(set(groups)):
        tr=groups!=g;te=~tr;mu=x[tr].mean(0);sd=x[tr].std(0);sd[sd<1e-8]=1
        tx=(x[tr]-mu)/sd;qx=(x[te]-mu)/sd;ym=y[tr].mean(0)
        # Fixed alpha=1, no fitting on the held-out group, dual ridge.
        coef=tx.T@np.linalg.solve(tx@tx.T+np.eye(tr.sum()),y[tr]-ym)
        pred[te]=qx@coef+ym
        folds.append(dict(group=str(g),train=int(tr.sum()),test=int(te.sum())))
    return pred[:,0].tolist() if one else pred.tolist(),folds

def knn_cv_multi(x,y,groups,k=5):
    x=np.asarray(x,float);y=np.asarray(y,float);groups=np.asarray(groups);pred=np.zeros_like(y);folds=[]
    for g in sorted(set(groups)):
        tr=groups!=g;te=~tr;mu=x[tr].mean(0);sd=x[tr].std(0);sd[sd<1e-8]=1
        tx=(x[tr]-mu)/sd;qx=(x[te]-mu)/sd
        dist=((qx[:,None,:]-tx[None,:,:])**2).mean(2)
        nn=np.argsort(dist,axis=1,kind='stable')[:,:min(k,tr.sum())]
        pred[te]=y[tr][nn].mean(1);folds.append(dict(group=str(g),train=int(tr.sum()),test=int(te.sum())))
    return pred.tolist(),folds

def summary(y,p,tol=1e-8):
    y=np.asarray(y,float);p=np.asarray(p,float);nz=np.abs(y)>tol;err=y-p;var=y.var()
    weights=np.abs(y[nz]);correct=np.sign(p[nz])==np.sign(y[nz])
    majority=max(float((y[nz]>0).mean()),float((y[nz]<0).mean())) if nz.any() else None
    def rank(v):
        order=np.argsort(v,kind='stable');r=np.zeros(len(v));i=0
        while i<len(v):
            j=i+1
            while j<len(v) and v[order[j]]==v[order[i]]:j+=1
            r[order[i:j]]=(i+j-1)/2;i=j
        return r
    ry,rp=rank(y),rank(p)
    rho=float(np.corrcoef(ry,rp)[0,1]) if ry.std()>0 and rp.std()>0 else None
    return dict(n=len(y),nonzero=int(nz.sum()),EV=float(1-err.var()/var) if var>1e-14 else None,
        target_variance=float(var),error_variance=float(err.var()),MAE=float(abs(err).mean()),
        nonzero_sign_accuracy=float(correct.mean()) if nz.any() else None,
        majority_sign_baseline=majority,regret_weighted_sign_accuracy=float((weights*correct).sum()/weights.sum()) if nz.any() else None,
        Spearman=rho)

def fitted_knn_latency(x,y,queries):
    x=np.asarray(x,float);y=np.asarray(y,float);mu=x.mean(0);sd=x.std(0);sd[sd<1e-8]=1;tx=(x-mu)/sd
    ns=[]
    for query in queries:
        start=perf_counter_ns();q=(np.asarray(query)-mu)/sd
        nn=np.argsort(((q-tx)**2).mean(1),kind='stable')[:5];_=y[nn].mean(0)
        ns.append(perf_counter_ns()-start)
    return ns
