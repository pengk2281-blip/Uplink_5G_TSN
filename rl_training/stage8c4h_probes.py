"""Fixed offline diagnostic regressors. Never called by a scheduler/policy."""
from fractions import Fraction as F
import numpy as np
from r20_6g_tsn.research.stage8c4h.common import OUT,read,write

def number(x):return float(F(x)) if isinstance(x,str) else float(x)

def metric(y,p,baseline):
    y,p,baseline=map(np.asarray,(y,p,baseline));var=float(np.var(y));nz=np.abs(y)>1e-12
    sign=float(np.mean(np.sign(y[nz])==np.sign(p[nz]))) if nz.any() else None
    return dict(N=len(y),nonzero=int(nz.sum()),EV=1-float(np.var(y-p))/var if var>1e-20 else None,
        MSE=float(np.mean((y-p)**2)),sign_accuracy=sign,
        train_majority_accuracy=float(np.mean(np.sign(y[nz])==np.sign(baseline[nz]))) if nz.any() else None,
        weighted_sign_accuracy=float(np.sum(np.abs(y[nz])*(np.sign(y[nz])==np.sign(p[nz])))/np.sum(np.abs(y[nz]))) if nz.any() else None,
        constant_or_zero_target=var<=1e-20)

def fit_predict(X,y,train,test,kind):
    # All preprocessing is fitted in training traces only.
    mean=X[train].mean(0);std=X[train].std(0);std[std<1e-9]=1
    A=(X[train]-mean)/std;B=(X[test]-mean)/std
    if kind=='ridge':
        ym=y[train].mean();coef=np.linalg.solve(A.T@A+np.eye(A.shape[1]),A.T@(y[train]-ym))
        return B@coef+ym
    d=((B[:,None,:]-A[None,:,:])**2).sum(2);idx=np.argsort(d,axis=1,kind='stable')[:,:min(5,len(A))]
    return y[train][idx].mean(1)

def cv(rows,target,kind):
    X=np.asarray([r['x'] for r in rows],float);y=np.asarray([r['y'][target] for r in rows],float)
    group=np.asarray([r['scenario'] for r in rows]);pred=np.zeros_like(y);base=np.zeros_like(y);folds=[]
    for g in sorted(set(group)):
        tr=group!=g;te=~tr
        pred[te]=fit_predict(X,y,tr,te,kind)
        labels=np.sign(y[tr][np.abs(y[tr])>1e-12]);majority=1 if np.sum(labels>=0)>=np.sum(labels<0) else -1
        base[te]=majority
        folds.append(dict(valid_trace=g,train_traces=sorted(set(group[tr])),train_rows=int(tr.sum()),valid_rows=int(te.sum()),
            **metric(y[te],pred[te],base[te])))
    return dict(target=target,model=kind,pooled=metric(y,pred,base),folds=folds,
        predictions=[dict(scenario=r['scenario'],root=r['root'],replica=r['replica'],truth=float(a),prediction=float(b),baseline=float(c))
                     for r,a,b,c in zip(rows,y,pred,base)])

def main():
    pairs=read(OUT/'paired_summary.json')['rows'];state=[];action=[];pair=[]
    for row in pairs:
        results=row['branches'];ys=[]
        for result in results:
            fs=result['flows'];met=result['metrics']
            ys.append(dict(Z=sum(number(f['remaining_Z']) for f in fs),
                Y=sum(number(f['remaining_Y']) for f in fs if f['remaining_Y'] is not None),
                excess=number(met['average_excess']),availability=number(met['time_excess']),
                worst=number(met['worst_flow_miss'])))
        tag={k:row[k] for k in ('scenario','root','replica')}
        state.append(dict(**tag,x=row['public_state_features'],y={k:(ys[0][k]+ys[1][k])/2 for k in ys[0]}))
        for choice,features,y in zip(('A','B'),(row['action_A_features'],row['action_B_features']),ys):
            action.append(dict(**tag,x=row['public_state_features']+features,y=y,choice=choice))
        target={k:ys[0][k]-ys[1][k] for k in ys[0]}
        target.update(residual_M=sum(number(v) for v in row['residual_M']),
            residual_U=sum(number(v) for v in row['residual_U'])/61440,
            tail_only_M=sum(number(v) for v in row['tail_only_M']),
            tail_only_U=sum(number(v) for v in row['tail_only_U'])/61440)
        pair.append(dict(**tag,x=row['pair_features'],y=target))
    tables={}
    for name,rows in (('state',state),('action',action),('pairwise',pair)):
        tables[name]=[cv(rows,target,kind) for target in rows[0]['y'] for kind in ('ridge','kNN5')] if rows else []
    write('probes.json',dict(results=tables,policy_updates=0,diagnostic_only=True,
        independent_roots=len(set(r['root'] for r in pairs)),supervised_algorithms=['ridge alpha=1','kNN k=5'],
        split='leave one whole V2 trace out',future_input=False,
        caveat='These fixed aggregate-feature probes are neither a predictability ceiling nor independent certification. Two tapes per root are dependent.'))
    for r in tables.get('pairwise',[]):print(r['model'],r['target'],r['pooled'],flush=True)

if __name__=='__main__':main()
