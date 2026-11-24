"""Offline diagnostic regression/ranking only. Cannot construct/control a scheduler.

No policy, optimizer, actor checkpoint or certification path. Whole configurations
are held out inside development data. Targets come from new P2 causal labels.
"""
from fractions import Fraction as F
from collections import defaultdict
import numpy as np
from scipy.optimize import linprog
from r20_6g_tsn.research.stage8c4l.common import read,write,OUT
from r20_6g_tsn.research.stage8c4k.analyze import comparison,PRIMARY

def num(x):return float(F(x)) if x is not None else 0.

def action_vector(v,cc):
    raw=[num(v[k]) for k in ('Z','Y','N','M','retry','slack')]
    raw += [num(x) for x in v['H']]+[float(v['traffic_class']=='A'),float(v['flow'] is None)]
    raw += [sum(map(num,v[k])) for k in ('O_X','O_U')]
    if not cc:return raw
    raw += [num(v[k]) for k in ('margin','S1','G','P1','P2')]
    raw += [float(v['margin'] is None),float(v['boundary_crossing'])]
    raw += [sum(num(x) for x in v['PCI'][k]) for k in ('avg','time')]
    raw += [num(v['PCI'][k]) for k in ('Z_score','Y_score')]
    return raw

def vectors(r,a,cc):
    vv={v['action']:v for v in r['features']};x=action_vector(vv[a],cc);y=action_vector(vv[r['original']],cc)
    # Pairwise differences only; arbitrary IDs, session truth and scenario strings are absent.
    return [v-w for v,w in zip(x,y)]

def tree_fit(X,y,depth=0):
    major=1 if sum(y==1)*2>=len(y) else -1
    if depth>=3 or len(y)<4 or len(set(y))==1:return major
    best=None
    for j in range(X.shape[1]):
        # Fixed median split: no model/threshold search against validation.
        threshold=np.median(X[:,j]);left=X[:,j]<=threshold
        if min(sum(left),sum(~left))<2:continue
        def impurity(z):
            p=sum(z==1)/len(z);return len(z)*2*p*(1-p)
        score=impurity(y[left])+impurity(y[~left])
        item=(score,j,threshold,left)
        if best is None or item[:2]<best[:2]:best=item
    if best is None:return major
    _,j,t,left=best
    return (j,t,tree_fit(X[left],y[left],depth+1),tree_fit(X[~left],y[~left],depth+1))

def tree_predict(node,x):
    if isinstance(node,int):return node
    j,t,a,b=node;return tree_predict(a if x[j]<=t else b,x)

def fit_predict(name,X,y,T):
    center=X.mean(0);scale=X.std(0);scale[scale<1e-9]=1
    if name=='pairwise_rank':center=np.zeros_like(center)
    X=(X-center)/scale;T=(T-center)/scale
    if name=='tree':return np.array([tree_predict(tree_fit(X,y),x) for x in T])
    if name in ('linear','pairwise_rank'):
        if name=='linear':X=np.column_stack([np.ones(len(X)),X]);T=np.column_stack([np.ones(len(T)),T])
        w=np.linalg.solve(X.T@X+np.eye(X.shape[1]),X.T@y)
        return np.where(T@w>=0,1,-1)
    # One fixed small diagnostic MLP, NumPy only; 200 steps, no policy gradients.
    rng=np.random.default_rng(0);w=rng.normal(0,.05,(X.shape[1],8));b=np.zeros(8);v=rng.normal(0,.05,8);c=0.
    target=(y+1)/2
    for _ in range(200):
        h=np.tanh(X@w+b);q=1/(1+np.exp(-np.clip(h@v+c,-30,30)));d=(q-target)/len(y)
        dv=h.T@d;dc=d.sum();dh=d[:,None]*v*(1-h*h)
        w-=.01*X.T@dh;b-=.01*dh.sum(0);v-=.01*dv;c-=.01*dc
    return np.where(np.tanh(T@w+b)@v+c>=0,1,-1)

def cv(labels,cc,name):
    pred=[];folds=[]
    for config in sorted({v['config'] for v in labels}):
        tr=[v for v in labels if v['config']!=config];ts=[v for v in labels if v['config']==config]
        if not tr:continue
        X=np.array([v['CC' if cc else 'raw'] for v in tr]);T=np.array([v['CC' if cc else 'raw'] for v in ts]);y=np.array([v['label'] for v in tr])
        major=1 if sum(y==1)*2>=len(y) else -1
        pp=fit_predict(name,X,y,T) if len(set(y))==2 else np.full(len(T),major)
        rows=[(int(a),v['label'],major) for a,v in zip(pp,ts)];pred+=rows
        folds.append(dict(config=config,train=len(tr),test=len(ts),correct=sum(a==b for a,b,_ in rows),majority_correct=sum(m==b for _,b,m in rows)))
    n=len(pred);acc=sum(a==b for a,b,m in pred)/n if n else None;base=sum(m==b for a,b,m in pred)/n if n else None
    recalls=[sum(a==b for a,b,m in pred if b==v)/sum(b==v for a,b,m in pred) for v in (1,-1) if any(b==v for a,b,m in pred)]
    bal=sum(recalls)/2 if len(recalls)==2 else None
    counts=[sum(v['label']==k for v in labels) for k in (1,-1)];configs=len({v['config'] for v in labels})
    eligible=len(labels)>=20 and configs>=3 and min(counts)>=5
    return dict(samples=len(labels),configs=configs,positive=counts[0],negative=counts[1],accuracy=acc,majority=base,
        balanced_accuracy=bal,eligible=eligible,passed=eligible and acc is not None and acc>=.7 and bal>=.65 and acc-base>=.1,
        folds=folds,scope='development-only stable three-CRN metric labels; not a policy model')

def joint_review(rows):
    out=[]
    for r in rows:
        co=r['CC']['cohort'];features=r['features'];X=np.array([[num(v) for v in f['O_X']] for f in features]);U=np.array([[num(v) for v in f['O_U']] for f in features])
        aa=[];bb=[]
        for i,c in enumerate(co):
            aa.append(-X[:,i]);bb.append(-num(F(c['M']+c['q'])-F(c['epsilon'])*c['D']))
        # Only channels actually evaluated by O are present in the time deficits.
        deficits=r['CC']['deficits'];first=deficits[0]['time']
        for i,c in enumerate(co):
            if first[i] is not None:
                aa.append(U[:,i]);bb.append(num(F(c['eta'])*c['projection_end']-c['U']-c['gap']))
        lp=linprog(np.zeros(len(features)),A_ub=np.array(aa),b_ub=np.array(bb),A_eq=np.ones((1,len(features))),b_eq=[1.],bounds=(0,None),method='highs')
        out.append(dict(root=r['root'],pure=bool(r['CC']['joint_pure_recoverable_actions']),convex_mean_feasible=lp.success,
            scope='one shared mixture of frozen O action rows; only current cohort, not complete session capacity'))
    # Strict common-resource red team: both independent maxima are 1; .8+.8>1 cannot jointly recover.
    lp=linprog([0.,0.],A_ub=[[-1.,0.],[0.,-1.]],b_ub=[-.8,-.8],A_eq=[[1.,1.]],b_eq=[1.],bounds=(0,None),method='highs')
    assert not lp.success
    return dict(rows=out,roots=len(out),pure_recoverable=sum(v['pure'] for v in out),convex_mean_recoverable=sum(v['convex_mean_feasible'] for v in out),
        independent_maxima_counterexample=dict(rows=[[1,0],[0,1]],required=[.8,.8],independent_check=True,joint_check=False),
        LP_offline_only=True,online_future_access=False)

def main():
    rows=read(OUT/'paired_summary.json')['rows'];labels=defaultdict(list)
    for r in rows:
        for a in r['legal']:
            if a==r['original']:continue
            c=comparison(r,a)
            for k in PRIMARY:
                d=[v[k] for v in c['deltas']]
                if any(x is None for x in d):continue
                if all(x>=F(1,1000) for x in d) or all(x<=-F(1,1000) for x in d):
                    labels[k].append(dict(config=r['scenario'],root=r['root'],label=1 if d[0]>0 else -1,
                        raw=vectors(r,a,False),CC=vectors(r,a,True)))
    result={}
    for k in PRIMARY:
        ll=labels[k];result[k]={space:{name:cv(ll,space=='CC',name) for name in ('linear','tree','MLP','pairwise_rank')} for space in ('raw','CC')}
    write('predictability.json',dict(metrics=result,passed=any(v['passed'] for metric in result.values() for methods in metric.values() for v in methods.values()),
        policy_updates=0,checkpoints=0,training_type='offline supervised diagnostic only',feature_ids=False,held_out_access=False))
    write('joint_recoverability.json',joint_review(rows))
    for k,v in result.items():print(k,[(space,name,x['samples'],x['accuracy'],x['balanced_accuracy'],x['passed']) for space,methods in v.items() for name,x in methods.items()],flush=True)
if __name__=='__main__':main()
