"""Independent endpoint-to-binary64 and full-state forward; no primary risk math."""
from decimal import Context,Decimal,ROUND_FLOOR,ROUND_CEILING
from fractions import Fraction as F
import math
import numpy as np
import torch
from ..mainline_behavior_repair_trial_v1.review import intervals,directions
from ..mainline_constraint_representation_trial_v1.proxy_review import full_proxy,own_map

def lower_bound(old,new,m):
    status=directions(old,new,m);out={};cache={}
    for kind in ('expected','high'):
        if status[kind]=='IDENTITY':low=Decimal(0);precision=None
        else:
            precision=None
            for n in (80,160):
                if n not in cache:cache[n]=(intervals(old,m,n),intervals(new,m,n))
                b,a=cache[n]
                if n==160 or a[kind][1]<=b[kind][0] or a[kind][0]>b[kind][1]:precision=n;break
            b,a=cache[precision];low=Context(prec=precision,rounding=ROUND_FLOOR).subtract(b[kind][0],a[kind][1])
        value=float(low)
        if F(value)>F(low):value=math.nextafter(value,-math.inf)
        if not math.isfinite(value) or F(value)>F(low):raise ValueError('independent risk lower bound invalid')
        out[kind]=dict(value=value,status=status[kind],precision=precision)
    return out

def own_coefficients(z,m):
    # Fixed 80-digit formula independently expressed; no primary coefficient function.
    ctx=Context(prec=80);ids=np.flatnonzero(m['mask']).tolist();scores=[F(m['guidance'][j]) for j in ids];best=max(scores)
    vals=[F(float(z[j])) for j in ids];peak=max(vals)
    dec=lambda q:ctx.divide(Decimal(q.numerator),Decimal(q.denominator))
    exponent=[ctx.exp(dec(q-peak)) for q in vals];total=Decimal(0)
    for w in exponent:total=ctx.add(total,w)
    probs=[ctx.divide(w,total) for w in exponent];r=[best-g for g in scores];out=np.zeros((2,9),np.float64)
    for row,c in enumerate((r,[F(int(v>F(1,20))) for v in r])):
        values=[dec(q) for q in c];weighted=Decimal(0)
        for p,q in zip(probs,values):weighted=ctx.add(weighted,ctx.multiply(p,q))
        for j,p,q in zip(ids,probs,values):out[row,j]=float(ctx.multiply(p,ctx.subtract(q,weighted)))
    return out

def deployed(l,b,theta,delta,u):
    radius=float(torch.tensor(delta,dtype=torch.float64).norm());stored=torch.tensor(theta,dtype=torch.float64)+radius*torch.tensor(u,dtype=torch.float64)
    named={};at=0
    for key,p in l.policy.named_parameters():named[key]=stored[at:at+p.numel()].reshape(p.shape);at+=p.numel()
    if at!=2305:raise ValueError('parameter scope')
    with torch.no_grad():z=torch.func.functional_call(l.policy,named,(b['dx'],b['dp'],b['dm']));weights=z.softmax(-1)
    return stored.numpy(),z.numpy(),weights.numpy()

def layout(meta,baseline):
    active=[];witness=[];es=[];hs=[]
    for i,m in enumerate(meta):
        ids=np.flatnonzero(m['mask']).tolist();scores={j:F(m['guidance'][j]) for j in ids};best=max(scores.values());r={j:best-g for j,g in scores.items()}
        if len(set(r.values()))<2:continue
        a=min(ids,key=lambda j:(-float(baseline[i,j]),m['deadlines'].get(m['actions'][j],10**30),m['actions'][j]))
        safe=[j for j in ids if r[j]<=r[a]];q=min(safe,key=lambda j:(-float(baseline[i,j]),m['deadlines'].get(m['actions'][j],10**30),m['actions'][j]))
        k=len(active);active.append(i);witness.extend((i,k,q,j) for j in ids if r[j]>r[a])
        if m['critical']:
            es.append((i,k))
            if min(r.values())<=F(1,20)<max(r.values()):hs.append((i,k))
    return dict(active=active,witness=witness,expected=es,high=hs)

def signed_vector(original,lay,meta,old,new,guard=lambda:None):
    result=original.copy();at=len(lay['witness']);cache={};statuses={};count=0
    for kind in ('expected','high'):
        for i,k in lay[kind]:
            if count%64==0:guard()
            if i not in cache:cache[i]=lower_bound(old[i],new[i],meta[i])
            result[at]=cache[i][kind]['value'];statuses[cache[i][kind]['status']]=statuses.get(cache[i][kind]['status'],0)+1
            at+=1;count+=1
    if at+3!=len(result):raise ValueError('row scope')
    return result,dict(rows=count,directions=statuses)

def gate(old_ok,signed_ok,raw_ok):
    return bool(raw_ok and old_ok and signed_ok)
