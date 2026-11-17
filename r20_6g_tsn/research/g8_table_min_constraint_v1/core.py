"""Exact finite-vector group minimum. No source, optimizer, or teacher access."""
from fractions import Fraction as F
import numpy as np

def layout(meta,old):
    witness=[];expected=[];high=[];eligible=set()
    for i,m in enumerate(meta):
        legal=[j for j,ok in enumerate(m['mask']) if ok];g=list(map(F,m['guidance']));top=max(g[j] for j in legal);r={j:top-g[j] for j in legal}
        if len(set(r.values()))==1:continue
        a=min(legal,key=lambda j:(-old[i,j],m['deadlines'].get(m['actions'][j],10**30),m['actions'][j]))
        safe=[j for j in legal if r[j]<=r[a]];q=min(safe,key=lambda j:(-old[i,j],m['deadlines'].get(m['actions'][j],10**30),m['actions'][j]))
        witness.extend(('gap',i,q,j) for j in legal if j not in safe)
        if m['critical']:
            expected.append(('expected',i,-1,-1))
            if len({int(r[j]>F(1,20)) for j in legal})>1:high.append(('high',i,-1,-1))
            if len(legal)==2:eligible.add(i)
    rows=witness+expected+high;groups=[];joined={}
    for at,(_,i,_,_) in enumerate(rows):
        if i in eligible:
            if i not in joined:joined[i]=len(groups);groups.append([])
            groups[joined[i]].append(at)
        else:groups.append([at])
    validate_groups(groups,len(rows))
    return tuple(rows),tuple(tuple(v) for v in groups)

def validate_groups(groups,n):
    ids=[]
    for group in groups:
        if not group:raise ValueError('empty constraint group')
        if any(type(i) not in (int,np.int64) or i<0 or i>=n for i in group):raise ValueError('invalid original row')
        ids.extend(group)
    if sorted(ids)!=list(range(n)):raise ValueError('every original row exactly once required')

def compress(full,groups):
    if full.ndim!=1 or full.dtype!=np.float64 or not np.isfinite(full).all():raise ValueError('finite binary64 original vector required')
    validate_groups(groups,len(full));selected=[]
    for group in groups:selected.append(min(group,key=lambda i:(full[i],i)))
    selected=np.array(selected,dtype=np.int64);return full[selected].copy(),selected
