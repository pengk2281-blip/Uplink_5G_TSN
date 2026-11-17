"""Static implication labels, not runtime row deletion. Original row IDs retained."""
from collections import Counter
from fractions import Fraction as F
import math
import numpy as np


def classify(meta,old):
    descriptions=[];active=[];witness=[];expected=[];high=[];groups={}
    for i,m in enumerate(meta):
        legal=[j for j,ok in enumerate(m['mask']) if ok]
        g=list(map(F,m['guidance']));best=max(g[j] for j in legal)
        r={j:best-g[j] for j in legal}
        a=min(legal,key=lambda j:(-old[i,j],m['deadlines'].get(m['actions'][j],10**30),m['actions'][j]))
        distinct=len(set(r.values()))>1
        counts=dict(states=1,active=int(distinct),entry_errors=int(r[a]>0),witness=0,expected=0,high=0,
                    identical_coefficients=0,single_bad_implication=0,retained_expected=0)
        if distinct:
            k=len(active);active.append(i)
            safe=[j for j in legal if r[j]<=r[a]]
            q=min(safe,key=lambda j:(-old[i,j],m['deadlines'].get(m['actions'][j],10**30),m['actions'][j]))
            w=[(k,q,j) for j in legal if j not in safe];witness.extend(w);counts['witness']=len(w)
            coeff=[float(r.get(j,0)) for j in range(9)]
            flag=[float(r.get(j,0)>F(1,20)) for j in range(9)]
            assert all(math.isfinite(v) and v>=0 for v in coeff)
            expected_exists=bool(m['critical'])
            high_exists=expected_exists and len({r[j]>F(1,20) for j in legal})>1
            label=None
            if expected_exists:
                expected.append(k);counts['expected']=1
                if high_exists:
                    high.append(k);counts['high']=1
                    if np.asarray(coeff,dtype=np.float64).tobytes()==np.asarray(flag,dtype=np.float64).tobytes():
                        label='identical_coefficients'
                    elif sum(r[j]>0 for j in legal)==1:label='single_bad_implication'
                counts[label or 'retained_expected']=1
            descriptions.append(dict(global_index=i,config=m['config'],record_index=m['record_index'],
                active_index=k,input_hash=m['input_hash'],critical=m['critical'],
                expected_exists=expected_exists,high_exists=high_exists,rule=label,
                legal_actions=legal,regrets={str(j):str(r[j]) for j in legal},
                witness_actions=[dict(q=q,j=j) for _,q,j in w]))
        for name in ['all',m['config']]:groups.setdefault(name,Counter()).update(counts)
    ne=len(witness);nh=len(expected);map_high={k:ne+nh+j for j,k in enumerate(high)}
    map_expected={k:ne+j for j,k in enumerate(expected)}
    relations=[]
    for d in descriptions:
        if d['rule']:
            k=d['active_index']
            relations.append(dict(global_index=d['global_index'],config=d['config'],record_index=d['record_index'],
                input_hash=d['input_hash'],expected_row=map_expected[k],retained_high_row=map_high[k],rule=d['rule']))
    m=ne+nh+len(high)+3;implied={d['expected_row'] for d in relations}
    keep=[j for j in range(m) if j not in implied]
    return dict(groups={k:dict(v) for k,v in groups.items()},original_rows=m,
        implied_expected_rows=len(implied),represented_rows=len(keep),retained_row_ids=keep,
        relations=relations,active_states=descriptions,
        all_witness_and_high_rows_retained=all(j in keep for j in list(range(ne))+list(range(ne+nh,m))),
        full_certificate_required=True,solver_trace_equivalence=False,runtime_speedup='UNKNOWN')
