import numpy as np
import torch
from ..mainline_signed_risk_adapter_v1.constructor import cache_hash

def workload(rows,states=7680,columns=2305):
    key=(np.arange(columns,dtype=np.float64)*2.**-15).tobytes()
    # Deterministic, nonuniform finite data; neither checkpoints nor forward calls.
    J=np.empty((rows,columns),dtype=np.float64)
    for i in range(rows):J[i]=(np.arange(columns,dtype=np.float64)%41-20)*(i%17-8)*2.**-18
    logits=(np.arange(states*9,dtype=np.float64).reshape(states,9)%53-26)*2.**-5
    coefficients=(np.arange(states*18,dtype=np.float64).reshape(states,2,9)%31-15)*2.**-10
    values=dict(key=key,theta=torch.arange(columns,dtype=torch.float64)*2.**-18,
        logits=logits,weights=np.full((states,9),1/9,dtype=np.float64),
        vector=np.arange(rows,dtype=np.float64)*2.**-20,
        detail={str(i):dict(expected=dict(precision=80,status='CERTIFIED_NONINCREASE',lower='0',upper='1E-80'),
                            high=dict(precision=160,status='UNRESOLVED_REJECT',lower='-1E-160',upper='1E-160')) for i in range(states)},
        coefficients=coefficients)
    derivative=dict(key=key,J=J)
    for v in (values,derivative):v['hash']=cache_hash(v)
    layout=dict(active=list(range(states)),witness=[(i,i,i%9,(i+1)%9) for i in range(states)],
                expected=[(i,i) for i in range(states)],high=[(i,i) for i in range(states)])
    return layout,values,derivative
