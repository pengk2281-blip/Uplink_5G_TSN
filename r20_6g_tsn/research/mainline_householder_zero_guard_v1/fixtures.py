import numpy as np
from ..mainline_householder_block_v1.fixtures import scalar_reference

ENV={'round_down':1,'round_up':2,'round_zero':3,'FTZ':4,'DAZ':5}
REJECT_MATRIX={'negative_zero_lower','negative_zero_upper','nan_active','inf_active','dense_lower'}
MID_FALLBACK={'overflow_up','overflow_sm','mixed_qr','near_pivot'}

def make_qr(name):
    n=6;me=8 if name in ('upper_rect','rect_gap') else 6;LE=me+2
    E=np.full((LE,n),77.,dtype=np.float64,order='F');E[:me]=0.
    for j in range(n):
        E[j,j]=2.
        for i in range(j):E[i,j]=((2*i+3*j)%7-3)/16
    f=np.full(LE,77.);f[:me]=(np.arange(me)%5-2)/8
    if name=='zero_diag':E[0,0]=0.
    if name=='negative_diag':
        for i in range(0,n,2):E[i,i]=-E[i,i]
    if name=='negative_zero_lower':E[1,0]=-0.
    if name=='negative_zero_upper':E[0,2]=-0.
    if name=='nan_active':E[0,3]=np.nan
    if name=='inf_active':E[0,3]=np.inf
    if name=='dense_lower':E[2,0]=.125
    if name=='overflow_up':E[0,0]=1e308
    if name=='overflow_sm':E[0,0]=4e307;E[0,1]=4.
    if name=='mixed_qr':E[1,1]=4e307;E[1,2]=4.
    if name=='underflow_b':E[0,0]=1e-200
    if name=='subnormal_C':E[0,1]=np.nextafter(0.,1.)
    if name=='underflow_sm':E[0,0]=1e-150;E[0,1]=1e-200
    if name=='negative_zero_padding':E[me:,0]=-0.;f[me:]=-0.
    if name=='nan_padding':E[me:,0]=np.nan;f[me:]=np.nan
    if name=='near_pivot':E[0,0]=np.nextafter(0.,1.)
    if name=='rect_gap':E[0,1:]=0.;E[1,2:]=0.
    return dict(E=E,f=f),dict(LE=LE,me=me,n=n),ENV.get(name,0)

def independent_qr(data,d):
    # Compose an independently implemented scalar H12, not the new native QR.
    E=data['E'].copy(order='F');f=data['f'].copy();t=np.array(0.)
    n=d['n'];me=d['me'];LE=d['LE']
    for i in range(n):
        j=min(i+1,n-1)
        hd=dict(mode=1,lpivot=i+1,l1=i+2,m=me,iue=1,ice=1,icv=LE,ncv=n-i-1)
        part=dict(U=E[:,i].copy(),UP=t.copy(),C=E[:,j:].ravel(order='F').copy())
        after=scalar_reference(part,hd);E[:,i]=after['U'];t=after['UP']
        if hd['ncv']>0:E[:,j:]=after['C'].reshape((LE,n-j),order='F')
        hd.update(mode=2,icv=1,ncv=1)
        after=scalar_reference(dict(U=E[:,i].copy(),UP=t.copy(),C=f.copy()),hd);f=after['C']
    return dict(E=E,f=f)

def design_checks():
    # Strong counterexamples to unconditional tail deletion, using scalar H2.
    dims=dict(mode=2,lpivot=1,l1=2,m=2,iue=1,ice=1,icv=2,ncv=1)
    signed=dict(U=np.array([-1.,0.]),UP=np.array(2.),C=np.array([-1.,-0.]))
    reference=scalar_reference(signed,dims)
    assert reference['C'][1]==0 and not np.signbit(reference['C'][1]) and np.signbit(signed['C'][1])
    bad=dict(U=np.array([-1.,0.]),UP=np.array(2.),C=np.array([1.,np.inf]))
    with np.errstate(all='ignore'):out=scalar_reference(bad,dims)
    assert np.isnan(out['C'][0])
    cases=[]
    for name in ('upper_square','upper_rect','negative_zero_lower','negative_zero_upper','nan_active','inf_active','dense_lower','negative_zero_padding','nan_padding'):
        data,d,env=make_qr(name);active=data['E'][:d['me']]
        eligible=np.isfinite(active).all() and not ((active==0)&np.signbit(active)).any() and np.all(active[np.tril_indices(d['me'],-1,d['n'])]==0)
        assert bool(eligible)==(name not in REJECT_MATRIX)
        cases.append(dict(case=name,expected_matrix_eligible=bool(eligible)))
    return dict(passed=True,unconditional_zero_elimination_refuted=True,negative_zero_counterexample=True,
        inf_times_zero_counterexample=True,matrix_classification=cases,
        proof_domain='finite clean upper-triangular active E; nearest-even, gradual underflow; guarded scalar intermediates',
        research_forwards=0,solver_calls=0)
