"""Post-QR matrix transform only, independently expressed as X E=G.

Mathematical specification: SciPy v1.15.3 slsqp_optmz.f, lines 937-944.
This is not a reimplementation of LSI/SLSQP and is not installed in SciPy.
"""
import numpy as np
from scipy.linalg.blas import dtrsm

RANK_THRESHOLD=2.22e-16


def validate(E,f,G,h):
    if any(not isinstance(a,np.ndarray) or a.dtype!=np.float64 for a in (E,f,G,h)):
        raise ValueError('float64 ndarray inputs required')
    if E.ndim!=2 or E.shape[0]!=E.shape[1] or E.shape[0]<1:raise ValueError('square nonempty E required')
    n=E.shape[0]
    if f.shape!=(n,) or G.ndim!=2 or G.shape[1]!=n or h.shape!=(G.shape[0],):raise ValueError('shape mismatch')
    if any(not np.isfinite(a).all() for a in (E,f,G,h)):raise ValueError('nonfinite input')
    if np.any(np.tril(E,-1)!=0):raise ValueError('post-QR upper triangular input required')
    if np.any(np.abs(np.diag(E))<RANK_THRESHOLD):raise ValueError('original rank threshold failure')


def transform(E,f,G,h):
    validate(E,f,G,h)
    if G.shape[0]==0:return G.copy(),h.copy()
    # Separate buffers: original scientific inputs never mutated.
    X=dtrsm(1.,np.array(E,order='F',copy=True),np.array(G,order='F',copy=True),
            side=1,lower=0,trans_a=0,diag=0,overwrite_b=1)
    hp=h-X@f
    if not np.isfinite(X).all() or not np.isfinite(hp).all():raise ValueError('nonfinite output')
    return X,hp


def scalar_reference(E,f,G,h):
    """Sequential recurrence for small controls; never used as speed baseline."""
    validate(E,f,G,h);X=G.copy();hp=h.copy();m,n=G.shape
    for i in range(m):
        for j in range(n):
            total=0.
            for k in range(j):total=total+X[i,k]*E[k,j]
            X[i,j]=(X[i,j]-total)/E[j,j]
        total=0.
        for k in range(n):total=total+X[i,k]*f[k]
        hp[i]=hp[i]-total
    return X,hp


def fixtures():
    result=[]
    for m,n in ((3,1),(4,3),(7,5)):
        E=np.eye(n,dtype=np.float64)
        for i in range(n):
            E[i,i]=(-1. if i%2 else 1.)*(2. if i%3==0 else .5)
            for j in range(i+1,n):E[i,j]=((i+2*j)%5-2)/16
        G=np.array([[((i+3*j)%7-3)/8 for j in range(n)] for i in range(m)],dtype=np.float64)
        f=np.array([(j%3-1)/4 for j in range(n)],dtype=np.float64)
        h=np.array([(i%5-2)/8 for i in range(m)],dtype=np.float64)
        result.append((f'n{n}_m{m}',E,f,G,h))
    E=np.array([[1.,1.,1.],[0.,2.,1.],[0.,0.,1.]],dtype=np.float64)
    result.append(('cancellation',E,np.zeros(3),np.array([[1e16,1e16+2,1e16]]),np.zeros(1)))
    return result


def large_fixture(m,n):
    E=np.eye(n,dtype=np.float64)
    i=np.arange(n-1);E[i,i+1]=.25
    i=np.arange(n-3);E[i,i+3]=1/32
    G=((np.arange(m,dtype=np.int64)[:,None]+3*np.arange(n,dtype=np.int64)[None,:])%17-8).astype(np.float64)/16
    f=(np.arange(n)%7-3).astype(np.float64)/16
    h=(np.arange(m)%11-5).astype(np.float64)/8
    return E,f,G,h
