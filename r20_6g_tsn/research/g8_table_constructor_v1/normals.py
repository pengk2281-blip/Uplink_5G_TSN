"""Exact one-inequality normal layout; preserve old C-driver spare-column behavior."""
import hashlib
import numpy as np
import scipy.optimize._slsqp_py as driver
ORIGINAL=driver._eval_con_normals
COUNTS=dict(direct_assemblies=0,fallback_assemblies=0,direct_native_calls=0,temporary_spare_writes=0)

def assemble(x,cons,la,n,m,meq,mieq):
    if meq or not m or len(cons['ineq'])!=1 or cons['eq']:
        COUNTS['fallback_assemblies']+=1;return ORIGINAL(x,cons,la,n,m,meq,mieq)
    con=cons['ineq'][0];view=con['jac'](x,*con['args'])
    if not isinstance(view,np.ndarray) or view.dtype!=np.float64 or view.shape!=(m,n) or la!=m or mieq!=m:raise ValueError('normal view dimensions')
    base=view.base
    if not isinstance(base,np.ndarray) or base.dtype!=np.float64 or base.shape!=(m,n+1) or not base.flags.f_contiguous or not base.flags.owndata:raise ValueError('owned full Fortran normals required')
    if not np.shares_memory(view,base) or view.ctypes.data!=base.ctypes.data or view.strides!=base.strides:raise ValueError('normal prefix view required')
    if not np.isfinite(view).all() or not np.all(base[:,-1]==0) or np.signbit(base[:,-1]).any():raise ValueError('finite prefix and positive-zero spare required')
    COUNTS['direct_assemblies']+=1;return base

def prefix_hash(a,n):
    h=hashlib.sha256()
    for first in range(0,n,32):h.update(a[:,first:min(first+32,n)].tobytes(order='F'))
    return h.hexdigest()

def call(backend,*args,**kw):
    a=args[8];n=len(args[2])
    if not isinstance(a,np.ndarray) or not a.flags.f_contiguous or a.flags.c_contiguous:return backend(*args,**kw)
    if a.shape!=(len(args[6]),n+1) or not np.all(a[:,-1]==0) or np.signbit(a[:,-1]).any():raise ValueError('original spare column required before native call')
    before=prefix_hash(a,n);COUNTS['direct_native_calls']+=1
    try:return backend(*args,**kw)
    finally:
        changed=bool(np.any(a[:,-1]!=0) or np.signbit(a[:,-1]).any());COUNTS['temporary_spare_writes']+=int(changed)
        a[:,-1]=0.
        if prefix_hash(a,n)!=before:raise ValueError('native changed non-spare normal columns')
