from copy import deepcopy
from unittest.mock import patch
from time import monotonic
import numpy as np
from scipy.optimize import minimize
import scipy.optimize._slsqp_py as driver
from . import normals
from ..mainline_slsqp_native_preflight_v1_1.fixtures import make
from ..mainline_zero_guard_adapter_v1.backend import kernel
from ..mainline_behavior_repair_trial_v1.transaction import digest

NAMES=('unconstrained','bounds','equality','inequality','redundant','mixed','disk','infeasible')

def run():
    answer=[];backend=kernel();begin=monotonic()
    for name in NAMES:
        results=[]
        for candidate in (False,True):
            f=make(name);trace=[]
            if candidate:
                for con in f['constraints']:
                    original=con['jac']
                    def padded(x,original=original):
                        a=np.asarray(original(x),dtype=np.float64);n=len(x);out=np.zeros((len(a),n+1),dtype=np.float64,order='F');out[:,:n]=a;return out[:,:n]
                    con['jac']=padded
            def native(*args,**kw):
                before=digest(args);result=normals.call(backend,*args,**kw) if candidate else backend(*args,**kw)
                trace.append((before,digest(args)));return result
            with patch.object(driver,'slsqp',native),patch.object(driver,'_eval_con_normals',normals.assemble if candidate else normals.ORIGINAL):
                result=minimize(lambda x:.5*float(np.dot(x-f['goal'],x-f['goal'])),f['x0'],jac=lambda x:x-f['goal'],method='SLSQP',bounds=f['bounds'],constraints=f['constraints'],options=dict(maxiter=20,ftol=1e-9,disp=False))
            results.append(dict(trace=trace,x=result.x.copy(),success=bool(result.success),status=int(result.status),nit=int(result.nit),fun=float(result.fun)))
        a,b=results;assert a['trace']==b['trace'] and np.array_equal(a['x'],b['x']) and all(a[k]==b[k] for k in ('success','status','nit','fun'))
        answer.append(dict(case=name,calls=len(a['trace']),status=a['status'],success=a['success'],iterations=a['nit'],full_32_buffer_and_trajectory_equal=True))
    assert monotonic()-begin<180 and normals.COUNTS['direct_native_calls']>0 and normals.COUNTS['temporary_spare_writes']>0
    return dict(cases=answer,synthetic_solves=16,normal_counters=dict(normals.COUNTS),seconds=monotonic()-begin)

def negative():
    m=2;n=3;labels=[]
    def attempt(label,a):
        try:normals.assemble(np.zeros(n),dict(eq=(),ineq=(dict(jac=lambda x:a,args=()),)),m,n,m,0,m)
        except ValueError:labels.append(label)
        else:raise AssertionError('invalid normal accepted: '+label)
    attempt('no_spare_owner',np.zeros((m,n)))
    a=np.zeros((m,n+1),order='C');attempt('C_order_owner',a[:,:n])
    a=np.zeros((m,n+1),order='F');a[:,-1]=-0.;attempt('negative_zero_spare',a[:,:n])
    a=np.zeros((m,n+1),order='F');a[0,0]=np.nan;attempt('nonfinite_prefix',a[:,:n])
    attempt('wrong_columns',np.zeros((m,n+1)))
    return labels
