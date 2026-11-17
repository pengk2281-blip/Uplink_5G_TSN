import ctypes
import json
import sys
from time import monotonic
from unittest.mock import patch
import numpy as np
from .common import *
from .fixtures import make,raw_args
from .adapter import Adapter


def journal(name,value):
    with (OUT/(name+'.jsonl')).open('a',encoding='utf-8') as f:f.write(json.dumps(value,allow_nan=False)+'\n');f.flush()


def solve(name,variant,backend,cfg,large=False):
    import scipy.optimize._slsqp_py as driver
    from scipy.optimize import minimize
    if large:
        m,n=cfg['large_shape'];x0=np.zeros(n);goal=np.zeros(n);C=np.ones(m);J=np.zeros((m,n))
        case=dict(x0=x0,goal=goal,bounds=None,constraints=[dict(type='ineq',fun=lambda x:C,jac=lambda x:J)])
    else:case=make(name)
    tag=variant+'_'+name;counter=0;original=driver.slsqp;calls=[]
    def observe(*args,**kw):
        nonlocal counter
        counter+=1;immutable={i:digest_array(args[i]) for i in (3,4,6,7,8,13)}
        ids=[id(a) for a in args[9:]];t=monotonic()
        journal(tag,dict(event='enter',call=counter,time=t,mode=int(args[11]),major=int(args[10]),
                        m=int(args[0]),n=len(args[2]),c_length=len(args[6]),a_shape=list(args[8].shape)))
        result=backend(*args,**kw);end=monotonic()
        assert immutable=={i:digest_array(args[i]) for i in (3,4,6,7,8,13)}
        assert ids==[id(a) for a in args[9:]]
        assert all(args[i].dtype==np.int64 and args[i].shape==() for i in (10,11,*range(24,32)))
        record=dict(event='return',call=counter,time=end,seconds=end-t,mode=int(args[11]),major=int(args[10]),
                    int64_states_after=[int(args[i]) for i in (10,11,*range(24,32))],immutable_inputs_and_types_preserved=True)
        journal(tag,record);calls.append(record);return result
    goal=case['goal'];t=monotonic()
    with patch.object(driver,'slsqp',observe):
        r=minimize(lambda x:.5*float((x-goal)@(x-goal)),case['x0'],jac=lambda x:x-goal,
                   constraints=case['constraints'],bounds=case['bounds'],method='SLSQP',
                   options=dict(maxiter=cfg['maxiter'],ftol=cfg['ftol'],disp=False))
    duration=monotonic()-t;assert driver.slsqp is original
    if name=='infeasible':assert not r.success and int(r.status) in cfg['failed_statuses']
    else:
        expected=np.zeros(len(r.x)) if large else case['expected']
        assert r.success and int(r.status)==0 and np.max(np.abs(r.x-expected))<=cfg['solution_absolute_tolerance']
    save_at(OUT,tag+'.npz',dict(x=r.x))
    record=dict(variant=variant,case=name,success=bool(r.success),status=int(r.status),nit=int(r.nit),fun=float(r.fun),
         minimize_seconds=duration,native_seconds=sum(c['seconds'] for c in calls),native_calls=counter,
         x_hash=digest_array(r.x),context_restored=True)
    write_at(OUT,tag+'.json',record);return record


def api_checks(backend):
    tests=[]
    for label in ('arity','x_strided','bad_a','bad_g','int_as_float','w_readonly','float_readonly','int_overflow','optional_n'):
        args=raw_args();kwargs={}
        if label=='arity':args=args[:-1]
        elif label=='x_strided':args[2]=np.zeros(4)[::2]
        elif label=='bad_a':args[8]=np.zeros((1,2))
        elif label=='bad_g':args[7]=np.zeros(2)
        elif label=='int_as_float':args[10]=np.array(19.)
        elif label=='w_readonly':args[12].flags.writeable=False
        elif label=='float_readonly':args[9].flags.writeable=False
        elif label=='int_overflow':args[10]=np.array(2**32,dtype=np.int64)
        elif label=='optional_n':kwargs['n']=3
        before=backend.calls
        try:backend(*args,**kwargs)
        except ValueError:pass
        else:raise AssertionError('invalid API accepted: '+label)
        assert backend.calls==before;tests.append(dict(id=label,rejected_before_native=True))
    args=raw_args();backend(*args)
    assert int(args[11])==129010 and int(args[29])==3 and np.all(args[2]==0)
    return dict(rejections=tests,short_workspace_mode=int(args[11]),n1_after=int(args[29]),short_workspace_native_calls=1)


def primitive(backend,name,variant):
    n=2;me=2;LE=4;mg=0 if name=='zero_rows' else 3;lg=max(1,mg+2)
    E=np.full((LE,n),77.,order='F');E[:me]=np.eye(n)
    f=np.full(LE,77.);f[:me]=[2.,2.]
    G=np.full((lg,n),77.,order='F');h=np.full(lg,77.)
    if mg:G[:mg]=[[1.,0.],[0.,1.],[-1.,-1.]];h[:mg]=[0.,0.,-1.]
    if name=='singular':E[1,1]=0.
    elif name=='tiny_pivot':E[1,1]=1e-17
    elif name=='nan_pivot':E[1,1]=np.nan
    elif name=='exact_threshold':E[1,1]=2.22e-16;G[:mg]=0.;h[:mg]=-1.;f[:me]=0.
    x=np.zeros(n);xnrm=np.array(0.);w=np.zeros(128);jw=np.zeros(lg,dtype=np.int32);mode=np.array(-99,dtype=np.int32)
    before={k:a.copy() for k,a in dict(E=E,f=f,G=G,h=h).items()}
    ints=[ctypes.c_int(i) for i in (LE,me,lg,mg,n)]
    ptr=lambda a:ctypes.c_void_p(a.ctypes.data)
    function=backend.lib.lsi_;function.argtypes=[ctypes.c_void_p]*14;function.restype=None
    function(ptr(E),ptr(f),ptr(G),ptr(h),*[ctypes.byref(i) for i in ints],ptr(x),ptr(xnrm),ptr(w),ptr(jw),ptr(mode))
    expected_mode=5 if name in ('singular','tiny_pivot','nan_pivot') else 1
    assert int(mode)==expected_mode and np.all(G[mg:]==77.) and np.all(h[mg:]==77.)
    if expected_mode==1:
        target=np.array([2.,2.]) if name=='zero_rows' else np.zeros(2) if name=='exact_threshold' else np.array([.5,.5])
        assert np.max(np.abs(x-target))<=1e-8
    save_at(OUT,f'primitive_{variant}_{name}.npz',dict(**{k+'0':a for k,a in before.items()},E=E,f=f,G=G,h=h,x=x))
    return dict(id=name,mode=int(mode),padding_preserved=True,xnorm=float(xnrm),partial_buffers_bitwise_equivalence_required=False)


def main(task):
    cfg=read(PLAN);group,variant=task.split('_');rows=[]
    import scipy.optimize._slsqp_py as driver
    backend=driver.slsqp if variant=='installed' else Adapter(variant)
    if group=='small':
        for name in cfg['small_cases']:rows.append(solve(name,variant,backend,cfg))
        apis=None if variant=='installed' else api_checks(backend)
        primitives=[] if variant=='installed' else [primitive(backend,name,variant) for name in cfg['primitive_cases']]
    else:
        rows=[solve('large',variant,backend,cfg,large=True)];apis=None;primitives=[]
    write_at(OUT,task+'.json',dict(task=task,passed=True,solves=rows,api=apis,primitive=primitives,
             loaded_blas_path=None if variant=='installed' else backend.loaded_blas_path,
             native_SLSQP_calls=sum(r['native_calls'] for r in rows)+(1 if apis else 0),
             native_LSI_calls=len(primitives),research_solver_calls=0,training_updates=0))


if __name__=='__main__':main(sys.argv[1])
