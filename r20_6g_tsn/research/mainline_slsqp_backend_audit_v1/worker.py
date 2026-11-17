import argparse
import json
from time import monotonic
import numpy as np
import scipy
from .common import PLAN,OUT,read,write_at,save_at,digest_array


def emit(path,record):
    with path.open('a',encoding='utf-8') as f:f.write(json.dumps(record,allow_nan=False)+'\n');f.flush()


def solve(control,cfg):
    import scipy.optimize._slsqp_py as driver
    from scipy.optimize import minimize
    assert scipy.__version__==cfg['scipy_version']
    name=control['id'];n=control['n'];m=control['m'];begin=monotonic()
    x0=np.zeros(n);C=np.ones(m);J=np.zeros((m,n));log=OUT/f'{name}.native.jsonl'
    raw=driver.slsqp;counter=0
    def observed(*args,**kwargs):
        nonlocal counter
        counter+=1;t=monotonic()
        emit(log,dict(event='enter',call=counter,time=t,mode=int(args[11]),major=int(args[10])))
        value=raw(*args,**kwargs)
        end=monotonic()
        emit(log,dict(event='return',call=counter,time=end,seconds=end-t,mode=int(args[11]),major=int(args[10])))
        return value
    counts=dict(fun=0,jac=0,constraint=0,constraint_jac=0)
    def fun(x):counts['fun']+=1;return .5*float(x@x)
    def jac(x):counts['jac']+=1;return x.copy()
    def con(x):counts['constraint']+=1;return C
    def cjac(x):counts['constraint_jac']+=1;return J
    prep=monotonic()-begin;driver.slsqp=observed;t=monotonic()
    try:r=minimize(fun,x0,method='SLSQP',jac=jac,constraints=[dict(type='ineq',fun=con,jac=cjac)],
                   options=dict(maxiter=cfg['solver']['maxiter'],ftol=cfg['solver']['ftol'],disp=False))
    finally:driver.slsqp=raw
    end=monotonic();save_at(OUT,f'{name}.npz',dict(x=r.x))
    write_at(OUT,f'{name}.json',dict(id=name,n=n,m=m,success=bool(r.success),status=int(r.status),message=str(r.message),
        fun=float(r.fun),nit=int(r.nit),preparation_seconds=prep,minimize_seconds=end-t,worker_seconds=end-begin,
        native_calls=counter,counts=counts,input_hashes={k:digest_array(a) for k,a in dict(x0=x0,C=C,J=J).items()},
        output_hash=digest_array(r.x),zero_solution=bool(np.all(r.x==0)),research_solver_calls=0))


def prototype(cfg):
    from .prototype import transform,scalar_reference,fixtures,large_fixture
    rows=[];checks=0
    for name,E,f,G,h in fixtures():
        inputs={k:digest_array(a) for k,a in dict(E=E,f=f,G=G,h=h).items()}
        X,hp=transform(E,f,G,h);S,sp=scalar_reference(E,f,G,h)
        assert inputs=={k:digest_array(a) for k,a in dict(E=E,f=f,G=G,h=h).items()};checks+=1
        save_at(OUT,f'prototype_{name}.npz',dict(E=E,f=f,G=G,h=h,X=X,hp=hp,scalarX=S,scalarh=sp))
        rows.append(dict(id=name,input_hashes=inputs,output_hashes=dict(X=digest_array(X),hp=digest_array(hp)),
                         scalar_max_difference=float(np.max(np.abs(X-S))),bitwise_same=bool(np.array_equal(X,S))))
    base=fixtures()[1];_,E,f,G,h=base
    bad=[]
    for label,which,value in [('zero_pivot',0,0.),('tiny_pivot',0,1e-17),('nan_pivot',0,float('nan'))]:
        ee=E.copy();ee[which,which]=value;bad.append((label,ee,f,G,h))
    bad.extend([('nonsquare',E[:,:2],f,G,h),('bad_f',E,f[:2],G,h),('bad_h',E,f,G,h[:1]),
                ('float32',E.astype(np.float32),f,G,h),('lower_triangle',E+np.tril(np.ones_like(E),-1),f,G,h)])
    outcomes=[]
    for label,ee,ff,gg,hh in bad:
        try:transform(ee,ff,gg,hh)
        except ValueError:outcomes.append(dict(id=label,rejected=True));checks+=1
        else:raise AssertionError('invalid input accepted: '+label)
    X,hp=transform(E,f,G[:0],h[:0]);assert X.shape==G[:0].shape and hp.size==0;checks+=1
    ee=E.copy();ee[0,0]=cfg['prototype']['rank_threshold'];X,hp=transform(ee,f,G,h)
    assert np.isfinite(X).all() and np.isfinite(hp).all();checks+=1
    m,n=cfg['prototype']['large_shape'];E,f,G,h=large_fixture(m,n)
    original={k:digest_array(a) for k,a in dict(E=E,f=f,G=G,h=h).items()}
    start=monotonic();X,hp=transform(E,f,G,h);seconds=monotonic()-start
    assert original=={k:digest_array(a) for k,a in dict(E=E,f=f,G=G,h=h).items()};checks+=1
    save_at(OUT,'prototype_large.npz',dict(X=X,hp=hp))
    rows.append(dict(id='large',m=m,n=n,input_hashes=original,output_hashes=dict(X=digest_array(X),hp=digest_array(hp)),
                     transform_seconds=seconds,original_Fortran_comparator_executed=False))
    write_at(OUT,'prototype.json',dict(checks=checks,rows=rows,invalid_cases=outcomes,
        integrated_in_solver=False,research_solver_calls=0,training_updates=0))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('task');a=p.parse_args();cfg=read(PLAN)
    if a.task=='prototype':prototype(cfg)
    else:solve(next(c for c in cfg['controls'] if c['id']==a.task),cfg)
