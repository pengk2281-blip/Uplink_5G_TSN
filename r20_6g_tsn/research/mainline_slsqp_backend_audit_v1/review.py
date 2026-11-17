"""Independent input regeneration, Fraction elimination, and residual review.

Does not import or call the tested prototype or optimizer.
"""
from fractions import Fraction as F
from time import monotonic
import json
import numpy as np
from .common import OUT,PLAN,read,write_at,verify_until,digest_array


def exact_oracle(E,f,G,h):
    n=len(f);X=[];hp=[]
    for i in range(len(h)):
        # General Gauss-Jordan solve of E.T x=G[i]. No triangular recurrence.
        a=[[F(float(E[k,j])) for k in range(n)]+[F(float(G[i,j]))] for j in range(n)]
        for col in range(n):
            pivot=next(r for r in range(col,n) if a[r][col])
            a[col],a[pivot]=a[pivot],a[col];v=a[col][col];a[col]=[q/v for q in a[col]]
            for row in range(n):
                if row!=col:
                    v=a[row][col];a[row]=[q-v*s for q,s in zip(a[row],a[col])]
        x=[a[j][-1] for j in range(n)];X.append(x)
        hp.append(F(float(h[i]))-sum(q*F(float(ff)) for q,ff in zip(x,f)))
    return X,hp


def small_inputs(m,n):
    E=np.zeros((n,n),dtype=np.float64)
    for row in range(n):
        for col in range(row,n):
            E[row,col]=((-1. if row%2 else 1.)*(2. if row%3==0 else .5)) if row==col else ((row+2*col)%5-2)/16
    f=np.array([(col%3-1)/4 for col in range(n)],dtype=np.float64)
    G=np.array([[((row+3*col)%7-3)/8 for col in range(n)] for row in range(m)],dtype=np.float64)
    h=np.array([(row%5-2)/8 for row in range(m)],dtype=np.float64)
    return E,f,G,h


def native_log(name,expected):
    path=OUT/f'{name}.native.jsonl';records=[json.loads(s) for s in path.read_text().splitlines()]
    assert len(records)==2*expected;times=[];advances=[]
    for index in range(expected):
        a,b=records[2*index:2*index+2]
        assert a['event']=='enter' and b['event']=='return' and a['call']==b['call']==index+1
        assert b['time']>=a['time'] and abs((b['time']-a['time'])-b['seconds'])<1e-9
        if index:assert a['time']>=records[2*index-1]['time']
        times.append(b['seconds']);advances.append(dict(mode_before=a['mode'],mode_after=b['mode'],
                    major_before=a['major'],major_after=b['major'],seconds=b['seconds']))
    return dict(native_calls=expected,returned_seconds=sum(times),calls=advances)


def main():
    start=monotonic();cfg=read(PLAN);end=start+cfg['review_seconds'];entry=read(OUT/'entry.json')
    verify_until(entry,end);execution=read(OUT/'execution.json');checks=0;rows=[]
    for c in cfg['controls']:
        name=c['id']
        if not (OUT/f'{name}.json').exists():continue
        v=read(OUT/f'{name}.json');z=np.zeros(c['n']);ones=np.ones(c['m']);J=np.zeros((c['m'],c['n']))
        assert v['input_hashes']==dict(x0=digest_array(z),C=digest_array(ones),J=digest_array(J));checks+=1
        with np.load(OUT/f'{name}.npz',allow_pickle=False) as archive:x=archive['x'].copy()
        assert np.array_equal(x,z) and digest_array(x)==v['output_hash'] and v['fun']==0.;checks+=1
        assert v['success'] and v['status']==0 and v['nit']==1;checks+=1
        native=native_log(name,v['native_calls']);assert native['returned_seconds']<=v['minimize_seconds'];checks+=1
        assert v['counts']==dict(fun=1,jac=1,constraint=2,constraint_jac=1);checks+=1
        supervision=read(OUT/f'supervision_{name}.json')
        assert supervision['retries']==0 and supervision['attempt']==1 and supervision['exit_code']==0 and not supervision['stop_reason'];checks+=1
        assert supervision['sampled_peak_working_set_bytes']<=cfg['worker_memory_bytes'];checks+=1
        rows.append(dict(id=name,n=c['n'],m=c['m'],minimize_seconds=v['minimize_seconds'],native=native,
                         known_global_optimum_verified=True,triangular_scalar_products=c['m']*c['n']*(c['n']-1)//2))
    prototype=[]
    if (OUT/'prototype.json').exists():
        p=read(OUT/'prototype.json')
        assert p['integrated_in_solver'] is False;checks+=1
        for rec in p['rows']:
            name=rec['id']
            if name=='large':continue
            with np.load(OUT/f'prototype_{name}.npz',allow_pickle=False) as a:d={k:a[k].copy() for k in a.files}
            m,n=d['G'].shape
            if name=='cancellation':
                original=(np.array([[1.,1.,1.],[0.,2.,1.],[0.,0.,1.]]),np.zeros(3),
                          np.array([[1e16,1e16+2,1e16]]),np.zeros(1))
            else:original=small_inputs(m,n)
            for k,a in zip(('E','f','G','h'),original):assert np.array_equal(a,d[k]);checks+=1
            assert rec['input_hashes']=={k:digest_array(d[k]) for k in ('E','f','G','h')};checks+=1
            assert rec['output_hashes']=={k:digest_array(d[k]) for k in ('X','hp')};checks+=1
            exactX,exacth=exact_oracle(*original)
            errors={}
            for field,oracle in [('X',exactX),('scalarX',exactX),('hp',exacth),('scalarh',exacth)]:
                actual=d[field];truth=np.array(oracle,dtype=np.float64)
                err=float(np.max(np.abs(actual-truth))) if actual.size else 0.
                errors[field]=err
                if name!='cancellation':assert err<=cfg['prototype']['backward_error_limit'];checks+=1
            # Independently multiply in exact arithmetic, including stored binary outputs.
            maxres=F(0)
            for i in range(m):
                for j in range(n):
                    r=sum(F(float(d['X'][i,k]))*F(float(d['E'][k,j])) for k in range(n))-F(float(d['G'][i,j]))
                    maxres=max(maxres,abs(r))
            scale=max(1.,float(np.max(np.abs(d['G']))))
            assert float(maxres)/scale<=cfg['prototype']['backward_error_limit'];checks+=1
            prototype.append(dict(id=name,exact_oracle_max_errors=errors,max_exact_binary_equation_residual=float(maxres),
                bitwise_scalar_vs_batched=bool(np.array_equal(d['X'],d['scalarX'])),
                exact_cancellation_solution=[str(q) for q in exactX[0]] if name=='cancellation' else None))
        assert len(p['invalid_cases'])==8 and all(v['rejected'] for v in p['invalid_cases']);checks+=1
        with np.load(OUT/'prototype_large.npz',allow_pickle=False) as a:X=a['X'].copy();hp=a['hp'].copy()
        m,n=cfg['prototype']['large_shape'];assert X.shape==(m,n) and hp.shape==(m,);checks+=1
        # Regenerate independently in row blocks, keeping audit memory bounded.
        E=np.eye(n);i=np.arange(n-1);E[i,i+1]=.25;i=np.arange(n-3);E[i,i+3]=1/32
        G=np.empty((m,n),dtype=np.float64)
        for lo in range(0,m,100):
            hi=min(m,lo+100)
            G[lo:hi]=((np.arange(lo,hi)[:,None]+3*np.arange(n)[None,:])%17-8)/16
        f=np.asarray([(j%7-3)/16 for j in range(n)],dtype=np.float64)
        h=np.asarray([(j%11-5)/8 for j in range(m)],dtype=np.float64)
        rec=p['rows'][-1];assert rec['input_hashes']=={k:digest_array(a) for k,a in dict(E=E,f=f,G=G,h=h).items()};checks+=1
        assert rec['output_hashes']==dict(X=digest_array(X),hp=digest_array(hp));checks+=1
        maxr=0.;maxh=0.;hscale=1.
        for lo in range(0,m,100):
            hi=min(m,lo+100);block=X[lo:hi];product=block.copy()
            product[:,1:]+=block[:,:-1]/4;product[:,3:]+=block[:,:-3]/32
            maxr=max(maxr,float(np.max(np.abs(product-G[lo:hi]))))
            # Independent elementwise sum instead of BLAS matrix-vector call.
            dot=np.sum(block*f[None,:],axis=1)
            maxh=max(maxh,float(np.max(np.abs(h[lo:hi]-hp[lo:hi]-dot))))
            hscale=max(hscale,float(np.max(np.abs(h[lo:hi])+np.abs(hp[lo:hi])+np.sum(np.abs(block*f[None,:]),axis=1))))
        gscale=max(1.,float(np.max(np.abs(G)))+float(np.max(np.abs(X)))*(1+1/4+1/32))
        assert maxr/gscale<=cfg['prototype']['backward_error_limit'];checks+=1
        assert maxh/hscale<=cfg['prototype']['backward_error_limit'];checks+=1
        prototype.append(dict(id='large',matrix_backward_error=maxr/gscale,h_backward_error=maxh/hscale,
            transform_seconds=rec['transform_seconds'],original_Fortran_comparator_executed=False,
            complete_backend_equivalence='NOT_TESTED'))
    verify_until(entry,end)
    assert execution['retries']==0 and all(execution[k]==v for k,v in cfg['closed'].items());checks+=1
    if execution['status']=='COMPLETED':
        assert execution['total_seconds_including_preparation']<=cfg['execution_seconds_including_preparation'];checks+=1
        for task in execution['tasks']:
            assert not task['stop_reason'] and task['exit_code']==0 and task['retries']==0
            assert task['sampled_peak_working_set_bytes']<=cfg['worker_memory_bytes'];checks+=1
    size=sum(p.stat().st_size for p in OUT.rglob('*') if p.is_file());assert size<=cfg['output_bytes'];checks+=1
    full=execution['status']=='COMPLETED' and len(rows)==4 and len(prototype)==5
    write_at(OUT,'review.json',dict(passed=full,checks=checks,controls=rows,prototype=prototype,
        seconds=monotonic()-start,budget_seconds=cfg['review_seconds'],file_bytes_before_review=size,
        independent_metric_implementation=True,new_optimizer_calls=0,research_solver_calls=0,
        final_research_candidate='ABSENT',correction_certificate_cells=0))
    print(dict(passed=full,checks=checks,review_seconds=monotonic()-start))


if __name__=='__main__':main()
