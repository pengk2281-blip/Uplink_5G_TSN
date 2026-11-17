import ctypes,hashlib,json,os
from pathlib import Path
from time import monotonic
from unittest.mock import patch
import numpy as np
from .common import *
from .fixtures import make_qr,ENV,REJECT_MATRIX,MID_FALLBACK
from ..mainline_native_internal_audit_v1.worker import make as make_lsi
from ..mainline_slsqp_native_preflight_v1_1.adapter import Adapter
from ..mainline_slsqp_native_preflight_v1_1.fixtures import make as make_solve

COUNTERS=('qr_calls','eligible','reject_shape','reject_environment','reject_matrix','fast_columns',
          'scalar_fallbacks','skipped_sum_terms','skipped_update_terms','invalidations')
def fingerprint(v):return hashlib.sha256(v.tobytes(order='A')).hexdigest()

def kernel():
    path=OUT/'slsqp_zero_guard.dll';b=read(OUT/'build.json');assert b['passed'] and sha(path)==b['library_sha256']
    handle=os.add_dll_directory(str(TOOLS/'mingw64/bin'));lib=ctypes.CDLL(str(path))
    blas=read(NATIVE/'build.json')['OpenBLAS'];assert sha(Path(blas['path']))==blas['sha256']
    lib.native_init_blas.argtypes=[ctypes.c_wchar_p];lib.native_init_blas.restype=ctypes.c_int
    assert lib.native_init_blas(blas['path'])==0
    lib.native_guard_reset.argtypes=[];lib.native_guard_reset.restype=None
    lib.native_guard_read.argtypes=[ctypes.POINTER(ctypes.c_uint64)];lib.native_guard_read.restype=None
    lib.native_env_begin.argtypes=[ctypes.c_int];lib.native_env_begin.restype=ctypes.c_int
    lib.native_env_end.argtypes=[];lib.native_env_end.restype=ctypes.c_int
    adapter=Adapter.__new__(Adapter);adapter.lib=lib;adapter.function=lib.slsqp_;adapter.calls=0
    adapter.function.argtypes=[ctypes.c_void_p]*36;adapter.function.restype=None
    return lib,adapter,handle

def stats(lib):
    data=(ctypes.c_uint64*len(COUNTERS))();lib.native_guard_read(data)
    return dict(zip(COUNTERS,map(int,data)))

def timed(name,variant,fn,lib,environment=0):
    p=OUT/'active_call.json';p.write_text(json.dumps(dict(name=name,variant=variant,since=monotonic())),encoding='utf-8')
    begin=monotonic();assert lib.native_env_begin(environment)==0
    try:answer=fn()
    finally:assert lib.native_env_end()==0
    seconds=monotonic()-begin
    p.write_text(json.dumps(dict(name=name,variant=variant,since=None)),encoding='utf-8')
    if seconds>read(PLAN)['native_call_seconds']:raise TimeoutError('fixed call/solve budget')
    return answer,seconds

def original_qr(lib,data,d):
    fn=lib.h12_;fn.argtypes=[ctypes.c_void_p]*11;fn.restype=None;t=np.array(0.)
    E=data['E'];f=data['f'];ptr=lambda a:ctypes.c_void_p(a.ctypes.data)
    for i in range(d['n']):
        j=min(i+1,d['n']-1)
        dims=[ctypes.c_int(v) for v in (1,i+1,i+2,d['me'],1,1,d['LE'],d['n']-i-1)]
        ref=lambda k:ctypes.byref(dims[k])
        fn(*[ref(k) for k in range(4)],ptr(E[:,i]),ref(4),ptr(t),ptr(E[:,j]),ref(5),ref(6),ref(7))
        dims[0].value=2;dims[6].value=1;dims[7].value=1
        fn(*[ref(k) for k in range(4)],ptr(E[:,i]),ref(4),ptr(t),ptr(f),ref(5),ref(6),ref(7))

def candidate_qr(lib,data,d):
    fn=lib.lsi_qr_guarded_;fn.argtypes=[ctypes.c_void_p]*5;fn.restype=None
    ints=[ctypes.c_int(d[k]) for k in ('LE','me','n')]
    fn(ctypes.c_void_p(data['E'].ctypes.data),*[ctypes.byref(v) for v in ints],ctypes.c_void_p(data['f'].ctypes.data))

def solve(name,variant,backend,cfg):
    import scipy.optimize._slsqp_py as driver
    from scipy.optimize import minimize
    case=make_solve(name);trace={};calls=[];goal=case['goal'];original=driver.slsqp
    def observe(*args,**kw):
        index=len(calls)+1
        if index>cfg['max_native_calls_per_solve']:raise RuntimeError('fixed native request cap')
        immutable={i:fingerprint(np.asarray(args[i])) for i in (3,4,6,7,8,13)}
        for i,a in enumerate(args):trace[f'{index}_before_{i}']=np.asarray(a).copy(order='K')
        backend(*args,**kw)
        assert immutable=={i:fingerprint(np.asarray(args[i])) for i in immutable}
        for i,a in enumerate(args):trace[f'{index}_after_{i}']=np.asarray(a).copy(order='K')
        calls.append(dict(call=index,mode=int(args[11]),major=int(args[10])))
    with patch.object(driver,'slsqp',observe):
        result=minimize(lambda x:.5*float((x-goal)@(x-goal)),case['x0'],jac=lambda x:x-goal,
            constraints=case['constraints'],bounds=case['bounds'],method='SLSQP',
            options=dict(maxiter=cfg['maxiter'],ftol=cfg['ftol'],disp=False))
    assert driver.slsqp is original
    if name=='infeasible':assert not result.success and int(result.status) in (4,8,9)
    else:assert result.success and int(result.status)==0 and np.max(np.abs(result.x-case['expected']))<=1e-8
    trace.update(final_x=result.x,final_fun=np.array(result.fun),final_jac=result.jac,final_status=np.array(result.status),final_nit=np.array(result.nit))
    return trace,dict(case=name,variant=variant,success=bool(result.success),status=int(result.status),nit=int(result.nit),calls=calls,
        native_calls=len(calls),driver_restored=True)

def main():
    begin=monotonic();cfg=read(PLAN);e=read(OUT/'entry.json');verify(e['bindings'],e['external'])
    old=Adapter('batched');lib,new,handle=kernel();qrows=[];lrows=[];srows=[]
    def limits():
        assert sha(OUT/'slsqp_zero_guard.dll')==read(OUT/'build.json')['library_sha256']
        if monotonic()-begin>=cfg['execution_seconds']:raise TimeoutError('fixed execution budget')
        if sum(v.stat().st_size for v in OUT.rglob('*') if v.is_file())>cfg['output_bytes']:raise MemoryError('fixed output cap')
    for name in cfg['QR_cases']:
        reference=None
        for variant in ('sealed','guarded'):
            limits();data,d,env=make_qr(name);initial={k:fingerprint(v) for k,v in data.items()};lib.native_guard_reset()
            operation=(lambda:original_qr(old.lib,data,d)) if variant=='sealed' else (lambda:candidate_qr(lib,data,d))
            _,seconds=timed(name,variant,operation,lib,env);after={k:fingerprint(v) for k,v in data.items()};counts=stats(lib)
            fname=f'QR_{name}_{variant}.npz';save_at(OUT,fname,data)
            row=dict(case=name,variant=variant,dimensions=d,environment=env,before_hashes=initial,after_hashes=after,
                file=fname,seconds=seconds,counters=counts)
            qrows.append(row);write_at(OUT,fname[:-4]+'.json',row)
            if variant=='sealed':reference=after
            else:
                assert reference==after,('QR_BUFFER_DIFFERENCE',name)
                assert counts['qr_calls']==1
                if name in ENV:assert counts['reject_environment']==1 and counts['eligible']==0
                elif name in REJECT_MATRIX:assert counts['reject_matrix']==1 and counts['eligible']==0
                else:assert counts['eligible']==1
                if name in MID_FALLBACK:assert counts['scalar_fallbacks']>0
    parent=read(AUDIT/'execution.json')
    for oldrow in parent['calls']:
        if oldrow['variant']!='sealed':continue
        limits();name=oldrow['case'];data,d=make_lsi(name,oldrow['large']);initial={k:fingerprint(v) for k,v in data.items()}
        assert initial==oldrow['before_hashes'] and d==oldrow['dimensions'];lib.native_guard_reset()
        f=lib.lsi_;f.argtypes=[ctypes.c_void_p]*14;f.restype=None;ptr=lambda a:ctypes.c_void_p(a.ctypes.data)
        ints=[ctypes.c_int(d[k]) for k in ('LE','me','lg','mg','n')]
        args=[ptr(data[k]) for k in ('E','f','G','h')]+[ctypes.byref(v) for v in ints]+[ptr(data[k]) for k in ('x','xnorm','w','jw','mode')]
        _,seconds=timed(name,'guarded_LSI',lambda:f(*args),lib)
        after={k:fingerprint(v) for k,v in data.items()};fname=f'LSI_{name}_guarded.npz';save_at(OUT,fname,data)
        row=dict(case=name,large=oldrow['large'],dimensions=d,before_hashes=initial,after_hashes=after,file=fname,
            seconds=seconds,inherited_sealed_seconds=oldrow['seconds'],inherited_sealed_file=oldrow['file'],counters=stats(lib))
        lrows.append(row);write_at(OUT,fname[:-4]+'.json',row)
        assert after==oldrow['after_hashes'],('LSI_BUFFER_DIFFERENCE',name)
    for name in cfg['SLSQP_cases']:
        reference=None
        for variant,backend in (('sealed',old),('guarded',new)):
            limits();lib.native_guard_reset()
            (trace,row),seconds=timed(name,variant,lambda:solve(name,variant,backend,cfg),lib)
            fname=f'SLSQP_{name}_{variant}.npz';save_at(OUT,fname,trace)
            hashes={k:fingerprint(v) for k,v in trace.items()};row.update(file=fname,after_hashes=hashes,seconds=seconds,counters=stats(lib))
            srows.append(row);write_at(OUT,fname[:-4]+'.json',row)
            if variant=='sealed':reference=hashes
            else:assert hashes==reference,('SLSQP_TRACE_DIFFERENCE',name)
    assert len(qrows)==cfg['native_QR_calls']==48 and len(lrows)==cfg['native_LSI_calls']==6 and len(srows)==cfg['synthetic_solves']==16
    limits();verify(e['bindings'],e['external'])
    write_at(OUT,'execution.json',dict(passed=True,QR_calls=qrows,LSI_calls=lrows,SLSQP_solves=srows,
        native_QR_calls=48,native_LSI_calls=6,synthetic_solves=16,native_SLSQP_calls=sum(v['native_calls'] for v in srows),
        seconds=monotonic()-begin,all_buffers_bitwise=True,research_solver_calls=0,training_updates=0,
        old_LSI_calls_repeated=0,policy_forwards=0,new_research_points=0,research_installed=False))
    print(dict(passed=True,QR_calls=48,LSI_calls=6,synthetic_solves=16),flush=True)

if __name__=='__main__':
    try:main()
    except BaseException as exc:write_at(OUT,'execution_failure.json',dict(error=repr(exc),no_retry=True));raise
