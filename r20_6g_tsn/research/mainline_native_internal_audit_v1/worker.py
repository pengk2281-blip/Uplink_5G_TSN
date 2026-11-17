import ctypes,hashlib,os,sys
from pathlib import Path
from time import monotonic
import numpy as np
from .common import *
from ..mainline_slsqp_native_preflight_v1_1.adapter import Adapter

def fingerprint(a):
    return hashlib.sha256(a.tobytes(order='A')).hexdigest()

def profile_kernel():
    libpath=OUT/'slsqp_profile.dll';build=read(OUT/'build.json');old=read(NATIVE/'build.json')
    if sha(libpath)!=build['library_sha256']:raise ValueError('profile library changed')
    handle=os.add_dll_directory(str(TOOLS/'mingw64/bin'));lib=ctypes.CDLL(str(libpath))
    dll=Path(old['OpenBLAS']['path'])
    if sha(dll)!=old['OpenBLAS']['sha256']:raise ValueError('BLAS changed')
    lib.native_init_blas.argtypes=[ctypes.c_wchar_p];lib.native_init_blas.restype=ctypes.c_int
    if lib.native_init_blas(str(dll)):raise RuntimeError('diagnostic BLAS binding failed')
    lib.profile_reset.argtypes=[];lib.profile_reset.restype=ctypes.c_int
    lib.profile_read.argtypes=[ctypes.c_int,*([ctypes.POINTER(ctypes.c_int64)]*4)];lib.profile_read.restype=ctypes.c_int
    return lib,handle

def make(name,large):
    cfg=read(PLAN);mg,n=cfg['large_shape'] if large else (0 if name=='zero_rows' else 3,2)
    LE=n;lg=max(1,mg+2*n)
    E=np.eye(n,dtype=np.float64,order='F');f=np.zeros(n);G=np.full((lg,n),77.,dtype=np.float64,order='F');h=np.full(lg,77.)
    if large:
        f[:]=(np.arange(n)%7-3)/128
        if name=='upper_band':
            i=np.arange(n-1);E[i,i+1]=.25;i=np.arange(n-3);E[i,i+3]=1/32
        G[:mg]=((np.arange(mg,dtype=np.int64)[:,None]+3*np.arange(n,dtype=np.int64)[None,:])%17-8).astype(np.float64)/16
        h[:mg]=-10000.
    else:
        f[:]=2.
        if mg:G[:mg]=[[1.,0.],[0.,1.],[-1.,-1.]];h[:mg]=[0.,0.,-1.]
        if name=='singular':E[1,1]=0.
        if name=='nan_pivot':E[1,1]=np.nan
    x=np.zeros(n);xn=np.array(0.);w=np.zeros((n+1)*(mg+2)+2*mg+n+20);jw=np.zeros(lg,dtype=np.int32);mode=np.array(-99,dtype=np.int32)
    return dict(E=E,f=f,G=G,h=h,x=x,xnorm=xn,w=w,jw=jw,mode=mode),dict(LE=LE,me=n,lg=lg,mg=mg,n=n)

def main():
    begin=monotonic();cfg=read(PLAN);e=read(OUT/'entry.json');verify(e['bindings'],e['external'])
    old=Adapter('batched');profile,handle=profile_kernel();rows=[]
    names=[(v,False) for v in cfg['small_cases']]+[(v,True) for v in cfg['large_cases']]
    for name,large in names:
        reference=None
        for variant,lib in (('sealed',old.lib),('profile',profile)):
            if monotonic()-begin>=cfg['execution_seconds']:raise TimeoutError('fixed execution time')
            data,dims=make(name,large);initial={k:fingerprint(v) for k,v in data.items()}
            if variant=='profile' and profile.profile_reset():raise RuntimeError('unbalanced profile state before call')
            stage=OUT/'active_call.json'
            stage.write_text(__import__('json').dumps(dict(name=name,variant=variant,since=monotonic())),encoding='utf-8')
            f=lib.lsi_;f.argtypes=[ctypes.c_void_p]*14;f.restype=None
            ints=[ctypes.c_int(dims[k]) for k in ('LE','me','lg','mg','n')]
            ptr=lambda a:ctypes.c_void_p(a.ctypes.data)
            t=monotonic();f(*[ptr(data[k]) for k in ('E','f','G','h')],*[ctypes.byref(i) for i in ints],
                *[ptr(data[k]) for k in ('x','xnorm','w','jw','mode')]);duration=monotonic()-t
            stage.write_text(__import__('json').dumps(dict(name=name,variant=variant,since=None)),encoding='utf-8')
            if duration>cfg['native_call_seconds']:raise TimeoutError('native call exceeded fixed limit')
            expected=5 if name in ('singular','nan_pivot') else 1
            assert int(data['mode'])==expected
            stats={}
            if variant=='profile':
                for i,tag in STAGES.items():
                    fields=[ctypes.c_int64() for _ in range(4)]
                    if profile.profile_read(i,*[ctypes.byref(v) for v in fields]):raise RuntimeError('unbalanced internal clock')
                    inc,exc,count,freq=[v.value for v in fields];assert 0<=exc<=inc and freq>0
                    stats[tag]=dict(inclusive_ticks=inc,exclusive_ticks=exc,calls=count,frequency=freq,inclusive_seconds=inc/freq,exclusive_seconds=exc/freq)
                assert sum(v['exclusive_ticks'] for v in stats.values())==stats['LSI']['inclusive_ticks']
                assert reference=={k:fingerprint(v) for k,v in data.items()}
            else:reference={k:fingerprint(v) for k,v in data.items()}
            fname=('large_' if large else 'small_')+name+'_'+variant
            save_at(OUT,fname+'.npz',data)
            row=dict(case=name,large=large,variant=variant,mode=int(data['mode']),dimensions=dims,seconds=duration,
                before_hashes=initial,after_hashes={k:fingerprint(v) for k,v in data.items()},internal=stats,file=fname+'.npz')
            rows.append(row);write_at(OUT,fname+'.json',row)
            if sum(p.stat().st_size for p in OUT.rglob('*') if p.is_file())>cfg['output_bytes']:raise MemoryError('fixed diagnostic output cap')
            if sha(OUT/'slsqp_profile.dll')!=read(OUT/'build.json')['library_sha256']:raise ValueError('profile binary changed')
    assert len(rows)==cfg['native_LSI_calls']==12
    verify(e['bindings'],e['external'])
    write_at(OUT,'execution.json',dict(passed=True,calls=rows,native_LSI_calls=12,research_solver_calls=0,training_updates=0,
        seconds=monotonic()-begin,profile_not_installed_in_research=True,all_profile_buffers_bitwise=True))
    print(dict(passed=True,LSI_calls=12),flush=True)

if __name__=='__main__':
    try:main()
    except BaseException as exc:write_at(OUT,'execution_failure.json',dict(error=repr(exc),no_retry=True));raise
