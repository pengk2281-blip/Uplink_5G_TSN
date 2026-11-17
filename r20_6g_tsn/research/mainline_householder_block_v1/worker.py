import ctypes,hashlib,os
from pathlib import Path
from time import monotonic
import numpy as np
from .common import *
from .fixtures import fixture
from ..mainline_slsqp_native_preflight_v1_1.adapter import Adapter
from ..mainline_native_internal_audit_v1.worker import make

def fingerprint(v):return hashlib.sha256(v.tobytes(order='A')).hexdigest()

def kernel():
    b=read(OUT/'build.json');libpath=OUT/'slsqp_block4.dll'
    assert b['passed'] and sha(libpath)==b['library_sha256']
    handle=os.add_dll_directory(str(TOOLS/'mingw64/bin'));lib=ctypes.CDLL(str(libpath))
    blas=read(NATIVE/'build.json')['OpenBLAS'];assert sha(Path(blas['path']))==blas['sha256']
    lib.native_init_blas.argtypes=[ctypes.c_wchar_p];lib.native_init_blas.restype=ctypes.c_int
    assert lib.native_init_blas(blas['path'])==0
    return lib,handle

def call(name,variant,fn):
    p=OUT/'active_call.json';p.write_text(__import__('json').dumps(dict(name=name,variant=variant,since=monotonic())),encoding='utf-8')
    start=monotonic();fn();elapsed=monotonic()-start
    p.write_text(__import__('json').dumps(dict(name=name,variant=variant,since=None)),encoding='utf-8')
    if elapsed>read(PLAN)['native_call_seconds']:raise TimeoutError('fixed native call budget')
    return elapsed

def main():
    begin=monotonic();cfg=read(PLAN);e=read(OUT/'entry.json');verify(e['bindings'],e['external'])
    old=Adapter('batched');new,handle=kernel();hrows=[];lrows=[]
    ptr=lambda v:ctypes.c_void_p(v.ctypes.data)
    def limits():
        if monotonic()-begin>=cfg['execution_seconds']:raise TimeoutError('fixed execution budget')
        if sum(v.stat().st_size for v in OUT.rglob('*') if v.is_file())>cfg['output_bytes']:raise MemoryError('fixed output cap')
        assert sha(OUT/'slsqp_block4.dll')==read(OUT/'build.json')['library_sha256']
    keys=('mode','lpivot','l1','m','iue','ice','icv','ncv')
    for name in cfg['H12_cases']:
        reference=None
        for variant,lib in (('sealed',old.lib),('block4',new)):
            limits();data,dims=fixture(name);initial={k:fingerprint(v) for k,v in data.items()}
            ints={k:ctypes.c_int(v) for k,v in dims.items()};ref=lambda k:ctypes.byref(ints[k])
            f=lib.h12_ if variant=='sealed' else lib.h12_block4_;f.argtypes=[ctypes.c_void_p]*11;f.restype=None
            args=[ref(k) for k in keys[:4]]+[ptr(data['U']),ref('iue'),ptr(data['UP']),ptr(data['C']),ref('ice'),ref('icv'),ref('ncv')]
            seconds=call(name,variant,lambda:f(*args));after={k:fingerprint(v) for k,v in data.items()}
            assert dims=={k:v.value for k,v in ints.items()}
            if variant=='sealed':reference=after
            else:assert after==reference,('H12_BUFFER_DIFFERENCE',name)
            fname='H12_'+name+'_'+variant+'.npz';save_at(OUT,fname,data)
            row=dict(case=name,variant=variant,dimensions=dims,before_hashes=initial,after_hashes=after,file=fname,seconds=seconds)
            hrows.append(row);write_at(OUT,fname[:-4]+'.json',row)
    parent=read(PARENT/'execution.json')
    for oldrow in parent['calls']:
        if oldrow['variant']!='sealed':continue
        limits();name=oldrow['case'];data,dims=make(name,oldrow['large']);initial={k:fingerprint(v) for k,v in data.items()}
        assert initial==oldrow['before_hashes'] and dims==oldrow['dimensions']
        f=new.lsi_;f.argtypes=[ctypes.c_void_p]*14;f.restype=None
        ints=[ctypes.c_int(dims[k]) for k in ('LE','me','lg','mg','n')]
        args=[ptr(data[k]) for k in ('E','f','G','h')]+[ctypes.byref(v) for v in ints]+[ptr(data[k]) for k in ('x','xnorm','w','jw','mode')]
        seconds=call(name,'block4_LSI',lambda:f(*args));after={k:fingerprint(v) for k,v in data.items()}
        assert after==oldrow['after_hashes'],('LSI_BUFFER_DIFFERENCE',name)
        fname='LSI_'+name+'_block4.npz';save_at(OUT,fname,data)
        row=dict(case=name,variant='block4',large=oldrow['large'],dimensions=dims,before_hashes=initial,after_hashes=after,file=fname,
            seconds=seconds,inherited_sealed_seconds=oldrow['seconds'],inherited_sealed_file=oldrow['file'])
        lrows.append(row);write_at(OUT,fname[:-4]+'.json',row)
    assert len(hrows)==cfg['native_H12_calls']==48 and len(lrows)==cfg['native_LSI_calls']==6
    limits();verify(e['bindings'],e['external'])
    write_at(OUT,'execution.json',dict(passed=True,H12_calls=hrows,LSI_calls=lrows,native_H12_calls=48,native_LSI_calls=6,
        seconds=monotonic()-begin,all_buffers_bitwise=True,research_solver_calls=0,policy_forwards=0,new_research_points=0,
        training_updates=0,old_LSI_calls_repeated=0,research_installed=False))
    print(dict(passed=True,H12_calls=48,LSI_calls=6),flush=True)

if __name__=='__main__':
    try:main()
    except BaseException as exc:write_at(OUT,'execution_failure.json',dict(error=repr(exc),no_retry=True));raise
