"""Load the sealed candidate with the exact inherited Adapter type and ABI.

The legacy variant='batched' is an API slot, not a library identity. The actual
compute_variant and DLL hash are separately bound and disclosed. This module
does not call the diagnostic environment/reset functions or install in SciPy.
"""
import ctypes
import os
from pathlib import Path
from .common import PARENT,NATIVE,TOOLS,read,sha
from ..mainline_slsqp_native_preflight_v1_1.adapter import Adapter

_kernel=None
COUNTERS=('qr_calls','eligible','reject_shape','reject_environment','reject_matrix',
          'fast_columns','scalar_fallbacks','skipped_sum_terms','skipped_update_terms','invalidations')

def kernel():
    global _kernel
    if _kernel is None:
        build=read(PARENT/'build.json');decision=read(PARENT/'decision.json')
        path=(PARENT/'slsqp_zero_guard.dll').resolve();blas=read(NATIVE/'build.json')['OpenBLAS']
        dll=Path(blas['path']).resolve()
        if not build['passed'] or decision['status']!='ZERO_GUARD_PREFLIGHT_PASSED':
            raise PermissionError('sealed guarded backend gate required')
        if sha(path)!=build['library_sha256'] or sha(dll)!=blas['sha256']:
            raise ValueError('guarded library/BLAS bytes changed')
        obj=Adapter.__new__(Adapter)
        obj.path=path;obj.variant='batched';obj.compute_variant='guarded_zero_tail'
        obj.handles=[os.add_dll_directory(str(TOOLS/'mingw64/bin'))]
        obj.lib=ctypes.CDLL(str(path))
        obj.lib.native_init_blas.argtypes=[ctypes.c_wchar_p];obj.lib.native_init_blas.restype=ctypes.c_int
        code=obj.lib.native_init_blas(str(dll))
        if code:raise RuntimeError('candidate BLAS initialization failed: '+str(code))
        obj.lib.native_blas_path.argtypes=[ctypes.c_wchar_p,ctypes.c_ulong]
        obj.lib.native_blas_path.restype=ctypes.c_ulong
        buf=ctypes.create_unicode_buffer(32768);length=obj.lib.native_blas_path(buf,len(buf))
        if not length or length>=len(buf) or Path(buf.value).resolve()!=dll:
            raise ValueError('candidate loaded BLAS path mismatch')
        obj.loaded_blas_path=buf.value
        obj.function=obj.lib.slsqp_;obj.function.argtypes=[ctypes.c_void_p]*36;obj.function.restype=None
        obj.lib.native_guard_read.argtypes=[ctypes.POINTER(ctypes.c_uint64)];obj.lib.native_guard_read.restype=None
        obj.calls=0;obj._bound_lib=obj.lib;obj._bound_function=obj.function
        obj._record=dict(compute_variant=obj.compute_variant,legacy_API_slot=obj.variant,
            legacy_slot_not_library_identity=True,library_path=str(path),library_sha256=build['library_sha256'],
            loaded_blas_path=buf.value,blas_sha256=blas['sha256'],pointer_arity=36,
            diagnostic_environment_and_counter_reset_calls=0,global_scipy_installation=False)
        _kernel=obj
    check(_kernel)
    return _kernel

def check(obj,full_files=False):
    if type(obj) is not Adapter or obj is not _kernel or obj.variant!='batched' or obj.compute_variant!='guarded_zero_tail':
        raise ValueError('candidate Adapter identity/variant changed')
    if obj.lib is not obj._bound_lib or obj.function is not obj._bound_function:
        raise ValueError('candidate library/function object changed')
    if obj.function.argtypes!=[ctypes.c_void_p]*36 or obj.function.restype is not None:
        raise ValueError('candidate ABI changed')
    r=obj._record
    if str(obj.path)!=r['library_path'] or obj.loaded_blas_path!=r['loaded_blas_path']:
        raise ValueError('candidate runtime path changed')
    if sha(obj.path)!=r['library_sha256']:raise ValueError('candidate DLL bytes changed')
    if full_files:
        if sha(Path(obj.loaded_blas_path))!=r['blas_sha256']:raise ValueError('candidate BLAS bytes changed')
        buf=ctypes.create_unicode_buffer(32768);n=obj.lib.native_blas_path(buf,len(buf))
        if not n or n>=len(buf) or buf.value!=r['loaded_blas_path']:raise ValueError('actual BLAS module changed')

def counters(obj):
    check(obj);buf=(ctypes.c_uint64*10)();obj.lib.native_guard_read(buf)
    return dict(zip(COUNTERS,map(int,buf)))
