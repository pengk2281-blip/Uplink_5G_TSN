"""Strict independent ctypes ABI adapter for the frozen SciPy 1.15.3 driver.

Not automatically installed in scipy.optimize or any research constructor.
"""
import ctypes
import os
from pathlib import Path
import numpy as np
from .common import ROOT,OUT,TOOLS,read,sha


class Backend:
    def __init__(self,variant):
        if variant not in ('original','batched'):raise ValueError('unknown native variant')
        record=read(OUT/'build.json')
        if record['status']!='COMPLETED':raise PermissionError('native build not complete')
        self.variant=variant;self.path=OUT/f'slsqp_{variant}.dll'
        if sha(self.path)!=record['libraries'][variant]['sha256']:raise ValueError('library bytes changed')
        self.handles=[os.add_dll_directory(str(TOOLS/'mingw64/bin'))]
        self.lib=ctypes.CDLL(str(self.path))
        import scipy.linalg._fblas as blas
        blaspath=Path(blas.__file__).parents[1].parent/'scipy.libs'
        candidates=list(blaspath.glob('*openblas*.dll'))
        if len(candidates)!=1:raise ValueError('unique bound OpenBLAS required')
        dll=candidates[0].resolve()
        if sha(dll)!=record['OpenBLAS']['sha256']:raise ValueError('BLAS bytes changed')
        self.lib.native_init_blas.argtypes=[ctypes.c_wchar_p];self.lib.native_init_blas.restype=ctypes.c_int
        code=self.lib.native_init_blas(str(dll))
        if code:raise RuntimeError('BLAS binding failed: '+str(code))
        self.lib.native_blas_path.argtypes=[ctypes.c_wchar_p,ctypes.c_ulong]
        self.lib.native_blas_path.restype=ctypes.c_ulong
        buffer=ctypes.create_unicode_buffer(32768);length=self.lib.native_blas_path(buffer,len(buffer))
        if not length or length>=len(buffer) or Path(buffer.value).resolve()!=dll:raise ValueError('loaded BLAS path mismatch')
        self.loaded_blas_path=buffer.value
        self.function=self.lib.slsqp_;self.function.argtypes=[ctypes.c_void_p]*40;self.function.restype=None
        self.calls=0

    @staticmethod
    def double_array(a,shape,mutable=False,order='C'):
        if mutable:
            if not isinstance(a,np.ndarray) or a.dtype!=np.float64 or a.shape!=shape or not a.flags.writeable:
                raise ValueError('mutable float64 ndarray shape required')
            if not a.flags.c_contiguous:raise ValueError('contiguous mutable input required')
            return a
        a=np.asarray(a,dtype=np.float64,order=order)
        if a.shape!=shape:raise ValueError('double input shape mismatch')
        return np.asfortranarray(a) if order=='F' else np.ascontiguousarray(a)

    @staticmethod
    def int_state(a):
        if not isinstance(a,np.ndarray) or a.shape!=() or a.dtype.kind not in 'iu' or not a.flags.writeable:
            raise ValueError('mutable zero-dimensional integer state required')
        v=int(a)
        if not -2147483648<=v<=2147483647:raise ValueError('int32 state range')
        tmp=a if a.dtype==np.int32 else np.asarray(v,dtype=np.int32)
        return tmp

    def __call__(self,*args,**options):
        if len(args)!=32:raise ValueError('original 32 positional arguments required')
        if set(options)-{'la','n','l_w','l_jw'}:raise ValueError('unsupported optional argument')
        m,meq,x,xl,xu,f,c,g,a,acc,it,mode,w,jw=args[:14]
        m=int(m);meq=int(meq);n=len(x);la=len(c);lw=len(w);ljw=len(jw)
        if n<1 or m<0 or meq<0 or meq>m or la<max(1,m):raise ValueError('invalid dimensions')
        for key,v in dict(la=la,n=n,l_w=lw,l_jw=ljw).items():
            if key in options and int(options[key])!=v:raise ValueError('explicit dimension mismatch')
        if max(m,meq,n,la,lw,ljw)>2147483647:raise ValueError('int32 dimension range')
        xx=self.double_array(x,(n,),True);ww=self.double_array(w,(lw,),True)
        xxlo=self.double_array(xl,(n,));xxhi=self.double_array(xu,(n,));cc=self.double_array(c,(la,))
        gg=self.double_array(g,(n+1,));aa=self.double_array(a,(la,n+1),order='F')
        jj=np.asarray(jw,dtype=np.int32,order='C')
        if jj.shape!=(ljw,):raise ValueError('integer workspace shape')
        float_states=[self.double_array(v,(),True) for v in [acc,*args[14:24]]]
        originals=[it,mode,*args[24:32]];int_states=[self.int_state(v) for v in originals]
        ints=[ctypes.c_int(v) for v in (m,meq,la,n,lw,ljw)]
        fp=ctypes.c_double(float(f));p=lambda z:ctypes.c_void_p(z.ctypes.data)
        refs=[ctypes.byref(v) for v in ints]
        call=[*refs[:4],p(xx),p(xxlo),p(xxhi),ctypes.byref(fp),p(cc),p(gg),p(aa),p(float_states[0]),
              p(int_states[0]),p(int_states[1]),p(ww),refs[4],p(jj),refs[5],
              *[p(v) for v in float_states[1:]],*[p(v) for v in int_states[2:]]]
        if len(call)!=40:raise AssertionError('native pointer arity')
        self.function(*call);self.calls+=1
        for source,tmp in zip(originals,int_states):
            if source is not tmp:source[...]=int(tmp)
        return None
