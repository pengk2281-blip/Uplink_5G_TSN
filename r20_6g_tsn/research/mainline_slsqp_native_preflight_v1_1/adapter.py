"""Add only the original driver's zero-constraint layout to the strict ABI."""
import ctypes
import numpy as np
from ..mainline_slsqp_native_backend_v1_1.backend import Backend


class Adapter(Backend):
    def __init__(self,variant):
        super().__init__(variant)
        self.function.argtypes=[ctypes.c_void_p]*36

    def __call__(self,*args,**options):
        if len(args)!=32:raise ValueError('original 32 positional arguments required')
        if set(options)-{'la','n','l_w','l_jw'}:raise ValueError('unsupported optional argument')
        m,meq,x,xl,xu,f,c,g,a,acc,it,mode,w,jw=args[:14]
        m=int(m);meq=int(meq);n=len(x);la=len(c);lw=len(w);ljw=len(jw)
        if n<1 or m<0 or meq<0 or meq>m or la<m:raise ValueError('invalid dimensions')
        for key,v in dict(la=la,n=n,l_w=lw,l_jw=ljw).items():
            if key in options and int(options[key])!=v:raise ValueError('explicit dimension mismatch')
        if max(m,meq,n,la,lw,ljw)>2147483647:raise ValueError('int32 dimension range')
        xx=self.double_array(x,(n,),True);ww=self.double_array(w,(lw,),True)
        xxlo=self.double_array(xl,(n,));xxhi=self.double_array(xu,(n,));cc=self.double_array(c,(la,))
        gg=self.double_array(g,(n+1,))
        if la==0:
            aa=np.asarray(a,dtype=np.float64,order='F')
            if aa.ndim!=2 or aa.shape[0] not in (0,1) or aa.shape[1]!=n+1:raise ValueError('empty-constraint normal layout')
            aa=np.asfortranarray(aa)
        else:aa=self.double_array(a,(la,n+1),order='F')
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
        if len(call)!=36:raise AssertionError('native pointer arity')
        self.function(*call);self.calls+=1
        for source,tmp in zip(originals,int_states):
            if source is not tmp:source[...]=int(tmp)
        return None
