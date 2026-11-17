"""Independent official-source signature and pointer-position controls."""
import ctypes
import re
import numpy as np
from .common import ROOT,BASE
from .adapter import Adapter
from .fixtures import raw_args


def check_signature():
    source=(BASE/'artifacts/mainline_slsqp_native_backend_v1_1/slsqp_original.f').read_text(encoding='utf-8')
    declaration=re.search(r'SUBROUTINE\s+slsqp\s*\((.*?)\)',source,re.I|re.S).group(1)
    names=re.findall(r'[a-z][a-z0-9_]*',declaration.lower())
    expected='m meq la n x xl xu f c g a acc iter mode w l_w jw l_jw alpha f0 gs h1 h2 h3 h4 t t0 tol iexact incons ireset itermx line n1 n2 n3'.split()
    assert names==expected and len(names)==36
    obj=object.__new__(Adapter);obj.calls=0;observed=[]
    def fake(*args):
        assert len(args)==36;observed.append(len(args))
        ctypes.cast(args[12],ctypes.POINTER(ctypes.c_int))[0]=2
        ctypes.cast(args[13],ctypes.POINTER(ctypes.c_int))[0]=7
        ctypes.cast(args[33],ctypes.POINTER(ctypes.c_int))[0]=3
        ctypes.cast(args[11],ctypes.POINTER(ctypes.c_double))[0]=.125
        ctypes.cast(args[4],ctypes.POINTER(ctypes.c_double))[0]=.5
        ctypes.cast(args[14],ctypes.POINTER(ctypes.c_double))[0]=77.
    obj.function=fake;a=raw_args();obj(*a)
    assert int(a[10])==2 and int(a[11])==7 and int(a[29])==3
    assert a[9]==.125 and a[2][0]==.5 and a[12][0]==77.
    assert all(a[i].dtype==np.int64 for i in (10,11,*range(24,32)))
    return dict(passed=True,official_signature_names=names,native_arity=len(names),pointer_positions_checked=6,
                mock_calls=1,compiled_numeric_calls=0,research_solver_calls=0,training_updates=0)
