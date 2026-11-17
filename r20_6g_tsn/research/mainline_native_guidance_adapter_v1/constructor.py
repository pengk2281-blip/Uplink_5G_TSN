"""Replace only the timed driver's native callable, not numerical callbacks."""
from unittest.mock import patch
import scipy.optimize._slsqp_py as py
from ..mainline_binding_guard_repair_v1_1.constructor import BindingConstructor
from ..mainline_slsqp_native_preflight_v1_1.adapter import Adapter
from ..mainline_behavior_repair_trial_v1.transaction import digest
from .common import sha

_kernel=None

def kernel():
    global _kernel
    if _kernel is None:_kernel=Adapter('batched')
    return _kernel

class NativeConstructor(BindingConstructor):
    def __init__(self,*a,**k):
        super().__init__(*a,**k)
        self.native=kernel();self.native_calls_before=self.native.calls
        self.native_record=dict(variant=self.native.variant,library_sha256=sha(self.native.path),
            loaded_blas_path=self.native.loaded_blas_path,pointer_arity=36,
            mathematical_callbacks_unchanged=True,floating_trajectory_bitwise_equivalent=False)
        self.plan['native_backend']=self.native_record.copy();self.plan_hash=digest(self.plan)

    def describe(self):
        return dict(super().describe(),native_backend=self.native_record)

    def solve(self):
        if type(self.native) is not Adapter or self.native is not kernel() or self.native.variant!='batched':
            raise ValueError('frozen native adapter identity changed')
        if sha(self.native.path)!=self.native_record['library_sha256']:raise ValueError('library bytes changed')
        with patch.object(py,'slsqp',self.native):result=super().solve()
        if sha(self.native.path)!=self.native_record['library_sha256']:raise ValueError('library bytes changed')
        return result
