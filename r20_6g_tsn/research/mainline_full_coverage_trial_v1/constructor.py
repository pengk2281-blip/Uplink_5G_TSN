"""One independent builtin digest control in preparation, before the solver."""
from ..mainline_signed_cache_marshal_adapter_v1_1.constructor import CacheMarshalConstructor as ExpReuseConstructor
from ..mainline_binding_guard_repair_v1_1.constructor import tree_digest,full_fields


from unittest.mock import patch
from .common import settings,configuration
from ..mainline_constraint_representation_adapter_v1 import constructor as representation

class TrialConstructor(ExpReuseConstructor):
    def __init__(self,*a,**k):
        self.initial_builtin_control=None
        configuration()
        with patch.object(representation,'settings',settings):super().__init__(*a,**k)

    def represented_values(self,u,original_fun):
        out=super().represented_values(u,original_fun)
        archive=getattr(self.observer,'diagnostic_archive',None)
        if archive is not None:archive.record(self,u,out)
        return out

    def basis_hash(self):
        result=super().basis_hash()
        if self.initial_builtin_control is None:
            baseline=self.observer.call('marshal_initial_builtin_control',lambda:tree_digest(full_fields(self)))
            if baseline!=result:raise ValueError('actual initial full basis differs from builtin')
            self.initial_builtin_control=dict(passed=True,candidate_digest=result,builtin_digest=baseline,
                controls=1,complete_fields=22,states=self.total_states,new_forward_or_J_or_parameter_points=0,
                preparation_only=True,baseline_implementation='sealed original builtin marshal2 plus SHA prefix')
        return result
