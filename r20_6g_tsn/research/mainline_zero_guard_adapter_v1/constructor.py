"""Replace only the backend factory; inherit every existing numerical gate."""
from copy import deepcopy
from unittest.mock import patch
from .backend import kernel,check,counters
from ..mainline_native_guidance_adapter_v1 import constructor as native_module
from ..mainline_baseline_risk_cache_v1.constructor import CachedInteriorConstructor
from ..mainline_behavior_repair_trial_v1.transaction import digest

class GuardedConstructor(CachedInteriorConstructor):
    def __init__(self,*a,**k):
        self.guarded_ready=False
        # Scoped factory override leaves the old module's singleton untouched.
        with patch.object(native_module,'kernel',kernel):super().__init__(*a,**k)
        self.guard_record=deepcopy(self.native._record)
        self.guard_record.update(all_parent_callbacks_and_final_gates_retained=True,
            floating_trajectory_bitwise_equivalent=False,registered_controls_bitwise_only=True)
        self.plan['guarded_backend']=deepcopy(self.guard_record);self.plan_hash=digest(self.plan)
        self.guarded_counters_before=counters(self.native);self.guarded_ready=True;self.bound()

    def bound(self,post_solver=False):
        super().bound(post_solver=post_solver)
        if self.guarded_ready:
            check(self.native)
            if self.native is not kernel() or self.plan['guarded_backend']!=self.guard_record:
                raise ValueError('candidate constructor/backend binding changed')
            for key,value in self.native._record.items():
                if self.guard_record[key]!=value:raise ValueError('candidate loader record changed')

    def solve(self):
        self.bound();check(self.native,full_files=True)
        try:
            with patch.object(native_module,'kernel',kernel):return super().solve()
        finally:
            # No restoration of flags, counters or RNG is invented on failure.
            check(self.native,full_files=True)

    def describe(self):
        return dict(super().describe(),guarded_backend=deepcopy(self.guard_record))

    def counter_delta(self):
        after=counters(self.native)
        if any(after[k]<v for k,v in self.guarded_counters_before.items()):
            raise ValueError('guard counters reset/wrapped during constructor lifetime')
        return {k:after[k]-v for k,v in self.guarded_counters_before.items()}
