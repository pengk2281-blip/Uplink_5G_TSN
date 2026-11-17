"""Read-only guard snapshots around each returned native call; no new oracle."""
from ..mainline_behavior_repair_timed_trial_v1.telemetry import Recorder
from ..mainline_zero_guard_adapter_v1.backend import kernel,counters

class GuardRecorder(Recorder):
    def call(self,stage,fn,*args,details=None,after=None,**kwargs):
        if stage!='slsqp_backend':return super().call(stage,fn,*args,details=details,after=after,**kwargs)
        if fn is not kernel():raise ValueError('guarded native callable required for telemetry')
        before=counters(fn);detail=dict(details or {},guard_counters_before=before,guard_read_only=True)
        def returned():
            current=counters(fn)
            if any(current[k]<v for k,v in before.items()):raise ValueError('guard counter reset/wrap during native call')
            return dict(after() if after else {},guard_counters_after=current,
                guard_counter_delta={k:current[k]-v for k,v in before.items()},guard_read_only=True)
        return super().call(stage,fn,*args,details=detail,after=returned,**kwargs)
