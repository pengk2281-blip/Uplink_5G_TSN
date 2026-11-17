"""Observe only: preserve the complete streamed numerical problem and all callbacks."""
from unittest.mock import patch
import scipy.optimize._slsqp_py as py
from ..mainline_behavior_repair_trial_v1 import constructor as original
from ..mainline_behavior_repair_stream_v1.constructor import StreamedConstructor


class TimedConstructor(StreamedConstructor):
    def __init__(self,*args,observer,**kwargs):
        super().__init__(*args,**kwargs);self.observer=observer;observer.attach(self.counts)

    def values(self,u):
        return self.observer.call('constraint_values',super().values,u,
                                  details=dict(cached=self.key(u) in self.cache))

    def jacobian(self,u):
        return self.observer.call('constraint_Jacobian',super().jacobian,u,
                                  details=dict(cached=self.key(u) in self.jac_cache))

    def solve(self):
        recorder=self.observer
        base_minimize=original.minimize;base_backend=py.slsqp
        base_pack=py._eval_constraint;base_normals=py._eval_con_normals
        def backend(*args,**kwargs):
            details=dict(constraints=int(args[0]),parameters=len(args[2]),Jacobian_shape=list(args[8].shape),
                         mode_before=int(args[11]),major_iteration_before=int(args[10]))
            return recorder.call('slsqp_backend',base_backend,*args,details=details,
                after=lambda:dict(mode_after=int(args[11]),major_iteration_after=int(args[10])),**kwargs)
        def minimize(fun,x0,*args,**kwargs):
            jac=kwargs['jac']
            def f(*a,**k):return recorder.call('objective_value',fun,*a,**k)
            def j(*a,**k):return recorder.call('objective_gradient',jac,*a,**k)
            # Only wrap the two callbacks; all method, options, arrays and constraints preserved.
            return base_minimize(f,x0,*args,**{**kwargs,'jac':j})
        def pack(*args,**kwargs):return recorder.call('constraint_pack',base_pack,*args,**kwargs)
        def normals(*args,**kwargs):return recorder.call('Jacobian_pack',base_normals,*args,**kwargs)
        frame=recorder.begin('solver')
        if recorder.solver_since is None:recorder.solver_since=frame['since']
        recorder.solver_active=True;recorder.state()
        try:
            with patch.object(original,'minimize',minimize),patch.object(py,'slsqp',backend),\
                 patch.object(py,'_eval_constraint',pack),patch.object(py,'_eval_con_normals',normals):
                result=super().solve()
        except BaseException as error:
            recorder.end(frame,type(error).__name__);raise
        recorder.end(frame);return result
