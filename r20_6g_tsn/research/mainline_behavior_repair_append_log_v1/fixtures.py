"""Deterministic observation fixtures; no policy, flow state, rollout or teacher."""
from ..mainline_behavior_repair_timed_trial_v1.telemetry import Recorder


class Clock:
    def __init__(self):self.value=100.
    def __call__(self):return self.value


def prepare(sink,clock):
    recorder=Recorder(sink,clock);counts=dict(solver_calls=1,synthetic_calls=0)
    recorder.external_phase('preparation',counts);recorder.external_phase('solver',counts)
    parent=recorder.begin('solver');recorder.state()  # Original TimedConstructor's additional status publication.
    backend=recorder.begin('slsqp_backend',dict(synthetic_only=True))
    return recorder,counts,parent,backend


def finish(recorder,parent,backend,clock):
    clock.value+=.5;recorder.end(backend);recorder.end(parent)
    recorder.external_phase('complete',recorder.counts)


def bare_state(active=False,since=None,count=0,event=0,phase='preparation'):
    return dict(phase=phase,stack=[dict(id=1,stage='solver',since=since)] if active else [],
        solver_active=active,solver_since=since,counts=dict(synthetic_calls=count),counts_complete=False,last_sequence=event)
