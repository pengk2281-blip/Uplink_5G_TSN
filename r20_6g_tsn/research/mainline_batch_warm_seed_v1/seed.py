from contextlib import contextmanager
from dataclasses import dataclass
from unittest.mock import patch
import numpy as np,torch
from ..mainline_behavior_repair_trial_v1.transaction import digest,snapshot
from ..mainline_continuous_full18_v1_1 import domain as original
from ..mainline_safe_witness_trial_v1.method import interior_start
from ..mainline_batch_window_v1_3.common import write_at,save_at

@dataclass(frozen=True)
class AcceptedDirection:
    before:np.ndarray
    after:np.ndarray
    step:object
    generation:int
    epoch:int
    token:str
    after_snapshot:str
    binding:str

def payload(d):
    return dict(before=d.before,after=d.after,step_hash=d.step.fingerprint,generation=d.generation,
                epoch=d.epoch,token=d.token,after_snapshot=d.after_snapshot)

def capture(origin,step,record):
    step.validate()
    if not record['adopted'] or not origin.consumed:raise ValueError('seed source was not actually adopted')
    if origin.session.last_step_hash!=step.fingerprint:raise ValueError('seed source is not last adoption')
    if origin.session.latest_adopted_hash!=record['after_snapshot_hash']:raise ValueError('seed source snapshot mismatch')
    if snapshot(origin.l).fingerprint()!=record['after_snapshot_hash']:raise ValueError('seed source current snapshot mismatch')
    before=origin.packet['theta_before'].copy();after=step.payload['policy_after'].copy()
    before.setflags(write=False);after.setflags(write=False)
    fields=dict(before=before,after=after,step=step,generation=origin.generation,epoch=origin.window_epoch,
                token=origin.window_token,after_snapshot=record['after_snapshot_hash'])
    d=AcceptedDirection(**fields,binding='');return AcceptedDirection(**fields,binding=digest(payload(d)))

def direction(origin,prior):
    origin.verify();prior.step.validate()
    if digest(payload(prior))!=prior.binding:raise ValueError('seed source changed')
    if origin.window_epoch!=prior.epoch or origin.window_token!=prior.token:raise ValueError('seed source belongs to another batch')
    if origin.generation!=prior.generation+1:raise ValueError('seed source generation mismatch')
    if origin.packet['parent_step_hash']!=prior.step.fingerprint:raise ValueError('seed source parent mismatch')
    if origin.before_hash!=prior.after_snapshot:raise ValueError('seed source snapshot mismatch')
    if not np.array_equal(origin.packet['theta_before'],prior.after) or not np.array_equal(prior.after,prior.step.payload['policy_after']):
        raise ValueError('seed source endpoint mismatch')
    v=prior.after-prior.before
    if not np.isfinite(v).all() or np.linalg.norm(v)==0:raise ValueError('seed source degenerate direction')
    return v

@contextmanager
def seed_scope(origin,prior,out):
    if prior is None:
        write_at(out,'seed_selection.json',dict(kind='CURRENT_ADAM',same_batch_predecessor=False))
        yield;return
    v=direction(origin,prior);calls=[0]
    radius=float(torch.tensor(origin.packet['Adam_delta']).norm());adam=origin.packet['Adam_delta']/radius
    def selected(start,guard):
        if calls[0] or not np.array_equal(start,adam):raise ValueError('warm seed must replace only one current Adam initial point')
        assert original.interior_start is selected
        direction(origin,prior);seed=interior_start(v,guard);calls[0]+=1
        save_at(out,'seed_source.npz',dict(previous_before=prior.before,previous_after=prior.after,direction=v,seed=seed,current_Adam=adam))
        write_at(out,'seed_selection.json',dict(kind='PREVIOUS_ACCEPTED_SAME_BATCH_DIRECTION',previous_step_hash=prior.step.fingerprint,
            previous_generation=prior.generation,current_generation=origin.generation,epoch=origin.window_epoch,token=origin.window_token,
            source_binding=prior.binding,current_radius=radius,guard=guard,initial_point_only=True,new_retry=False))
        return seed
    with patch.object(original,'interior_start',selected):
        yield
    assert calls==[1]
