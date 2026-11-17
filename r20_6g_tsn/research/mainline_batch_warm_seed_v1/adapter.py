"""Public shadow-only step API joining current issuance, solve, gates and adoption."""
from . import common
from .seed import seed_scope,direction
from ..mainline_behavior_repair_trial_v1.transaction import digest
from ..mainline_continuous_proof_guard_v1.origin import IssuedOrigin
from ..mainline_continuous_correction_trial_v1.constructor import ProgressConstructor,fixed_selection,common_gap
from ..mainline_continuous_full18_v1_1.domain import EarlyDomain as ProgressDomain
from ..mainline_current_origin_chain_v1_2.runtime import archive
from ..mainline_behavior_repair_trial_v1.transaction import snapshot

def solve_and_advance(origin,target,*,out,cell,observer,end,synthetic_only=False,prior=None):
    if not isinstance(origin,IssuedOrigin):raise TypeError('current-issued certificate origin required')
    origin.verify();counts=origin.counts;remaining=200-counts['continuous_iterations']
    if remaining<=0:raise TimeoutError('shared iteration budget exhausted before step')
    with fixed_selection(target):
        obj=ProgressConstructor(origin,common.settings(),counts,end,observer=observer,cell=cell,
            proxy_source_hash=common.sha(common.BASE/'research/mainline_behavior_repair_trial_v1/constructor.py'),synthetic_only=synthetic_only)
        if prior is not None:direction(origin,prior)
        obj.plan['feasibility_restoration']['initialization']='current Adam' if prior is None else 'same-batch previous actual accepted displacement direction'
        obj.plan['continuous_initialization']=dict(kind='CURRENT_ADAM' if prior is None else 'PREVIOUS_ACCEPTED_SAME_BATCH_DIRECTION',initial_point_only=True,original_Adam_and_radius_unchanged=True)
        obj.plan_hash=digest(obj.plan);obj.bound()
        common.write_at(out/'solver','plan.json',obj.plan)
        domain=ProgressDomain(obj,out/'solver',remaining)
        with seed_scope(origin,prior,out):u,solver=domain.solve()
        obj.started=None
        candidate=obj.signed_values(u)['theta'].numpy().copy()
    step=origin.evaluate(candidate,claim=origin.token,out=out,name=cell,end=end)
    archive(origin,step,out,cell,origin.b)
    before=common_gap(origin.packet['logits_before'],target);after=common_gap(step.payload['logits_after'],target)
    allowed=bool(solver['structural_gate_pass'] and after>before and step.payload['finite']['status'] in ('SAFE_PROGRESS','SAFE_CORRECTION'))
    state_after=origin.advance_shadow(step) if allowed else origin.before_hash
    if not allowed:assert snapshot(origin.l).fingerprint()==origin.before_hash
    record=dict(adopted=allowed,after_snapshot_hash=state_after,target_gap_before=str(before),target_gap_after=str(after),
        genuine_current_issued_object_used=True,shared_iteration_cost=counts['continuous_iterations'],
        status=step.payload['finite']['status'],structural_gate_pass=solver['structural_gate_pass'])
    common.write_at(out,'adoption.json',record)
    return step,record
