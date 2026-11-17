"""Public shadow-only step API joining current issuance, solve, gates and adoption."""
from . import common
from ..mainline_continuous_proof_guard_v1.origin import IssuedOrigin
from ..mainline_continuous_correction_trial_v1.constructor import ProgressConstructor,fixed_selection,common_gap
from .domain import EarlyDomain as ProgressDomain
from ..mainline_current_origin_chain_v1_2.runtime import archive
from ..mainline_behavior_repair_trial_v1.transaction import snapshot

def solve_and_advance(origin,target,*,out,cell,observer,end,synthetic_only=False):
    if not isinstance(origin,IssuedOrigin):raise TypeError('current-issued certificate origin required')
    origin.verify();counts=origin.counts;remaining=200-counts['continuous_iterations']
    if remaining<=0:raise TimeoutError('shared iteration budget exhausted before step')
    with fixed_selection(target):
        obj=ProgressConstructor(origin,common.settings(),counts,end,observer=observer,cell=cell,
            proxy_source_hash=common.sha(common.BASE/'research/mainline_behavior_repair_trial_v1/constructor.py'),synthetic_only=synthetic_only)
        common.write_at(out/'solver','plan.json',obj.plan)
        domain=ProgressDomain(obj,out/'solver',remaining);u,solver=domain.solve();obj.started=None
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
