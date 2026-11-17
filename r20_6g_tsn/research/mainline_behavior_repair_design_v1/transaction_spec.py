"""Immutable design state machine, not a real tensor/optimizer adapter."""
from dataclasses import dataclass, replace
import hashlib

FIELDS = ('policy_parameters_buffers_gradients_modes', 'value_parameters_buffers_gradients_modes',
          'policy_Adam_state_groups', 'value_Adam_state_groups', 'learner_sampling_rng', 'action_rng',
          'python_numpy_torch_global_rng', 'optimizer_steps_teacher_exposures_committed_counters')


@dataclass(frozen=True)
class Payload:
    entries: tuple

    def __post_init__(self):
        if tuple(k for k, _ in self.entries) != FIELDS or not all(isinstance(v, bytes) for _, v in self.entries):
            raise ValueError('complete ordered payload required')

    def digest(self):
        h = hashlib.sha256()
        for key, value in self.entries:
            h.update(key.encode()); h.update(len(value).to_bytes(8, 'big')); h.update(value)
        return h.hexdigest()


@dataclass(frozen=True)
class Plan:
    slots: tuple

    def digest(self):
        return hashlib.sha256(repr(self.slots).encode()).hexdigest()


@dataclass(frozen=True)
class Audit:
    plan_hash: str
    cursor: int = 0
    accepted: int = 0
    rejected: int = 0
    attempts: tuple = ()


@dataclass(frozen=True)
class Proposal:
    parent_hash: str
    position: int
    batch_hash: str
    payload: Payload
    certified_safe_progress: bool


def attempt(live, audit, plan, proposal, fault=False):
    if audit.plan_hash != plan.digest():
        raise ValueError('plan binding changed')
    if audit.cursor >= len(plan.slots):
        raise ValueError('fixed window exhausted; no appended positions')
    batch_hash, planned_rng_after = plan.slots[audit.cursor]
    if (proposal.parent_hash != live.digest() or proposal.position != audit.cursor or
            proposal.batch_hash != batch_hash):
        raise ValueError('stale proposal or changed sampling slot')
    accepted = proposal.certified_safe_progress and not fault
    if accepted and dict(proposal.payload.entries)['learner_sampling_rng'] != planned_rng_after:
        raise ValueError('proposal sampling RNG does not match preplanned tail')
    # The atomic operation in this reference is a return of an immutable payload.
    # It cannot certify atomic replacement of real module/optimizer tensors.
    out = proposal.payload if accepted else live
    reason = 'ACCEPT' if accepted else 'PUBLISH_EXCEPTION_ROLLBACK' if fault else 'REJECT'
    record = (audit.cursor, batch_hash, reason, live.digest(), out.digest())
    after = replace(audit, cursor=audit.cursor + 1, accepted=audit.accepted + int(accepted),
                    rejected=audit.rejected + int(not accepted), attempts=audit.attempts + (record,))
    return out, after
