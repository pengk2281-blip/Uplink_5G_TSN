"""Offline endpoint-credit preparation. No simulator, optimizer, or actor access.

Private endpoint events are training labels only on independently registered
TRAIN data. EVAL validation never grants training permission. Old artifacts
and scientific code are not modified.
"""
from bisect import bisect_left
from dataclasses import dataclass
from fractions import Fraction
import math


@dataclass(frozen=True)
class EndpointCredit:
    role: str
    denominator: int
    counts: tuple
    class_counts: dict
    nonterminal_events: int
    pending_future_events: int

    @property
    def rewards(self):
        return tuple(Fraction(n, self.denominator) for n in self.counts)

    def require_training_role(self):
        # This is a role check, never an authorization to run an optimizer.
        if not self.role.startswith('TRAIN/'):
            raise ValueError('evaluation labels cannot train')


def endpoint_credit(sources, receipts, action_ticks, *, end_tick, denominator, role):
    """Map completed CQF messages to causal (action_tick, next_tick] intervals.

    receipts: (source token, ACTUAL complete CQF finish tick); no raw MAC events.
    Sources retain all generated messages. Equal-time commits do not create time
    or repeated reward. Future events stay unpaid, exact-deadline delivery counts.
    """
    if denominator != len(sources) or denominator <= 0:
        raise ValueError('full source denominator required')
    if not action_ticks or any(type(t) is not int for t in action_ticks):
        raise ValueError('integer action times required')
    if list(action_ticks) != sorted(action_ticks) or action_ticks[0] < 0 or action_ticks[-1] >= end_tick:
        raise ValueError('invalid half-open action timeline')
    if not (role.startswith('TRAIN/') or role.startswith('EVAL/')):
        raise ValueError('explicit data role required')
    for token, row in sources.items():
        if row['token'] != token or row['deadline_tick'] < row['generation_tick']:
            raise ValueError('invalid source identity or deadline')
    ends = list(action_ticks[1:]) + [end_tick]
    counts = [0] * len(action_ticks)
    classes = {row['class_id']: 0 for row in sources.values()}
    seen = {}
    future = 0
    nonterminal = 0
    for token, finish in receipts:
        if token not in sources or type(finish) is not int:
            raise ValueError('unknown source or noninteger completion')
        if token in seen:
            if seen[token] != finish:
                raise ValueError('conflicting completion identity')
            continue
        seen[token] = finish
        source = sources[token]
        if finish < source['generation_tick']:
            raise ValueError('completion before source')
        if finish > end_tick:
            future += 1
            continue
        if finish > source['deadline_tick']:
            continue
        index = bisect_left(ends, finish)
        if index == len(ends) or not action_ticks[index] < finish <= ends[index]:
            raise ValueError('completion not covered by an elapsed macro transition')
        counts[index] += 1
        classes[source['class_id']] += 1
        nonterminal += index < len(ends) - 1
    return EndpointCredit(role, denominator, tuple(counts), classes, nonterminal, future)


def undiscounted_returns(rewards):
    result = []
    running = Fraction(0)
    for reward in reversed(rewards):
        running += reward
        result.append(running)
    return tuple(reversed(result))


def bind_public_vq_contract(contract):
    """Validate a future binding; missing science is not a numerical default.

    This does not implement a business VQ, provide a stability proof, or grant
    training permission. Current candidate intentionally has no bound contract.
    """
    required = ('target', 'target_source', 'units', 'classes', 'clock',
                'arrival_observable', 'service_observable', 'availability_rule',
                'identity', 'deadline_representation', 'action_coupling',
                'duplicate_rule', 'expiry_rule', 'restore_rule')
    missing = [key for key in required if contract.get(key) is None or contract.get(key) == '']
    if missing:
        raise ValueError('unbound VQ contract: ' + ', '.join(missing))
    target = contract['target']
    if isinstance(target, bool) or not isinstance(target, (int, float)) or not math.isfinite(target) or not 0 <= target <= 1:
        raise ValueError('invalid service-ratio target')
    if contract['identity'] not in ('public_model_proxy', 'public_confirmed_contract'):
        raise ValueError('explicit VQ identity required')
    arrivals = {'public_expected_arrivals', 'public_confirmed_arrivals'}
    services = {'public_expected_timely_completions', 'public_confirmed_timely_completions'}
    if contract['arrival_observable'] not in arrivals or contract['service_observable'] not in services:
        raise ValueError('private/future/fragment information is not an online service observable')
    if contract['identity'] == 'public_confirmed_contract' and (
            contract['arrival_observable'].startswith('public_expected') or
            contract['service_observable'].startswith('public_expected')):
        raise ValueError('a public proxy is not confirmed contract service')
    return dict(contract)
