"""Causal integer-tick one-failure recovery reserve; untrained prototype only."""
from fractions import Fraction
from .reachability_debt import future_windows

RULES = ('P1R', 'P3R', 'HR_EWMA', 'HR_cumulative')


def required_attempts(probability, reliability):
    """Individual iid algebra only; None means no finite attempt budget suffices."""
    p, rho = Fraction(str(probability)), Fraction(str(reliability))
    if not 0 <= p <= 1 or not 0 <= rho <= 1:
        raise ValueError('invalid nominal probability/target')
    if rho == 0:
        return 0
    if p == 0:
        return 1
    if p == 1 or rho == 1:
        return None
    n, residual = 0, Fraction(1)
    while 1-residual < rho:
        residual *= p
        n += 1
    return n


def reserve_profile(packet, context, config):
    """No outcome/arrival/hidden CQF access. Each pair is an individual possibility.

    Current prepared candidate: skipping changes no preparation state. A failed
    transmission WOULD require decode, feedback, and fresh retry preparation.
    """
    if packet.ready_tick > context.tick:
        raise ValueError('only currently prepared candidates may be analysed')
    remaining = config.max_attempts-packet.attempt_count
    slots = [(a, b) for a, b, bits in future_windows(config, context.tick, packet.deadline_tick)
             if remaining > 0 and bits >= packet.pdu_bits and a >= packet.ready_tick
             and config.optimistic_delivery(b) <= packet.deadline_tick]
    pairs = []
    if remaining >= 2:
        for a, end in slots:
            ready = end+config.decode_ticks+config.feedback_ticks+config.preparation_ticks
            pairs += [(a, b) for b, _ in slots if b >= ready]
    later_slots = [(a, b) for a, b in slots if a > context.tick]
    later_pairs = [(a, b) for a, b in pairs if a > context.tick]
    h = 2 if pairs else int(bool(slots))
    h_skip = 2 if later_pairs else int(bool(later_slots))
    classification = ('physically_unreachable' if h == 0 else
                      'retry_reserve_available' if h == 2 else
                      'isolated_success_only' if len(slots) == 1 else
                      'multiple_success_slots_without_retry_reserve')
    return {'remaining_attempt_budget': max(0, remaining),
            'final_allowed_attempt': remaining == 1,
            'nominal_slots': [a for a, _ in slots], 'nominal_slot_count': len(slots),
            'legal_one_failure_pairs': pairs,
            'H_now': h, 'H_skip': h_skip, 'classification': classification,
            'last_nominal_success': h > 0 and h_skip == 0,
            'last_retry_preserving_start': h == 2 and h_skip < 2,
            'current_success_delivery_tick': config.optimistic_delivery(context.end_tick)}


def select(context, config, rule, debts, history):
    if rule not in RULES:
        raise ValueError('unregistered retry-reserve rule')
    scores, rows = [], []
    for i, p in enumerate(context.candidates):
        profile = reserve_profile(p, context, config)
        if not profile['H_now'] or context.tick not in profile['nominal_slots']:
            raise ValueError('shared-kernel candidate must be currently feasible')
        tier = 0 if profile['last_nominal_success'] else 1 if profile['last_retry_preserving_start'] else 2
        score = (Fraction(debts.get(p.flow_id, 0)) if rule == 'P3R' else
                 history.score(p.flow_id, 'ewma') if rule == 'HR_EWMA' else
                 history.score(p.flow_id, 'cumulative') if rule == 'HR_cumulative' else Fraction(0))
        cost = (tier, -score, p.deadline_tick, p.packet_id)
        scores.append((cost, i+1))
        rows.append({'packet_id': p.packet_id, 'flow_id': p.flow_id, 'tier': tier,
                     'history_score': str(score), 'cost': tuple(map(str, cost)), **profile})
    action = min(scores)[1] if scores else 0
    return action, {'tick': context.tick, 'rule': rule, 'action': action, 'candidates': rows}
