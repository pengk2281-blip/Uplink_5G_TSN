"""Read-only audit of original AoS predicate at an actual gateway event.

Does not alter the shared CQF service or grant this information to UL policies.
Hop-only predicted latency is retained rather than replacing Eq.(12) silently.
"""
from .original_policy_logic import aos_gate_allows


def audit_gateway(*, generation_tick, enqueue_tick, deadline_tick, cycle_ticks, delivery_tick):
    admitted = aos_gate_allows(age_ticks=enqueue_tick-generation_tick, hop_count=1,
                              cycle_ticks=cycle_ticks, deadline_duration_ticks=deadline_tick-generation_tick)
    return {'paper_predicate_allows': admitted,
            'paper_optimistic_delivery_tick': enqueue_tick + cycle_ticks,
            'actual_delivery_tick': delivery_tick,
            'actual_on_time': delivery_tick is not None and delivery_tick <= deadline_tick,
            'scope': 'diagnostic gateway component only; not an active UL scheduler'}
