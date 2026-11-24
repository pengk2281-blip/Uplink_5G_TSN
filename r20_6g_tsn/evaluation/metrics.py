"""Keep all generated packets in the denominator, including failed/tail packets."""
from collections import Counter
from fractions import Fraction
from ..model.timebase import integer_tick


def meets_deadline(delivery_tick, deadline_tick):
    integer_tick(deadline_tick)
    if delivery_tick is None:
        return False
    integer_tick(delivery_tick)
    return delivery_tick <= deadline_tick


def summarize(packets, *, finalized, elapsed_ticks, reservations=(), ticks_per_ms=30720):
    integer_tick(elapsed_ticks)
    packets = tuple(packets)
    delivered = [p for p in packets if p.delivered]
    on_time = sum(meets_deadline(p.delivery_tick, p.deadline_tick) for p in packets)
    bits = sum(8 * p.spec.payload_bytes for p in delivered)
    throughput = Fraction(bits * ticks_per_ms * 1000, elapsed_ticks) if elapsed_ticks else None
    return {
        'generated': len(packets), 'delivered': len(delivered), 'on_time': on_time,
        'late_delivered': len(delivered) - on_time,
        'undelivered': len(packets) - len(delivered),
        'not_on_time': len(packets) - on_time,
        'deadline_missed': sum(p.deadline_missed for p in packets),
        'pending': sum(p.current_state.value not in ('delivered', 'undelivered') for p in packets),
        'denominator_packet_ids': sorted(p.packet_id for p in packets),
        'on_time_fraction': [on_time, len(packets)],
        'delivery_delays_ticks': {p.packet_id: p.delivery_tick - p.generation_tick for p in delivered},
        'gateway_delays_ticks': {p.packet_id: p.delivery_tick - p.cqf_enqueue_tick for p in delivered},
        'failure_reasons': dict(Counter(p.failure_reason for p in packets if p.failure_reason)),
        'radio_attempts': sum(p.attempt_count for p in packets),
        'resource_prb_symbols': sum(len(r.opportunity.rb_indices) * r.opportunity.symbols for r in reservations),
        'delivered_payload_bits': bits,
        'payload_throughput_bps': ({'numerator': throughput.numerator, 'denominator': throughput.denominator,
                                    'unit': 'bit/s'} if throughput is not None else None),
        'elapsed_ticks': elapsed_ticks, 'finalized': finalized,
    }
