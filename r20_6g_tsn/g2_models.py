"""Pure G2 accounting models. Inputs are explicit study choices, not 6G defaults.

The radio calculation is an explicit RE-budget abstraction, not an NR TBS
algorithm. One grant carries one transport block; all packets in it share its
decode outcome. No simulator state or random draws live here.
"""
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation, ROUND_FLOOR


def _d(value):
    if isinstance(value, bool):
        raise ValueError('boolean is not a numeric input')
    try:
        result = Decimal(str(value))
    except (InvalidOperation, TypeError, ValueError) as exc:
        raise ValueError('expected a numeric input') from exc
    if not result.is_finite():
        raise ValueError('numeric input must be finite')
    return result


@dataclass(frozen=True)
class RadioCapacity:
    resource_elements: int
    data_resource_elements: int
    coded_bits: int
    information_bits: int
    payload_budget_bits: int
    packets: int


def radio_capacity(*, rbs, symbols, subcarriers_per_rb, modulation_order,
                   target_code_rate, overhead_re_per_rb, tb_crc_bits,
                   l2_overhead_bytes, packet_size_bytes):
    """RB x symbols -> RE -> coded bits -> information -> packet payload.

    Code rate accounts for coding redundancy. RE overhead accounts for control
    and reference symbols; these must not be counted a second time in code rate.
    The floor is a study bound, not the 38.214 TBS rounding/segmentation rule.
    """
    integers = (rbs, symbols, subcarriers_per_rb, modulation_order,
                overhead_re_per_rb, tb_crc_bits, l2_overhead_bytes,
                packet_size_bytes)
    if any(type(v) is not int for v in integers):
        raise ValueError('resource and byte counts must be integers')
    if any(v <= 0 for v in (rbs, symbols, subcarriers_per_rb,
                             modulation_order, packet_size_bytes)):
        raise ValueError('resources, modulation and payload must be positive')
    if any(v < 0 for v in (overhead_re_per_rb, tb_crc_bits, l2_overhead_bytes)):
        raise ValueError('overheads must be nonnegative')
    rate = _d(target_code_rate)
    if not 0 < rate <= 1:
        raise ValueError('target code rate must be in (0, 1]')
    re_per_rb = symbols * subcarriers_per_rb
    if overhead_re_per_rb >= re_per_rb:
        raise ValueError('overhead exhausts resource elements')
    total_re = rbs * re_per_rb
    data_re = rbs * (re_per_rb - overhead_re_per_rb)
    coded = data_re * modulation_order
    info = int((Decimal(coded) * rate).to_integral_value(rounding=ROUND_FLOOR))
    budget = max(0, info - tb_crc_bits)
    packets = budget // (8 * (packet_size_bytes + l2_overhead_bytes))
    return RadioCapacity(total_re, data_re, coded, info, budget, packets)


def failure_probability(*, tb_per, previous_failure=None, after_failure_per=None):
    """Return TB error probability for an iid or conditional retry branch."""
    p = _d(tb_per)
    if not 0 <= p <= 1:
        raise ValueError('TB PER must be in [0, 1]')
    if after_failure_per is None:
        return p
    q = _d(after_failure_per)
    if not 0 <= q <= 1:
        raise ValueError('conditional retry PER must be in [0, 1]')
    if previous_failure is None or type(previous_failure) is not bool:
        raise ValueError('conditional model requires previous failure state')
    return q if previous_failure else p


def retry_opportunity(*, tx_end_ms, decode_delay_ms, feedback_delay_ms,
                      opportunities, attempt_number, max_attempts, deadline_ms,
                      post_radio_min_ms=0, cqf_path=None, ue_preparation_ms=0):
    """First legal next grant, or None. Attempt 1 is the completed transmission."""
    if type(attempt_number) is not int or type(max_attempts) is not int or not 1 <= attempt_number <= max_attempts:
        raise ValueError('invalid attempt count')
    values = [_d(v) for v in (tx_end_ms, decode_delay_ms, feedback_delay_ms,
                              deadline_ms, post_radio_min_ms, ue_preparation_ms)]
    tx_end, decode, feedback, deadline, post_radio, preparation = values
    if min(values) < 0:
        raise ValueError('times must be nonnegative')
    if attempt_number == max_attempts:
        return None
    ready = tx_end + decode + feedback + preparation
    checked = []
    for start, end in opportunities:
        start, end = _d(start), _d(end)
        if start < 0 or end <= start:
            raise ValueError('invalid opportunity')
        checked.append((start, end))
    for start, end in sorted(checked):
        if cqf_path is None:
            completion = end + decode + post_radio
        else:
            completion = cqf_earliest_completion(
                entry_ms=end + decode + post_radio, **cqf_path)
        if start >= ready and completion <= deadline:
            return (start, end)
    return None


def cqf_capacity(*, link_rate_mbps, cycle_ms, packet_size_bytes,
                 l2_overhead_bytes, buffer_packets, gate_limit_packets):
    """Cycle link budget and queue/gate bounds; radio arrivals are separate."""
    rate, cycle = _d(link_rate_mbps), _d(cycle_ms)
    if rate <= 0 or cycle <= 0:
        raise ValueError('link rate and cycle must be positive')
    if any(type(v) is not int for v in (packet_size_bytes, l2_overhead_bytes,
                                        buffer_packets, gate_limit_packets)):
        raise ValueError('packet and queue counts must be integers')
    if packet_size_bytes <= 0 or min(l2_overhead_bytes, buffer_packets, gate_limit_packets) < 0:
        raise ValueError('invalid packet or queue counts')
    link_bits = int((rate * 1000 * cycle).to_integral_value(rounding=ROUND_FLOOR))
    link_packets = link_bits // (8 * (packet_size_bytes + l2_overhead_bytes))
    return min(link_packets, buffer_packets, gate_limit_packets)


def cqf_earliest_completion(*, entry_ms, cycle_ms, phase_ms, hops,
                            interhop_delay_ms):
    """No-congestion lower bound under EVENT_CONTRACT's strict-next-cycle rule."""
    entry, cycle, phase, delay = map(_d, (entry_ms, cycle_ms, phase_ms,
                                           interhop_delay_ms))
    if type(hops) is not int or hops <= 0 or entry < 0 or cycle <= 0 or not 0 <= phase < cycle or delay < 0:
        raise ValueError('invalid CQF path or time')
    current = entry
    for hop in range(hops):
        k = ((current - phase) / cycle).to_integral_value(rounding=ROUND_FLOOR) + 1
        boundary = phase + k * cycle
        current = boundary + cycle
        if hop + 1 < hops:
            current += delay
    return current


def cqf_cycle_service(*, radio_arrivals, queued_packets, link_rate_mbps,
                      cycle_ms, packet_size_bytes, l2_overhead_bytes,
                      buffer_packets, gate_limit_packets):
    """Admission and service bounds for one cycle with its explicit arrivals."""
    if any(type(v) is not int or v < 0 for v in (radio_arrivals, queued_packets)):
        raise ValueError('arrivals and queue count must be nonnegative integers')
    if queued_packets > buffer_packets:
        raise ValueError('existing queue exceeds buffer')
    admitted = min(radio_arrivals, buffer_packets - queued_packets)
    service = min(queued_packets + admitted,
                  cqf_capacity(link_rate_mbps=link_rate_mbps, cycle_ms=cycle_ms,
                               packet_size_bytes=packet_size_bytes,
                               l2_overhead_bytes=l2_overhead_bytes,
                               buffer_packets=buffer_packets,
                               gate_limit_packets=gate_limit_packets))
    return {'admitted': admitted, 'dropped': radio_arrivals - admitted,
            'served': service, 'remaining': queued_packets + admitted - service}
