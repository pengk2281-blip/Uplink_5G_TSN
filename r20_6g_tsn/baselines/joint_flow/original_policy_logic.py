"""Joint Flow Eq.(12)-(13), Algorithm 3: gateway admission, not UL priority."""


def aos_gate_allows(*, age_ticks, hop_count, cycle_ticks, deadline_duration_ticks):
    if any(type(x) is not int or x < 0 for x in (age_ticks, hop_count, cycle_ticks, deadline_duration_ticks)):
        raise ValueError('nonnegative integer ticks/hops required')
    if min(hop_count, cycle_ticks, deadline_duration_ticks) <= 0:
        raise ValueError('positive route length, cycle and deadline required')
    return age_ticks + hop_count * cycle_ticks <= deadline_duration_ticks
