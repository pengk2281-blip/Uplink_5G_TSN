"""Enumerate every integer arrival phase; no stochastic or policy input."""
from .stage7_bounds import independent_path


def phase_envelope(config):
    result = {}
    for attempts in (1, 2):
        values = [independent_path(config, tick, attempts)['delay']
                  for tick in range(config.calendar_period_ticks)]
        result[str(attempts)] = {'min_delay_ticks': min(values), 'max_candidate_delay_ticks': max(values),
            'reachable_phase_ticks': sum(v <= config.deadline_ticks for v in values),
            'phase_count': len(values),
            'all_arrival_phases_deadline_feasible': all(v <= config.deadline_ticks for v in values)}
    return {'phase0_first': independent_path(config), 'phase0_retry': independent_path(config, attempts=2),
            'integer_phase_envelopes': result,
            'scope': 'No contention, fixed public CQF phase zero and no injection offset. Candidate paths after deadline are NOT admitted by actual schedulers.',
            'critical_finding': '0.625/1 ms describes phase-zero traffic; it is not a universal delay or arbitrary-phase deadline guarantee.'}
