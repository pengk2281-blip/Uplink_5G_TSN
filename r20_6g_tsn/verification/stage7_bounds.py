"""Independent integer arithmetic bounds; never ask simulator helpers for answers."""
from fractions import Fraction
import math


def next_boundary(entry, cycle, phase):
    return phase+((entry-phase)//cycle+1)*cycle


def independent_path(config, generation=0, attempts=1):
    if type(attempts) is not int or not 1 <= attempts <= config.max_attempts:
        raise ValueError('attempt count outside frozen limit')
    ready = generation+config.preparation_ticks
    timeline = []
    # No contention, no offset, success exactly on the requested attempt.
    for _ in range(attempts):
        period = ready//config.calendar_period_ticks
        options = [(period*config.calendar_period_ticks+w.start_tick,
                    period*config.calendar_period_ticks+w.end_tick) for w in config.windows]
        options += [((period+1)*config.calendar_period_ticks+w.start_tick,
                     (period+1)*config.calendar_period_ticks+w.end_tick) for w in config.windows]
        start, end = min((a,b) for a,b in options if a >= ready)
        decoded = end+config.decode_ticks
        feedback = decoded+config.feedback_ticks
        timeline.append(dict(ready=ready, start=start, end=end, decode=decoded, feedback=feedback))
        ready = feedback+config.preparation_ticks
    entry = timeline[-1]['decode']+config.forwarding_ticks
    boundary = next_boundary(entry, config.cqf_cycle_ticks, config.cqf_phase_ticks)
    delivered = boundary+config.cqf_cycle_ticks
    return {'attempts': timeline, 'entry': entry, 'service': boundary, 'delivery': delivered,
            'delay': delivered-generation, 'entry_margin': boundary-entry,
            'deadline_margin': generation+config.deadline_ticks-delivered}


def rate_bounds(c):
    second = c.ticks_per_ms*1000
    radio = Fraction(len(c.windows)*second, c.calendar_period_ticks)
    cqf = Fraction(c.cqf_gate_packets*second, c.cqf_cycle_ticks)
    usable = Fraction(sum(w.budget_bits >= (c.payload_bytes+c.radio_overhead_bytes)*8 for w in c.windows)*second, c.calendar_period_ticks)
    p = c.tb_failure_probability
    average_attempts = 1+p  # truncated iid, both attempts allowed; not deadline guarantee
    return {'radio_attempts_per_second': float(radio), 'radio_payload_attempts_per_second': float(usable),
        'cqf_packets_per_second': float(cqf),
        'iid_average_attempts': float(average_attempts),
        'iid_offered_packets_attempt_budget_per_second': float(radio/average_attempts),
        'worst_two_attempt_packets_per_second': float(radio/2),
        'wire_packets_per_cycle': c.cqf_cycle_bits//((c.payload_bytes+c.wire_overhead_bytes)*8),
        'single_buffer_packets': c.cqf_buffer_packets,
        'scope': 'Rate/attempt budget only; calendar, deadline, offset and CQF burst constraints also apply.'}


def reward_audit(report):
    on_time_events = [e for e in report['events'] if e['event'] == 'packet_delivered'
        and e['tick'] <= report['packets'][e['packet_id']]['spec']['generation_tick']
                           + report['packets'][e['packet_id']]['spec']['deadline_duration_ticks']]
    event_ticks = [e['tick'] for e in on_time_events]
    steps = report['rl_steps']
    # At a paused UL, all earlier same-tick priorities have already completed.
    initial_tick = steps[0]['tick'] if steps else report['metrics']['elapsed_ticks']
    initial = sum(t <= initial_tick for t in event_ticks)
    expected = [sum(s['tick'] < t <= s['next_tick'] for t in event_ticks) for s in steps]
    return {'passed': (report['initial_reward'] == initial
        and [s['reward'] for s in steps] == expected
        and len({e['packet_id'] for e in on_time_events}) == len(on_time_events)
        and report['rl_reward_sum'] == len(on_time_events) == report['metrics']['on_time']),
        'initial_expected': initial, 'window_rewards_expected': expected,
        'total_on_time_delivery_events': len(on_time_events),
        'late_deliveries_excluded': report['metrics']['late_delivered']}


def audit_report(report, scenario, c):
    packets = report['packets']; m = report['metrics']; events = report['events']
    specs = {p.packet_id: p for p in scenario.packets}
    transmissions = [e for e in events if e['event'] == 'transmission_start']
    starts = {e['detail']['opportunity_id'] for e in transmissions}
    max_end = m['elapsed_ticks']
    legal_ops = {f'{n}:{w.opportunity_id}': (n*c.calendar_period_ticks+w.start_tick,
                 n*c.calendar_period_ticks+w.end_tick, w.budget_bits)
                 for n in range(max_end//c.calendar_period_ticks+1) for w in c.windows}
    packet_checks = []
    service_ticks = []
    attempts = []
    for pid, p in packets.items():
        spec = specs[pid]; previous = None
        for a in p['attempts']:
            op = legal_ops[a['opportunity_id']]
            packet_checks.append(a['tx_start_tick'] == op[0] and a['tx_end_tick'] == op[1]
                and (spec.payload_bytes+c.radio_overhead_bytes)*8 <= op[2]
                and a['decode_tick'] == a['tx_end_tick']+c.decode_ticks
                and a['feedback_tick'] == a['decode_tick']+c.feedback_ticks)
            earliest = spec.generation_tick+c.preparation_ticks if previous is None else previous['feedback_tick']+c.preparation_ticks
            packet_checks.append(a['tx_start_tick'] >= earliest)
            previous = a
            attempts.append(a)
        packet_checks.append(len(p['attempts']) <= c.max_attempts)
        if p['delivered']:
            entry = p['cqf_enqueue_tick']
            boundary = next_boundary(entry, c.cqf_cycle_ticks, c.cqf_phase_ticks)
            packet_checks.append(p['cqf_service_tick'] == boundary
                and p['delivery_tick'] == boundary+c.cqf_cycle_ticks
                and p['on_time'] == (p['delivery_tick'] <= spec.generation_tick+spec.deadline_duration_ticks))
            service_ticks.append(boundary)
            if pid not in dict(scenario.gateway_entries):
                packet_checks.append(entry >= p['attempts'][-1]['decode_tick']+c.forwarding_ticks)
                bound = independent_path(c, spec.generation_tick, len(p['attempts']))
                packet_checks.append(p['delivery_tick'] >= bound['delivery'])
    checks = {'integer_events': all(type(e['tick']) is int for e in events),
        'complete_generated_denominator': set(packets) == set(specs)
            and m['generated'] == len(specs) and m['on_time_fraction'] == [m['on_time'],len(specs)],
        'complete_drain': m['pending'] == 0 and m['finalized'],
        'packet_timing_capacity_deadline': all(packet_checks),
        'one_TB_per_resource': len(starts) == len(transmissions) == m['radio_attempts'],
        'attempts_within_calendar_bound': len(transmissions) <= len(legal_ops),
        'one_packet_per_CQF_gate': len(service_ticks) == len(set(service_ticks)),
        'buffer_bound': report['peak_cqf_buffer_packets'] <= c.cqf_buffer_packets,
        'no_invalid_gateway_action': m['invalid_gateway_actions'] == 0,
        'accounting': m['on_time']+m['not_on_time'] == m['generated']
            and m['delivered']+m['undelivered'] == m['generated'],
        'one_packet_per_decision': all(len(d['decision']['packet_ids']) <= 1 for d in report['decisions'])}
    if 'rl_steps' in report:
        checks['reward_exact_event_windows'] = reward_audit(report)['passed']
        checks['masked_actions'] = not report['invalid_rl_actions'] and all(s['mask'][s['action']] for s in report['rl_steps'])
    delays = sorted(m['delivery_delays_ticks'].values())
    mean = sum(delays)/len(delays) if delays else None
    # Descriptive Wilson interval only: not a certified CI under serial dependence.
    n = m['generated']; proportion = m['on_time']/n if n else 0
    z = 1.96; denom = 1+z*z/n if n else 1
    center = (proportion+z*z/(2*n))/denom if n else 0
    radius = z*math.sqrt(proportion*(1-proportion)/n+z*z/(4*n*n))/denom if n else 0
    return {'passed': all(checks.values()), 'checks': checks, 'bounds': rate_bounds(c),
        'statistics': {'mean_successful_delay_ticks': mean,
            'p95_successful_delay_ticks': delays[math.ceil(.95*len(delays))-1] if delays else None,
            'max_successful_delay_ticks': max(delays) if delays else None,
            'retransmissions': sum(max(0,len(p['attempts'])-1) for p in packets.values()),
            'resource_opportunities_used': len(starts),
            'nominal_iid_Wilson95_on_time': [max(0,center-radius), min(1,center+radius)],
            'interval_limitation': 'Not valid as a certified dependence-aware confidence interval or 1-1e-5 reliability claim.'}}
