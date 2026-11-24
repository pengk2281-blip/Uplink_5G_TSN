"""Six finite joint-budget worksheets, not a simulator or parameter search.

Inputs/selection rules are declared in G2_RECLOSURE_ASSUMPTIONS_V2.md. Run from
the repository root with python -m r20_6g_tsn.verification.evaluate_g2_candidates.
Candidate profiles are hypothetical alternatives and never grant a gate.
"""
import copy
import json
from pathlib import Path

from .stage3_independent import compute, encode

WORKSPACE = Path(__file__).resolve().parents[1]


def main():
    output = WORKSPACE / 'artifacts/reclosure_v2/candidates'
    output.mkdir(parents=True, exist_ok=True)
    baseline = json.loads((WORKSPACE / 'configs/study_profile.json').read_text(encoding='utf-8'))
    cases = [
        ('A_no_retry', 1, [(6592, 8784), (21952, 24144)], 'GGGGGGUUGDDGGG', 9, 1, 0,
         'Keep old calendar, no deadline retry; minimal capacity and thin CQF margin.'),
        ('B0_uniform_shift', 1, [(7688, 9880), (23048, 25240)], 'GGGGGGGUUGDDGG', 12, 2, .25,
         'Uniform symbol7 shift fails the retry deadline.'),
        ('B1_asymmetric_minimum', 1, [(7688, 9880), (20856, 23048)], 'GGGGGGGUUGDDGGGGGGGUUGDDGGGG', 9, 2, 0,
         'Timing feasible but only2bit capacity spare; below selected headroom policy.'),
        ('B2_asymmetric_headroom', 1, [(7688, 9880), (20856, 23048)], 'GGGGGGGUUGDDGGGGGGGUUGDDGGGG', 12, 2, .25,
         'Selected: earliest legal per-attempt windows, minimum PRBs meeting declared headroom.'),
        ('C1_relaxed_1p5', 1.5, [(6592, 8784), (21952, 24144)], 'GGGGGGUUGDDGGG', 12, 2, .25,
         'Timing-only counterfactual;1.5ms lacks registered business-class support.'),
        ('C2_other_class_2', 2, [(6592, 8784), (21952, 24144)], 'GGGGGGUUGDDGGG', 12, 2, .25,
         '2ms has a different inherited application-class source, but changes core1ms flow.')]
    results = []
    for name, deadline, windows, directions, prbs, attempts, headroom, reason in cases:
        profile = copy.deepcopy(baseline)
        records = profile['parameters']
        values = dict(baseline_deadline_ms=deadline, tdd_symbol_directions=directions,
            available_rb_budget=prbs, max_attempts=attempts, radio_capacity_headroom_fraction=headroom,
            calendar_spacing_model='uniform' if windows[1][0] - windows[0][0] == 15360 else 'explicit_nonuniform',
            ul_resource_calendar=[dict(start_ms=a / 30720, end_ms=b / 30720,
                                      rb_indices=list(range(prbs)), symbols=2) for a, b in windows])
        for key, value in values.items():
            records[key]['value'] = value
            if value != baseline['parameters'][key]['value']:
                records[key]['assumption_reason'] = reason + ' Candidate alternative only: ' + key
        if deadline == 1.5:
            records['baseline_deadline_ms'].update(evidence_type='research_assumption',
                source_id='STUDY_G2_RECLOSURE_2', version='2.0',
                clause='Unselected1.5ms counterfactual; no inherited business support')
        elif deadline == 2:
            records['baseline_deadline_ms']['clause'] = 'Original Table III: different2ms application class'
        profile.update(candidate_id=name, candidate_scope='Finite comparison only; not active or gate evidence')
        path = output / (name + '.json')
        path.write_text(json.dumps(profile, ensure_ascii=False, indent=2) + '\n', encoding='utf-8', newline='\n')
        result = compute(path)
        supported = deadline in records['application_deadlines_ms']['value']
        results.append(dict(candidate=name, deadline_ms=deadline, UL_ticks=windows, PRBs=prbs,
            attempt_limit=attempts, headroom_criterion=headroom,
            first_total_ticks=result['first_success']['total_ms'] * 30720,
            retry_candidate_total_ticks=result['one_retry']['total_ms'] * 30720,
            retry_within_candidate_time_limit=result['one_retry']['on_time'],
            retry_permitted=attempts > 1 and result['one_retry']['on_time'] and supported,
            business_class_supported=supported, current_business_deadline_preserved=deadline == 1,
            payload_budget_bits=result['radio']['payload_budget_bits'], spare_bits=result['radio']['spare_bits_for_one_packet'],
            CQF_retry_entry_margin_ticks=result['CQF_capacity']['strict_entry_margin_ticks'],
            independent_checks_passed=result['independent_calculations_passed'],
            failed_checks=[check['name'] for check in result['checks'] if not check['passed']],
            selected=name == 'B2_asymmetric_headroom', reason=reason))
    (output.parent / 'candidate_comparison.json').write_text(
        json.dumps(encode(results), ensure_ascii=False, indent=2) + '\n', encoding='utf-8', newline='\n')
    print(json.dumps([dict(candidate=r['candidate'], first_us=float(r['first_total_ticks'] * 1000 / 30720),
                           retry_us=float(r['retry_candidate_total_ticks'] * 1000 / 30720), selected=r['selected'])
                      for r in results], indent=2))


if __name__ == '__main__':
    main()
