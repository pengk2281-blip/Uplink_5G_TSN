"""Independent exact arithmetic for Stage 8C-1 drafts, not a scheduler.

No simulator, checkpoint, training runtime or random outcome trace is read.
Illustrations do not establish novelty, optimality or empirical improvement.
"""
from fractions import Fraction as F
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'artifacts' / 'stage8c_novelty'


def history(bits, epsilon=F(1, 10)):
    z, ewma, run, over = F(0), F(0), 0, 0
    for m in bits:
        z = max(F(0), z + m - epsilon)
        ewma = (ewma + m) / 2
        run = run + 1 if m else 0
        over += int(run > 1)
    return dict(Z=str(z), cumulative=str(F(sum(bits), len(bits))),
                EWMA=str(ewma), trailing_misses=run, overrun_count_K1=over)


def main():
    cases = []
    checks = []

    def check(name, condition):
        checks.append(dict(name=name, passed=bool(condition)))
        if not condition:
            raise AssertionError(name)

    # Independently transcribed frozen inputs, integer ticks throughout.
    starts, duration, decode, feedback, prep, forwarding = [7688, 20856], 2192, 1096, 2192, 7124, 1536
    cycle, deadline = 3840, 30720

    def cqf_delivery(enqueue):
        return (enqueue // cycle + 2) * cycle

    entries = [s + duration + decode + forwarding for s in starts]
    deliveries = [cqf_delivery(e) for e in entries]
    ready_retry = starts[0] + duration + decode + feedback + prep
    check('first delivery 19200 ticks', deliveries[0] == 19200)
    check('retry ready before second slot', ready_retry == 20292 and ready_retry <= starts[1])
    check('retry delivery equals deadline', deliveries[1] == deadline)
    check('CQF boundary jump', cqf_delivery(26880) == 34560)
    check('strict CQF last admissible tick', cqf_delivery(26879) == deadline)
    cases.append(dict(id='C01_integer_timing', entries=entries, deliveries=deliveries,
        retry_ready_tick=ready_retry, boundary_tick=26880,
        distance_to_boundary_ticks=1200, maximum_admissible_extra_ticks=1199,
        scope='Frozen isolated path, no congestion; not a joint scheduling certificate.'))

    p = F(1, 10)
    expected_first = p - F(1, 10)
    expected_retry = p*p - F(1, 10)
    check('single attempt has no expected repayment slack', expected_first == 0)
    check('two isolated attempts net constraint surplus .09', expected_retry == -F(9, 100))
    cases.append(dict(id='C02_expected_debt_slack', p=str(p), epsilon='1/10',
        one_attempt_g=str(expected_first), two_attempt_g=str(expected_retry),
        scope='Linear expected g, not expected reflected Z change or a guaranteed repayment.'))

    # Two known packets, two legal one-PDU windows, deadline tick 30720.
    # Both independently have H_now=2; allocation cannot promise two retries.
    individual_success = 1-p*p
    total_upper = 2*(1-p)
    # Causal policy: send A first; after received success send B, after failure retry A.
    success_a = 1-p*p
    success_b = (1-p)*(1-p)
    check('two individual .99 promises exceed joint capacity', 2*individual_success > total_upper)
    check('causal retry-first endpoint exhausts joint expected bound', success_a+success_b == total_upper)
    cases.append(dict(id='C03_joint_opportunity_counterexample', each_H_now=2, each_H_skip=1,
        sum_individual_success=str(2*individual_success), joint_expected_upper=str(total_upper),
        causal_priority_A_success=str(success_a), causal_priority_B_success=str(success_b),
        distinct_first_attempt_success=['9/10', '9/10'],
        scope='Finite stochastic branch calculation, same frozen timing; policies observe only first feedback.'))

    a, b = [1,0,1,0,0,0,0,0,0,1], [1,0,0,0,0,0,0,0,1,1]
    ha, hb = history(a), history(b)
    check('same ordinary debt, different run state', ha['Z'] == hb['Z'] == '2' and ha['trailing_misses'] != hb['trailing_misses'])
    check('same cumulative ratio, different burst constraint', ha['cumulative'] == hb['cumulative'] == '3/10' and ha['overrun_count_K1'] == 0 and hb['overrun_count_K1'] == 1)
    check('EWMA is not universally information blind', ha['EWMA'] != hb['EWMA'])
    cases.append(dict(id='C04_history_noninjectivity', history_A=a, history_B=b, state_A=ha, state_B=hb,
        scope='K=1 illustration only, not an industrial parameter; no claim EWMA can never encode run history.'))

    # Identical full history/statistics but different application tolerance contracts.
    check('different class contracts can demand different protection', int(hb['trailing_misses'] > 1) != int(hb['trailing_misses'] > 3))
    cases.append(dict(id='C05_class_contract', same_history=b, same_state=hb,
        K1_failure=True, K3_failure=False,
        scope='Requires externally justified application contract; timing of arrivals alone does not define criticality.'))

    # An average burst-overrun queue can drain after a real hard violation.
    eta, y, peak = F(1, 10), F(0), F(0)
    events = [1] + [0]*19
    for event in events:
        y = max(F(0), y+event-eta)
        peak = max(peak, y)
    check('average burst queue does not prohibit a hard burst', y == 0 and sum(events) == 1 and F(sum(events), len(events)) <= eta)
    cases.append(dict(id='C06_average_vs_hard', overrun_events=events, eta=str(eta),
        final_queue=str(y), peak_queue=str(peak),
        scope='Stability/frequency control never implies zero burst violations.'))

    check('raw debt cannot be erased because flow presently unserviceable', max(F(0), F(2)+1-F(1,10)) == F(29,10))
    cases.append(dict(id='C07_infeasible_debt', old_Z='2', current_unavoidable_miss=1,
        new_Z='29/10', repayability_now='0',
        scope='Zero present service pressure cannot justify deleting the miss or the raw debt.'))

    check('recounting an unobserved risk multiplies a fictitious arrival', 5*F(1,10) != F(1,10))
    cases.append(dict(id='C08_prediction_double_count', one_packet_risk='1/10',
        five_repeated_estimates_total='1/2', real_miss_before_deadline=None,
        scope='Forecast is not a new actual violation at every decision; label once after outcome.'))

    # Fixed deterministic CQF rule: last possible entry = preceding boundary - 1.
    last_entry, latest_radio = 26879, 26879-forwarding
    check('RAN cut is a coupled phase budget, not root-cause attribution', latest_radio == 25343 and entries[1]-forwarding <= latest_radio)
    check('future truth not needed for a strict cutoff', cqf_delivery(last_entry) <= deadline and cqf_delivery(last_entry+1) > deadline)
    cases.append(dict(id='C09_cross_domain_cut', deadline_tick=deadline,
        last_entry_tick=last_entry, latest_radio_tick=latest_radio,
        scope='No-congestion nominal budget. Hidden downstream traffic prevents causal TSN outcome identification under existing G1.'))

    # Even reserved retry leaves a strictly positive radio-loss probability.
    irreducible_run = (p*p)**3
    check('finite iid retry cannot give absolute no-consecutive-miss guarantee', irreducible_run > 0)
    cases.append(dict(id='C10_hard_burst_impossibility', best_isolated_packet_miss='1/100',
        three_consecutive_all_attempt_failures=str(irreducible_run),
        scope='Independent TB assumption; not an estimate of actual run probability with competition.'))

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT/'mathematical_cases.json').write_text(json.dumps(dict(
        id='STAGE8C-1-MATH-v1', exact_arithmetic=True, simulator_called=False,
        training_executed=False, performance_verified=False, novelty_verified=False,
        checks=checks, cases=cases), ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    print(f'{len(cases)} mathematical cases; {len(checks)} exact checks passed; no training.')


if __name__ == '__main__':
    main()
