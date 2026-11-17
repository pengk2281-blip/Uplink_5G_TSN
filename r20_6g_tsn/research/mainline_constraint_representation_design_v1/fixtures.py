"""Fixed algebra-only examples; no network, checkpoint, trajectories or solver."""
from copy import deepcopy
from fractions import Fraction


def binding():
    return dict(cell='SYNTHETIC_ONLY', baseline='a'*64, inputs='b'*64, proxy_source='c'*64,
                states=7680, parameters=2305)


def state(index, regrets, critical=True):
    legal = list(range(len(regrets)))
    r = list(map(Fraction, regrets))
    return dict(global_index=index, config='synthetic', record_index=index, active_index=index,
                input_hash=f'{index:064x}', critical=critical, expected_exists=critical,
                high_exists=critical and min(r) <= Fraction(1, 20) < max(r),
                legal_actions=legal, regrets={str(j): str(v) for j, v in enumerate(r)},
                witness_actions=[dict(q=0, j=j) for j in legal if r[j] > r[0]])


def states():
    return [state(0, ['0', '1/10']), state(1, ['0', '1/20']),
            state(2, ['0', '1/10'], False), state(3, ['0', '1/10', '1/10']),
            state(4, ['0', '1'])]


def certificate(correction=False):
    counts = dict(greedy_regression=0, corrected=int(correction), mask_errors=0, H_errors=0, last_errors=0,
                  retry_errors=0, expected_increase=0, high_increase=0, unresolved=0,
                  binary_expected_increase=0, binary_high_increase=0, margin_declines=7)
    return dict(status='SAFE_CORRECTION' if correction else 'SAFE_PROGRESS', states=7680, counts=counts,
                norm_safe=True, objectives_safe=True, finite_teacher_only=True, closed_loop_SLA=False,
                entry_errors=1, entry_binary_expected_before='1/10', entry_binary_expected_after='1/20',
                entry_greedy_regret_before='1/10', entry_greedy_regret_after='0' if correction else '1/10',
                entry_ideal_expected={'80': [['0.10', '0.11'], ['0.04', '0.05']],
                                      '160': [['0.10', '0.11'], ['0.04', '0.05']]})


def bad_certificates():
    result = []
    for key in ('greedy_regression', 'mask_errors', 'H_errors', 'last_errors', 'retry_errors', 'expected_increase',
                'high_increase', 'unresolved', 'binary_expected_increase', 'binary_high_increase'):
        c = certificate(); c['counts'][key] = 1; result.append((key, c))
    for key, value in [('states', 7679), ('norm_safe', False), ('objectives_safe', False),
                       ('closed_loop_SLA', True), ('finite_teacher_only', False), ('entry_errors', 0),
                       ('entry_binary_expected_after', '1/10'), ('entry_greedy_regret_after', '1/5')]:
        c = certificate(); c[key] = value; result.append((key, c))
    c = certificate(); c['entry_ideal_expected'] = deepcopy(c['entry_ideal_expected'])
    c['entry_ideal_expected']['80'][1] = ['0.10', '0.11']
    c['entry_ideal_expected']['160'][1] = ['0.10', '0.11']; result.append(('no_ideal_progress', c))
    c = certificate(); del c['counts']['H_errors']; result.append(('missing_H_field', c))
    c = certificate(); c['counts']['corrected'] = 1; c['entry_greedy_regret_after'] = '0'
    result.append(('status_contradiction', c))
    c = certificate(); c['entry_ideal_expected']['160'][0] = ['Infinity', 'Infinity']
    result.append(('nonfinite_certificate', c))
    return result
