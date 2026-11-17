"""Pure finite-state gate reference for synthetic fixtures, not learner wiring."""
from fractions import Fraction as F
import math
from .numeric_spec import compare, greedy, binary_weight_risks, risks, Outward


def displacement_safe(before, after, original_delta):
    if not (len(before) == len(after) == len(original_delta)) or not before:
        return False
    if not all(math.isfinite(v) for vector in (before, after, original_delta) for v in vector):
        return False
    exact = lambda x: F.from_float(float(x))
    original_norm2 = sum((exact(d)**2 for d in original_delta), F(0))
    actual_norm2 = sum(((exact(a) - exact(b))**2 for b,a in zip(before,after)), F(0))
    return original_norm2 > 0 and original_norm2/F(400) <= actual_norm2 <= original_norm2


def objective_safe(old_policy, new_policy, old_value=None, new_value=None):
    values = [old_policy, new_policy]
    if (old_value is None) != (new_value is None):
        return False
    if old_value is not None:
        values.extend((old_value, new_value))
    if not all(math.isfinite(v) for v in values):
        return False
    return new_policy <= old_policy and (old_value is None or new_value <= old_value)


def witness_constraints(old, new, scores, mask, tie_keys):
    action, old_regret = greedy(old, scores, mask, tie_keys)
    best = max(F(scores[j]) for j,ok in enumerate(mask) if ok)
    safe = [j for j,ok in enumerate(mask) if ok and best - F(scores[j]) <= old_regret]
    q = min(safe, key=lambda j: (-old[j], tie_keys[j]))
    unsafe = [j for j,ok in enumerate(mask) if ok and j not in safe]
    return q, all(new[q] >= new[j] for j in unsafe)


def classify(rows, entry_errors, norm_safe, objectives_safe):
    """Each row: old/new logits and weights, G, mask, exact tie keys."""
    if not norm_safe or not objectives_safe:
        return 'UNSAFE'
    if any(i < 0 or i >= len(rows) for i in entry_errors) or len(set(entry_errors)) != len(entry_errors):
        raise ValueError('invalid fixed entry-error indices')
    if not entry_errors:
        return 'PRESERVATION_ONLY_NA'
    discrete = []
    for row in rows:
        b = greedy(row['old'], row['scores'], row['mask'], row['keys'])[1]
        a = greedy(row['new'], row['scores'], row['mask'], row['keys'])[1]
        discrete.append((b, a))
        if a > b:
            return 'UNSAFE'
        if row['critical']:
            result = compare(row['old'], row['new'], row['scores'], row['mask'])
            if any(v['status'] == 'UNRESOLVED_REJECT' for v in result.values()):
                return 'UNRESOLVED'
            if any(not v['nonincrease'] for v in result.values()):
                return 'UNSAFE'
            wb = binary_weight_risks(row['old_weights'], row['scores'], row['mask'])
            wa = binary_weight_risks(row['new_weights'], row['scores'], row['mask'])
            if any(wa[k] > wb[k] for k in wb):
                return 'UNSAFE'
    strict = False
    for precision in (80, 160):
        q = Outward(precision)
        before, after = q.rational(0), q.rational(0)
        for i in entry_errors:
            row = rows[i]
            before = q.add(before, risks(row['old'], row['scores'], row['mask'], precision)['expected'])
            after = q.add(after, risks(row['new'], row['scores'], row['mask'], precision)['expected'])
        if after.upper < before.lower:
            strict = True
            break
        if after.lower >= before.upper:
            break
    if not strict:
        return 'SAFE_NO_PROGRESS'
    nominal_before = sum((binary_weight_risks(rows[i]['old_weights'], rows[i]['scores'], rows[i]['mask'])['expected']
                          for i in entry_errors), F(0))
    nominal_after = sum((binary_weight_risks(rows[i]['new_weights'], rows[i]['scores'], rows[i]['mask'])['expected']
                         for i in entry_errors), F(0))
    if nominal_after >= nominal_before:
        return 'SAFE_NO_PROGRESS'
    corrected = any(b > 0 and a == 0 for i,(b,a) in enumerate(discrete) if i in entry_errors)
    greedy_sum_decreases = sum(discrete[i][1] for i in entry_errors) < sum(discrete[i][0] for i in entry_errors)
    return 'SAFE_CORRECTION' if corrected and greedy_sum_decreases else 'SAFE_PROGRESS'


def window_verdict(planned_positions, consumed_positions, rejected, entry_regrets, end_regrets, all_steps_certified):
    if not all_steps_certified:
        return 'FAIL_UNCERTIFIED_STEP'
    if not 0 <= rejected <= consumed_positions <= planned_positions:
        raise ValueError('invalid plan accounting')
    if planned_positions != 40 or consumed_positions != planned_positions:
        return 'INCOMPLETE'
    if len(entry_regrets) != len(end_regrets) or not entry_regrets:
        return 'NA'
    before, after = tuple(map(F, entry_regrets)), tuple(map(F, end_regrets))
    if rejected == planned_positions:
        return 'FAIL_ALL_REJECTED'
    if any(a > b for b,a in zip(before,after)):
        return 'FAIL_GREEDY_REGRESSION'
    return ('PASS_FINITE_CORRECTION' if any(b > 0 and a == 0 for b,a in zip(before,after)) and sum(after) < sum(before)
            else 'FAIL_NO_CORRECTION')
