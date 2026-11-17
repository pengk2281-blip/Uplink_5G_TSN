"""Declarative design exercised on algebra/arrays, never connected to a solver."""
import hashlib
import json
import math
from fractions import Fraction as F
import numpy as np


def digest(value):
    data = json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False, allow_nan=False).encode()
    return hashlib.sha256(data).hexdigest()


def representation(active_states, binding):
    if binding['states'] != 7680 or binding['parameters'] != 2305 or not binding['cell']:
        raise ValueError('full original state/parameter contract')
    for key in ('baseline', 'inputs', 'proxy_source'):
        value = binding[key]
        if len(value) != 64 or any(c not in '0123456789abcdef' for c in value):
            raise ValueError('missing baseline/input/source binding')
    witnesses = 0
    expected, high, states = [], [], []
    seen_global, seen_local = set(), set()
    for at, row in enumerate(active_states):
        if row['active_index'] != at or not 0 <= row['global_index'] < binding['states']:
            raise ValueError('original active index/order')
        local = (row['config'], row['record_index'])
        if row['global_index'] in seen_global or local in seen_local:
            raise ValueError('duplicate state')
        seen_global.add(row['global_index']); seen_local.add(local)
        if len(row['input_hash']) != 64 or any(c not in '0123456789abcdef' for c in row['input_hash']):
            raise ValueError('state input binding')
        legal = row['legal_actions']
        if len(set(legal)) != len(legal) or not legal or any(type(j) is not int or not 0 <= j < 9 for j in legal):
            raise ValueError('original legal action indices')
        if set(row['regrets']) != {str(j) for j in legal}:
            raise ValueError('all legal regrets required')
        r = {j: F(row['regrets'][str(j)]) for j in legal}
        if min(r.values()) != 0 or max(r.values()) <= 0:
            raise ValueError('active exact regret must vary from zero')
        if any(not math.isfinite(float(x)) or float(x) < 0 for x in r.values()):
            raise ValueError('finite nonnegative coefficients')
        critical = row['critical']
        if type(critical) is not bool or type(row['expected_exists']) is not bool or type(row['high_exists']) is not bool:
            raise ValueError('explicit original critical flags')
        has_high = critical and any(x > F(1, 20) for x in r.values()) and any(x <= F(1, 20) for x in r.values())
        if row['expected_exists'] != critical or row['high_exists'] != has_high:
            raise ValueError('original expected/high layout mismatch')
        for w in row['witness_actions']:
            if w['q'] not in legal or w['j'] not in legal or r[w['q']] >= r[w['j']]:
                raise ValueError('original witness direction')
        witnesses += len(row['witness_actions'])
        if critical: expected.append(at)
        if has_high: high.append(at)
        states.append((row, r))
    eids = {k: witnesses+j for j, k in enumerate(expected)}
    hids = {k: witnesses+len(expected)+j for j, k in enumerate(high)}
    relations = []
    for k, (row, r) in enumerate(states):
        positive = [j for j, value in r.items() if value > 0]
        if len(positive) == 1 and k in hids:
            j = positive[0]
            relations.append(dict(global_index=row['global_index'], config=row['config'], record_index=row['record_index'],
                                  input_hash=row['input_hash'], expected_row=eids[k], retained_high_row=hids[k],
                                  bad_action=j, exact_regret=str(r[j]), rule='single_bad_implication'))
    m = witnesses+len(expected)+len(high)+3
    omitted = {x['expected_row'] for x in relations}
    return dict(binding=dict(binding), layout_digest=digest(active_states), original_rows=m,
                witnesses=witnesses, expected=len(expected), high=len(high),
                retained_row_ids=[j for j in range(m) if j not in omitted], relations=relations,
                all_states_preserved=7680, all_parameters_preserved=2305,
                full_certificate_required=True, solver_trace_equivalence=False)


def validate(saved, active_states, binding):
    if saved != representation(active_states, binding):
        raise ValueError('cell/baseline/input/layout/relation changed')


def project(full, saved, active_states, binding):
    validate(saved, active_states, binding)
    a = np.asarray(full)
    if a.dtype != np.dtype(np.float64) or a.ndim not in (1, 2) or a.shape[0] != saved['original_rows']:
        raise ValueError('full binary64 vector/J required')
    if a.ndim == 2 and a.shape[1] != binding['parameters']:
        raise ValueError('all original parameter columns required')
    if not np.isfinite(a).all():
        raise ValueError('nonfinite original value/J')
    result = a[saved['retained_row_ids']].copy()
    result.setflags(write=False)
    return result


def full_proxy_gate(full, saved, active_states, binding):
    validate(saved, active_states, binding)
    a = np.asarray(full)
    if a.dtype != np.dtype(np.float64) or a.shape != (saved['original_rows'],) or not np.isfinite(a).all():
        return 'INTEGRITY_STOP'
    if any(a[r['retained_high_row']] >= 0 > a[r['expected_row']] for r in saved['relations']):
        return 'INTEGRITY_STOP'
    return 'FULL_PROXY_PASS' if (a >= 0).all() else 'REJECT_FULL_PROXY'


def review_eligibility(solver_success, proxy_status, certificate, independent_passed):
    """Eligibility for evidence review only, never a live publication permission."""
    if solver_success is not True:
        return 'NO_CERTIFIED_CANDIDATE'
    if proxy_status != 'FULL_PROXY_PASS':
        return proxy_status if proxy_status == 'INTEGRITY_STOP' else 'REJECT_FULL_PROXY'
    if not certificate or certificate.get('states') != 7680 or certificate.get('status') not in ('SAFE_PROGRESS', 'SAFE_CORRECTION'):
        return 'REJECT_FULL_CERTIFICATE'
    if certificate.get('norm_safe') is not True or certificate.get('objectives_safe') is not True:
        return 'REJECT_FULL_CERTIFICATE'
    if certificate.get('closed_loop_SLA') is not False or certificate.get('finite_teacher_only') is not True:
        return 'REJECT_FULL_CERTIFICATE'
    try:
        counts = certificate['counts']
        safety = ('greedy_regression', 'mask_errors', 'H_errors', 'last_errors', 'retry_errors', 'expected_increase',
                  'high_increase', 'unresolved', 'binary_expected_increase', 'binary_high_increase')
        if any(type(counts[k]) is not int or counts[k] != 0 for k in safety):
            return 'REJECT_FULL_CERTIFICATE'
        if type(counts['corrected']) is not int or counts['corrected'] < 0:
            return 'REJECT_FULL_CERTIFICATE'
        if type(certificate['entry_errors']) is not int or not 0 < certificate['entry_errors'] <= 7680:
            return 'REJECT_FULL_CERTIFICATE'
        bb, ba = F(certificate['entry_binary_expected_before']), F(certificate['entry_binary_expected_after'])
        gb, ga = F(certificate['entry_greedy_regret_before']), F(certificate['entry_greedy_regret_after'])
        if not 0 <= ba < bb or not 0 <= ga <= gb:
            return 'REJECT_FULL_CERTIFICATE'
        strict = False
        for precision in ('80', '160'):
            before, after = certificate['entry_ideal_expected'][precision]
            bl, bu = map(F, before); al, au = map(F, after)
            if not 0 <= bl <= bu or not 0 <= al <= au:
                return 'REJECT_FULL_CERTIFICATE'
            strict |= au < bl
        if not strict:
            return 'REJECT_FULL_CERTIFICATE'
        correction = counts['corrected'] > 0 and ga < gb
        if (certificate['status'] == 'SAFE_CORRECTION') != correction:
            return 'REJECT_FULL_CERTIFICATE'
    except (KeyError, ValueError, TypeError, ZeroDivisionError):
        return 'REJECT_FULL_CERTIFICATE'
    if independent_passed is not True:
        return 'PENDING_OR_FAILED_INDEPENDENT_REVIEW'
    return 'FINITE_EVIDENCE_REVIEW_ELIGIBLE_NO_LIVE_PUBLICATION'
