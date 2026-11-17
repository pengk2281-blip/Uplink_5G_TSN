"""Semantic counterexamples only; no traffic scenarios or learned candidates."""
import numpy as np
from .common import state, compare


def fixture(scores, g, target=0, actions=None):
    n = len(scores)
    z = np.full(9, -np.inf)
    z[:n] = scores
    m = dict(mask=[True] * n, h_mask=[True] * n, guidance=list(map(str, g)), target=target,
             deadlines={}, actions=actions or [str(j) for j in range(n)], last=False, retry=False)
    return z, m


def main():
    names = []
    a, m = fixture([0.], [5])
    assert state(a, m)['regret'] == '0' and state(a, m)['boundary_gap'] is None
    names.append('single legal / no boundary')
    a, m = fixture([0., 0.], [0, 1], 1)
    assert state(a, m)['error_exact_tie']
    names.append('wrong exact tie is an error')
    b = a.copy(); b[1] = np.nextafter(0., 1.)
    assert state(b, m)['action'] == 1
    names.append('no tolerant tie overrides a strictly larger logit')
    a, m = fixture([0., 1., -1.], [1, 1, 0])
    assert state(a, m)['action'] != m['target'] and state(a, m)['regret'] == '0'
    names.append('teacher optimal set differs from single-label agreement')
    a, m = fixture([0., -2.], [1, 0]); b = a.copy(); b[1] = -1.
    q = compare(a, b, m, [(0, 1)], {'absolute': 1e-10, 'relative': 1e-8})
    assert q['flags']['margin_declined_action_unchanged'] and q['flags']['expected_increased']
    names.append('greedy preservation does not protect exploration')
    a, m = fixture([0., -.1, -.1], [1, 0, '.99']); b = a.copy(); b[1:3] = [-.2, -10.]
    q = compare(a, b, m, [(0, 1)], {'absolute': 1e-10, 'relative': 1e-8})
    assert q['protected_margin_declines'] == 0 and q['flags']['expected_increased']
    assert b[0] - b[2] > a[0] - a[2]
    names.append('every teacher margin improves while sampling regret worsens')
    a, m = fixture([0., 2., 1.], [100, 99, 0]); b = a.copy(); b[1:3] = [1., -10.]
    q = compare(a, b, m, [], {'absolute': 1e-10, 'relative': 1e-8})
    assert q['flags']['expected_decreased'] and not q['flags']['corrected']
    names.append('distribution progress is not real correction')
    a, m = fixture([0., 2.], [1, 0]); b = a.copy(); b[0] = .1
    assert state(b, m)['regret'] == '1' and state(b, m)['boundary_gap'] < 0
    names.append('positive direction does not cross a finite boundary')
    a, m = fixture([0., -2.], [1, 0]); b = a.copy(); b[:2] += 4.
    q = compare(a, b, m, [], {'absolute': 1e-10, 'relative': 1e-8})
    assert q['expected']['direction'] == 'unchanged_identity'
    names.append('uniform logit shift is not learning progress')
    bad = dict(m, mask=[False, False])
    try:
        state(np.full(9, -np.inf), bad)
        raise AssertionError('empty domain accepted')
    except ValueError:
        names.append('empty legal domain rejected')
    b = a.copy(); b[0] = np.inf
    try:
        state(b, m)
        raise AssertionError('infinite legal score accepted')
    except ValueError:
        names.append('nonfinite legal score rejected')
    return dict(passed=True, checks=len(names), names=names,
                interpretation='metric semantics only; no parameter feasibility or learner transaction implementation')


if __name__ == '__main__':
    print(main())
