"""Conservative zero-regret witness target with exact binary margin semantics."""
import math
from fractions import Fraction as F
import numpy as np


def key(m, j):
    return m['deadlines'].get(m['actions'][j], 10**30), m['actions'][j]


def winner(z, m, domain=None):
    domain = [j for j, ok in enumerate(m['mask']) if ok] if domain is None else domain
    return min(domain, key=lambda j: (-F(float(z[j])), *key(m, j)))


def sets(m):
    legal = [j for j, ok in enumerate(m['mask']) if ok]
    if not legal:
        raise ValueError('empty legal set')
    scores = list(map(F, m['guidance']))
    top = max(scores[j] for j in legal)
    good = [j for j in legal if scores[j] == top]
    bad = [j for j in legal if scores[j] < top]
    return legal, good, bad, scores, top


def state(z, m):
    legal, good, bad, scores, top = sets(m)
    a = winner(z, m, legal)
    q = winner(z, m, good)
    b = winner(z, m, bad) if bad else None
    gap = F(float(z[q])) - F(float(z[b])) if b is not None else None
    return dict(action=a, regret=str(top-scores[a]), q=q, b=b,
                gap=None if gap is None else str(gap), good=good, bad=bad)


def select(logits, meta):
    candidates = []
    for i, m in enumerate(meta):
        s = state(logits[i], m)
        if F(s['regret']) > 0:
            candidates.append((F(s['gap']), i, s))
    if not candidates:
        return None
    gap, i, s = min(candidates, key=lambda t: (-t[0], t[1]))
    return dict(global_index=i, **s)


def margins(z, target, margin):
    q = target['q']
    exact = [F(float(z[q])) - F(float(z[j])) for j in target['bad']]
    floor = F(float(margin))
    return dict(exact_gaps=list(map(str, exact)), minimum=str(min(exact)),
                satisfied=all(g >= floor for g in exact))


def rows(z, target, margin):
    # Conversion then next_down conservatively brackets the exact binary difference.
    return np.asarray([math.nextafter(float(F(float(z[target['q']]))-F(float(z[j]))-F(float(margin))),
                                     -math.inf) for j in target['bad']])


def jacobian(action_jacobian, target, radius):
    return radius * np.asarray([action_jacobian[target['q']]-action_jacobian[j] for j in target['bad']])
