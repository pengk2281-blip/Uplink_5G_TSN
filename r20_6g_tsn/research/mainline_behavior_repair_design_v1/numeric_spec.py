"""Outward risk intervals conditional on returned logits, not network proofs.

Uses Decimal.exp's documented correct rounding and explicit outward operations.
No torch, policy, optimizer, solver, environment, or research data imports.
"""
from dataclasses import dataclass
from decimal import Context, Decimal, ROUND_CEILING, ROUND_FLOOR
from fractions import Fraction as F
import math


@dataclass(frozen=True)
class Interval:
    lower: Decimal
    upper: Decimal

    def __post_init__(self):
        if not self.lower.is_finite() or not self.upper.is_finite() or self.lower > self.upper:
            raise ValueError('invalid finite interval')


class Outward:
    def __init__(self, precision):
        if precision not in (80, 160):
            raise ValueError('only the frozen two precisions are permitted')
        self.down = Context(prec=precision, rounding=ROUND_FLOOR)
        self.up = Context(prec=precision, rounding=ROUND_CEILING)

    def rational(self, value):
        q = F(value)
        numerator, denominator = Decimal(q.numerator), Decimal(q.denominator)
        return Interval(self.down.divide(numerator, denominator), self.up.divide(numerator, denominator))

    def add(self, x, y):
        return Interval(self.down.add(x.lower, y.lower), self.up.add(x.upper, y.upper))

    def multiply_nonnegative(self, x, y):
        if min(x.lower, y.lower) < 0:
            raise ValueError('nonnegative multiplication required')
        return Interval(self.down.multiply(x.lower, y.lower), self.up.multiply(x.upper, y.upper))

    def divide_nonnegative(self, x, y):
        if x.lower < 0 or y.lower <= 0:
            raise ValueError('positive denominator required')
        return Interval(self.down.divide(x.lower, y.upper), self.up.divide(x.upper, y.lower))

    def exp(self, x):
        # exp always rounds half-even, even on a floor/ceiling context.
        # Neighbouring representable numbers safely bracket its rounded result.
        lo = self.down.exp(x.lower)
        hi = self.up.exp(x.upper)
        return Interval(max(Decimal(0), self.down.next_minus(lo)), self.up.next_plus(hi))


def validate(logits, scores, mask):
    if not (len(logits) == len(scores) == len(mask)):
        raise ValueError('length mismatch')
    legal = tuple(j for j, ok in enumerate(mask) if ok)
    if not legal:
        raise ValueError('empty legal domain')
    for j, z in enumerate(logits):
        if (j in legal and not math.isfinite(z)) or (j not in legal and z != -math.inf):
            raise ValueError('invalid masked logits')
    g = tuple(F(x) for x in scores)
    best = max(g[j] for j in legal)
    regret = tuple(best - g[j] if j in legal else None for j in range(len(g)))
    return legal, regret


def greedy(logits, scores, mask, tie_keys):
    legal, regret = validate(logits, scores, mask)
    if len(tie_keys) != len(logits):
        raise ValueError('tie-key length mismatch')
    top = max(logits[j] for j in legal)
    chosen = min((j for j in legal if logits[j] == top), key=lambda j: tie_keys[j])
    return chosen, regret[chosen]


def relative_identity(old, new, legal):
    ref = legal[0]
    return all(F.from_float(float(old[j])) - F.from_float(float(old[ref])) ==
               F.from_float(float(new[j])) - F.from_float(float(new[ref])) for j in legal)


def risks(logits, scores, mask, precision):
    legal, regret = validate(logits, scores, mask)
    q = Outward(precision)
    zero = q.rational(0)
    reference = max(F.from_float(float(logits[j])) for j in legal)
    denominator, expected, high = zero, zero, zero
    for j in legal:
        delta = F.from_float(float(logits[j])) - reference
        weight = q.rational(1) if delta == 0 else q.exp(q.rational(delta))
        denominator = q.add(denominator, weight)
        expected = q.add(expected, q.multiply_nonnegative(weight, q.rational(regret[j])))
        if regret[j] > F(1, 20):
            high = q.add(high, weight)
    return dict(expected=q.divide_nonnegative(expected, denominator),
                high=q.divide_nonnegative(high, denominator))


def compare(old, new, scores, mask):
    legal, regret = validate(old, scores, mask)
    if validate(new, scores, mask)[0] != legal:
        raise ValueError('domain changed')
    identity = relative_identity(old, new, legal)
    result = {}
    for name in ('expected', 'high'):
        values = [regret[j] if name == 'expected' else int(regret[j] > F(1, 20)) for j in legal]
        if identity or len(set(values)) == 1:
            result[name] = dict(status='IDENTITY', nonincrease=True, strict_decrease=False, precision=None)
    for precision in (80, 160):
        if len(result) == 2:
            break
        before, after = risks(old, scores, mask, precision), risks(new, scores, mask, precision)
        for name in ('expected', 'high'):
            if name in result:
                continue
            b, a = before[name], after[name]
            info = dict(precision=precision, before=[str(b.lower), str(b.upper)], after=[str(a.lower), str(a.upper)])
            if a.upper <= b.lower:
                result[name] = dict(status='CERTIFIED_NONINCREASE', nonincrease=True,
                                    strict_decrease=a.upper < b.lower, **info)
            elif a.lower > b.upper:
                result[name] = dict(status='CERTIFIED_INCREASE', nonincrease=False, strict_decrease=False, **info)
            elif precision == 160:
                result[name] = dict(status='UNRESOLVED_REJECT', nonincrease=False, strict_decrease=False, **info)
    return result


def binary_weight_risks(weights, scores, mask):
    if not (len(weights) == len(scores) == len(mask)):
        raise ValueError('weight length mismatch')
    legal = [j for j, ok in enumerate(mask) if ok]
    if not legal or any(not math.isfinite(w) or w < 0 or (not mask[j] and w != 0)
                        for j, w in enumerate(weights)):
        raise ValueError('invalid sampling weights')
    total = sum((F.from_float(float(weights[j])) for j in legal), F(0))
    if total <= 0:
        raise ValueError('zero total sampling weight')
    gg = [F(x) for x in scores]
    best = max(gg[j] for j in legal)
    expected = sum((F.from_float(float(weights[j])) * (best - gg[j]) for j in legal), F(0)) / total
    high = sum((F.from_float(float(weights[j])) for j in legal if best - gg[j] > F(1, 20)), F(0)) / total
    return dict(expected=expected, high=high)
