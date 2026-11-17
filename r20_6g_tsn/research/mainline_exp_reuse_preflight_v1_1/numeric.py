"""Reuse exp only for the identical Decimal operand and complete exp context.

The memo is private to one state's current evaluation. All directed rational,
sum, product, quotient, endpoint, precision escalation and gradient operations
remain in their original order. exp itself always uses ROUND_HALF_EVEN.
"""
from decimal import Context, Decimal
from fractions import Fraction as F
import numpy as np
from ..mainline_behavior_repair_design_v1.numeric_spec import Outward, Interval, validate


class ExpMemo:
    def __init__(self):
        self._values = {}
        self.requests = self.calls = self.hits = 0

    def exp(self, context, operand):
        self.requests += 1
        signals = tuple(context.traps)
        # Rounding is deliberately omitted only for this correctly rounded exp.
        # Operand representation, exponent limits, clamp and traps stay bound.
        key = (context.prec, context.Emin, context.Emax, context.capitals,
               context.clamp, tuple(context.traps[s] for s in signals),
               operand.as_tuple())
        if key in self._values:
            result, flags = self._values[key]
            self.hits += 1
        else:
            temp = context.copy()
            temp.clear_flags()
            self.calls += 1
            try:
                result = temp.exp(operand)
            finally:
                for signal in signals:
                    if temp.flags[signal]: context.flags[signal] = True
            flags = tuple(temp.flags[s] for s in signals)
            # Exceptions never insert a result. Restore exp's sticky flags on hits.
            self._values[key] = result, flags
        for signal, flag in zip(signals, flags):
            if flag: context.flags[signal] = True
        return result


class ReusedOutward(Outward):
    def __init__(self, precision, memo):
        super().__init__(precision)
        self.memo = memo

    def exp(self, x):
        lo = self.memo.exp(self.down, x.lower)
        hi = self.memo.exp(self.up, x.upper)
        return Interval(max(Decimal(0), self.down.next_minus(lo)), self.up.next_plus(hi))


def risks(logits, scores, mask, precision, memo):
    legal, regret = validate(logits, scores, mask)
    q = ReusedOutward(precision, memo)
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


def coefficients(logits, m, memo):
    ctx = Context(prec=80)
    legal = [j for j, ok in enumerate(m['mask']) if ok]
    zz = [F(float(logits[j])) for j in legal]; mx = max(zz)
    gg = [F(m['guidance'][j]) for j in legal]; top = max(gg)
    def decimal(q): return ctx.divide(Decimal(q.numerator), Decimal(q.denominator))
    w = [memo.exp(ctx, decimal(z-mx)) for z in zz]; den = Decimal(0)
    for v in w: den = ctx.add(den, v)
    pp = [ctx.divide(v, den) for v in w]
    rr = [top-g for g in gg]; hh = [int(r > F(1,20)) for r in rr]
    ans = np.zeros((2,9), dtype=np.float64)
    for row,c in enumerate((rr, hh)):
        cc = [decimal(F(v)) for v in c]; mean = Decimal(0)
        for p,v in zip(pp, cc): mean = ctx.add(mean, ctx.multiply(p,v))
        for j,p,v in zip(legal,pp,cc): ans[row,j] = float(ctx.multiply(p,ctx.subtract(v,mean)))
    return ans
