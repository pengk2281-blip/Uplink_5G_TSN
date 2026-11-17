from ..mainline_baseline_risk_cache_v1.numeric import KINDS
from decimal import Decimal, Context, ROUND_FLOOR, ROUND_CEILING
from fractions import Fraction as F
from ..mainline_behavior_repair_design_v1.numeric_spec import validate, binary_weight_risks
from ..mainline_signed_risk_difference_v1.core import binary64_lower
from .numeric import risks

def difference(self, new, memo, oldweights=None, newweights=None):
    legal, _ = validate(new, self.scores, self.mask)
    if legal != self.legal: raise ValueError('domain changed')
    ref = legal[0]
    relative = tuple(F.from_float(float(new[j])) - F.from_float(float(new[ref])) for j in legal)
    identity = relative == self.relative
    proof = {k: dict(status='IDENTITY', precision=None) for k,c in zip(KINDS,self.constant) if identity or c}
    for index, precision in enumerate((80,160)):
        if len(proof) == 2: break
        after = risks(new, self.scores, self.mask, precision, memo)
        for kind_index, kind in enumerate(KINDS):
            if kind in proof: continue
            bl,bu = map(Decimal, self.endpoints[index][kind_index]); a = after[kind]
            status = ('CERTIFIED_NONINCREASE' if a.upper <= bl else
                      'CERTIFIED_INCREASE' if a.lower > bu else
                      'UNRESOLVED_REJECT' if precision == 160 else None)
            if status is not None:
                proof[kind] = dict(status=status, precision=precision, before=(bl,bu), after=(a.lower,a.upper))
    binary = None
    if oldweights is not None or newweights is not None:
        if oldweights is None or newweights is None: raise ValueError('both sampling weight arrays required')
        b = binary_weight_risks(oldweights,self.scores,self.mask)
        a = binary_weight_risks(newweights,self.scores,self.mask)
        binary = {k:b[k]-a[k] for k in KINDS}
    result = {}
    for kind in KINDS:
        p = proof[kind]
        if p['status'] == 'IDENTITY': lo=hi=Decimal(0)
        else:
            lo=Context(prec=p['precision'],rounding=ROUND_FLOOR).subtract(p['before'][0],p['after'][1])
            hi=Context(prec=p['precision'],rounding=ROUND_CEILING).subtract(p['before'][1],p['after'][0])
        value=binary64_lower(lo)
        result[kind]=dict(lower=str(lo),upper=str(hi),value=value,status=p['status'],precision=p['precision'],nonincrease_gate=value>=0)
        if binary is not None:
            result[kind].update(binary_exact=str(binary[kind]),binary_value=binary64_lower(binary[kind]),binary_nonincrease_gate=binary[kind]>=0)
    return result
