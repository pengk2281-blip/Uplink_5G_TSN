"""Reuse only invariant baseline endpoints, in the original operation order."""
from dataclasses import dataclass
from decimal import Context, Decimal, ROUND_FLOOR, ROUND_CEILING
from fractions import Fraction as F
import hashlib
import json
import numpy as np
from ..mainline_behavior_repair_design_v1.numeric_spec import validate, risks, binary_weight_risks
from ..mainline_signed_risk_difference_v1.core import binary64_lower

KINDS = ('expected', 'high')

@dataclass(frozen=True)
class Baseline:
    mask: tuple
    scores: tuple
    legal: tuple
    relative: tuple
    constant: tuple
    endpoints: tuple

    @classmethod
    def prepare(cls, old, scores, mask):
        legal, regret = validate(old, scores, mask)
        ref = legal[0]
        relative = tuple(F.from_float(float(old[j])) - F.from_float(float(old[ref])) for j in legal)
        constant = tuple(len(set(regret[j] if kind == 'expected' else int(regret[j] > F(1,20)) for j in legal)) == 1 for kind in KINDS)
        ends = []
        for precision in (80, 160):
            b = risks(old, scores, mask, precision)
            ends.append(tuple((str(b[k].lower), str(b[k].upper)) for k in KINDS))
        return cls(tuple(mask), tuple(F(g) for g in scores), legal, relative, constant, tuple(ends))

    def difference(self, new, oldweights=None, newweights=None):
        legal, _ = validate(new, self.scores, self.mask)
        if legal != self.legal: raise ValueError('domain changed')
        ref = legal[0]
        relative = tuple(F.from_float(float(new[j])) - F.from_float(float(new[ref])) for j in legal)
        identity = relative == self.relative
        proof = {k: dict(status='IDENTITY', precision=None) for k,c in zip(KINDS,self.constant) if identity or c}
        for index, precision in enumerate((80,160)):
            if len(proof) == 2: break
            after = risks(new, self.scores, self.mask, precision)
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

    def token(self):
        return (self.mask,tuple(str(v) for v in self.scores),self.legal,tuple(str(v) for v in self.relative),self.constant,self.endpoints)

class BaselineTable:
    def __init__(self, layout, meta, old):
        ids=tuple(sorted(set(i for kind in KINDS for i,k in layout[kind])))
        self.entries=tuple((i,Baseline.prepare(old[i,:len(meta[i]['mask'])].tolist(),meta[i]['guidance'],meta[i]['mask'])) for i in ids)
        self.lookup=dict(self.entries)
        self.states=len(meta)
        self.expected=tuple(tuple(pair) for pair in layout['expected'])
        self.high=tuple(tuple(pair) for pair in layout['high'])
        self.witness_count=len(layout['witness'])
        self.hash=self.fingerprint()

    def fingerprint(self):
        if len(self.lookup)!=len(self.entries) or any(self.lookup.get(i) is not b for i,b in self.entries):
            raise ValueError('baseline lookup changed')
        token=(self.states,self.expected,self.high,self.witness_count,tuple((i,b.token()) for i,b in self.entries))
        return hashlib.sha256(json.dumps(token,separators=(',',':'),allow_nan=False).encode()).hexdigest()

    def verify(self):
        if self.fingerprint()!=self.hash: raise ValueError('baseline risk table changed')

    def replace(self, full, new):
        original=np.asarray(full)
        expected=self.witness_count+len(self.expected)+len(self.high)+3
        if original.shape!=(expected,) or original.dtype!=np.float64 or not np.isfinite(original).all():
            raise ValueError('invalid full original vector')
        if len(new)!=self.states: raise ValueError('full original state scope required')
        result=original.copy(); details=[]; cache={}; at=self.witness_count
        for kind,pairs in (('expected',self.expected),('high',self.high)):
            for i,k in pairs:
                entry=self.lookup[i];n=len(entry.mask)
                if i not in cache: cache[i]=entry.difference(new[i,:n].tolist())
                info=cache[i][kind];result[at]=info['value']
                details.append(dict(row=at,global_index=i,kind=kind,**info));at+=1
        assert at+3==len(result)
        assert result[:self.witness_count].tobytes()==original[:self.witness_count].tobytes()
        assert result[-3:].tobytes()==original[-3:].tobytes()
        return result,details
