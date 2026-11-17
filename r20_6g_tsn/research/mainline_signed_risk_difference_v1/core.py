from decimal import Decimal,Context,ROUND_FLOOR,ROUND_CEILING
from fractions import Fraction as F
import math
import numpy as np
from ..mainline_behavior_repair_design_v1.numeric_spec import compare,binary_weight_risks

def binary64_lower(value):
    exact=F(value);answer=float(exact)
    if not math.isfinite(answer):raise OverflowError('nonfinite risk difference; reject')
    if F.from_float(answer)>exact:answer=float(np.nextafter(answer,-math.inf))
    assert math.isfinite(answer) and F.from_float(answer)<=exact
    return answer

def difference(old,new,scores,mask,oldweights=None,newweights=None):
    proof=compare(old,new,scores,mask);out={}
    binary=None
    if oldweights is not None or newweights is not None:
        if oldweights is None or newweights is None:raise ValueError('both sampling weight arrays required')
        b=binary_weight_risks(oldweights,scores,mask);a=binary_weight_risks(newweights,scores,mask)
        binary={k:b[k]-a[k] for k in ('expected','high')}
    for kind in ('expected','high'):
        p=proof[kind]
        if p['status']=='IDENTITY':lo=hi=Decimal(0)
        else:
            down=Context(prec=p['precision'],rounding=ROUND_FLOOR);up=Context(prec=p['precision'],rounding=ROUND_CEILING)
            lo=down.subtract(Decimal(p['before'][0]),Decimal(p['after'][1]))
            hi=up.subtract(Decimal(p['before'][1]),Decimal(p['after'][0]))
        value=binary64_lower(lo)
        out[kind]=dict(lower=str(lo),upper=str(hi),value=value,status=p['status'],
            precision=p.get('precision'),nonincrease_gate=value>=0)
        if binary is not None:out[kind].update(binary_exact=str(binary[kind]),binary_value=binary64_lower(binary[kind]),binary_nonincrease_gate=binary[kind]>=0)
    return out

def replace_risk_rows(full,lay,meta,old,new,oldweights=None,newweights=None):
    """All rows retained; new is full-state deployed logits, not compressed scope."""
    original=np.asarray(full)
    expected=len(lay['witness'])+len(lay['expected'])+len(lay['high'])+3
    if original.shape!=(expected,) or original.dtype!=np.float64 or not np.isfinite(original).all():raise ValueError('invalid full original vector')
    if len(old)!=len(meta) or len(new)!=len(meta):raise ValueError('full original state scope required')
    result=original.copy();details=[];cache={};at=len(lay['witness'])
    for kind in ('expected','high'):
        for i,k in lay[kind]:
            if i not in cache:
                m=meta[i];n=len(m['mask'])
                cache[i]=difference(old[i,:n].tolist(),new[i,:n].tolist(),m['guidance'],m['mask'],
                    None if oldweights is None else oldweights[i,:n],None if newweights is None else newweights[i,:n])
            info=cache[i][kind];result[at]=info['value'];details.append(dict(row=at,global_index=i,kind=kind,**info));at+=1
    assert at+3==len(result) and np.array_equal(result[:len(lay['witness'])],original[:len(lay['witness'])]) and np.array_equal(result[-3:],original[-3:])
    return result,details
