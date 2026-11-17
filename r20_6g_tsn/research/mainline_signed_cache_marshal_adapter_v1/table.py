import numpy as np
from ..mainline_exp_reuse_preflight_v1_1.numeric import ExpMemo
from ..mainline_exp_reuse_preflight_v1_1.difference import difference

def replace(self, full, new):
    original=np.asarray(full)
    expected=self.witness_count+len(self.expected)+len(self.high)+3
    if original.shape!=(expected,) or original.dtype!=np.float64 or not np.isfinite(original).all():
        raise ValueError('invalid full original vector')
    if len(new)!=self.states: raise ValueError('full original state scope required')
    result=original.copy(); details=[]; cache={}; memos={}; at=self.witness_count
    for kind,pairs in (('expected',self.expected),('high',self.high)):
        for i,k in pairs:
            entry=self.lookup[i];n=len(entry.mask)
            if i not in cache:
                memos[i]=ExpMemo();cache[i]=difference(entry,new[i,:n].tolist(),memos[i])
            info=cache[i][kind];result[at]=info['value']
            details.append(dict(row=at,global_index=i,kind=kind,**info));at+=1
    assert at+3==len(result)
    assert result[:self.witness_count].tobytes()==original[:self.witness_count].tobytes()
    assert result[-3:].tobytes()==original[-3:].tobytes()
    return result,details,memos
