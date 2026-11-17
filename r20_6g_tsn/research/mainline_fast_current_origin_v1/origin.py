"""Complete current-packet hashing in native marshal; original token remains."""
import hashlib,marshal
import numpy as np,torch
from ..mainline_continuous_proof_guard_v1.origin import IssuedOrigin
from ..mainline_behavior_repair_trial_v1.transaction import snapshot,digest

def scalar_token(value):
    if isinstance(value,torch.Tensor):
        a=value.detach().cpu().contiguous()
        return ('TorchTensor',type(value).__name__,str(a.dtype),tuple(a.shape),str(value.device),a.numpy().tobytes())
    if isinstance(value,np.ndarray):
        return ('NumpyArray',type(value).__name__,str(value.dtype),value.shape,value.tobytes())
    return ('PlainValue',type(value).__name__,value)

def packet_hash(packet):
    tokens=[]
    for key in sorted(packet):
        value=packet[key]
        if key=='batch':
            token=('Batch',type(value).__name__,[(k,scalar_token(v)) for k,v in sorted(value.items())])
        elif key in ('Adam_states','value_Adam_states'):
            token=('AdamStates',type(value).__name__,[(type(s).__name__,[(k,scalar_token(v)) for k,v in sorted(s.items())]) for s in value])
        else:token=scalar_token(value)
        tokens.append((key,token))
    raw=marshal.dumps(tokens,2)
    return hashlib.sha256(b'full-current-origin-packet/native-marshal2-v1\0'+raw).hexdigest(),len(raw)

class FastIssuedOrigin(IssuedOrigin):
    def __init__(self,*a,**k):
        self._fast_ready=False;self.validation_counts=dict(legacy_packet_calls=0,fast_packet_calls=0,fast_packet_bytes=0)
        super().__init__(*a,**k)
        self._original_packet_hash=self.packet_hash
        self._expected_fast_hash,_=packet_hash(self.packet)
        self._fast_ready=True;self.verify()

    def verify(self):
        if not self._fast_ready:
            self.validation_counts['legacy_packet_calls']+=1
            return super().verify()
        self.session.validate_live()
        if self.consumed:raise ValueError('origin already consumed')
        if self.session.generation!=self.generation:raise ValueError('shadow generation advanced without this certificate')
        if self.packet['parent_step_hash']!=self.session.last_step_hash:raise ValueError('parent step link changed')
        if snapshot(self.l).fingerprint()!=self.before_hash:raise ValueError('current learner no longer matches origin')
        if self.packet['batch'] is not self.b or self.packet['metadata'] is not self.meta or self.packet['protected_pairs'] is not self.pairs:
            raise ValueError('origin functional input references changed')
        if self.packet_hash!=self._original_packet_hash:raise ValueError('original packet baseline hash changed')
        current,n=packet_hash(self.packet);self.validation_counts['fast_packet_calls']+=1;self.validation_counts['fast_packet_bytes']+=n
        if current!=self._expected_fast_hash:raise ValueError('origin packet changed')
        if digest(dict(generation=self.generation,before=self.before_hash,packet=self.packet_hash))!=self.token:
            raise ValueError('origin generation or token changed')
