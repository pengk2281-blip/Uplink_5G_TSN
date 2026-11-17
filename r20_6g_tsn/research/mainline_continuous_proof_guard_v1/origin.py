"""Only a still-unchanged Step issued by this current instance may be adopted."""
from ..mainline_current_origin_chain_v1_2.origin import CurrentOrigin

class IssuedOrigin(CurrentOrigin):
    def __init__(self,*a,**k):
        super().__init__(*a,**k);self._issued_steps={}

    def evaluate(self,*a,**k):
        step=super().evaluate(*a,**k)
        # Retain the object, so object IDs cannot be recycled within this origin.
        self._issued_steps[id(step)]=(step,step.fingerprint)
        return step

    def advance_shadow(self,step,**k):
        self.verify();issued=self._issued_steps.get(id(step))
        if issued is None or issued[0] is not step:
            raise ValueError('certificate not issued by this current origin instance')
        if issued[1]!=step.fingerprint:
            raise ValueError('issued certificate fingerprint rebound after issuance')
        result=super().advance_shadow(step,**k)
        self._issued_steps.clear()
        return result
