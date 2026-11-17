"""A batch epoch is distinct from the parameter/optimizer generation."""
from copy import deepcopy
from ..mainline_current_origin_chain_v1_2.origin import ShadowSession
from ..mainline_fast_current_origin_v1.origin import FastIssuedOrigin,packet_hash
from ..mainline_behavior_repair_trial_v1.transaction import snapshot,digest
from ..mainline_explicit_correction_target_audit_v1.spec import state

def batch_hash(batch):return packet_hash({'batch':batch})[0]

class BatchWindow(ShadowSession):
    def __init__(self,live):
        super().__init__(live);self.batch_epoch=-1;self.batch=None;self.batch_token=None
        self.batch_open=False;self.aborted=False;self.selected=False;self.events=[];self.teacher_digest=None

    def open_batch(self,batch):
        self.validate_live()
        if self.aborted or self.batch_open:raise ValueError('prior batch unfinished or window aborted')
        self.batch_epoch+=1;self.batch=deepcopy(batch);self.batch_digest=batch_hash(self.batch)
        self.batch_token=digest(dict(epoch=self.batch_epoch,batch=self.batch_digest,parent=self.last_step_hash,
                                     snapshot=snapshot(self.shadow).fingerprint()))
        self.batch_open=True;self.selected=False
        return self.batch_token

    def verify_batch(self,epoch,token):
        self.validate_live()
        if not self.batch_open or epoch!=self.batch_epoch or token!=self.batch_token:
            raise ValueError('stale or closed batch epoch')
        if batch_hash(self.batch)!=self.batch_digest:raise ValueError('active batch changed')

    def finish_correction(self,origin,target,margin):
        from ..mainline_continuous_full18_v1_1.runtime import terminal
        if not origin.consumed:raise ValueError('batch correction has no certified adoption')
        self.verify_batch(origin.window_epoch,origin.window_token)
        from ..mainline_behavior_repair_trial_v1.math_core import flat,forward
        import torch
        with torch.no_grad():z=forward(self.shadow.policy,flat(self.shadow.policy),origin.b['dx'],origin.b['dp'],origin.b['dm'],origin.counts).numpy()
        if not terminal(z,target,margin,origin.meta):raise ValueError('fixed batch target not reached')
        self.batch_open=False;self.events.append(dict(epoch=self.batch_epoch,status='CORRECTED',generation=self.generation,
                                                    token=self.batch_token,after=snapshot(self.shadow).fingerprint()))

    def hold(self,origin):
        origin.verify()
        errors=[i for i,m in enumerate(origin.meta) if state(origin.packet['logits_before'][i],m)['regret']!='0']
        if errors:raise ValueError('no-error hold requested with current errors')
        before=snapshot(self.shadow).fingerprint();generation=self.generation
        self.batch_open=False
        record=dict(epoch=self.batch_epoch,status='NO_ERROR_HOLD',generation=generation,token=self.batch_token,
                    before=before,after=snapshot(self.shadow).fingerprint(),parameter_adoptions=0,optimizer_advances=0,
                    solver_calls=0,corrected=0,full_state_identity_preservation=True)
        assert record['before']==record['after'];self.events.append(record);return record

    def abort(self,reason):
        self.batch_open=False;self.aborted=True;self.events.append(dict(epoch=self.batch_epoch,status='ABORTED',reason=reason))

class BatchOrigin(FastIssuedOrigin):
    def __init__(self,session,batch,meta,pairs,counts,**kwargs):
        if not isinstance(session,BatchWindow):raise TypeError('explicit batch window required')
        self.window_epoch=session.batch_epoch;self.window_token=session.batch_token
        session.verify_batch(self.window_epoch,self.window_token)
        if batch_hash(batch)!=session.batch_digest:raise ValueError('origin batch differs from active batch')
        teacher=digest((meta,pairs))
        if session.teacher_digest is None:session.teacher_digest=teacher
        elif teacher!=session.teacher_digest:raise ValueError('window teacher protection scope changed')
        super().__init__(session,batch,meta,pairs,counts,**kwargs)

    def verify(self):
        self.session.verify_batch(self.window_epoch,self.window_token)
        return super().verify()
