"""Derive certificate inputs from one current learner snapshot, never from a caller's old metrics."""
import copy
from dataclasses import dataclass
from unittest.mock import patch
import numpy as np,torch
from ..mainline_behavior_repair_trial_v1 import worker
from ..mainline_behavior_repair_trial_v1.math_core import flat,forward,policy_loss,value_loss,predict_adam,install_prediction
from ..mainline_behavior_repair_trial_v1.transaction import snapshot,restore,digest,clone
from ..mainline_explicit_correction_target_audit_v1.spec import state


@dataclass(frozen=True)
class Step:
    payload:dict
    fingerprint:str

    def validate(self):
        if digest(self.payload)!=self.fingerprint:raise ValueError('certified step payload changed')


class ShadowSession:
    def __init__(self,live):
        self.live=live;self.live_hash=snapshot(live).fingerprint();self.shadow=clone(live);self.generation=0
        self.last_step_hash=None;self.latest_adopted_hash=None
        self.validate_live()

    def validate_live(self):
        if self.shadow is self.live or snapshot(self.live).fingerprint()!=self.live_hash:
            raise ValueError('live learner changed or shadow identity invalid')


class CurrentOrigin:
    def __init__(self,session,batch,meta,pairs,counts,*,generation,source_kind):
        if not isinstance(session,ShadowSession):raise TypeError('explicit cloned shadow session required')
        session.validate_live()
        if generation!=session.generation:raise ValueError('wrong shadow generation')
        self.session=session;learner=session.shadow
        if source_kind not in ('original_checkpoint','certified_shadow_successor','hypothetical_archive','synthetic'):
            raise ValueError('unregistered origin source')
        if source_kind!='synthetic' and len(meta)!=7680:raise ValueError('full original scope required')
        if source_kind=='synthetic' and not all(m.get('synthetic_only') for m in meta):raise ValueError('synthetic scope missing')
        self.l=learner;self.b=copy.deepcopy(batch);self.meta=copy.deepcopy(meta);self.pairs=copy.deepcopy(pairs)
        self.counts=counts;self.generation=generation;self.source_kind=source_kind;self.consumed=False
        self.before=snapshot(learner);self.before_hash=self.before.fingerprint()
        if source_kind=='original_checkpoint' and (generation!=0 or self.before_hash!=session.live_hash):
            raise ValueError('checkpoint origin does not match original source')
        if source_kind=='certified_shadow_successor' and (generation<=0 or session.last_step_hash is None or self.before_hash!=session.latest_adopted_hash):
            raise ValueError('successor origin lacks the prior certified adoption')
        theta=flat(learner.policy);t=theta.detach().requires_grad_(True)
        loss=policy_loss(learner,self.b,t,counts);g=torch.autograd.grad(loss,t)[0].detach();counts['autograd_calls']+=1
        delta,states,gn,clipped=predict_adam(learner.policy,learner.opt,g,learner.config['max_grad_norm'])
        counts['current_policy_Adam_predictions']+=1
        with torch.no_grad():z=forward(learner.policy,theta,self.b['dx'],self.b['dp'],self.b['dm'],counts).numpy()
        weights=torch.tensor(z).softmax(-1).numpy()
        vt=vd=vafter=np.empty(0);vstates=[];vl=va=None
        if learner.variant=='B4':
            tv=flat(learner.value).requires_grad_(True);value=value_loss(learner,self.b,tv,counts)
            vg=torch.autograd.grad(value,tv)[0].detach();counts['autograd_calls']+=1
            vdelta,vstates,_,_=predict_adam(learner.value,learner.vopt,vg,learner.config['max_grad_norm'])
            counts['current_value_Adam_predictions']+=1
            vt=tv.detach().numpy().copy();vd=vdelta.numpy().copy();vafter=(tv.detach()+vdelta).numpy().copy();vl=float(value.detach())
            with torch.no_grad():va=float(value_loss(learner,self.b,torch.tensor(vafter),counts))
        self.packet=dict(generation=generation,source_kind=source_kind,before_snapshot_hash=self.before_hash,parent_step_hash=session.last_step_hash,
            theta_before=theta.numpy().copy(),value_before=vt,logits_before=z.copy(),weights_before=weights.copy(),
            policy_loss_before=float(loss.detach()),value_loss_before=vl,value_loss_predicted=va,
            gradient=g.numpy().copy(),clipped_gradient=clipped.numpy().copy(),Adam_delta=delta.numpy().copy(),Adam_states=states,
            value_Adam_delta=vd,value_Adam_states=vstates,value_parameters_predicted=vafter,
            unclipped_gradient_norm=gn,batch=self.b,metadata=self.meta,protected_pairs=self.pairs)
        self.packet_hash=digest(self.packet)
        self.token=digest(dict(generation=generation,before=self.before_hash,packet=self.packet_hash))
        self.verify()

    def verify(self):
        self.session.validate_live()
        if self.consumed:raise ValueError('origin already consumed')
        if self.session.generation!=self.generation:raise ValueError('shadow generation advanced without this certificate')
        if self.packet['parent_step_hash']!=self.session.last_step_hash:raise ValueError('parent step link changed')
        if snapshot(self.l).fingerprint()!=self.before_hash:raise ValueError('current learner no longer matches origin')
        if digest(self.packet)!=self.packet_hash:raise ValueError('origin packet changed')
        if digest(dict(generation=self.generation,before=self.before_hash,packet=self.packet_hash))!=self.token:
            raise ValueError('origin generation or token changed')

    def require_before(self,claim):
        self.verify()
        if claim!=self.token:raise ValueError('stale certificate comparison origin')

    def evaluate(self,candidate,*,claim,out,name,end):
        self.require_before(claim);p=self.packet;t=np.asarray(candidate,dtype=np.float64)
        if t.shape!=p['theta_before'].shape or not np.isfinite(t).all():raise ValueError('invalid stored policy candidate')
        with torch.no_grad():
            z=forward(self.l.policy,torch.tensor(t),self.b['dx'],self.b['dp'],self.b['dm'],self.counts).numpy()
            loss=float(policy_loss(self.l,self.b,torch.tensor(t),self.counts))
        weights=torch.tensor(z).softmax(-1).numpy()
        errors=[i for i,m in enumerate(self.meta) if state(p['logits_before'][i],m)['regret']!='0']
        with patch.object(worker,'OUT',out):
            finite=worker.certificate(name,p['logits_before'],z,p['weights_before'],weights,self.meta,self.pairs,errors,
                p['theta_before'],t,p['Adam_delta'],p['policy_loss_before'],loss,p['value_loss_before'],p['value_loss_predicted'],end)
        self.counts['current_origin_certificates']+=1;self.verify()
        payload=dict(origin_token=self.token,generation=self.generation,before_snapshot_hash=self.before_hash,
            policy_after=t.copy(),value_after=p['value_parameters_predicted'].copy(),logits_after=z.copy(),weights_after=weights.copy(),
            finite=finite,policy_loss_after=loss,value_loss_after=p['value_loss_predicted'])
        return Step(payload,digest(payload))

    def advance_shadow(self,step,*,fault_after=None):
        self.verify();step.validate();d=step.payload
        if self.source_kind=='hypothetical_archive':raise ValueError('hypothetical rejected parent cannot advance a certified chain')
        if d['origin_token']!=self.token or d['generation']!=self.generation or d['before_snapshot_hash']!=self.before_hash:
            raise ValueError('step certified from another origin')
        f=d['finite'];unsafe=['greedy_regression','mask_errors','H_errors','last_errors','retry_errors','expected_increase',
            'high_increase','binary_expected_increase','binary_high_increase','unresolved']
        if f['status'] not in ('SAFE_PROGRESS','SAFE_CORRECTION') or not f['norm_safe'] or not f['objectives_safe'] or any(f['counts'][k] for k in unsafe):
            raise ValueError('unsafe or non-progress step cannot advance origin')
        before=snapshot(self.l)
        try:
            install_prediction(self.l.policy,self.l.opt,torch.tensor(d['policy_after']),self.packet['Adam_states'])
            if fault_after=='policy':raise RuntimeError('synthetic shadow adoption fault')
            if self.l.variant=='B4':
                install_prediction(self.l.value,self.l.vopt,torch.tensor(d['value_after']),self.packet['value_Adam_states'])
            if not np.array_equal(flat(self.l.policy).numpy(),d['policy_after']):raise ValueError('shadow parameter storage mismatch')
            if any(digest(self.l.opt.state[p])!=digest(s) for p,s in zip(self.l.policy.parameters(),self.packet['Adam_states'])):
                raise ValueError('shadow Adam state handoff mismatch')
            if self.l.variant=='B4' and any(digest(self.l.vopt.state[p])!=digest(s) for p,s in zip(self.l.value.parameters(),self.packet['value_Adam_states'])):
                raise ValueError('shadow value Adam state handoff mismatch')
            self.session.validate_live()
            self.counts['shadow_origin_advances']+=1;self.consumed=True;self.session.generation+=1
        except BaseException:
            restore(self.l,before)
            if snapshot(self.l).fingerprint()!=self.before_hash:raise AssertionError('shadow origin rollback incomplete')
            self.counts['shadow_adoption_rollbacks']+=1;raise
        after_hash=snapshot(self.l).fingerprint()
        self.session.last_step_hash=step.fingerprint;self.session.latest_adopted_hash=after_hash
        return after_hash
