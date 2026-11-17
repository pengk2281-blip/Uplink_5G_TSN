from dataclasses import dataclass
from copy import deepcopy
import numpy as np
import torch
from ..mainline_behavior_repair_trial_v1.transaction import snapshot,restore,digest
from unittest.mock import patch
from .common import CELL,save_at
from ..mainline_behavior_repair_trial_v1.math_core import flat,policy_loss,value_loss,predict_adam,install_prediction,forward

@dataclass(frozen=True)
class Step:
    payload:dict
    fingerprint:str

class Origin:
    def __init__(self,l,b,meta,counts):
        self.l=l;self.b=b;self.meta=meta;self.counts=counts;self.before=snapshot(l);self.before_hash=self.before.fingerprint()
        if len(meta) not in (7008,7040) or [m['global_index'] for m in meta]!=list(range(len(meta))):raise ValueError('complete new public-state scope required')
        if b['dx'].shape!=(len(meta),9,29):raise ValueError('new whole-state input scope')
        self.source=digest(dict(batch=b,metadata=meta));self.generation=l.generation;self.consumed=False;self.issued=None;self.approved=None
        # Current parameter generation is separate from the collection anchor.
        t=flat(l.policy).requires_grad_(True);loss=policy_loss(l,b,t);g=torch.autograd.grad(loss,t)[0].detach();counts['autograd_calls']+=1
        delta,states,gn,clipped=predict_adam(l.policy,l.opt,g,.5)
        v=flat(l.value).requires_grad_(True);vl=value_loss(l,b,v);vg=torch.autograd.grad(vl,v)[0].detach();counts['autograd_calls']+=1
        vd,vstates,vgn,vclipped=predict_adam(l.value,l.vopt,vg,.5)
        with torch.no_grad():old=forward(l.policy,t.detach(),b['dx'],b['dp'],b['dm']).numpy();new_vloss=float(value_loss(l,b,v.detach()+vd))
        self.packet=dict(theta=t.detach().numpy().copy(),value=v.detach().numpy().copy(),gradient=g.numpy(),value_gradient=vg.numpy(),
            clipped_gradient=clipped.numpy(),value_clipped_gradient=vclipped.numpy(),delta=delta.numpy(),value_delta=vd.numpy(),
            predicted_value=(v.detach()+vd).numpy(),loss=float(loss.detach()),value_loss=float(vl.detach()),predicted_value_loss=new_vloss,
            old_logits=old,old_weights=torch.tensor(old).softmax(-1).numpy(),states=states,value_states=vstates,
            rollout_policy_hash=b['rollout_policy_hash'],rollout_value_hash=b['rollout_value_hash'],rollout_generation=b['rollout_generation'],
            current_generation=self.generation,unclipped_gradient_norm=gn,value_unclipped_gradient_norm=vgn)
        self.packet_hash=digest(self.packet);self.token=digest(dict(before=self.before_hash,packet=self.packet_hash,source=self.source,generation=self.generation))
        self.verify()

    def verify(self):
        if self.consumed or self.l.generation!=self.generation:raise ValueError('consumed or stale current origin')
        if snapshot(self.l).fingerprint()!=self.before_hash:raise ValueError('current learner or RNG changed')
        if digest(dict(batch=self.b,metadata=self.meta))!=self.source or digest(self.packet)!=self.packet_hash:raise ValueError('source bundle changed')

    def certify(self,con,u,leaf,pairs,errors,end):
        from .constructor import OnlineConstructor
        from ..mainline_behavior_repair_trial_v1 import worker
        self.verify()
        if type(con) is not OnlineConstructor or con.origin is not self or con.b is not self.b or con.meta is not self.meta:raise ValueError('different constructor origin')
        con.bound();result=con.values(u)
        after=result['theta'].detach().numpy().copy();value_after=self.packet['predicted_value'].copy()
        save_at(leaf,'candidate.npz',dict(theta=after,value=value_after,logits=result['logits'],weights=result['weights']))
        import numpy as np
        with np.load(leaf/'candidate.npz',allow_pickle=False) as stored:
            assert np.array_equal(stored['theta'],after) and np.array_equal(stored['value'],value_after)
            with torch.no_grad():
                logits=forward(self.l.policy,torch.tensor(stored['theta']),self.b['dx'],self.b['dp'],self.b['dm']).numpy()
                weights=torch.tensor(logits).softmax(-1).numpy()
                loss=float(policy_loss(self.l,self.b,torch.tensor(stored['theta'])))
                vloss=float(value_loss(self.l,self.b,torch.tensor(stored['value'])))
        assert np.array_equal(logits,result['logits']) and np.array_equal(weights,result['weights'])
        with patch.object(worker,'OUT',leaf/'finite'):
            finite=worker.certificate(CELL,self.packet['old_logits'],logits,self.packet['old_weights'],weights,self.meta,pairs,errors,
                self.packet['theta'],after,self.packet['delta'],self.packet['loss'],loss,self.packet['value_loss'],vloss,end)
        target=con.target;i=target['global_index'];q=target['q']
        from fractions import Fraction as F
        before_gap=min(F(float(self.packet['old_logits'][i,q]))-F(float(self.packet['old_logits'][i,j])) for j in target['bad'])
        after_gap=min(F(float(logits[i,q]))-F(float(logits[i,j])) for j in target['bad'])
        self.approved=dict(origin_token=self.token,generation=self.generation,finite=finite,
            permission=con.final_permission and finite['status'] in ('SAFE_PROGRESS','SAFE_CORRECTION') and after_gap>before_gap,
            theta_after=after,value_after=value_after,exact_target_gap_before=str(before_gap),exact_target_gap_after=str(after_gap))
        self.approval_hash=digest(self.approved)
        return self.approved

    def issue(self,payload):
        self.verify()
        if payload is not self.approved or digest(payload)!=self.approval_hash:raise ValueError('not the actually certified payload')
        if payload['finite']['status'] not in ('SAFE_PROGRESS','SAFE_CORRECTION') or not payload['permission']:raise ValueError('not certified')
        self.issued=Step(payload,digest(payload));return self.issued

    def adopt(self,step,fault_after=None):
        self.verify()
        if step is not self.issued or digest(step.payload)!=step.fingerprint:raise ValueError('not issued or changed step')
        if step.payload['origin_token']!=self.token or step.payload['generation']!=self.generation:raise ValueError('wrong current generation')
        before=snapshot(self.l)
        try:
            install_prediction(self.l.policy,self.l.opt,torch.tensor(step.payload['theta_after']),self.packet['states'])
            if fault_after=='policy':raise RuntimeError('planned adoption rollback control')
            install_prediction(self.l.value,self.l.vopt,torch.tensor(step.payload['value_after']),self.packet['value_states'])
            assert np.array_equal(flat(self.l.policy).numpy(),step.payload['theta_after'])
            assert np.array_equal(flat(self.l.value).numpy(),step.payload['value_after'])
            for module,opt,states in ((self.l.policy,self.l.opt,self.packet['states']),(self.l.value,self.l.vopt,self.packet['value_states'])):
                assert all(digest(opt.state[p])==digest(s) for p,s in zip(module.parameters(),states))
            self.l.generation+=1;self.consumed=True
        except BaseException:
            restore(self.l,before);assert snapshot(self.l).fingerprint()==self.before_hash;raise
        return snapshot(self.l).fingerprint()
