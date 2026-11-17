from copy import deepcopy
from dataclasses import dataclass
from fractions import Fraction as F
from unittest.mock import patch
import numpy as np
import torch
from ..g8_table_source_admission_v1.interface import forward,policy_loss,value_loss
from ..g8_relation_table_v1_1.model import fingerprint
from ..g8_table_derivative_v1.math_core import named
from ..mainline_behavior_repair_trial_v1.math_core import flat,predict_adam,install_prediction
from ..mainline_behavior_repair_trial_v1.transaction import snapshot,restore,digest
from ..mainline_behavior_repair_trial_v1 import worker
from ..mainline_warm_transfer_v1.common import write_at,save_at,read
from ..mainline_explicit_correction_target_audit_v1.spec import margins

def stored_fingerprint(module,theta):
    shadow=deepcopy(module)
    with torch.no_grad():
        for key,p in shadow.named_parameters():p.copy_(named(shadow,theta)[key])
    return fingerprint(shadow)

@dataclass(frozen=True)
class Step:
    payload:dict
    fingerprint:str

class Origin:
    def __init__(self,l,b,meta,collection_hash,counts):
        self.l=l;self.b=b;self.meta=meta;self.counts=counts;self.generation=l.generation;self.collection_hash=collection_hash;self.consumed=False;self.approved=None;self.issued=None
        if len(meta)!=len(b['guard']['x']) or b['rollout_generation']>l.generation:raise ValueError('wrong complete/current source scope')
        if b['rollout_policy_hash']!=stored_fingerprint(l.policy,b['rollout_theta']) or b['rollout_value_hash']!=stored_fingerprint(l.value,b['rollout_value']):raise ValueError('collection parameter signature mismatch')
        # PPO keeps its actual collection probabilities even after earlier minibatch updates.
        with torch.no_grad():
            for i in range(len(b['own']['x'])):
                z=forward(l.policy,b['rollout_theta'],{k:v[i:i+1] for k,v in b['own'].items()})[0]
                logp=float(torch.distributions.Categorical(logits=z).log_prob(b['action'][i]))
                if logp!=float(b['oldlogp'][i]):raise ValueError('not the actual collection probability')
        self.before_snapshot=snapshot(l);self.before=self.before_snapshot.fingerprint();self.policy_hash=fingerprint(l.policy);self.value_hash=fingerprint(l.value);self.source=digest(dict(batch=b,meta=meta,collection=collection_hash))
        t=flat(l.policy).requires_grad_(True);v=flat(l.value).requires_grad_(True);pl=policy_loss(l,b,t);vl=value_loss(l,b,v)
        pg=torch.autograd.grad(pl,t)[0].detach();vg=torch.autograd.grad(vl,v)[0].detach();counts['autograd_calls']+=2
        delta,states,pgn,pc=predict_adam(l.policy,l.opt,pg,.5);vd,vs,vgn,vc=predict_adam(l.value,l.vopt,vg,.5)
        self.packet=dict(theta=t.detach(),value=v.detach(),gradient=pg,value_gradient=vg,delta=delta,value_delta=vd,states=states,value_states=vs,clipped_gradient=pc,value_clipped_gradient=vc,
            gradient_norm=pgn,value_gradient_norm=vgn,loss=float(pl.detach()),value_loss=float(vl.detach()),rollout_generation=b['rollout_generation'],rollout_policy_hash=b['rollout_policy_hash'],rollout_value_hash=b['rollout_value_hash'],current_generation=l.generation)
        self.packet_hash=digest(self.packet);self.token=digest(dict(before=self.before,source=self.source,packet=self.packet_hash,current_policy=self.policy_hash,current_value=self.value_hash));self.verify()
    def verify(self):
        if self.consumed or self.l.generation!=self.generation or fingerprint(self.l.policy)!=self.policy_hash or fingerprint(self.l.value)!=self.value_hash:raise ValueError('consumed or stale current source')
        if snapshot(self.l).fingerprint()!=self.before or digest(dict(batch=self.b,meta=self.meta,collection=self.collection_hash))!=self.source or digest(self.packet)!=self.packet_hash:raise ValueError('current complete source changed')
    def certify(self,con,u,permission,cm,leaf,end):
        from .constructor import Constructor
        self.verify()
        if type(con) is not Constructor or con.origin is not self:raise ValueError('wrong actual constructor')
        solver=read(leaf/'solver.json');assert solver['permission']==permission and solver['parameters']==4529
        v=con.values(u);after=v['theta'].numpy().copy();value=(self.packet['value']+self.packet['value_delta']).numpy().copy()
        save_at(leaf,'candidate.npz',dict(theta=after,value=value,logits=v['logits'],weights=v['weights']))
        with np.load(leaf/'candidate.npz',allow_pickle=False) as h:
            with torch.no_grad():
                z=forward(self.l.policy,torch.tensor(h['theta']),self.b['guard'],64).numpy();w=torch.tensor(z).softmax(-1).numpy();pl=float(policy_loss(self.l,self.b,torch.tensor(h['theta'])));vl=float(value_loss(self.l,self.b,torch.tensor(h['value'])))
            assert np.array_equal(z,h['logits']) and np.array_equal(w,h['weights'])
        pairs=[];errors=[]
        from ..mainline_explicit_correction_target_audit_v1.spec import state
        for i,m in enumerate(self.meta):
            legal=[j for j,ok in enumerate(m['mask']) if ok];g=list(map(F,m['guidance']));top=max(g[j] for j in legal);pairs.append([(q,j) for q in legal if g[q]==top for j in legal if g[j]<top])
            if F(state(con.old[i],m)['regret'])>0:errors.append(i)
        with patch.object(worker,'OUT',leaf/'finite'):
            finite=worker.certificate('candidate',con.old,z,con.old_weights,w,cm,pairs,errors,self.packet['theta'].numpy(),after,self.packet['delta'].numpy(),self.packet['loss'],pl,self.packet['value_loss'],vl,end)
        target=con.target;i=target['global_index'];q=target['q'];before_gap=min(F(float(con.old[i,q]))-F(float(con.old[i,j])) for j in target['bad']);after_gap=min(F(float(z[i,q]))-F(float(z[i,j])) for j in target['bad'])
        retained=all(margins(z[t['global_index']],t,con.target_margin)['satisfied'] for t in con.retained)
        self.approved=dict(origin_token=self.token,generation=self.generation,finite=finite,permission=bool(permission and con.final_basic(u) and finite['status'] in ('SAFE_PROGRESS','SAFE_CORRECTION') and after_gap>before_gap and retained),theta_after=after,value_after=value,before_gap=str(before_gap),after_gap=str(after_gap),retained_targets_safe=retained)
        self.approval_hash=digest(self.approved);self.verify();return self.approved
    def issue(self,payload):
        self.verify()
        if payload is not self.approved or payload is None or digest(payload)!=self.approval_hash or not payload['permission']:raise ValueError('only actual certified payload may issue')
        self.issued=Step(payload,digest(payload));return self.issued
    def adopt(self,step,fault_after=None):
        self.verify()
        if step is not self.issued or step is None or digest(step.payload)!=step.fingerprint or step.payload['origin_token']!=self.token:raise ValueError('wrong issued step')
        before=snapshot(self.l)
        try:
            install_prediction(self.l.policy,self.l.opt,torch.tensor(step.payload['theta_after']),self.packet['states'])
            if fault_after=='policy':raise RuntimeError('planned partial publication rollback')
            install_prediction(self.l.value,self.l.vopt,torch.tensor(step.payload['value_after']),self.packet['value_states'])
            assert np.array_equal(flat(self.l.policy).numpy(),step.payload['theta_after']) and np.array_equal(flat(self.l.value).numpy(),step.payload['value_after'])
            for module,opt,states in [(self.l.policy,self.l.opt,self.packet['states']),(self.l.value,self.l.vopt,self.packet['value_states'])]:
                assert all(digest(opt.state[p])==digest(s) for p,s in zip(module.parameters(),states))
            self.l.generation+=1;self.consumed=True
        except BaseException:restore(self.l,before);assert snapshot(self.l).fingerprint()==self.before;raise
        return snapshot(self.l).fingerprint()
