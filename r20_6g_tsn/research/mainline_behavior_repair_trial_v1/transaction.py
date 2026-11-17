"""Single-worker snapshot, cloned proposals, and complete failure rollback.

This adapter does not invoke Learner.update or either optimizer.step.
Concurrent readers must not observe the publication section.
"""
import copy
from dataclasses import dataclass
import hashlib
import random
from collections import defaultdict
import numpy as np
import torch


def digest(value):
    h=hashlib.sha256()
    def add(v):
        h.update(type(v).__name__.encode()+b':')
        if isinstance(v,torch.Tensor):
            a=v.detach().cpu().contiguous();h.update(str((a.dtype,tuple(a.shape),str(v.device))).encode());h.update(a.numpy().tobytes())
        elif isinstance(v,np.ndarray):
            h.update(str((v.dtype,v.shape)).encode());h.update(v.tobytes())
        elif isinstance(v,dict):
            for k in sorted(v,key=lambda x:repr(x)):
                add(k);add(v[k])
        elif isinstance(v,(list,tuple)):
            h.update(str(len(v)).encode())
            for x in v:add(x)
        else:h.update(repr(v).encode())
        h.update(b';')
    add(value);return h.hexdigest()


def module_state(module):
    return dict(state=copy.deepcopy(module.state_dict()),
                gradients={n:None if p.grad is None else p.grad.detach().clone() for n,p in module.named_parameters()},
                requires_grad={n:p.requires_grad for n,p in module.named_parameters()},
                modes={n:m.training for n,m in module.named_modules()})


def restore_module(module,state):
    module.load_state_dict(state['state'],strict=True)
    for name,p in module.named_parameters():
        p.requires_grad_(state['requires_grad'][name]);g=state['gradients'][name]
        p.grad=None if g is None else g.clone()
    for name,m in module.named_modules():m.training=state['modes'][name]


def restore_optimizer(optimizer,state,defaults):
    # Adam.__setstate__/load_state_dict may insert extra group defaults.
    # Preserve the exact saved dictionaries and tensor dtypes instead.
    params=[p for group in optimizer.param_groups for p in group['params']]
    saved_ids=[key for group in state['param_groups'] for key in group['params']]
    if len(params)!=len(saved_ids) or len(set(saved_ids))!=len(saved_ids):
        raise ValueError('optimizer parameter layout mismatch')
    mapping=dict(zip(saved_ids,params));groups=[]
    for group in state['param_groups']:
        data=copy.deepcopy({k:v for k,v in group.items() if k!='params'})
        data['params']=[mapping[key] for key in group['params']];groups.append(data)
    optimizer.param_groups=groups
    optimizer.state=defaultdict(dict,{mapping[k] if k in mapping else k:copy.deepcopy(v) for k,v in state['state'].items()})
    optimizer.defaults=copy.deepcopy(defaults)


@dataclass
class Snapshot:
    payload: dict

    def fingerprint(self):return digest(self.payload)


def snapshot(learner):
    exclude={'policy','value','opt','vopt','rng','action_rng'}
    attrs={k:copy.deepcopy(v) for k,v in learner.__dict__.items() if k not in exclude and not callable(v)}
    data=dict(policy=module_state(learner.policy),value=module_state(learner.value),
              opt=copy.deepcopy(learner.opt.state_dict()),vopt=copy.deepcopy(learner.vopt.state_dict()),
              opt_defaults=copy.deepcopy(learner.opt.defaults),vopt_defaults=copy.deepcopy(learner.vopt.defaults),
              rng=learner.rng.get_state().clone(),action_rng=learner.action_rng.get_state().clone(),attrs=attrs,
              python_rng=random.getstate(),numpy_rng=np.random.get_state(),torch_rng=torch.random.get_rng_state().clone(),
              cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None)
    return Snapshot(data)


def restore(learner,state):
    d=state.payload
    restore_module(learner.policy,d['policy']);restore_module(learner.value,d['value'])
    restore_optimizer(learner.opt,d['opt'],d['opt_defaults']);restore_optimizer(learner.vopt,d['vopt'],d['vopt_defaults'])
    exclude={'policy','value','opt','vopt','rng','action_rng'}
    for k in list(learner.__dict__):
        if k not in exclude and not callable(learner.__dict__[k]) and k not in d['attrs']:delattr(learner,k)
    for k,v in d['attrs'].items():setattr(learner,k,copy.deepcopy(v))
    learner.rng.set_state(d['rng']);learner.action_rng.set_state(d['action_rng'])
    random.setstate(d['python_rng']);np.random.set_state(d['numpy_rng']);torch.random.set_rng_state(d['torch_rng'])
    if d['cuda_rng'] is not None:torch.cuda.set_rng_state_all(d['cuda_rng'])


def clone(learner):
    before=snapshot(learner);shadow=copy.deepcopy(learner);restore(shadow,before)
    assert snapshot(shadow).fingerprint()==before.fingerprint()
    return shadow


def publish(learner,candidate,*,certified,parent_hash,planned_rng_after,audit,fault_after=None):
    before=snapshot(learner)
    if before.fingerprint()!=parent_hash:
        raise ValueError('stale parent: publication forbidden')
    audit['attempts']+=1;audit['cursor']+=1
    if not certified:
        audit['rejected']+=1;audit['records'].append(dict(reason='REJECT',parent=parent_hash,after=before.fingerprint()))
        return False
    if not torch.equal(candidate.payload['rng'],planned_rng_after):
        audit['rejected']+=1;audit['records'].append(dict(reason='INVALID_PLAN_RNG',parent=parent_hash,after=before.fingerprint()))
        raise ValueError('candidate sampler tail mismatch')
    d=candidate.payload
    stages=('policy','value','opt','vopt','attrs','rng','global_rng')
    try:
        for stage in stages:
            if stage in ('policy','value'):restore_module(getattr(learner,stage),d[stage])
            elif stage in ('opt','vopt'):
                restore_optimizer(getattr(learner,stage),d[stage],d[stage+'_defaults'])
            elif stage=='attrs':
                for k,v in d['attrs'].items():setattr(learner,k,copy.deepcopy(v))
            elif stage=='rng':
                learner.rng.set_state(d['rng']);learner.action_rng.set_state(d['action_rng'])
            else:
                random.setstate(d['python_rng']);np.random.set_state(d['numpy_rng']);torch.random.set_rng_state(d['torch_rng'])
                if d['cuda_rng'] is not None:torch.cuda.set_rng_state_all(d['cuda_rng'])
            if stage==fault_after:raise RuntimeError('synthetic publication fault after '+stage)
        if snapshot(learner).fingerprint()!=candidate.fingerprint():raise AssertionError('published payload mismatch')
    except BaseException as error:
        restore(learner,before)
        assert snapshot(learner).fingerprint()==parent_hash,'complete rollback failed'
        audit['rejected']+=1;audit['records'].append(dict(reason='ROLLBACK',error=type(error).__name__,parent=parent_hash,after=parent_hash))
        raise
    audit['accepted']+=1;audit['records'].append(dict(reason='ACCEPT',parent=parent_hash,after=candidate.fingerprint()))
    return True


def sampling_plan(learner,n,demos):
    generator=torch.Generator();generator.set_state(learner.rng.get_state())
    plan=[];config=learner.config
    for epoch in range(config['epochs']):
        order=torch.randperm(n,generator=generator)
        for start in range(0,n,config['minibatch']):
            idx=order[start:start+config['minibatch']];ids=torch.randint(demos,(len(idx),),generator=generator)
            second=torch.randint(demos,(len(idx),),generator=generator) if learner.variant=='B5' else None
            row=dict(epoch=epoch,start=start,idx=idx.clone(),ids=ids.clone(),second=None if second is None else second.clone(),
                     rng_after=generator.get_state().clone())
            row['hash']=digest(row);plan.append(row)
    return tuple(plan),generator.get_state().clone()


def new_audit():return dict(attempts=0,cursor=0,accepted=0,rejected=0,records=[])
