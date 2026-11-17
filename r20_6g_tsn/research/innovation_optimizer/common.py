from datetime import datetime, timezone
from pathlib import Path
import importlib
import json
from r20_6g_tsn.research.innovation_gradient.common import REPO, ROOT, read, sha, flatgrad, sign, memory_hash, load_roots

OUT=ROOT/'artifacts/innovation_optimizer_audit'
CONFIG=ROOT/'configs/innovation_optimizer_audit.json'
PROTOCOL=ROOT/'docs/INNOVATION_OPTIMIZER_AUDIT_PROTOCOL.md'
E3=ROOT/'artifacts/innovation_gradient_audit'
OLD=ROOT/'artifacts/stage8c4n'


def write(name,obj):
    p=OUT/name;p.parent.mkdir(parents=True,exist_ok=True)
    if p.exists():raise FileExistsError(p)
    p.write_text(json.dumps(obj,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False)+'\n',encoding='utf-8')


def freeze():
    e=read(E3/'evidence_manifest.json');b={**e['files'],**e['source_and_input_bindings']}
    assert not [p for p,h in b.items() if sha(REPO/p)!=h]
    c=read(CONFIG)
    paths=list(Path(__file__).parent.glob('*.py'))+[CONFIG,PROTOCOL,E3/'evidence_manifest.json',
        ROOT/'docs/EXPERIMENT_E3_MECHANISM_FINDINGS.md',ROOT/'research/stage8c4n/run.py',ROOT/'configs/stage8c4n.json']
    for v in c['variants']:
        for s in c['seeds']:
            paths += [OLD/f'{v}/seed{s}/training.json',OLD/f'{v}/seed{s}/complete.json']
            if v!='B5':paths+=list((OLD/f'{v}/seed{s}').glob('trajectory*.json'))
    b.update({p.relative_to(REPO).as_posix():sha(p) for p in paths})
    adam=importlib.import_module('torch.optim.adam')
    optimizer=importlib.import_module('torch.optim.optimizer')
    clip=importlib.import_module('torch.nn.utils.clip_grad')
    external={str(Path(m.__file__).resolve()):sha(Path(m.__file__)) for m in (adam,optimizer,clip)}
    write('entry.json',dict(config=c,utc=datetime.now(timezone.utc).isoformat(),bindings=b,external_runtime_bindings=external,
        frozen_before_gradient_projection=True,policy_updates=0,environment_steps=0,held_out_reads=0,G8=False))


def integrity():
    e=read(OUT/'entry.json')
    return [p for p,h in e['bindings'].items() if sha(REPO/p)!=h]+[p for p,h in e['external_runtime_bindings'].items() if sha(Path(p))!=h]


def adam_vector(m,v,step,group,torch):
    assert step>0 and group['weight_decay']==0 and not any(group.get(k) for k in ('amsgrad','maximize','capturable','differentiable','fused','decoupled_weight_decay'))
    b1,b2=group['betas'];denom=(v.sqrt()/(1-b2**step)**.5).add(group['eps'])
    return torch.zeros_like(m).addcdiv_(m,denom,value=-group['lr']/(1-b1**step))


def clipped_vector(g,maxnorm,torch):
    norm=float(g.norm());scale=min(1.,maxnorm/(norm+1e-6))
    return g*scale,norm,scale


def vectors(learner,g,torch):
    params=list(learner.policy.parameters());group=learner.opt.param_groups[0]
    assert len(learner.opt.param_groups)==1 and group['foreach'] in (None,False)
    adam=importlib.import_module('torch.optim.adam')
    assert adam._default_to_fused_or_foreach(params,False)==(False,False)
    last=[];nxt=[];offset=0;steps=[]
    b1,b2=group['betas']
    for p in params:
        s=learner.opt.state[p];step=int(s['step']);steps.append(step)
        m=s['exp_avg'];v=s['exp_avg_sq'];n=p.numel();grad=g[offset:offset+n].reshape(p.shape);offset+=n
        assert p.device.type=='cpu' and p.dtype==torch.float64 and m.shape==v.shape==p.shape
        assert (v>=0).all() and step==learner.optimizer_steps
        last.append(adam_vector(m,v,step,group,torch).flatten())
        # Only cloned moments are modified. No optimizer.step, no p assignment.
        nm=m.clone().lerp_(grad,1-b1);nv=v.clone().mul_(b2).addcmul_(grad,grad,value=1-b2)
        nxt.append(adam_vector(nm,nv,step+1,group,torch).flatten())
    assert offset==len(g)
    return torch.cat(last),torch.cat(nxt),steps


def summary(rows,c):
    from collections import Counter
    wrong=[r for r in rows if r['target']!=r['selected']]
    fields=('full_static_CE','last_static_component','last_Adam_operator','hypothetical_next_static_Adam')
    return dict(states=len(rows),errors=len(wrong),controls=len(rows)-len(wrong),
        counts={f:dict(Counter(sign(r['directions'][f],c['direction_zero_tolerance']) for r in wrong)) for f in fields},
        ranges={f:[min(r['directions'][f] for r in wrong),max(r['directions'][f] for r in wrong)] for f in fields})
