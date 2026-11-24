"""Frozen-checkpoint gradients/MC critic audit, no optimizer step or new seed."""
import math
import statistics as st
import torch
from r20_6g_tsn.rl.interfaces import gae
from .constraint_active_runtime import per_flow_returns


def norm(gs):return math.sqrt(sum(float(g.detach().square().sum()) for g in gs if g is not None))


def explained(y,p):
    v=float(y.var(unbiased=False));return None if v<1e-12 else 1-float((y-p).var(unbiased=False))/v


def greedy(actor,o):
    with torch.no_grad():
        b=actor.inputs([o]);u,e,_=actor.model.fast(b['x'],b['features']);v,_=actor.model.slow(e,b['z'],b['rho'])
        return int((u+v).masked_fill(~b['masks'],float('-inf')).argmax(-1).item())


def audit_checkpoint(actor,observations,steps,probabilities):
    before=actor.parameter_digest();b=actor.inputs(observations);c=actor.config;n=len(steps)
    with torch.no_grad():
        u,e,value=actor.model.fast(b['x'],b['features']);v,_=actor.model.slow(e,b['z'],b['rho'])
        pred=actor.model.cost_critic(b['costs'])
    tr=[dict(increments={f:float(__import__('fractions').Fraction(g)) for f,g in r['increments'].items()},terminated=r['terminated']) for r in steps]
    flowret=per_flow_returns(tr)
    y=torch.tensor([[ret.get(f,0.) for f in o.flow_order]+[0.]*(4-len(o.flow_order)) for o,ret in zip(observations,flowret)],dtype=torch.float32)
    w=torch.tensor([[math.log1p(float(__import__('fractions').Fraction(r['weights'].get(f,'0')))) for f in o.flow_order]+[0.]*(4-len(o.flow_order))
        for o,r in zip(observations,steps)],dtype=torch.float32)
    adv,ret=gae([r['reward'] for r in steps],value.tolist(),[r['terminated'] for r in steps],c['gamma'],c['gae_lambda'],bootstrap_value=0.)
    reward=torch.tensor(adv,dtype=torch.float32);scale=reward.std(unbiased=False).clamp_min(1e-8)
    reward=(reward-reward.mean())/scale;cost=(w*(y-pred)).sum(-1)/scale
    actions=torch.tensor([r['action'] for r in steps],dtype=torch.long)
    oldlp=torch.tensor([math.log(ps[r['action']]) for r,ps in zip(steps,probabilities)],dtype=torch.float32)
    uf,ef,vf=actor.model.fast(b['x'],b['features']);dist=actor.model.distribution(uf+v,b['masks'])
    ratio=(dist.log_prob(actions)-oldlp).exp();clip=ratio.clamp(1-c['clip_epsilon'],1+c['clip_epsilon'])
    fast_loss=-torch.minimum(ratio*reward,clip*reward).mean()+c['value_coef']*(vf-torch.tensor(ret)).square().mean()-c['entropy_coef']*dist.entropy().mean()
    named=list(actor.model.named_parameters());params=[p for _,p in named]
    fg=torch.autograd.grad(fast_loss,params,allow_unused=True)
    sv,_=actor.model.slow(e,b['z'],b['rho']);cd=actor.model.distribution(u+sv,b['masks'])
    ratio=(cd.log_prob(actions)-oldlp).exp();clip=ratio.clamp(1-c['clip_epsilon'],1+c['clip_epsilon'])
    slow_loss=torch.maximum(ratio*cost,clip*cost).mean()+c['value_coef']*(actor.model.cost_critic(b['costs'])-y).square().mean()
    sg=torch.autograd.grad(slow_loss,params,allow_unused=True)
    group=lambda gs,prefix:norm([g for (name,_),g in zip(named,gs) if name.startswith(prefix)])
    cross_fast_slow=norm([g for (name,_),g in zip(named,fg) if name.startswith(('slow_head','cost_critic'))])
    cross_slow_fast=norm([g for (name,_),g in zip(named,sg) if name.startswith(('encoder','fast_head','idle_head','reward_critic'))])
    dot=sum(float((a*bb).sum()) for a,bb in zip(fg,sg) if a is not None and bb is not None)
    cosine=dot/(norm(fg)*norm(sg)) if norm(fg)*norm(sg)>0 else None
    ps=torch.tensor(probabilities,dtype=torch.float32);score=torch.nn.functional.one_hot(actions,5)-ps
    rf=-reward[:,None]*score/n;cf=cost[:,None]*score/n
    cos_logits=float((rf*cf).sum()/(rf.norm()*cf.norm())) if rf.norm()*cf.norm()>0 else None
    increment=torch.tensor([[tr[j]['increments'].get(f,0.) for f in o.flow_order]+[0.]*(4-len(o.flow_order)) for j,o in enumerate(observations)])
    nxt=torch.cat([pred[1:],torch.zeros_like(pred[:1])],0)
    td=increment+nxt-pred  # Diagnostic only; this critic was trained on MC returns.
    flows={}
    for j,f in enumerate(observations[0].flow_order):
        flows[f]=dict(target_mean=float(y[:,j].mean()),target_variance=float(y[:,j].var(unbiased=False)),
            prediction_mean=float(pred[:,j].mean()),MSE=float((y[:,j]-pred[:,j]).square().mean()),
            explained_variance=explained(y[:,j],pred[:,j]),one_step_TD_RMSE=float(td[:,j].square().mean().sqrt()))
    def distribution(x):
        return dict(mean=float(x.mean()),sd=float(x.std(unbiased=False)),min=float(x.min()),max=float(x.max()),
            positive_fraction=float((x>0).float().mean()),negative_fraction=float((x<0).float().mean()),
            fraction_abs_over_3sd=float((x.abs()>3*x.std(unbiased=False).clamp_min(1e-8)).float().mean()))
    if before!=actor.parameter_digest():raise AssertionError('diagnostic mutated model')
    return dict(scope='last checkpoint on frozen greedy evaluation trajectory; NOT historical training gradient reconstruction',
        model_parameters_unchanged=True,MC_critic=flows,reward_advantage=distribution(reward),constraint_advantage=distribution(cost),
        gradient=dict(fast_norm=norm(fg),slow_norm=norm(sg),fast_encoder=group(fg,'encoder'),fast_packet_head=group(fg,'fast_head'),
            fast_idle_head=group(fg,'idle_head'),slow_debt_head=group(sg,'slow_head'),slow_cost_critic=group(sg,'cost_critic'),
            fast_into_slow_norm=cross_fast_slow,slow_into_fast_norm=cross_slow_fast,parameter_cosine=cosine,
            action_logit_objective_cosine=cos_logits),reward_scale=float(scale),
        TD_scope='undiscounted one-step residual for diagnosis, not the implemented learning target')
