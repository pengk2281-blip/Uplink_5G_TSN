"""One discrete causal control variate; no added critic/network or logit prior.

Action-dependent baselines REQUIRE the exact expected-q gradient correction.
The identity holds on-policy before clipping. PPO clipping is an approximation.
"""
import hashlib
import io
import math
import torch
from torch import nn
from .ppo_runtime import PPO
from .constraint_active_runtime import numerical_config,per_flow_returns
from r20_6g_tsn.rl.interfaces import gae


def config():
    c=numerical_config(); c.update(identity='G8-VQ-INTERFACE-v1',pressure='log1p',
        constraint_interface='packet_decomposed_complete_returns_plus_corrected_discrete_control_variate')
    return c


def control_variate_checks():
    logits=torch.tensor([.3,-.4],dtype=torch.float64,requires_grad=True);pi=logits.softmax(0)
    G=torch.tensor([.9,-.1],dtype=torch.float64);q=torch.tensor([.4,-.2],dtype=torch.float64)
    a=torch.autograd.grad((pi*G).sum(),logits,retain_graph=True)[0]
    surrogate=(pi.detach()*pi.log()*(G-q)).sum()+(pi*q).sum()
    b=torch.autograd.grad(surrogate,logits,retain_graph=True)[0]
    wrong=(pi.detach()*pi.log()*(G-q)).sum();c=torch.autograd.grad(wrong,logits)[0]
    return dict(corrected_identity=bool(torch.allclose(a,b,atol=1e-12)),
        uncorrected_biased=not bool(torch.allclose(a,c)),max_error=float((a-b).abs().max()))


def credit_values(trajectory,version='Z2'):
    returns=per_flow_returns(trajectory); raw=[]; adjusted=[]; qrows=[]
    for step,G in zip(trajectory,returns):
        cost=sum(w*G.get(f,0.) for f,w in step['weights'].items())
        q=step['q_actions']; expected=sum(p*x for p,x in zip(step['probabilities'],q))
        baseline=step['known_fixed_cost']
        raw.append(cost); qrows.append(q)
        adjusted.append(cost-baseline-(q[step['action']] if version=='Z2' else expected))
    return raw,adjusted,qrows


class InterfacePPO(PPO):
    def __init__(self,*,seed=42,arm='L2_Z',version='Z2'):
        if arm not in ['L1','L2_Z','L2_E','L2_C'] or version not in ['Z1','Z2']: raise ValueError('unknown candidate')
        super().__init__(config(),seed=seed); self.arm=arm; self.version=version

    def update(self,trajectory):
        if self.arm=='L1': return super().update(trajectory)
        raw,cost,qrows=credit_values(trajectory,self.version)
        c=self.config; features,masks=self._inputs([r['observation'] for r in trajectory])
        actions=torch.tensor([r['action'] for r in trajectory],dtype=torch.long)
        if not masks[torch.arange(len(actions)),actions].all(): raise ValueError('masked action')
        old_log=torch.tensor([r['log_prob'] for r in trajectory])
        adv,returns=gae([r['reward'] for r in trajectory],[r['value'] for r in trajectory],
            [r['terminated'] for r in trajectory],c['gamma'],c['gae_lambda'],bootstrap_value=0.)
        reward=torch.tensor(adv,dtype=torch.float32); scale=reward.std(unbiased=False).clamp_min(1e-8)
        reward=(reward-reward.mean())/scale
        residual=torch.tensor(cost,dtype=torch.float32)/scale
        q=torch.tensor(qrows,dtype=torch.float32)/scale
        old_probs=torch.tensor([r['probabilities'] for r in trajectory],dtype=torch.float32)
        old_expected=(old_probs*q).sum(-1)
        targets=torch.tensor(returns,dtype=torch.float32); logs=[]
        # This is label/advantage dispersion, NOT empirical gradient covariance.
        dispersion=dict(raw_cost_sd=float(torch.tensor(raw).std(unbiased=False)),
            residual_cost_sd=float(torch.tensor(cost).std(unbiased=False)))
        for _ in range(c['update_epochs']):
            indices=torch.randperm(len(trajectory))
            for start in range(0,len(indices),c['minibatch_size']):
                b=indices[start:start+c['minibatch_size']]
                dist,value=self.model(features[b],masks[b]); ratio=(dist.log_prob(actions[b])-old_log[b]).exp()
                clipped=ratio.clamp(1-c['clip_epsilon'],1+c['clip_epsilon'])
                policy=-torch.minimum(ratio*reward[b],clipped*reward[b]).mean()
                correction=((dist.probs*q[b]).sum(-1)-old_expected[b]).mean() if self.version=='Z2' else torch.tensor(0.)
                constraint=torch.maximum(ratio*residual[b],clipped*residual[b]).mean()+correction
                value_loss=(value-targets[b]).square().mean(); entropy=dist.entropy().mean()
                loss=policy+constraint+c['value_coef']*value_loss-c['entropy_coef']*entropy
                if not torch.isfinite(loss): raise FloatingPointError('nonfinite surrogate')
                self.optimizer.zero_grad(); loss.backward()
                norm=nn.utils.clip_grad_norm_(self.model.parameters(),c['max_grad_norm'])
                if not torch.isfinite(norm): raise FloatingPointError('nonfinite gradient')
                self.optimizer.step(); self.updates+=1
                row=dict(loss=float(loss.detach()),policy_loss=float(policy.detach()),
                    constraint_loss=float(constraint.detach()),correction=float(correction.detach()),
                    value_loss=float(value_loss.detach()),entropy=float(entropy.detach()),gradient_norm=float(norm),
                    reward_scale=float(scale),max_abs_cost_advantage=float(residual.abs().max()),update=self.updates,**dispersion)
                if not all(math.isfinite(v) for v in row.values()): raise FloatingPointError('nonfinite log')
                logs.append(row)
        return logs

    def save(self,path,bindings):
        p=dict(format='G8-VQ-INTERFACE-v1',config=self.config,arm=self.arm,version=self.version,seed=self.seed,
            model=self.model.state_dict(),optimizer=self.optimizer.state_dict(),rng=torch.get_rng_state(),
            updates=self.updates,bindings=bindings,checkpoint_selection='last_not_best')
        buffer=io.BytesIO(); torch.save(p,buffer); path.parent.mkdir(parents=True,exist_ok=True)
        path.write_bytes(buffer.getvalue()); return hashlib.sha256(buffer.getvalue()).hexdigest()

    @classmethod
    def load(cls,path,*,expected_bindings):
        p=torch.load(path,map_location='cpu',weights_only=True)
        if p['format']!='G8-VQ-INTERFACE-v1' or p['config']!=config() or p['bindings']!=expected_bindings:
            raise ValueError('foreign/stale interface checkpoint')
        obj=cls(seed=p['seed'],arm=p['arm'],version=p['version']); obj.model.load_state_dict(p['model'])
        obj.optimizer.load_state_dict(p['optimizer']); obj.updates=p['updates']; torch.set_rng_state(p['rng']); return obj
