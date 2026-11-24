"""Decision-time projected debt multipliers; finite PPO approximation, not CPO."""
import hashlib
import io
import math
import torch
from torch import nn
from .ppo_runtime import PPO
from r20_6g_tsn.rl.interfaces import gae,load_rl_config
from r20_6g_tsn.mechanisms.constraint_active import ARMS,GUIDED


def numerical_config():
    c = dict(load_rl_config()); c.update(observation_dim=39,
        identity='G8-CONSTRAINT-ACTIVE-v1',virtual_queue='arm-specific',
        history_slots=4,epsilon_slots=4,logit_prior=False,constraint_discount=1)
    return c


def per_flow_returns(trajectory):
    if not trajectory or not trajectory[-1]['terminated']:
        raise ValueError('constraint returns require full drain')
    result = [None]*len(trajectory); running = {}
    for j in reversed(range(len(trajectory))):
        if trajectory[j]['terminated']: running = {}
        for f,g in trajectory[j]['increments'].items():
            if not math.isfinite(g): raise ValueError('nonfinite cost')
            running[f] = running.get(f,0.)+g
        result[j] = dict(running)
    return result


def dynamic_advantages(trajectory,baseline):
    returns = per_flow_returns(trajectory)
    # All multipliers were recorded BEFORE the action. No terminal debt repricing.
    advantages = [sum(w*(r.get(f,0.)-baseline.get(f,0.)) for f,w in step['weights'].items())
                  for step,r in zip(trajectory,returns)]
    return advantages,returns


class ActivePPO(PPO):
    def __init__(self,*,seed=42,arm='L2_Z'):
        if arm not in ARMS: raise ValueError('unknown arm')
        super().__init__(numerical_config(),seed=seed)
        self.arm = arm; self.past_baseline = {}; self.past_episodes = 0

    def update(self,trajectory):
        if self.arm not in GUIDED: return super().update(trajectory)
        raw_cost,flow_returns = dynamic_advantages(trajectory,self.past_baseline)
        c = self.config; features,masks = self._inputs([r['observation'] for r in trajectory])
        actions = torch.tensor([r['action'] for r in trajectory],dtype=torch.long)
        if not masks[torch.arange(len(actions)),actions].all(): raise ValueError('masked action')
        old_log = torch.tensor([r['log_prob'] for r in trajectory],dtype=torch.float32)
        adv,returns = gae([r['reward'] for r in trajectory],[r['value'] for r in trajectory],
            [r['terminated'] for r in trajectory],c['gamma'],c['gae_lambda'],bootstrap_value=0.)
        reward_adv = torch.tensor(adv,dtype=torch.float32)
        scale = reward_adv.std(unbiased=False).clamp_min(1e-8)
        reward_adv = (reward_adv-reward_adv.mean())/scale
        cost_adv = torch.tensor(raw_cost,dtype=torch.float32)/scale
        targets = torch.tensor(returns,dtype=torch.float32); log = []
        for _ in range(c['update_epochs']):
            indices = torch.randperm(len(trajectory))
            for start in range(0,len(indices),c['minibatch_size']):
                b = indices[start:start+c['minibatch_size']]
                dist,value = self.model(features[b],masks[b])
                ratio = (dist.log_prob(actions[b])-old_log[b]).exp()
                clipped = ratio.clamp(1-c['clip_epsilon'],1+c['clip_epsilon'])
                policy_loss = -torch.minimum(ratio*reward_adv[b],clipped*reward_adv[b]).mean()
                constraint_loss = torch.maximum(ratio*cost_adv[b],clipped*cost_adv[b]).mean()
                value_loss = (value-targets[b]).square().mean(); entropy = dist.entropy().mean()
                loss = policy_loss+constraint_loss+c['value_coef']*value_loss-c['entropy_coef']*entropy
                if not torch.isfinite(loss): raise FloatingPointError('nonfinite constrained surrogate')
                self.optimizer.zero_grad(); loss.backward()
                norm = nn.utils.clip_grad_norm_(self.model.parameters(),c['max_grad_norm'])
                if not torch.isfinite(norm): raise FloatingPointError('nonfinite gradient')
                self.optimizer.step(); self.updates += 1
                row = dict(loss=float(loss.detach()),policy_loss=float(policy_loss.detach()),
                    constraint_loss=float(constraint_loss.detach()),value_loss=float(value_loss.detach()),
                    entropy=float(entropy.detach()),gradient_norm=float(norm),update=self.updates,
                    reward_scale=float(scale),max_abs_cost_advantage=float(cost_adv.abs().max()))
                if not all(math.isfinite(x) for x in row.values()): raise FloatingPointError('nonfinite log')
                log.append(row)
        # Past-only baseline: current episode never centers its own terminal cost away.
        flows = set().union(*(r.keys() for r in flow_returns))
        for f in flows:
            mean = sum(r.get(f,0.) for r in flow_returns)/len(flow_returns)
            self.past_baseline[f] = (self.past_baseline.get(f,0.)*self.past_episodes+mean)/(self.past_episodes+1)
        self.past_episodes += 1
        return log

    def save(self,path,bindings):
        payload = dict(format='G8-CONSTRAINT-ACTIVE-v1',config=self.config,seed=self.seed,arm=self.arm,
            model=self.model.state_dict(),optimizer=self.optimizer.state_dict(),rng=torch.get_rng_state(),
            updates=self.updates,bindings=bindings,past_baseline=self.past_baseline,past_episodes=self.past_episodes,
            checkpoint_selection='last_not_best')
        buffer = io.BytesIO(); torch.save(payload,buffer)
        path.parent.mkdir(parents=True,exist_ok=True); path.write_bytes(buffer.getvalue())
        return hashlib.sha256(buffer.getvalue()).hexdigest()

    @classmethod
    def load(cls,path,*,expected_bindings):
        p = torch.load(path,map_location='cpu',weights_only=True)
        if p['format'] != 'G8-CONSTRAINT-ACTIVE-v1' or p['config'] != numerical_config() or p['bindings'] != expected_bindings:
            raise ValueError('foreign/stale checkpoint')
        obj = cls(seed=p['seed'],arm=p['arm']); obj.model.load_state_dict(p['model'])
        obj.optimizer.load_state_dict(p['optimizer']); obj.updates = p['updates']
        obj.past_baseline = p['past_baseline']; obj.past_episodes = p['past_episodes']
        torch.set_rng_state(p['rng']); return obj
