"""Matched PPO, explicit undiscounted cost surrogate; no stability guarantee."""
import hashlib
import io
import math
import torch
from torch import nn
from .constraint_final_runtime import ConstraintPPO, numerical_config
from r20_6g_tsn.mechanisms.vq_guidance import MAPPING, GUIDED
from r20_6g_tsn.rl.interfaces import gae


def cost_returns(costs, terminated):
    if len(costs) != len(terminated) or not costs or not terminated[-1]:
        raise ValueError('constraint credit requires complete drained trajectory')
    result = [0.0]*len(costs)
    total = 0.0
    for index in reversed(range(len(costs))):
        if not math.isfinite(costs[index]):
            raise ValueError('non-finite cost')
        if terminated[index]:
            total = 0.0
        total += costs[index]
        result[index] = total
    return result


def clipped_cost(ratio, advantage, clip=.1):
    return max(ratio*advantage, min(1+clip,max(1-clip,ratio))*advantage)


class GuidancePPO(ConstraintPPO):
    def __init__(self, *, seed=42, variant='G_Z'):
        if variant not in MAPPING:
            raise ValueError('unknown guidance variant')
        super().__init__(seed=seed)
        self.variant = variant

    def update(self, trajectory):
        if self.variant not in GUIDED:
            return super().update(trajectory)
        if not trajectory or not trajectory[-1]['terminated']:
            raise ValueError('complete drained episode required')
        c = self.config
        features, masks = self._inputs([r['observation'] for r in trajectory])
        actions = torch.tensor([r['action'] for r in trajectory], dtype=torch.long)
        if not masks[torch.arange(len(actions)), actions].all():
            raise ValueError('masked action in replay')
        old_log = torch.tensor([r['log_prob'] for r in trajectory], dtype=torch.float32)
        adv, returns = gae([r['reward'] for r in trajectory], [r['value'] for r in trajectory],
            [r['terminated'] for r in trajectory], c['gamma'], c['gae_lambda'], bootstrap_value=0.0)
        raw_reward_adv = torch.tensor(adv, dtype=torch.float32)
        scale = raw_reward_adv.std(unbiased=False).clamp_min(1e-8)
        reward_adv = (raw_reward_adv-raw_reward_adv.mean())/scale
        costs = cost_returns([r['constraint_cost'] for r in trajectory],
                             [r['terminated'] for r in trajectory])
        raw_cost_adv = torch.tensor(costs, dtype=torch.float32)
        cost_adv = (raw_cost_adv-raw_cost_adv.mean())/scale
        targets = torch.tensor(returns, dtype=torch.float32)
        log = []
        for _ in range(c['update_epochs']):
            indices = torch.randperm(len(trajectory))
            for start in range(0, len(indices), c['minibatch_size']):
                batch = indices[start:start+c['minibatch_size']]
                dist, value = self.model(features[batch], masks[batch])
                ratio = (dist.log_prob(actions[batch])-old_log[batch]).exp()
                clipped = ratio.clamp(1-c['clip_epsilon'],1+c['clip_epsilon'])
                policy_loss = -torch.minimum(ratio*reward_adv[batch],clipped*reward_adv[batch]).mean()
                constraint_loss = torch.maximum(ratio*cost_adv[batch],clipped*cost_adv[batch]).mean()
                value_loss = (value-targets[batch]).square().mean()
                entropy = dist.entropy().mean()
                loss = policy_loss+constraint_loss+c['value_coef']*value_loss-c['entropy_coef']*entropy
                if not torch.isfinite(loss):
                    raise FloatingPointError('non-finite explicit-cost objective')
                self.optimizer.zero_grad(); loss.backward()
                norm = nn.utils.clip_grad_norm_(self.model.parameters(),c['max_grad_norm'])
                if not torch.isfinite(norm):
                    raise FloatingPointError('non-finite explicit-cost gradient')
                self.optimizer.step(); self.updates += 1
                row = dict(loss=float(loss.detach()),policy_loss=float(policy_loss.detach()),
                    constraint_loss=float(constraint_loss.detach()),value_loss=float(value_loss.detach()),
                    entropy=float(entropy.detach()),gradient_norm=float(norm),update=self.updates,
                    shared_advantage_scale=float(scale),max_abs_cost_advantage=float(cost_adv.abs().max()))
                if not all(math.isfinite(v) for v in row.values()):
                    raise FloatingPointError('non-finite log')
                log.append(row)
        return log

    def save(self, path, bindings):
        payload = dict(format='G8-VQ-GUIDANCE-v1',config=self.config,seed=self.seed,variant=self.variant,
            model=self.model.state_dict(),optimizer=self.optimizer.state_dict(),rng=torch.get_rng_state(),
            updates=self.updates,bindings=dict(bindings),checkpoint_selection='last_not_best',
            torch_version=str(torch.__version__),constraint_discount=1,tradeoff_V=1)
        buffer = io.BytesIO(); torch.save(payload,buffer)
        path.parent.mkdir(parents=True,exist_ok=True); path.write_bytes(buffer.getvalue())
        return hashlib.sha256(buffer.getvalue()).hexdigest()

    @classmethod
    def load(cls, path, *, expected_bindings):
        p = torch.load(path,map_location='cpu',weights_only=True)
        if (p.get('format')!='G8-VQ-GUIDANCE-v1' or p['config']!=numerical_config()
                or p['bindings']!=expected_bindings or p['variant']!=expected_bindings['variant']):
            raise ValueError('foreign/stale guidance checkpoint')
        obj = cls(seed=p['seed'],variant=p['variant']); obj.model.load_state_dict(p['model'])
        obj.optimizer.load_state_dict(p['optimizer']); obj.updates=p['updates']; torch.set_rng_state(p['rng'])
        return obj
