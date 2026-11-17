"""Frozen episodic PPO with public ten-flow Lagrange signal; no extra paths."""
from dataclasses import dataclass
import math

import numpy as np
import torch

from .data import spec
from ..thesis_batch_guidance_v2.interfaces import (Policy, FLOW_IDS, parameter_sha,
                                                  terminal_signals, multiplier_step)


@dataclass
class Trajectory:
    data: list
    choices: list
    logprobs: list
    logvectors: list
    values: list
    terminal_obs: object


def ppo_terms(logits, choices, old_logprobs, advantages):
    cfg = spec()['ppo']
    selected = torch.stack([torch.log_softmax(z,0)[a] for z,a in zip(logits,choices)])
    old = torch.as_tensor(old_logprobs,dtype=torch.float64)
    adv = torch.as_tensor(advantages,dtype=torch.float64)
    ratio = torch.exp(selected-old)
    loss = -torch.minimum(ratio*adv,torch.clamp(ratio,1-cfg['clip_ratio'],1+cfg['clip_ratio'])*adv).sum()/cfg['actor_normalizer']
    return loss,ratio,selected


class Learner:
    def __init__(self, seed, budget):
        self.model = Policy(seed)
        self.optimizer = torch.optim.Adam(self.model.parameters(),lr=spec()['ppo']['learning_rate'])
        self.multipliers = {f:0. for f in FLOW_IDS}
        self.updates = 0
        self.episodes = 0
        budget.optimizer_constructions += 1

    def update(self, trajectory, reference, budget, check_first=False):
        cfg = spec()['ppo']
        signals = terminal_signals(trajectory.terminal_obs,reference,self.multipliers)
        target = torch.full((len(trajectory.data),),signals['lagrangian'],dtype=torch.float64)
        advantages = target-torch.as_tensor(trajectory.values,dtype=torch.float64)
        before = parameter_sha(self.model)
        before_dual = dict(self.multipliers)
        logs, first_check = [], None
        for epoch in range(cfg['epochs_per_episode']):
            budget.check()
            pairs = [self.model(data) for data in trajectory.data]
            logits = [p[0] for p in pairs]
            values = torch.stack([p[1] for p in pairs])
            actor,ratio,new_selected = ppo_terms(logits,trajectory.choices,trajectory.logprobs,advantages)
            critic = ((values-target)**2).mean()
            loss = actor+cfg['value_coefficient']*critic
            if not torch.isfinite(loss):
                raise ValueError('nonfinite PPO objective')
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            parameters = dict(self.model.named_parameters())
            if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in parameters.values()):
                raise ValueError('nonfinite gradient')
            actor_head_grad = float(torch.linalg.vector_norm(self.model.actor[-1].weight.grad))
            critic_head_grad = float(torch.linalg.vector_norm(self.model.value[-1].weight.grad))
            norm = float(torch.nn.utils.clip_grad_norm_(self.model.parameters(),cfg['gradient_norm']))
            verify = check_first and epoch == 0
            old_values = {n:p.detach().clone() for n,p in parameters.items()} if verify else None
            gradients = {n:p.grad.detach().clone() for n,p in parameters.items() if p.grad is not None} if verify else None
            budget.check_update()
            self.optimizer.step()
            self.updates += 1
            budget.note_update()
            if any(not torch.isfinite(p).all() for p in parameters.values()):
                raise ValueError('nonfinite updated parameter')
            if verify:
                errors = []
                for name,g in gradients.items():
                    expected = old_values[name]-cfg['learning_rate']*g/(torch.abs(g)+self.optimizer.defaults['eps'])
                    errors.append(float((parameters[name].detach()-expected).abs().max()))
                first_check = {'max_first_Adam_equation_error':max(errors),
                               'actor_head_gradient':actor_head_grad,'critic_head_gradient':critic_head_grad,
                               'all_steps_one':all(int(state['step']) == 1 for state in self.optimizer.state.values()),
                               'parameter_changed':parameter_sha(self.model) != before,
                               'cumulative_actual_updates':budget.updates}
                if max(errors) > 1e-12 or actor_head_grad <= 0 or critic_head_grad <= 0 or not first_check['all_steps_one'] or not first_check['parameter_changed']:
                    raise AssertionError('first actual Adam update mechanism check')
            with torch.no_grad():
                entropy = float(torch.stack([-(torch.softmax(z,0)*torch.log_softmax(z,0)).sum() for z in logits]).mean())
                kl = float(torch.stack([torch.sum(torch.exp(old)*(old-torch.log_softmax(z,0)))
                                        for old,z in zip(trajectory.logvectors,logits)]).mean())
                clip_fraction = float(((ratio-1).abs() > cfg['clip_ratio']).double().mean())
            logs.append({'epoch':epoch+1,'actor':float(actor.detach()),'critic':float(critic.detach()),
                         'loss':float(loss.detach()),'entropy':entropy,'full_categorical_KL':kl,
                         'clip_fraction':clip_fraction,'gradient_norm_before_clip':norm,
                         'actor_head_gradient':actor_head_grad,'critic_head_gradient':critic_head_grad,
                         'advantage_mean':float(advantages.mean()),
                         'advantage_std':float(advantages.std(unbiased=False)),
                         'terminal_lagrangian':signals['lagrangian']})
            if not all(math.isfinite(v) for log in logs[-1:] for v in log.values()):
                raise ValueError('nonfinite optimizer diagnostics')
        self.multipliers = multiplier_step(self.multipliers,signals['flow'],reference,cfg['dual_step'])
        self.episodes += 1
        after = parameter_sha(self.model)
        if self.updates != self.episodes*4:
            raise ValueError('actual update count inconsistent')
        return {'episode':self.episodes,'update_count':self.updates,'before_sha256':before,'after_sha256':after,
                'raw_terminal':signals['raw'],'flow':signals['flow'],
                'constraint_components':signals['constraint_components'],'multipliers_before':before_dual,
                'multipliers_after':self.multipliers,'epochs':logs,'first_update_check':first_check}
