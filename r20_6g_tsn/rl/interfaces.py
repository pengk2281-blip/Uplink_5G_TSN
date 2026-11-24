"""Immutable actor/critic input: only the existing causal Scheduler Context."""
from dataclasses import dataclass
import json
import math
from pathlib import Path
from ..baselines.base_scheduler import choose

CONFIG_PATH = Path(__file__).resolve().parents[1] / 'configs/stage6_ppo.json'


def load_rl_config(path=CONFIG_PATH):
    c = json.loads(Path(path).read_text(encoding='utf-8'))
    if (c['contract_id'] != 'G6-PPO-v1' or c['virtual_queue'] is not False
        or c['reward'] != 'new_actual_on_time_deliveries'
        or c['decision_clock'] != 'every_UL_opportunity_including_empty'
        or c['discount_unit'] != 'UL_decision_step_not_CQF_cycle_or_ms'):
        raise ValueError('unapproved RL contract/reward/clock')
    for k in ('max_candidates', 'hidden_dim', 'num_layers', 'minibatch_size',
              'update_epochs', 'episodes', 'packets_per_episode'):
        if type(c[k]) is not int or c[k] <= 0:
            raise ValueError('positive integer required: ' + k)
    if c['observation_dim'] != 7 + 6*c['max_candidates'] or c['action_dim'] != 1+c['max_candidates']:
        raise ValueError('inconsistent observation/action dimensions')
    for k in ('gamma', 'gae_lambda', 'clip_epsilon'):
        if not isinstance(c[k], (int, float)) or isinstance(c[k], bool) or not 0 < c[k] <= 1:
            raise ValueError('invalid probability/coefficient: ' + k)
    for k in ('learning_rate', 'adam_eps', 'max_grad_norm', 'value_coef', 'entropy_coef'):
        if not isinstance(c[k], (int, float)) or isinstance(c[k], bool) or not math.isfinite(c[k]) or c[k] <= 0:
            raise ValueError('positive finite hyperparameter required: ' + k)
    if c['checkpoint_selection'] != 'last_not_best' or c['device'] != 'cpu_single_thread_deterministic':
        raise ValueError('this acceptance recipe uses deterministic CPU and last checkpoint')
    return c


@dataclass(frozen=True)
class Observation:
    tick: int
    features: tuple[float, ...]
    action_mask: tuple[bool, ...]
    candidate_ids: tuple[str, ...]
    opportunity_id: str | None


def observe(context, config, rl_config, *, terminal_tick=0):
    k = rl_config['max_candidates']
    if context is None:
        return Observation(terminal_tick, (0.0,)*rl_config['observation_dim'],
                           (True,)+(False,)*k, (), None)
    if len(context.candidates) > k:
        # No hidden top-k heuristic or dropped packet candidates.
        raise ValueError('candidate count exceeds registered finite interface')
    last = context.feedback_history[-1] if context.feedback_history else None
    d = config.deadline_ticks
    values = [context.tick % config.calendar_period_ticks / config.calendar_period_ticks,
        (context.tick-config.cqf_phase_ticks) % config.cqf_cycle_ticks / config.cqf_cycle_ticks,
        (context.end_tick-context.tick)/d, context.budget_bits/config.windows[0].budget_bits,
        context.local_queue_packets/k, (1.0 if last.success else -1.0) if last else 0.0,
        (context.tick-last.tick)/d if last else 0.0]
    for p in context.candidates:
        values.extend((1.0, (p.deadline_tick-context.tick)/d,
            (context.tick-p.generation_tick)/d, (context.tick-p.ready_tick)/d,
            p.attempt_count/config.max_attempts, p.pdu_bits/context.budget_bits))
    values.extend([0.0]*6*(k-len(context.candidates)))
    return Observation(context.tick, tuple(values),
        (True,)+(True,)*len(context.candidates)+(False,)*(k-len(context.candidates)),
        tuple(p.packet_id for p in context.candidates), context.opportunity_id)


def to_decision(context, observation, action):
    if type(action) is not int or not 0 <= action < len(observation.action_mask):
        raise ValueError('invalid_action_type_or_index')
    if not observation.action_mask[action]:
        raise ValueError('masked_action')
    if context.opportunity_id != observation.opportunity_id or context.tick != observation.tick:
        raise ValueError('stale_observation')
    if tuple(p.packet_id for p in context.candidates) != observation.candidate_ids:
        raise ValueError('candidate_mapping_changed')
    return choose(context, None if action == 0 else context.candidates[action-1],
                  'masked_PPO_UL_selection')


def gae(rewards, values, terminated, gamma, lam, *, bootstrap_value=0.0):
    """Independent scalar GAE used by optional numerical backend; no clock alias."""
    if not (len(rewards) == len(values) == len(terminated)):
        raise ValueError('trajectory lengths differ')
    advantages = [0.0]*len(rewards)
    carry = 0.0
    for i in range(len(rewards)-1, -1, -1):
        continuation = 0.0 if terminated[i] else 1.0
        next_value = values[i+1] if i+1 < len(values) else bootstrap_value
        delta = rewards[i]+gamma*next_value*continuation-values[i]
        carry = delta+gamma*lam*continuation*carry
        advantages[i] = carry
    return advantages, [a+v for a,v in zip(advantages, values)]
