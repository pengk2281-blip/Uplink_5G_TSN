"""Pure control-occasion TD(0) design, with no environment or optimizer access.

Gamma=1 is the undiscounted complete-delivery objective. One sample consists
of every same-tick physical macro action through its actual advance record.
Each macro log probability already includes root plus conditional child.
This changes the learning estimator/sample unit, not the physical menu.
"""
from dataclasses import dataclass
from fractions import Fraction
import math
from numbers import Real


def _number(value):
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(float(value)):
        raise ValueError('finite numeric value required')
    return value if isinstance(value, Fraction) else Fraction(value)


@dataclass(frozen=True)
class ControlOccasion:
    tick: int
    next_tick: int
    indices: tuple
    dg_count: int
    reward: Fraction
    log_prob: float | None
    terminal: bool


def group_control_occasions(rows, rewards=None, *, end_tick, max_dg=8):
    """Group a complete ordered action log without selecting/replaying actions.

    ``rewards`` are per-macro endpoint rewards from the independent credit
    ledger. None uses recorded rewards (zero if absent) for structural audits.
    Logs with no probabilities are valid for grouping only; partially missing
    probabilities are rejected. A forced, sole advance is still a real record.
    Exact rational summation preserves the represented input reward total.
    """
    if not rows or type(end_tick) is not int or max_dg != 8:
        raise ValueError('complete log, integer endpoint, and frozen eight-DG limit required')
    ticks = [r['tick'] for r in rows]
    if any(type(t) is not int or t < 0 for t in ticks) or ticks != sorted(ticks) or ticks[-1] >= end_tick:
        raise ValueError('invalid half-open action timeline')
    if rewards is None:
        rewards = [r.get('reward', 0) for r in rows]
    if len(rewards) != len(rows):
        raise ValueError('one endpoint reward per macro action required')
    rewards = tuple(_number(r) for r in rewards)
    probabilities_present = ['log_prob' in row for row in rows]
    if any(probabilities_present) and not all(probabilities_present):
        raise ValueError('partially missing macro probabilities')
    with_probabilities = all(probabilities_present)
    out = []
    start = 0
    while start < len(rows):
        stop = start + 1
        while stop < len(rows) and ticks[stop] == ticks[start]:
            stop += 1
        part = rows[start:stop]
        if part[-1]['kind'] != 'advance' or any(r['kind'] == 'advance' for r in part[:-1]):
            raise ValueError('each control occasion must end with exactly one actual advance')
        if any(r['kind'] not in ('small', 'full', 'recovery', 'advance') for r in part):
            raise ValueError('unknown physical macro action kind')
        count = len(part)-1
        if count > max_dg:
            raise ValueError('more than eight DG commits at one control occasion')
        for used, row in enumerate(part):
            if 'used' in row and row['used'] != used:
                raise ValueError('DCI used counter disagrees with complete occasion')
        logs = []
        if with_probabilities:
            for row in part:
                value = float(row['log_prob'])
                if not math.isfinite(value):
                    raise ValueError('nonfinite macro probability')
                logs.append(value)
        out.append(ControlOccasion(ticks[start], ticks[stop] if stop < len(rows) else end_tick,
            tuple(range(start, stop)), count, sum(rewards[start:stop], Fraction(0)),
            math.fsum(logs) if with_probabilities else None, stop == len(rows)))
        start = stop
    if sum((x.reward for x in out), Fraction(0)) != sum(rewards, Fraction(0)):
        raise AssertionError('grouping changed endpoint reward')
    return tuple(out)


def td0_targets(rewards, old_values, terminals):
    """Undiscounted targets for ONE complete episode, no optimization.

    old_values[k] is the frozen critic at the beginning of control occasion k.
    Interior bootstrap uses old_values[k+1]; the actual final endpoint is zero.
    The caller must detach these numeric old-policy targets in any future
    learner. Truncated trajectories are rejected, not treated as terminal.
    """
    if not rewards or len(rewards) != len(old_values) or len(rewards) != len(terminals):
        raise ValueError('aligned nonempty complete episode required')
    if any(type(t) is not bool for t in terminals) or terminals[-1] is not True or any(terminals[:-1]):
        raise ValueError('only the complete final endpoint may terminate')
    rewards = tuple(_number(r) for r in rewards)
    values = tuple(_number(v) for v in old_values)
    targets = tuple(reward + (Fraction(0) if terminal else values[k+1])
                    for k, (reward, terminal) in enumerate(zip(rewards, terminals)))
    advantages = tuple(target-value for target, value in zip(targets, values))
    return targets, advantages


def joint_clipped_objective(new_macro_log_probs, old_macro_log_probs, advantage, *, clip_epsilon):
    """One whole-occasion likelihood ratio and ONE PPO clip, pure arithmetic.

    Every provided log probability is already root+child for one macro action;
    no stage or commit is separately clipped. No learning-rate/default epsilon
    is supplied, and no optimizer or network is constructed.
    """
    if not new_macro_log_probs or len(new_macro_log_probs) != len(old_macro_log_probs):
        raise ValueError('aligned nonempty complete occasion probabilities required')
    if not 0 < clip_epsilon < 1 or not math.isfinite(float(clip_epsilon)):
        raise ValueError('explicit finite clip epsilon in (0,1) required')
    new = [float(x) for x in new_macro_log_probs]
    old = [float(x) for x in old_macro_log_probs]
    if not all(math.isfinite(x) for x in new+old):
        raise ValueError('nonfinite log probability')
    advantage = float(_number(advantage))
    log_ratio = math.fsum(new)-math.fsum(old)
    ratio = math.exp(log_ratio)
    if not math.isfinite(ratio):
        raise ValueError('nonfinite joint likelihood ratio')
    clipped = max(1-clip_epsilon, min(1+clip_epsilon, ratio))
    surrogate = min(ratio*advantage, clipped*advantage)
    return dict(log_ratio=log_ratio, ratio=ratio, clipped_ratio=clipped,
                surrogate=surrogate, policy_loss=-surrogate)


def require_training_role(role):
    """A role check only; never a substitute for hashes or authorization."""
    if not isinstance(role, str) or not role.startswith('TRAIN/'):
        raise ValueError('evaluation/unknown labels cannot train')
