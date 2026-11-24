"""Same-information comparison interface; no new baseline algorithm training."""
from dataclasses import dataclass, replace
from fractions import Fraction as F
from typing import Protocol


@dataclass(frozen=True)
class SharedDecisionView:
    context: object
    observation: object
    opportunity: object


class SharedController(Protocol):
    def select_shared(self, view: SharedDecisionView): ...


def replace_average_signal(obs, signal):
    """Retain EXACT same class, Y, timer, pending state, H and O.

    E/C are dimensionless excess-rate signals (one-packet normalization). Their
    scale is explicitly different from accumulated debt, never called a queue.
    """
    if signal not in ('Z', 'EWMA', 'cumulative'):
        raise ValueError('unknown historical representation')
    if signal == 'Z': return obs
    views = []
    for v in obs.flows:
        rate = v.ewma if signal == 'EWMA' else (F(v.M, v.N) if v.N else F(0))
        views.append(replace(v, Z=max(F(0), rate-v.contract.epsilon)))
    return replace(obs, flows=tuple(views))


class GuidanceRule:
    """Explicit RULE comparator; never passed off as the learned actor."""
    def __init__(self, actor, signal='Z', use_O=True):
        self.actor, self.signal, self.use_O = actor, signal, use_O
    def select_shared(self, view):
        obs = replace_average_signal(view.observation, self.signal)
        out = self.actor(obs, view.opportunity, view.context)
        scores = out['guidance'].detach().tolist()
        if not self.use_O:
            lookup = {v.contract.flow_id:v.Z for v in obs.flows}
            flow = {p.packet_id:p.flow_id for p in obs.packets}
            scores = [float(lookup[flow[a]]) if a != 'idle' else 0 for a in view.opportunity.action_ids]
        legal = [j for j, ok in enumerate(view.opportunity.legal_mask) if ok]
        best = max(scores[j] for j in legal)
        return view.opportunity.action_ids[next(j for j in legal if scores[j] == best)]


class NativeSchedulerView:
    """Wrap frozen EDF/FIFO/FDRS/PPO adapters without changing native logic.

    Extra information is offered uniformly but a legacy policy may ignore it.
    Matched-information E/C above, not old31-D PPO, isolate representation.
    """
    def __init__(self, scheduler): self.scheduler = scheduler
    def select_shared(self, view): return self.scheduler.select(view.context)


INTERFACES = {
    'PPO':'NativeSchedulerView; frozen native input projection',
    'PPO+H':'NativeSchedulerView + immutable H legality intersection',
    'old Z-PPO':'NativeSchedulerView; historical inputs/checkpoints unchanged',
    'Z+H':'GuidanceRule(use_O=False)', 'Z+H+O':'GuidanceRule(use_O=True)',
    'EWMA+O':'GuidanceRule(signal=EWMA); same heterogeneous Y/class/timer/O',
    'cumulative+O':'GuidanceRule(signal=cumulative); same heterogeneous Y/class/timer/O',
    'EDF':'NativeSchedulerView', 'FIFO':'NativeSchedulerView',
    'FDRS':'NativeSchedulerView; paper-level reimplementation; R1 assumption retained',
    'exact DP':'offline teacher only; no actor/online import; small-state reference'}
