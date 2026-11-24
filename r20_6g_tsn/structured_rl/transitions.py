"""Training-ready vector labels, recorded after causal outcomes; no learning.

One transition per actual UL decision. Report/delivery events at the next UL's
tick occur BEFORE that action, so settle in the just-completed transition.
The final transition remains open until complete physical/report FLUSH.
"""
from fractions import Fraction as F


class TransitionRecorder:
    def __init__(self, contracts):
        self.contracts={c.flow_id:c for c in contracts}
        self.transitions=[]; self.prelude=[]; self._labels=set(); self._rewarded=set()
        self.exogenous_deliveries=[]

    def action(self, now, action):
        if self.transitions:
            if now<=self.transitions[-1]['action_tick']:raise ValueError('decision clock must advance')
            self.transitions[-1]['end_tick']=now
        self.transitions.append(dict(action_tick=now,action=action,end_tick=None,
            on_time_reward=0,vector_costs=[],terminal=False))

    def delivery(self, pid, now, deadline):
        if pid in self._rewarded:raise ValueError('duplicate delivered reward')
        self._rewarded.add(pid)
        if now<=deadline:
            if not self.transitions:raise ValueError('radio delivery cannot precede its action')
            self.transitions[-1]['on_time_reward']+=1

    def report(self, row):
        key=(row['flow_id'],row['release_tick'])
        if key in self._labels:raise ValueError('duplicate constraint credit')
        self._labels.add(key);c=self.contracts[row['flow_id']]
        label=dict(row,time_normalized=row['time_channel']/c.period_ticks if c.has_time else None,
                   credit_rule='latest occurred UL decision before report release; no pre-outcome labels')
        if not self.transitions:self.prelude.append(label)
        else:self.transitions[-1]['vector_costs'].append(label)

    def exogenous_delivery(self,pid,now,deadline):
        if pid in self._rewarded:raise ValueError('duplicate exogenous delivery')
        self._rewarded.add(pid)
        self.exogenous_deliveries.append(dict(packet_id=pid,tick=now,on_time=now<=deadline,
                                             policy_credit=False))

    def finish(self, now):
        if self.transitions:
            self.transitions[-1].update(end_tick=now,terminal=True)
