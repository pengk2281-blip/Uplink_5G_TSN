from dataclasses import dataclass
from fractions import Fraction as F
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
def load_settings():return json.loads((ROOT/'configs/stage8c3c.json').read_text(encoding='utf-8'))
def tick(x):
    if type(x) is not int or x<0:raise ValueError('nonnegative integer ticks required')
    return x
@dataclass(frozen=True)
class FlowContract:
    flow_id:str
    traffic_class:str
    period:int
    deadline:int
    payload:int
    epsilon:F
    survival:int|None
    eta:F|None
    scope:str
    def __post_init__(self):
        if self.traffic_class not in ('A','B') or not self.flow_id:raise ValueError('invalid class/identity')
        if min(tick(self.period),tick(self.deadline),self.payload)<=0 or not 0<=self.epsilon<=1:raise ValueError('invalid contract')
        if self.traffic_class=='A':
            if self.survival is None or self.eta is None or tick(self.survival)<=0 or not 0<=self.eta<=1:raise ValueError('invalid time contract')
        elif self.survival is not None or self.eta is not None:raise ValueError('Class B has no Y contract')
    @property
    def has_time(self):return self.traffic_class=='A'
    @property
    def period_ticks(self):return self.period
    @property
    def survival_ticks(self):return self.survival
    @property
    def eta_time(self):return self.eta
def make_contract(flow_id,kind='B',settings=None):
    c=(settings or load_settings())['contracts'][kind]
    return FlowContract(flow_id,c['class'],c['period_ticks'],c['deadline_ticks'],c['payload_bytes'],F(c['epsilon']),c['survival_ticks'],None if c['eta_time'] is None else F(c['eta_time']),c['scope'])
