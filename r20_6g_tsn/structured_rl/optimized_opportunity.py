"""Frozen C-O2 binding. Same math as reference; no policy/trace capability."""
from copy import deepcopy
from .contracts import load_settings
from r20_6g_tsn.research.stage8c4g.exact import ExactOpportunity

class OptimizedJointOpportunity(ExactOpportunity):
    def __init__(self,model,settings=None):
        frozen=load_settings();settings=deepcopy(settings or frozen)
        if settings['opportunity']!=frozen['opportunity']:
            raise ValueError('official optimized O requires frozen four-opportunity contract')
        super().__init__(model,settings)
    def calculate(self,observation,context):
        return super().calculate(observation,context)
