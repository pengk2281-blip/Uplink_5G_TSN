"""Change registered resource limits, retaining every sealed numerical layer."""
from unittest.mock import patch
from .common import settings,configuration
from ..mainline_norm_reserve_trial_v1.constructor import NormReserveConstructor
from ..mainline_full_coverage_trial_v1 import constructor as parent


class HighBudgetConstructor(NormReserveConstructor):
    def __init__(self,*a,**k):
        configuration()
        with patch.object(parent,'configuration',configuration),patch.object(parent,'settings',settings):
            super().__init__(*a,**k)
        if self.cfg!=settings():raise ValueError('registered high budget not forwarded to constructor')
