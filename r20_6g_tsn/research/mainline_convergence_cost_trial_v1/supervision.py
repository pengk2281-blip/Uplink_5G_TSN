"""Reuse owned-PID watchdog with this registration's settings."""
from unittest.mock import patch
from .common import settings
from ..mainline_full_coverage_trial_v1 import supervision as parent


validate_limit=parent.validate_limit


def bounded(*a,**k):
    with patch.object(parent,'settings',settings):return parent.bounded(*a,**k)
