"""Declare all counters before the first status; no numerical operation."""
from ..mainline_behavior_repair_trial_v1.worker import initial_counts as original


def initial_counts():
    return dict(original(),target_selection_derivative_passes=0,target_selection_analytic_actions=0)
