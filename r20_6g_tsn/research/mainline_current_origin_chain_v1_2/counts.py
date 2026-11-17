from ..mainline_behavior_repair_trial_v1.worker import initial_counts as original

def initial_counts():
    return dict(original(),current_policy_Adam_predictions=0,current_value_Adam_predictions=0,
        current_origin_certificates=0,shadow_origin_advances=0,shadow_adoption_rollbacks=0,
        diagnostic_policy_positions=0)
