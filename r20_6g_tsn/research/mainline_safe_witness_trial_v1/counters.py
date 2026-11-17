from ..mainline_convergence_cost_trial_v1_1.counters import initial_counts as original


def initial_counts():
    return dict(original(),restoration_solver_calls=0,distance_solver_calls=0,
        restoration_objective_calls=0,distance_objective_calls=0,accepted_position_records=0,
        safe_witness_derivative_passes=0,safe_witness_analytic_actions=0)
