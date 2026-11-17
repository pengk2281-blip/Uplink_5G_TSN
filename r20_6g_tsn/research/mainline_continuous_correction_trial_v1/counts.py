from ..mainline_safe_witness_trial_v1.counters import initial_counts as solver_counts
from ..mainline_current_origin_chain_v1_2.counts import initial_counts as origin_counts

def initial_counts():
    return dict(**{**solver_counts(),**origin_counts()},continuous_solver_steps=0,
        continuous_target_solver_calls=0,continuous_target_objective_calls=0,continuous_iterations=0,cumulative_certificates=0)
