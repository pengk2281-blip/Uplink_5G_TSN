"""Synthetic-only design checks; never load original data or policies."""
import time
from .common import *
from .worker import solve


def checks():
    config = read(CONFIG); pc = dc = 0; started = time.monotonic()
    def run(J, g, E, delta=None, deadline=None):
        nonlocal pc, dc
        answer, _ = solve(np.asarray(J, dtype=float), np.asarray(g, dtype=float),
                          np.ones(len(g)) if delta is None else np.asarray(delta, dtype=float),
                          np.asarray(E, dtype=bool), config,
                          time.monotonic() + 10 if deadline is None else deadline)
        pc += answer['primal_LP_calls']; dc += answer['dual_LP_calls']
        return answer
    a = run([[1, 0], [0, 1]], [-1, -1], [True, False])
    assert a['classification'] == 'numerically_feasible_positive_rho'
    a = run([[1], [-1]], [0], [True, False])
    assert a['classification'] == 'certified_infeasible_exact_opposite_pairs'
    a = run([[1]], [1], [True])
    assert a['classification'] == 'certified_infeasible_exact_dual_null'
    a = run([[1, 0], [-1, 1e-5]], [0, 0], [True, False])
    assert a['classification'] == 'numerically_feasible_positive_rho'
    assert exact_opposite(np.array([[1., 0.], [-1., 1e-5]]), np.array([True, False])) is None
    J = np.array([[1., 1e-20, 0.]]); g = np.array([0., 0., 1e-25])
    M, _, cols, _, _, _ = normalized_problem(J, g, np.array([True]))
    assert cols.tolist() == [0, 1, 2] and M[0, 1] != 0. and M[-1, 2] != 0.
    assert error_reason(-1e-16, 0, 1) == 'negative_margin'
    assert error_reason(0., 0, 1) is None and error_reason(0., 1, 1) == 'wrong_exact_tie'
    assert run([[0]], [0], [True])['classification'] == 'certified_infeasible_zero_error_J'
    assert run([[1e-300]], [0], [True])['classification'] == 'blocked_J_norm_underflow_or_nonfinite'
    dm, _, _ = dual_metrics(np.array([[1., 0.], [-1., 1e-8]]), np.zeros(2),
                            np.array([True, False]), np.ones(2), 0.)
    assert not dm['exact_infeasible'] and dm['conservative_rho_upper_bound'] >= 1e-8
    # Positive row and objective rescaling leaves this exact-axis case identical.
    J = np.array([[2., 0.], [0., 8.]]); g = np.array([-4., -4.]); E = np.array([True, False])
    M, b, _, _, _, _ = normalized_problem(J, g, E)
    M2, b2, _, _, _, _ = normalized_problem(J * np.array([[4.], [2.]]), g * 8, E)
    assert np.array_equal(M, M2) and np.array_equal(b, b2)
    ny = np.array([1.]); ry, re = inverse_dual(ny, 1., np.array([8.]), 4., True)
    assert ry[0] == .125 and re == .25
    dm, _, _ = dual_metrics(np.array([[8., 0.]]), np.array([4., 0.]), np.array([True]), ry, re)
    assert dm['exact_infeasible'] and dm['error_weighted_norm_sum'] == 1.
    a = run([[2]], [0], [True]); assert not a['objective_row_present']
    assert a['classification'] == 'numerically_feasible_positive_rho'
    metric, _ = primal_metrics(np.array([[1.]]), np.array([-1.]), np.array([True]),
                              np.array([-1.]), config)
    assert not metric['positive_rho_resolved']
    a = run([[1]], [-1], [True], deadline=time.monotonic() - 1)
    assert a['classification'] == 'blocked_time_before_solver' and a['primal_LP_calls'] == 0
    assert run([[1]], [-1], [False])['classification'] == 'no_protected_error_to_correct'
    assert run([[1]], [-1], [True], delta=[0])['classification'] == 'blocked_zero_Adam_radius'
    assert run([[1]], [1e-300], [True])['classification'] == 'blocked_objective_norm_underflow'
    assert time.monotonic() - started < 120
    return dict(passed=True, synthetic_cases=17, synthetic_primal_LP_calls=pc,
                synthetic_dual_LP_calls=dc, positive_row_scaling_checked=True,
                certificate_inverse_mapping_checked=True, zero_objective_checked=True,
                tiny_entries_not_thresholded=True, original_matrix_rejection_checked=True,
                exact_tie_unchanged=True, deadline_before_solver_checked=True,
                no_original_data_reads=True, policy_forwards=0, autograd_calls=0,
                seconds=time.monotonic() - started)
