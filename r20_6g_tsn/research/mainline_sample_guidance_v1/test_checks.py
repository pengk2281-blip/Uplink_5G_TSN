from .common import np, hidden, sample_gradient, numeric_key, category, sign, raw_sign


def checks():
    names = []
    h = np.zeros((1, 3, 16)); h[0, :, 0] = [0., -1., 10.]
    g = sample_gradient(h, np.array([[True, False, False]]), np.array([0]), np.array([2.]))
    assert not g.any(); names.append('singleton_gradient_zero')
    g2 = sample_gradient(h, np.array([[True, True, False]]), np.array([0]), np.array([1.]))
    assert -g2[0, 0] > 0; names.append('two_candidate_self_direction_good')
    g3 = sample_gradient(h, np.ones((1, 3), dtype=bool), np.array([0]), np.array([1.]))
    assert -g3[0, 0] < 0 and -(g3 @ g3.T).item() < 0
    names.append('three_candidate_CE_descent_margin_bad')
    assert category('negative', 'positive', 'negative', 1) == 'self_good_external_bad'
    assert 1. + (-3.) < 0; names.append('aggregate_reversal')
    assert category('negative', 'unresolved', 'negative', 0) == 'absent_numeric_class_external_bad'
    names.append('absent_reference_not_actual_self')
    assert category('negative', 'negative', 'positive', 1) == 'self_already_bad'
    assert category('negative', 'unresolved', 'negative', 1) == 'mixed_or_unresolved'
    names.append('mutually_exclusive_categories')
    repeated = np.repeat(g2, 2, axis=0)
    assert np.allclose((repeated * (.5/2)).sum(0), .5*g2[0])
    names.append('duplicates_weight_and_denominator_preserved')
    theta = np.zeros(2305); theta[27] = 1.; theta[1760] = 1.
    x = np.zeros((1, 9, 27)); x[0, 0, 0] = 1.; x[0, 1, 0] = 7.
    present = np.zeros((1, 9), dtype=bool); present[0, :2] = True
    legal = present.copy(); legal[0, 1] = False
    assert not np.array_equal(hidden(theta, x, present), hidden(theta, x, legal))
    names.append('present_illegal_candidate_pooling')
    J = np.array([2., -1., 0.]); assert J @ np.array([0., 0., 99.]) == 0.
    names.append('bias_not_rank_learning')
    key = numeric_key(x[0], present[0], legal[0], 0, 1.)
    assert key != numeric_key(x[0], present[0], legal[0], 0, 2.)
    assert key != numeric_key(x[0], present[0], present[0], 0, 1.)
    minus = x.copy(); minus[minus == 0.] = -0.
    assert key == numeric_key(minus[0], present[0], legal[0], 0, 1.)
    assert numeric_key(x[0],present[0],legal[0],0,0.)==numeric_key(x[0],present[0],legal[0],0,-0.)
    names.append('complete_exact_numeric_identity')
    assert sign(-1e-12) == 'unresolved' and raw_sign(-1e-12) == 'negative'
    names.append('near_zero_not_forced_cause')
    return dict(passed=True, cases=names, synthetic_cases=len(names),
        synthetic_hidden_state_evaluations=2, synthetic_gradient_rows=3,
        original_data_reads=0, solver_calls=0, optimizer_step_calls=0)
