from fractions import Fraction as F

from r20_6g_tsn.research.thesis_candidate_x_e1a_two_epoch_information_value_v1 import run as X


def test_bayes_martingale_and_posterior_order():
    row = X.bayes_cell(F(1, 5), F(4, 5), F(1, 2), F(11, 20), F(1))
    assert row["posterior_mean_after_incorrect"] < row["prior_mean"]
    assert row["prior_mean"] < row["posterior_mean_after_correct"]


def test_interior_information_value_flip_exists():
    row = X.bayes_cell(F(1, 5), F(4, 5), F(1, 2), F(11, 20), F(1))
    assert row["myopic_action"] == "fallback"
    assert row["information_value_flip"]


def test_no_future_weight_equals_myopic():
    row = X.bayes_cell(F(1, 5), F(4, 5), F(1, 2), F(11, 20), F(0))
    assert row["V_on"] == row["prior_mean"] - row["r_K_over_G"]
    assert not row["information_value_flip"]


def test_uninformative_hypotheses_rejected():
    try:
        X.bayes_cell(F(1, 2), F(1, 2), F(1, 2), F(1, 2), F(1))
    except ValueError:
        return
    raise AssertionError("equal reliability hypotheses must be rejected")

