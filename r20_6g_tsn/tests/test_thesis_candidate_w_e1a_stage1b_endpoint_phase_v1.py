from fractions import Fraction as F

from r20_6g_tsn.research.thesis_candidate_w_e1a_stage1b_endpoint_phase_v1 import run as W


def test_index21_closes_before_generation_but_transmits_after_generation():
    generation = W.tick(W.SPEC["event_generation_ms"])
    assert W.E.decision(21) < generation < W.E.window(21)[0]


def test_useful_windows_include_strict_cqf_endpoint_only():
    deadline = W.tick(W.SPEC["event_deadline_ms"])
    assert W.useful_indices(21, deadline) == tuple(range(21, 32))
    assert W.Ctl.wire_finish(31) <= deadline < W.Ctl.wire_finish(32)


def test_completion_probability_boundaries():
    deadline = W.tick(W.SPEC["event_deadline_ms"])
    assert W.completion_probability(100, 21, deadline) == F(99, 100) ** 4
    assert W.completion_probability(150, 21, deadline) == F(99, 100) ** 5
    assert W.completion_probability(100, 29, deadline) == 0


def test_one_window_gain_is_size_dependent():
    deadline = W.tick(W.SPEC["event_deadline_ms"])
    gains = {
        size: W.completion_probability(size, 21, deadline)
        - W.completion_probability(size, 22, deadline)
        for size in (100, 150, 200)
    }
    assert gains[100] == 0
    assert gains[150] == 0
    assert gains[200] > 0


def test_reserved_hook_reaches_full_endpoint():
    assert W.all_success_reachable(100, 21)
    assert W.all_success_reachable(150, 21)
    assert W.all_success_reachable(200, 21)

