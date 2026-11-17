from r20_6g_tsn.research.thesis_candidate_v_e1a_stage1c_endpoint_class_witness_v1 import run as V


def test_registered_root_has_nested_periodic_actions():
    env = V.M0.environment(V.messages(None), key="candidate-v-stage1c/test-root")
    V.advance_to(env, V.SPEC["cb_index"])
    served = []
    for capacity in range(5):
        action = V.root_prefix_action(env.observation, capacity)
        served.append({part.mid for command in action for part in command.parts})
    assert all(served[index] <= served[index + 1] for index in range(4))
    assert [len(row) for row in served] == [0, 1, 2, 3, 4]


def test_low_root_capacity_is_componentwise_nested():
    # CQF admits at most two frames, so 3->2 is intentionally absorbed;
    # the next 2->1 class is the first complete-endpoint difference.
    assert V.evaluate(3) == V.evaluate(2)
    high = V.evaluate(2)
    low = V.evaluate(1)
    delta = V.sub(high, low)
    assert all(value >= 0 for value in delta)
    assert sum(delta) == 1


def test_event_deadline_window_boundaries_cross_complete_endpoint():
    # All-success positive branch: 100/150/200 B need 4/5/7 per-UE windows.
    for size, last_ready in ((100, 28), (150, 27), (200, 25)):
        feasible = V.evaluate(2, size, V.EVENT_UES, last_ready)
        late = V.evaluate(2, size, V.EVENT_UES, last_ready + 1)
        assert feasible[-2:] == (1, 1)
        assert late[-2:] == (0, 0)


def test_no_physical_or_probability_defaults_are_frozen():
    assert V.SPEC["root_weights"] is None
    assert V.SPEC["physical_cb_cost_default"] is None
    assert V.SPEC["response_delay_default"] is None
    assert V.SPEC["training_updates"] == 0
