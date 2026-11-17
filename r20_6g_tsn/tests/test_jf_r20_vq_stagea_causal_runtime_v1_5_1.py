import unittest

from r20_6g_tsn.research import jf_r20_vq_stagea_causal_runtime_v1_5_1 as R
from r20_6g_tsn.research import jf_r20_vq_stagea_message_kernel_v1_5_1 as K


class JfR20VqStageACausalRuntimeV151Tests(unittest.TestCase):
    def fixture(self):
        action = K.SlowAction(1, 1, 1, 0, 0, 1000, ((1, 1, 0), (0, 0, 1)))
        specs = (
            K.MessageSpec("p", "A0", "periodic", 0, 30720, 20, 1),
            K.MessageSpec("e", "level", "event", 0, 153600, 31, 2),
        )
        outcomes = K.ExplicitOutcomes(
            access_units={("e", 0): 0},
            detections={("e", 0): True},
            data_success={
                ("p", 0, 0): False,
                ("p", 0, 1): True,
                ("e", 0, 0): True,
            },
        )
        return action, specs, outcomes

    def test_public_observation_hides_unreported_event_and_future_tape(self):
        action, specs, outcomes = self.fixture()
        session = R.MessageServiceSession(specs, outcomes)
        observation = session.begin_period()
        self.assertEqual(observation["pending_periodic_fragments"], 1)
        self.assertEqual(observation["pending_reported_event_fragments"], 0)
        self.assertFalse(observation["unreported_event_count_exposed"])
        self.assertFalse(observation["future_outcomes_exposed"])
        session.apply_action(action)

    def test_incremental_runtime_matches_fixed_episode_endpoint(self):
        action, specs, outcomes = self.fixture()
        online, observations, actions = R.run_causal_episode(
            specs, 1, outcomes, lambda observation: action, phase_tick=1920
        )
        offline = K.simulate_episode(specs, (action,), outcomes, phase_tick=1920)
        self.assertEqual(online.timely_by_class(), offline.timely_by_class())
        self.assertEqual(
            {key: state.delivery_tick for key, state in online.messages.items()},
            {key: state.delivery_tick for key, state in offline.messages.items()},
        )
        self.assertEqual(actions, (action,))
        self.assertEqual(len(observations), 1)

    def test_internal_cqf_handoff_can_be_seen_only_after_completion(self):
        action, specs, outcomes = self.fixture()
        session = R.MessageServiceSession(specs, outcomes)
        session.begin_period()
        after = session.apply_action(action)
        self.assertEqual(after["tick"], 30720)
        self.assertEqual(after["delivered_by_class"], {"A0": 1, "level": 1})

    def test_previous_period_public_feedback_is_causal_and_aggregated(self):
        action, specs, outcomes = self.fixture()
        session = R.MessageServiceSession(specs, outcomes)
        before = session.begin_period()
        self.assertFalse(before["completed_cb_feedback_previous_period"]["available"])
        after = session.apply_action(action)
        self.assertEqual(
            after["completed_cb_feedback_previous_period"],
            {
                "available": True,
                "idle_units": 0,
                "singleton_units": 1,
                "collision_units": 0,
                "detected_reports": 1,
            },
        )
        self.assertEqual(
            after["public_data_feedback_previous_period"],
            {"available": True, "ack": 2, "nack": 1},
        )
        self.assertEqual(after["previous_applied_action"]["g"], 1)
        self.assertFalse(after["unreported_event_count_exposed"])

    def test_causal_runtime_preflight_has_no_scientific_execution(self):
        result = R.causal_runtime_preflight()
        self.assertEqual(
            result["status"],
            "PASS_CAUSAL_RUNTIME_INTERFACE__ALLOW_TARGET_BLIND_ACTION_MENU_CLOSURE",
        )
        self.assertTrue(all(result["controls"].values()))
        self.assertEqual(result["business_objectives_evaluated"], 0)
        self.assertEqual(result["controllers_evaluated"], 0)
        self.assertEqual(result["optimizer_constructions"], 0)


if __name__ == "__main__":
    unittest.main()
