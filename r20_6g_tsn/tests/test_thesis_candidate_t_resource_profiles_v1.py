import unittest

from r20_6g_tsn.research.thesis_message_service_v1 import engine as E
from r20_6g_tsn.research import thesis_m0_l1_contract_v1 as M0
from r20_6g_tsn.research.thesis_candidate_t_resource_profiles_v1 import config as T


class CandidateTResourceProfileTests(unittest.TestCase):
    def test_source_lineage_resource_and_stage_contract(self):
        result = T.validate()
        self.assertEqual(result["ran2_status"], "Draft")
        self.assertEqual(result["window_quota_count"], 15)
        self.assertEqual(result["profile_count"], 225)
        self.assertEqual(result["total_lane_credits_per_period"], 8)
        self.assertFalse(result["training_authorized"])

    def test_every_profile_preserves_each_window_and_period_budget(self):
        profiles = T.profiles()
        self.assertEqual(len(set(profiles)), 225)
        for profile in profiles:
            self.assertEqual([sum(row) for row in profile], [4, 4])
            self.assertEqual(sum(sum(row) for row in profile), 8)

    def test_initial_profile_and_activation_are_causal_and_closed(self):
        control = T.CONFIG["slow_control"]
        initial = tuple(tuple(row) for row in control["initial_profile"])
        self.assertIn(initial, T.profiles())
        self.assertGreaterEqual(control["activation_lead_periods"], 1)

    def test_command_pool_uses_only_public_message_and_ack_state(self):
        periodic = E.Message("p", "g0/A0", "u0", 0, E.MS, 20)
        event = E.Message("e", "g0/E1", "u1", 0, 6 * E.MS, 100)
        env = M0.environment((periodic, event), key="candidate-t/classify",
                             forced={(0, "u1"): False})
        actions = E.legal_actions(env.observation)
        periodic_command = next(command for action in actions for command in action
                                if command.ue == "u0")
        event_command = next(command for action in actions for command in action
                             if command.ue == "u1")
        self.assertEqual(T.command_pool(env.observation, periodic_command),
                         "periodic_only_fresh_TB")
        self.assertEqual(T.command_pool(env.observation, event_command),
                         "event_bearing_fresh_TB")
        env.step((event_command,))
        retry = next(command for action in E.legal_actions(env.observation)
                     for command in action if command.tbid == event_command.tbid)
        self.assertEqual(T.command_pool(env.observation, retry),
                         "feedback_eligible_retry_TB")

    def test_e0_does_not_open_forbidden_parent_parameters(self):
        config = T.CONFIG
        forbidden = " ".join(config["forbidden_policy_knobs"])
        self.assertIn("success probability", forbidden)
        self.assertIn("application deadline", forbidden)
        self.assertTrue(config["fixed_system"]["fixed_total_resource"])
        self.assertIsNone(config["vq_guided_rl_contract"]["contract_targets"]["values"])


if __name__ == "__main__":
    unittest.main()
