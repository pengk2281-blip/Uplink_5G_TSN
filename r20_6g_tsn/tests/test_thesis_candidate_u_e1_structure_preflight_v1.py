import unittest

from r20_6g_tsn.research.thesis_candidate_s_e1a_v1 import run as S
from r20_6g_tsn.research.thesis_candidate_u_e1_structure_preflight_v1 import run as U
from r20_6g_tsn.research.thesis_message_service_v1 import controls as Ctl
from r20_6g_tsn.research.thesis_message_service_v1 import engine as E


class CandidateUE1StructurePreflightTests(unittest.TestCase):
    def test_bindings_and_profile_grammar(self):
        self.assertEqual(U.validate_bindings(), U.SPEC["bindings"])
        self.assertEqual(len(U.profiles()), 25)
        for profile in U.profiles():
            self.assertEqual(len(profile), 2)
            self.assertTrue(all(len(U.active_ues(excluded)) == 4 for excluded in profile))

    def test_activation_lead_arithmetic(self):
        check = U.structural_checks()
        self.assertEqual(check["activation_decision_index"], 26)
        self.assertEqual(check["effective_indices"], [28, 29])
        self.assertEqual(check["activation_lead_ticks"], E.MS)

    def test_conservative_and_optimistic_mapping(self):
        root = S.build_root("EV_FRESH", 0)
        excluded = "g0/A1"
        conservative = U.conservative_action(root.observation, excluded)
        self.assertNotIn(excluded, {command.ue for command in conservative})
        optimistic = U.optimistic_action(root.observation, excluded)
        expected = Ctl.simple_control(root.observation, E.legal_actions(root.observation),
                                      "window_work")
        self.assertEqual(optimistic, expected)

    def test_effective_roots_have_registered_ue_set(self):
        for signature in ("EV_FRESH", "EV_RETRY"):
            for critical_group in (0, 1):
                root = S.build_root(signature, critical_group)
                actual = {command.ue for action in E.legal_actions(root.observation)
                          for command in action}
                self.assertEqual(actual, set(U.UES))


if __name__ == "__main__":
    unittest.main()
