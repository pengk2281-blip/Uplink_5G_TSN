import unittest

from r20_6g_tsn.research.thesis_message_service_v1 import engine as E
from r20_6g_tsn.research import thesis_m0_l1_contract_v1 as M0


def finish_with_idle(env):
    while not env.done:
        env.step(())


class ThesisM0ModelConsistencyTests(unittest.TestCase):
    def test_probability_has_one_registered_source(self):
        self.assertEqual(M0.P_SUCCESS, E.SPEC["radio"]["success_probability"])
        branches = M0.joint_outcomes((object(), object(), object()))
        self.assertEqual(len(branches), 8)
        self.assertAlmostEqual(sum(weight for _, weight in branches), 1.0)
        self.assertAlmostEqual(M0.outcome_probability((True, False, True)),
                               M0.P_SUCCESS ** 2 * (1.0 - M0.P_SUCCESS))
        self.assertAlmostEqual(M0.probability_by_slots((2, 2), 2), M0.P_SUCCESS ** 2)

    def test_every_primary_command_consumes_a_lane_and_one_ue_slot(self):
        messages = tuple(E.Message(f"m{i}", "g0/A0", f"u{i}", 0, E.MS, 20)
                         for i in range(5))
        env = M0.environment(messages, key="m0/primary")
        actions = E.legal_actions(env.observation)
        self.assertTrue(any(len(action) == E.R["lanes"] for action in actions))
        for action in actions:
            self.assertLessEqual(len(action), E.R["lanes"])
            self.assertEqual(len({command.ue for command in action}), len(action))
            for command in action:
                used = sum(part.size + E.R["fragment_header_bytes"]
                           for part in command.parts)
                self.assertLessEqual(used, E.R["capacity_bytes"])

    def test_retry_and_fresh_work_compete_for_the_same_ue_slot(self):
        old = E.Message("old", "g0/E1", "u", 0, 6 * E.MS, 100)
        fresh = E.Message("fresh", "g0/A1", "u", 12000, 6 * E.MS, 20)
        env = M0.environment((old, fresh), key="m0/retry", forced={(0, "u"): False})
        first = next(action for action in E.legal_actions(env.observation) if action)
        old_tbid = first[0].tbid
        env.step(first)
        actions = E.legal_actions(env.observation)
        self.assertTrue(any(action and action[0].tbid == old_tbid for action in actions))
        self.assertTrue(any(action and action[0].tbid != old_tbid for action in actions))
        self.assertTrue(all(len(action) <= 1 for action in actions))

    def test_partial_message_never_counts_as_delivery(self):
        message = E.Message("large", "g0/E1", "u", 0, 6 * E.MS, 100)
        env = M0.environment((message,), key="m0/complete", forced={(0, "u"): True})
        action = next(action for action in E.legal_actions(env.observation) if action)
        env.step(action)
        self.assertGreater(len(E.knowledge(env.observation)[1][message.mid]), 0)
        self.assertLess(len(E.knowledge(env.observation)[1][message.mid]), message.size)
        self.assertNotIn(message.mid, env.rx_complete)
        self.assertNotIn(message.mid, env.completed)

    def test_cqf_boundary_is_strict(self):
        before = E.Message("before", "g0/A0", "u0", 0, 2 * E.T, 20)
        at = E.Message("at", "g0/A1", "u1", 0, 3 * E.T, 20)
        env = M0.environment((before, at), key="m0/cqf")
        env.schedule(E.T - 1, "entry", before)
        env.schedule(E.T, "entry", at)
        finish_with_idle(env)
        self.assertEqual(env.completed[before.mid], 2 * E.T)
        self.assertEqual(env.completed[at.mid], 3 * E.T)

    def test_contract_debt_uses_only_released_report_outcomes(self):
        reports = (E.Report("a", 10, True, 8), E.Report("b", 11, False, None))
        debt = M0.contract_debt_update({"g0/A0": 0.0}, {"g0/A0": 0.9}, reports,
                                       {"a": "g0/A0", "b": "g0/A0"})
        self.assertAlmostEqual(debt["g0/A0"], 0.8)


if __name__ == "__main__":
    unittest.main()
