import unittest

from r20_6g_tsn.research.jf_industrial_mixed_flow_v1 import Message, build_workload
from r20_6g_tsn.research.jf_industrial_mixed_rollout_v1 import run_episode
from r20_6g_tsn.research.jf_periodic_protection_cost_v1 import simulate_cost


class ProtectionAccountingTests(unittest.TestCase):
    def test_frozen_reference_and_event_only(self):
        workload = build_workload("poisson", 2, frames=10)
        reference = run_episode(workload, 11, "fixed", frames=10)
        result = simulate_cost(workload, 11, reference.decisions, "fixed_old")
        for mid, outcome in result.outcomes.items():
            self.assertEqual(outcome["reason"], reference.outcomes[mid]["reason"])
            self.assertEqual(outcome["completion_ns"], reference.outcomes[mid]["completion_ns"])
        baseline = simulate_cost(workload, 11, reference.decisions, "event_only")
        self.assertEqual(baseline.costs["gf_open_rb_slots"], len(reference.decisions) * 16)
        self.assertEqual(baseline.costs["periodic_first"], 0)

    def test_conditional_isolation_cost_and_outcomes(self):
        status = Message("p:0", "periodic", 0, 0, 16320, 4_000_000, 40)
        event = Message("e:1", "event", 11, 0, 0, 2_000_000, 40)
        calendar = [{"frame": i, "directed": [(4, status.mid)] if i == 0 else []}
                    for i in range(4)]
        result = simulate_cost((status, event), 2, calendar, "reliable_isolated")
        self.assertTrue(result.outcomes[status.mid]["timely"])
        self.assertEqual(result.outcomes[event.mid]["reason"], "pool_closed")
        self.assertEqual(result.outcomes[event.mid]["attempt_count"], 0)
        self.assertEqual(result.costs["periodic_first"], 1)
        self.assertEqual(result.costs["muted_rb_slots"], 3)
        self.assertEqual(result.costs["gf_open_rb_slots"], 60)
        self.assertEqual(result.costs["occupied_rb_slots"], 1)

    def test_feedback_retry_changes_one_real_occasion(self):
        p = Message("p:0", "periodic", 0, 0, 16320, 4_000_000, 40)
        calendar = [{"frame": i, "directed": [(4, p.mid)] if i == 0 else []}
                    for i in range(4)]
        for radio_seed in range(40):
            result = simulate_cost([p], radio_seed, calendar, "one_retry")
            if result.outcomes[p.mid]["retry_radio"] == "decoded":
                break
        self.assertEqual(result.outcomes[p.mid]["first_radio"], "sinr")
        self.assertEqual(result.outcomes[p.mid]["retry_radio"], "decoded")
        self.assertEqual(result.outcomes[p.mid]["attempt_count"], 2)
        self.assertTrue(result.outcomes[p.mid]["timely"])
        self.assertEqual(result.costs["periodic_retries"], 1)
        self.assertEqual(result.costs["directed_result_entries"], 2)
        slot, mid, feedback_ns = result.frames[1]["retry_grants"][0]
        self.assertEqual((slot, mid), (0, p.mid))
        self.assertLess(feedback_ns, result.frames[1]["freeze_ns"])


if __name__ == "__main__":
    unittest.main()
