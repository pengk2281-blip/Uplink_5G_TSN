import json
import unittest
from pathlib import Path

from r20_6g_tsn.research import jf_r20_joint_template_structural_witness_v1 as W


class JointTemplateStructuralWitnessTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = W.load(W.DEFAULT_CONFIG)

    def test_complete_finite_action_set_and_resource_invariants(self):
        cb, data = W.templates(self.config)
        actions = W.joint_actions(self.config)
        self.assertEqual(330, len(cb))
        self.assertEqual(330, len(data))
        self.assertEqual(5398, len(actions))
        self.assertTrue(all(sum(action[0]) == 4 and sum(action[1]) == 28 for action in actions))
        self.assertTrue(all(W.legal(action, self.config) for action in actions))

    def test_public_observation_does_not_expose_hidden_future_count(self):
        fields = json.dumps(self.config["public_roots"], ensure_ascii=False)
        self.assertNotIn("unreported_event_count", fields)
        self.assertEqual("not used; hidden all-arrival event debt is not causally observable",
                         self.config["observation_contract"]["event_vq"])

    def test_reduced_simulation_is_deterministic_and_uses_complete_endpoint(self):
        action = W.joint_actions(self.config)[0]
        root = self.config["public_roots"][0]
        one = W.simulate(root, action, self.config)
        two = W.simulate(root, action, self.config)
        self.assertEqual(W.business(one), W.business(two))
        self.assertTrue(all(state.delivery_tick is None or state.gateway_entry_tick is not None
                            for state in one.messages.values()))


if __name__ == "__main__":
    unittest.main()
