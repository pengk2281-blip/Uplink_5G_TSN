import unittest
from copy import deepcopy

from r20_6g_tsn.research import jf_r20_vq_su_control_interface_v1_1 as C
from r20_6g_tsn.research import jf_r20_vq_su_message_kernel_v1 as K


class JfR20VqSuControlInterfaceV11Tests(unittest.TestCase):
    def test_response_delay_is_not_a_policy_action_field(self):
        self.assertEqual(
            tuple(C.SuControlAction.__dataclass_fields__),
            ("n_rb", "g", "quotas"),
        )

    def test_binding_changes_only_exogenous_response_coordinate(self):
        service = K.load_contract()
        action = C.SuControlAction(1, 1, ((0, 0, 0), *((0, 1, 0) for _ in range(7))))
        first = C.bind_response_delay(action, 2208, service)
        second = C.bind_response_delay(action, 2209, service)
        self.assertEqual(C.strip_exogenous(first), C.strip_exogenous(second))
        self.assertNotEqual(first.response_delay_ticks, second.response_delay_ticks)

    def test_raw_action_count_does_not_include_response_classes(self):
        service = K.load_contract()
        conservative = deepcopy(service)
        conservative["resource_ledger"]["implemented_s_residual_branch"] = (
            "conservative_cb_exclusive"
        )
        self.assertGreater(C.raw_control_action_count(service), 10**12)
        self.assertGreater(C.raw_control_action_count(conservative), 10**12)
        self.assertEqual(len(K.response_equivalence_classes(service)), 40)

    def test_preflight(self):
        result = C.preflight_summary()
        self.assertEqual(
            result["status"],
            "PASS_SU_CONTROL_EXOGENOUS_SEPARATION__REQUIRE_TARGET_BLIND_PROPOSAL_PROTOCOL",
        )
        self.assertTrue(all(result["controls"].values()))
        self.assertEqual(result["controllers_evaluated"], 0)
        self.assertEqual(result["training_updates"], 0)


if __name__ == "__main__":
    unittest.main()
