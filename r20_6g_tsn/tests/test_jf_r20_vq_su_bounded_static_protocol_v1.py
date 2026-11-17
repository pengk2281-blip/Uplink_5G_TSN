import unittest

from r20_6g_tsn.research import jf_r20_vq_su_bounded_static_protocol_v1 as B
from r20_6g_tsn.research import jf_r20_vq_su_factorized_static_evaluator_preflight_v1 as F
from r20_6g_tsn.research import jf_r20_vq_su_optimizer_cost_preflight_v1 as C


class JfR20VqSuBoundedStaticProtocolV1Tests(unittest.TestCase):
    def test_seed_bank_covers_each_access_family(self):
        for branch, expected_families, expected_seeds in (
            ("frequency_disjoint_coexistence", 66, 72),
            ("conservative_cb_exclusive", 48, 54),
        ):
            service = F._service_contract(branch)
            representatives = B.effect_representatives(service)
            seeds = B.primary_seed_actions(service)
            families = {
                (action.g, C.transition_effect_signature(action, service)[2])
                for action in representatives
            }
            seed_families = {
                (action.g, C.transition_effect_signature(action, service)[2])
                for action in seeds
            }
            self.assertEqual(len(families), expected_families)
            self.assertTrue(families.issubset(seed_families))
            self.assertEqual(len(seeds), expected_seeds)

    def test_challenger_stream_is_deterministic_and_distinct(self):
        contract = B.load_contract()
        service = F._service_contract("frequency_disjoint_coexistence")
        left = B.challenger_calendars(
            service,
            "frequency_disjoint_coexistence",
            "no_cross_category_reclaim",
            8,
            contract["id"],
        )
        right = B.challenger_calendars(
            service,
            "frequency_disjoint_coexistence",
            "no_cross_category_reclaim",
            8,
            contract["id"],
        )
        self.assertEqual(left, right)
        self.assertEqual(len(set(left)), 8)

    def test_preflight_closes_business_execution(self):
        result = B.preflight_summary()
        self.assertEqual(
            result["status"],
            "PASS_BOUNDED_STATIC_PROTOCOL_STRUCTURE__REQUIRE_TAPE_AND_ARCHIVE_PREFLIGHT",
        )
        self.assertTrue(all(result["controls"].values()))
        self.assertEqual(result["business_objectives_evaluated"], 0)


if __name__ == "__main__":
    unittest.main()
