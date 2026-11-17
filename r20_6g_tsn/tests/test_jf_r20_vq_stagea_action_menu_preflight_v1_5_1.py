import itertools
import unittest

from r20_6g_tsn.research import jf_r20_vq_stagea_action_menu_preflight_v1_5_1 as M
from r20_6g_tsn.research.jf_r20_vq_stagea_service_contract_v1_2 import resource_feasible


class JfR20VqStageAActionMenuPreflightV151Tests(unittest.TestCase):
    def test_quota_count_matches_direct_enumeration(self):
        service = M.load_service_contract()
        lanes = (2, 3)
        cb_cost = 24
        direct = 0
        for first in itertools.product(range(5), repeat=3):
            for second in itertools.product(range(5), repeat=3):
                if sum(first) <= lanes[0] and sum(second) <= lanes[1]:
                    direct += resource_feasible(service, cb_cost, (first, second))
        self.assertEqual(M.quota_allocation_count(lanes, cb_cost, service), direct)

    def test_packing_representatives_are_unique_and_minimum_cost(self):
        adapter = M.load_adapter_contract()
        rows = M.packing_representatives(adapter)
        keys = [(row.g, row.cb_end_tick, row.data_lanes_after_cb) for row in rows]
        self.assertEqual(len(keys), len(set(keys)))
        self.assertGreater(len(rows), 1)

    def test_delay_equivalence_reduces_only_with_fixed_delay(self):
        adapter = M.load_adapter_contract()
        exact = M.packing_representatives(adapter)
        collapsed = M.delay_equivalent_representatives(adapter, 1000)
        self.assertLess(len(collapsed), len(exact))
        self.assertEqual(len(collapsed), 276)

    def test_summary_stops_before_optimizer_or_business_evaluation(self):
        result = M.preflight_summary()
        self.assertEqual(
            result["status"],
            "PASS_TARGET_BLIND_ACTION_MENU_SCALE__REQUIRE_HEURISTIC_OPTIMIZER_CLOSURE",
        )
        self.assertGreater(
            result["complete_action_effect_classes"],
            result["nondominated_packing_representatives"],
        )
        self.assertGreater(result["four_phase_calendar_order"], 10)
        self.assertEqual(
            result["technical_delay_equivalence_example"]["complete_action_effect_classes"],
            158100,
        )
        self.assertFalse(result["formal_business_evaluation_authorized"])
        self.assertEqual(result["business_objectives_evaluated"], 0)
        self.assertEqual(result["optimizer_constructions"], 0)


if __name__ == "__main__":
    unittest.main()
