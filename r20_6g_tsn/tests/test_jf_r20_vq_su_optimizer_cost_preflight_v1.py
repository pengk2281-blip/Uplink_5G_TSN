import unittest

from r20_6g_tsn.research import jf_r20_vq_su_aggregate_resource_action_v1 as A
from r20_6g_tsn.research import jf_r20_vq_su_message_kernel_v1 as K
from r20_6g_tsn.research import jf_r20_vq_su_optimizer_cost_preflight_v1 as C


class JfR20VqSuOptimizerCostPreflightV1Tests(unittest.TestCase):
    def test_technical_fixture_uses_registered_periodic_phases(self):
        fixture = C.load_contract()["technical_fixture"]
        specs = C.technical_specs(4, fixture)
        periodic = {(item.class_id, item.generation_tick) for item in specs if item.kind == "periodic"}
        self.assertEqual(
            periodic,
            {
                ("A0", 0),
                ("A0", 61440),
                ("A1", 30720),
                ("A1", 92160),
                ("B0", 0),
                ("B1", 61440),
            },
        )

    def test_action_sample_is_deterministic_and_spans_menu(self):
        menu = A.enumerate_actions(K.load_contract())
        sample = C.evenly_spaced_actions(menu, 16)
        self.assertEqual(sample[0], menu[0])
        self.assertEqual(sample[-1], menu[-1])
        self.assertEqual(sample, C.evenly_spaced_actions(menu, 16))

    def test_dynamic_outcomes_are_valid_for_every_g(self):
        outcomes = C.TargetBlindTechnicalOutcomes()
        for g in (1, 2, 3, 24, 48):
            self.assertIn(outcomes.access_unit("e:0:0", 0, g), range(g))
        self.assertTrue(outcomes.detected("e:0:0", 0))
        self.assertTrue(outcomes.tb_success("e:0:0", 0, 0))

    def test_duplicate_effect_signature_has_identical_technical_replay(self):
        service = K.load_contract()
        menu = A.enumerate_actions(service)
        seen = {}
        pair = None
        for action in menu:
            signature = C.transition_effect_signature(action, service)
            if signature in seen and seen[signature] != action:
                pair = (seen[signature], action)
                break
            seen[signature] = action
        self.assertIsNotNone(pair)
        specs = C.technical_specs(4, C.load_contract()["technical_fixture"])
        outcomes = C.TargetBlindTechnicalOutcomes()
        for reclaim_mode in (
            "no_cross_category_reclaim",
            "causal_work_conserving_reclaim",
        ):
            left = A.simulate_episode(
                specs,
                (pair[0],) * 9,
                outcomes,
                response_delay_ticks=2208,
                service_contract=service,
                reclaim_mode=reclaim_mode,
            )
            right = A.simulate_episode(
                specs,
                (pair[1],) * 9,
                outcomes,
                response_delay_ticks=2208,
                service_contract=service,
                reclaim_mode=reclaim_mode,
            )
            self.assertEqual(left.access_log, right.access_log)
            self.assertEqual(left.data_log, right.data_log)
            self.assertEqual(
                {key: value.delivery_tick for key, value in left.messages.items()},
                {key: value.delivery_tick for key, value in right.messages.items()},
            )

    def test_contract_keeps_business_execution_closed(self):
        bounds = C.load_contract()["execution_bounds"]
        self.assertEqual(bounds["technical_calendar_replays"], 192)
        self.assertTrue(
            all(
                bounds[key] == 0
                for key in bounds
                if key != "technical_calendar_replays"
            )
        )


if __name__ == "__main__":
    unittest.main()
