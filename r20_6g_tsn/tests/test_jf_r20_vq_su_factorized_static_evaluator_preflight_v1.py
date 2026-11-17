import unittest

from r20_6g_tsn.research import jf_r20_vq_su_aggregate_resource_action_v1 as A
from r20_6g_tsn.research import jf_r20_vq_su_factorized_static_evaluator_preflight_v1 as F
from r20_6g_tsn.research import jf_r20_vq_su_message_kernel_v1 as K
from r20_6g_tsn.research import jf_r20_vq_su_optimizer_cost_preflight_v1 as C


class JfR20VqSuFactorizedStaticEvaluatorPreflightV1Tests(unittest.TestCase):
    def test_indexed_evaluator_matches_retry_trajectory(self):
        contract = F.load_contract()
        service = F._service_contract("frequency_disjoint_coexistence")
        specs = C.technical_specs(4, contract["technical_fixture"])
        action = C.evenly_spaced_actions(A.enumerate_actions(service), 4)[2]
        outcomes = F.RetryTechnicalOutcomes()
        for reclaim_mode in (
            "no_cross_category_reclaim",
            "causal_work_conserving_reclaim",
        ):
            reference = A.simulate_episode(
                specs,
                (action,) * 9,
                outcomes,
                response_delay_ticks=2208,
                service_contract=service,
                reclaim_mode=reclaim_mode,
            )
            indexed = F.simulate_episode_indexed(
                specs,
                (action,) * 9,
                outcomes,
                response_delay_ticks=2208,
                service_contract=service,
                reclaim_mode=reclaim_mode,
            )
            self.assertEqual(F._state_signature(reference), F._state_signature(indexed))

    def test_access_family_changes_data_not_access(self):
        contract = F.load_contract()
        access = F._access_invariance_suite(contract)
        self.assertEqual(access["pairs"], 4)
        self.assertTrue(access["all_access_equal"])
        self.assertTrue(access["at_least_one_data_difference"])

    def test_indexed_cqf_matches_reference_on_mixed_hops_and_drops(self):
        adapter = K.build_adapter(K.load_contract())
        messages = {}
        rows = (
            ("a", 0, 30720, 20, 1),
            ("b", 0, 61440, 20, 2),
            ("c", 1000, 92160, 200, 3),
            ("d", 1000, 3840, 20, 1),
            ("e", 5000, 153600, 1000000, 2),
            ("f", 5000, 153600, 20, 3),
        )
        for message_id, entry, deadline, payload, hops in rows:
            spec = K.MessageSpec(
                message_id,
                "technical",
                "periodic",
                0,
                deadline,
                payload,
                hops,
            )
            messages[message_id] = K.MessageState(
                spec=spec,
                fragments=[],
                reported=True,
                report_ready_tick=0,
                gateway_entry_tick=entry,
            )
        reference = K.BASE.schedule_cqf(messages, adapter, 0)
        indexed = F.schedule_cqf_indexed(messages, adapter, 0)
        self.assertEqual(reference, indexed)

    def test_contract_keeps_scientific_execution_closed(self):
        bounds = F.load_contract()["execution_bounds"]
        self.assertEqual(bounds["technical_equivalence_pairs"], 64)
        self.assertTrue(
            all(
                bounds[key] == 0
                for key in (
                    "business_traffic_samples",
                    "business_objectives_evaluated",
                    "controllers_evaluated",
                    "optimizer_constructions",
                    "training_updates",
                    "confirmation_accesses",
                )
            )
        )


if __name__ == "__main__":
    unittest.main()
