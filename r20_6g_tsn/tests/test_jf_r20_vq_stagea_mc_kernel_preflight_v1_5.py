import math
import unittest

from r20_6g_tsn.research import jf_r20_vq_stagea_mc_kernel_preflight_v1_5 as K


class JfR20VqStageAMcKernelPreflightV15Tests(unittest.TestCase):
    def test_keyed_uniform_is_call_order_independent(self):
        first = K.keyed_uniform("scenario", 3, "message", 1)
        K.keyed_uniform("unrelated", 99)
        second = K.keyed_uniform("scenario", 3, "message", 1)
        self.assertEqual(first, second)
        self.assertGreaterEqual(first, 0.0)
        self.assertLess(first, 1.0)

    def test_action_maps_same_uniform_instead_of_consuming_new_rng(self):
        attempts = {f"m{index}": index % 2 for index in range(20)}
        g2 = K.access_assignments("s", 9, attempts, 2)
        g4 = K.access_assignments("s", 9, attempts, 4)
        self.assertTrue(all(g4[key] // 2 == g2[key] for key in attempts))

    def test_reduced_labelled_enumeration_matches_exact_distribution(self):
        for active_devices in range(7):
            for g in range(1, 5):
                brute = K.exhaustive_singleton_distribution(active_devices, g)
                exact = K.singleton_distribution(active_devices, g)
                self.assertEqual(len(brute), len(exact))
                self.assertLessEqual(
                    max(abs(left - right) for left, right in zip(brute, exact)),
                    1e-12,
                )

    def test_poisson_inverse_boundaries(self):
        mean = 10.0
        p0 = math.exp(-mean)
        self.assertEqual(K.poisson_from_uniform(mean, 0.0), 0)
        self.assertEqual(K.poisson_from_uniform(mean, p0 / 2), 0)
        self.assertEqual(K.poisson_from_uniform(mean, p0), 1)
        self.assertGreaterEqual(K.poisson_from_uniform(50.0, 1.0 - 2**-53), 50)

    def test_data_outcome_is_keyed_by_message_fragment_and_attempt(self):
        first = K.data_tb_success("s", 1, "m", 2, 0, 0.9)
        second = K.data_tb_success("s", 1, "m", 2, 0, 0.9)
        self.assertEqual(first, second)

    def test_preflight_has_no_business_or_controller_execution(self):
        result = K.kernel_preflight_summary(K.load_contract())
        self.assertEqual(result["reduced_exact_occupancy_cases"], 28)
        self.assertLessEqual(result["maximum_probability_error"], 1e-12)
        self.assertFalse(result["formal_business_evaluation_authorized"])
        self.assertEqual(result["business_objectives_evaluated"], 0)
        self.assertEqual(result["controllers_evaluated"], 0)
        self.assertEqual(result["training_updates"], 0)


if __name__ == "__main__":
    unittest.main()
