import unittest
from copy import deepcopy

from r20_6g_tsn.research import jf_r20_channel_aware_profile_formal_stage1_v1 as F


class ChannelAwareProfileFormalStage1Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.formal = deepcopy(F.load(F.DEFAULT_FORMAL))
        cls.formal["execution"]["arrival_periods"] = 6
        cls.formal["execution"]["drain_periods"] = 2
        cls.protocol = F.load(F.DEFAULT_PROTOCOL)
        cls.amendment = F.load(F.DEFAULT_AMENDMENT)
        cls.srs_population = F.load(F.DEFAULT_SRS_POPULATION)
        cls.link = F.load(F.DEFAULT_LINK)
        cls.recurrent = F.load(F.DEFAULT_RECURRENT)
        separability = F.load(F.DEFAULT_SEPARABILITY)
        cls.metadata = F.profile_metadata(separability, cls.protocol)
        cls.curves = F.load_floor_curves(cls.metadata)
        cls.prior_sinr, cls.prior_probabilities = F.fixed_population_prior(
            cls.amendment, cls.protocol, cls.link, cls.metadata, cls.curves
        )

    def simulate(self, method):
        return F.simulate_replay(
            "JF_R20_CHANNEL_PROFILE_FORMAL_UNIT_TECH", 7, method, "POISSON10",
            self.formal, self.protocol, self.amendment, self.srs_population,
            self.link, self.recurrent, self.metadata, self.curves,
            self.prior_sinr, self.prior_probabilities,
        )

    def test_fixed_and_mpc_share_generated_denominators(self):
        fixed, _ = self.simulate(F.method_spec("fixed", 0))
        mpc, _ = self.simulate(F.method_spec("mpc"))
        left = {name: total for name, (_, total) in fixed.timely_by_class().items()}
        right = {name: total for name, (_, total) in mpc.timely_by_class().items()}
        self.assertEqual(left, right)

    def test_detected_event_cannot_enter_data_in_same_epoch(self):
        result, _ = self.simulate(F.method_spec("fixed", 0))
        detected_epoch = {
            row["message_id"]: row["epoch"] for row in result.access_log if row["detected"]
        }
        for row in result.data_log:
            if row["message_id"] in detected_epoch:
                self.assertGreater(row["epoch"], detected_epoch[row["message_id"]])

    def test_stable_event_identity_is_unique_and_action_independent(self):
        tape = F.KEYED.TapeRef("JF_R20_CHANNEL_PROFILE_FORMAL_UNIT_TECH", 11)
        specs, ue_by_message = F.build_specs_and_ues(
            tape, self.recurrent, "BETA10000", "E2", 1000
        )
        event_ids = [ue_by_message[spec.message_id] for spec in specs if spec.kind == "event"]
        self.assertEqual(len(event_ids), 10000)
        self.assertEqual(len(set(event_ids)), 10000)
        self.assertTrue(all(item.startswith("beta-device-") for item in event_ids))


if __name__ == "__main__":
    unittest.main()
