import json
import unittest

from r20_6g_tsn.research.jf_r20_provisioned_periodic_channel_v1 import (
    ProvisionedPeriodicChannelSrsKernel,
)


def _load(path):
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


class ProvisionedPeriodicChannelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.protocol = _load("r20_6g_tsn/configs/jf_r20_channel_aware_profile_e1_protocol_v1.json")
        cls.link = _load("r20_6g_tsn/configs/jf_r20_channel_aware_link_srs_ledger_v1.json")
        cls.deployment = _load("r20_6g_tsn/configs/jf_r20_shadow_aware_e1_successor_contract_v1.json")

    def _kernel(self, namespace="PROVISIONED_PERIODIC_TEST", tape=1):
        return ProvisionedPeriodicChannelSrsKernel(
            self.protocol, self.link, namespace, tape, self.deployment
        )

    def test_four_periodic_ues_use_explicit_equal_distance_manifest(self):
        kernel = self._kernel()
        rows = [kernel.ue_static(f"periodic-flow-{flow}") for flow in ("A0", "A1", "B0", "B1")]
        self.assertEqual(len({round(row.distance_2d_m, 12) for row in rows}), 1)
        self.assertEqual({row.shadow_db for row in rows}, {0.0})

    def test_event_ue_remains_keyed_random_and_action_independent(self):
        first = self._kernel().ue_static("beta-device-1")
        second = self._kernel().ue_static("beta-device-1")
        self.assertEqual(first, second)
        changed_tape = self._kernel(tape=2).ue_static("beta-device-1")
        self.assertNotEqual((first.x_m, first.y_m, first.shadow_db), (changed_tape.x_m, changed_tape.y_m, changed_tape.shadow_db))

    def test_periodic_static_is_tape_independent_but_fast_channel_is_not(self):
        first = self._kernel(tape=1)
        second = self._kernel(tape=2)
        self.assertEqual(first.ue_static("periodic-flow-A1"), second.ue_static("periodic-flow-A1"))
        self.assertNotEqual(
            first.true_channel("periodic-flow-A1", 0),
            second.true_channel("periodic-flow-A1", 0),
        )


if __name__ == "__main__":
    unittest.main()

