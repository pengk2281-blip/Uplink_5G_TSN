import unittest

from r20_6g_tsn.research.jf_industrial_mixed_flow_v1 import periodic_calendar
from r20_6g_tsn.research.jf_periodic_public_phase_v1 import phase_calendars


class PublicPhaseTest(unittest.TestCase):
    def test_current_outcomes_only_affect_oracle_and_closed_phase_stays_stale(self):
        jobs = periodic_calendar(1)
        base = [{}, {0: jobs[0].mid}, {0: jobs[1].mid}]
        observations = {}

        def add(frame, slot, n):
            for i in range(n):
                observations[frame, slot, i] = dict(kind="event", tx_frame=frame,
                                                    tx_tile=4*slot+i, gateway_ns=1, timely=True)

        for slot, n in enumerate([2, 0, 2, 2]):
            add(0, slot, n)
        for slot, n in enumerate([1, 3, 0, 2]):
            add(1, slot, n)
        history, oracle, diag = phase_calendars(jobs, base, observations)
        self.assertEqual(history[1], {4: jobs[0].mid})
        self.assertEqual(oracle[1], {8: jobs[0].mid})
        self.assertEqual(diag["frames"][2]["observation_frame"], [1, 0, 1, 1])
        self.assertEqual(diag["frames"][2]["previous_open_decodes"], [1, 0, 0, 2])
        # Remove all current and future outcomes: the first rephase must agree.
        prefix = {k: v for k, v in observations.items() if k[0] == 0}
        other, _, _ = phase_calendars(jobs, base, prefix)
        self.assertEqual(other[0:2], history[0:2])
