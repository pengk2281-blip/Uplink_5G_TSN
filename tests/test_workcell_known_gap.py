import unittest

from tools import replay_workcell_known_gap as gap


class WorkcellMeasurementGapTests(unittest.TestCase):
    def test_public_calendar_matches_interval_overlaps_for_all_registered_offsets(self):
        for offset in range(40):
            calendar = gap.Calendar(offset)
            starts = [offset + k * 40 - 0.5 for k in (-1, 0, 1)]

            def free(t):
                return not any(t < start + 6 and start < t + 0.5 for start in starts)

            for batch in range(8):
                t = 5 * batch
                expected = tuple(free(t + 0.5) and free(t + position) for position in (4, 4.5))
                self.assertEqual(calendar.menu[batch], expected, (offset, batch))
                self.assertEqual(calendar.sr_available(0, t * gap.core.MS), free(t + 4.5))
                self.assertTrue(calendar.sr_available(1, t * gap.core.MS))

    def test_blocked_request_cannot_make_the_station_eligible_at_the_next_free_batch(self):
        core = gap.core
        records = [core.Record(core.mira.HEAT, g, 8 * core.MS, 1000, g, 58 * core.MS)
                   for g in (0, 1)]
        received = []
        for offset in (None, 8):
            calendar = gap.Calendar(offset)
            rows, _ = core.run(records, 'wide', 'controlled', controller=gap.Controller(calendar, False),
                               sr_available=calendar.sr_available, source_end=60 * core.MS,
                               drain_end=100 * core.MS)
            received.append([rows[g]['last_packet_port_ns'] for g in (0, 1)])
        # Both SRs at 9.5 ms are receivable without the gap. With the gap,
        # only G1 is known at the 15 ms cut. G0's SR published at 15 ms
        # becomes usable at the 20 ms cut. Delivery includes the 1 ms path.
        self.assertTrue(all(t < 21 * core.MS for t in received[0]))
        self.assertEqual(received[1], [25 * core.MS, 20 * core.MS])
