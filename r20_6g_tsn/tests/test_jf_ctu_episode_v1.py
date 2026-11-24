import unittest
from unittest.mock import patch

from r20_6g_tsn.research import jf_ctu_episode_v1 as episode
from r20_6g_tsn.research import jf_industrial_mixed_access_v1 as air
from r20_6g_tsn.research.jf_crossframe_evaluation_v1 import evaluate_arm
from r20_6g_tsn.research.jf_industrial_mixed_flow_v1 import Message


class RecordingControl:
    def __init__(self, calendar):
        self.calendar = calendar
        self.ctu_history = []
        self.debt_decodes = []

    def current_costs(self, frame, public_decodes):
        self.debt_decodes.append(dict(public_decodes))
        return [0] * air.DATA_SLOTS

    def choose_frame(self, frame, served, costs):
        grants = self.calendar[frame]
        return grants, served + len(grants)

    def choose_transfer(self, frame, opened, previous):
        self.ctu_history.append(previous)
        return ((0, 2) if frame == 0 else None), {}


class CtuEpisodeTests(unittest.TestCase):
    def test_fixed_retains_previous_endpoints_and_online_history_never_exposes_protected_slots(self):
        jobs = [Message('p', 'periodic', 0, 0, 16_320, 4_000_000, 40),
                Message('blocked', 'event', 10, 0, 0, 2_000_000, 40),
                Message('open', 'event', 11, 125_000, 125_000, 2_125_000, 40)]
        calendar = [{4: 'p'}, {}]
        fixed, costs, _ = episode.run_arm(jobs, 29, None, None, None, 'fixed', calendar)
        reference = evaluate_arm(jobs, 29, calendar)
        for key, value in reference.costs.items():
            self.assertEqual(costs[key], value)
        for mid in fixed:
            for key in ('reason', 'completion_ns', 'gateway_ns', 'timely'):
                self.assertEqual(fixed[mid][key], reference.outcomes[mid][key])
        ctl = RecordingControl(calendar)
        _, costs, actual = episode.run_arm(jobs, 29, ctl, ctl, ctl, 'joint', calendar)
        self.assertEqual(costs['control_menu_bits'], 8)
        self.assertEqual(costs['transfer_frames'], 1)
        self.assertEqual(costs['gf_ctus'], 7 * 16)
        self.assertEqual(ctl.ctu_history[0], (None,) * 4)
        self.assertEqual([None if o is None else o.opened for o in ctl.ctu_history[1]], [12, None, 20, 16])
        self.assertEqual(ctl.debt_decodes[0], {})
        self.assertEqual(set(ctl.debt_decodes[1]), {3})
        self.assertEqual(ctl.ctu_history[1][2].visible_ns, air.OBSERVATION_OFFSET_NS)
        self.assertLess(ctl.ctu_history[1][2].visible_ns, actual[1]['freeze_ns'])
        clk = RecordingControl(calendar)
        episode.run_arm(jobs, 29, clk, clk, clk, 'clock_ctu', calendar)
        self.assertTrue(all(o is None for frame in clk.ctu_history for o in frame))
        self.assertEqual(clk.debt_decodes, ctl.debt_decodes)

    def test_successful_radio_packets_are_counted_separately_from_tsn_overflow(self):
        jobs = [Message(str(k), 'event', k, 0, 0, 2_000_000, 40) for k in range(4)]

        def four_decodes(frame, events, opened, transfer, radio):
            slot = 1
            ingress = air.gateway_ingress_ns(frame, slot * air.RBS)
            attempts = [air.Attempt(m.mid, m.ue, 'event', slot, k, 4, True,
                                    'decoded', ingress, air.OBSERVATION_OFFSET_NS)
                        for k, m in enumerate(events)]
            stats = tuple(air.GroupObservation(s, 16, 12 if s == slot else 16,
                                               4 if s == slot else 0, 0, 4 if s == slot else 0,
                                               air.OBSERVATION_OFFSET_NS) for s in opened)
            return attempts, stats, 4

        with patch.object(episode, 'run_event_groups', side_effect=four_decodes):
            outcomes, costs, _ = episode.run_arm(jobs, 1, None, None, None, 'fixed', [{}])
        self.assertEqual(costs['gf_attempts'], 4)
        self.assertEqual(sum(r['radio_reason'] == 'decoded' for r in outcomes.values()), 4)
        self.assertEqual(sum(r['timely'] for r in outcomes.values()), 3)
        self.assertEqual(sum(r['reason'] == 'cqf_buffer_overflow' for r in outcomes.values()), 1)


if __name__ == '__main__':
    unittest.main()
