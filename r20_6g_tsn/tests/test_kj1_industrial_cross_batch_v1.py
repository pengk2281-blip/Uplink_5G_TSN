from itertools import combinations, permutations
import unittest

from r20_6g_tsn.research import kj1_industrial_mixed_v1 as base
from r20_6g_tsn.research.kj1_industrial_cross_batch_v1 import Clock, DecisionState, Episode
from r20_6g_tsn.research.kj1_industrial_flow_profile_v1 import Message
from r20_6g_tsn.research.kj1_industrial_rules_v1 import Rule
from tools.check_industrial_oai_trace import trace_summary
from tools.check_kj1_cross_batch import finish, match_slots, sample_compatible_upper

PROFILE = base.Profile.create('control', 7)


class CrossBatchTests(unittest.TestCase):
    def test_full_cutoff_applies_to_sr_including_exact_boundary(self):
        msg = Message(12, 0, 4500)
        outcomes = []
        for ahead in (0, 499, 500, 1000):
            ep = Episode(PROFILE, [msg], Rule('oldest'), Clock('technical', freeze_us=ahead))
            for _ in range(5):
                ep.step()
            outcomes.append(ep.runtime.sent[msg])
        self.assertEqual(outcomes, [2, 2, 4, 4])

    def test_late_notice_preserves_actual_rx_and_egress(self):
        msgs = [Message(12, 0, 4500), Message(13, 0, 4500), Message(14, 0, 9950)]
        for wait, expected in ((499, ()), (500, (13,)), (1000, (12, 13))):
            ep = Episode(PROFILE, msgs, Rule('oldest'), Clock('technical', notify_us=wait))
            for _ in range(3):
                ep.step()
            self.assertEqual(tuple(g.ue for g in ep.public.inflight_at_start), expected)
            self.assertEqual(ep.runtime.decoded[msgs[1]], 10000 * base.US)
            self.assertEqual(ep.runtime.egress.gated[msgs[0]], 10002160)
            self.assertEqual(ep.runtime.egress.gated[msgs[1]], 10512160)

    def test_late_positive_does_not_reopen_consumed_request(self):
        public = DecisionState(PROFILE, Clock('technical', freeze_us=500))
        public.observe(10500000, ((5000000, ('sr', (4500000, (12,), ()))),))
        public.commit(public.legal_actions()[0])
        public.observe(15500000, ((10000000, ('sr', (9500000, (12,), ()))),))
        self.assertFalse(public.legal_actions())

    def test_truth_cannot_admit_a_dci_from_newer_invisible_request(self):
        ep = Episode(PROFILE, [Message(12, 0, 4500)], Rule('oldest'), Clock('technical', freeze_us=500))
        ep.step()
        ep.step()
        self.assertEqual(ep.runtime.positive, {12})
        self.assertEqual(ep.public.legal_actions(), ())
        with self.assertRaises(ValueError):
            ep.port.submit(base.Grant(12, 2, 27, 15, 0))

    def test_matching_upper_against_small_exhaustive_schedule(self):
        msgs = [Message(12, 0, 4900), Message(13, 0, 5000), Message(14, 0, 9010)]
        for allow_old in (False, True):
            maximum = 0
            for n in range(1, 4):
                for group in combinations(msgs, n):
                    for slots in permutations(range(12), n):
                        def valid(m, s):
                            sr = max(0, (m.born - 4500 + 4999) // 5000)
                            return (allow_old or s//2 >= sr+2) and m.born <= s//2*5000+4000+s%2*500 and finish(s)<=m.due*base.US
                        if all(valid(m, s) for m, s in zip(group, slots)):
                            maximum = n
            self.assertEqual(len(match_slots(msgs, 2, allow_old)), maximum)

    def test_trace_pairing_handles_equal_time_mismatch_and_frame_wrap(self):
        sample = b"""1.000000 D pusch.sched rnti=7,sfn=1023,slot=19,hpid=2,round=1,tbs=116
1.005000 D pusch.sched rnti=7,sfn=0,slot=9,hpid=3,round=0,tbs=24
1.005000 U phy.ok rnti=7,sfn=1023,slot=19,hpid=2,rnd=1,tbs=116
1.006200 U phy.nok rnti=7,sfn=0,slot=9,hpid=3,rnd=0,tbs=72
"""
        counts = trace_summary(sample)['counts']
        self.assertEqual(counts['same_microsecond'], 1)
        self.assertEqual(counts['unmatched_grant'], 1)
        self.assertEqual(counts['unmatched_phy'], 1)

    def test_upper_bounds_include_exhaustive_stale_request_schedules(self):
        events = [Message(12, 0, 4200), Message(12, 1, 24400), Message(13, 0, 4100),
                  Message(14, 0, 4000), Message(15, 0, 3900)]
        borrowed = []

        def search(cycle, snapshots, last, sent, good):
            if cycle == 9:
                return len(good)
            menu = [u for u in snapshots[0] if last.get(u, -1) <= cycle-2]
            possibilities = [()]
            possibilities += [((u, s),) for s in (0, 1) for u in menu]
            possibilities += [((a, 0), (b, 1)) for a, b in permutations(menu, 2)]
            best = 0
            for plan in possibilities:
                issued, sent_now, timely = dict(last), set(sent), set(good)
                for u, offset in plan:
                    issued[u] = cycle
                    t = 5000*cycle + 4000 + 500*offset
                    head = next((m for m in events if m.ue==u and m.born<=t<m.due and m not in sent_now), None)
                    if head:
                        sent_now.add(head)
                        if finish(2*cycle+offset) <= head.due*base.US:
                            timely.add(head)
                            if head.born > (cycle-2)*5000+4500:
                                borrowed.append(head)
                s = 5000*cycle+4500
                positives = {m.ue for m in events if m.born<=s<m.due and m not in sent_now and
                             issued.get(m.ue, -1)!=cycle}
                best = max(best, search(cycle+1, (snapshots[1], positives), issued, sent_now, timely))
            return best

        achievable = search(0, (set(),set()), {}, set(), set())
        self.assertIn(events[1], borrowed)
        self.assertLessEqual(achievable, sample_compatible_upper(events, 2))
        self.assertLessEqual(achievable, (len(match_slots(events,2,False))+len(events))//2)


if __name__ == '__main__':
    unittest.main()
