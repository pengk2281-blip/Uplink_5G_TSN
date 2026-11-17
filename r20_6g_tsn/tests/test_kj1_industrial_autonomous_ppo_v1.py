import unittest

import numpy as np
import torch

from r20_6g_tsn.research import kj1_industrial_autonomous_ppo_v1 as p
from r20_6g_tsn.research.kj1_industrial_cross_batch_v1 import DecisionState, Episode
from r20_6g_tsn.research.kj1_industrial_flow_profile_v1 import Message
from r20_6g_tsn.research.kj1_industrial_rules_v1 import Rule


class AutonomousTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_same_public_prefix_even_with_different_private_births(self):
        ctrls = [p.Controller(), p.Controller()]
        for born, ctrl in zip((700, 4100), ctrls):
            ep = Episode(p.PROFILE, [Message(12, 0, born)], ctrl, p.CLOCK)
            for _ in range(3):
                ep.step()
        for a, b in zip(ctrls[0].decisions, ctrls[1].decisions):
            for x, y in ((a.raw, b.raw), (a.queues, b.queues), (a.mask, b.mask)):
                np.testing.assert_array_equal(x, y)
        self.assertTrue(any(d.action != p.STOP for d in ctrls[0].decisions))

    def test_ledger_transfers_and_mask_keeps_all_legal_choices(self):
        state = DecisionState(p.PROFILE, p.CLOCK)
        state.observe(10500000, [(5000000, ("sr", (4500000, (12, 13), ())))])
        grants = state.legal_actions()
        menu = {p.action_id(g): g for g in grants}
        _, before, mask = p.observation(state, menu)
        self.assertEqual(set(np.flatnonzero(mask)), {0, 1, 2, 3, p.STOP})
        self.assertGreater(before[0, 0], 0)
        state.commit(menu[1])
        _, after, mask = p.observation(state, {p.action_id(g): g for g in state.legal_actions()})
        self.assertEqual(set(np.flatnonzero(mask)), {2, p.STOP})
        self.assertEqual(after[0, 0], 0)
        state.observe(15500000, [(10000000, ("sr", (9500000, (12, 13), ())))])
        _, after, _ = p.observation(state, {})
        self.assertEqual(after[p.STOP, -1], .5)
        self.assertNotIn(12, state.pending)

    def test_frozen_start_and_private_credit(self):
        net = p.GrantNet()
        ctrl = p.Controller()
        messages = [Message(12, 0, 1300), Message(13, 0, 1900), Message(14, 0, 3900),
                    Message(15, 0, 4100), Message(16, 0, 3300)]
        ep, journal = p.rollout(messages, ctrl)
        baseline = Episode(p.PROFILE, messages, Rule("lookahead_history"), p.CLOCK)
        while not baseline.complete:
            baseline.step()
        self.assertEqual(journal, baseline.result())
        self.assertEqual(ep.grant_log, baseline.grant_log)
        x, q, mask, _ = p.packed(ctrl.decisions[:12], True)
        a, v = net(x, q, mask)
        b, w = net(x, q * 0, mask)
        self.assertTrue(torch.equal(a, b) and torch.equal(v, w))
        adv, ret = p.credit(ctrl.decisions, journal)
        self.assertTrue(np.isfinite(ret).all())
        self.assertTrue(np.array_equal(adv, ret))
        # Recover undiscounted outcomes from the zero-value GAE recurrence.
        recovered = 0.
        for i, d in enumerate(ctrl.decisions):
            next_a = adv[i + 1] if i + 1 < len(adv) else 0.
            factor = 1. if i + 1 < len(adv) and d.batch == ctrl.decisions[i + 1].batch else .99 * .95
            recovered += adv[i] - factor * next_a
        self.assertAlmostEqual(recovered, sum(1 if ok else -1 for _, ok in journal.values()))


if __name__ == "__main__":
    unittest.main()
