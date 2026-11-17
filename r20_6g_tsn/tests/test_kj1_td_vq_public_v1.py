"""Synthetic public-state fixtures; no source tape or business trajectory."""
import pickle
import unittest
from r20_6g_tsn.research import standard_nr_kj1_causal_adapter_v1 as A
from r20_6g_tsn.research import standard_nr_kj1_factorized_policy_v1 as old
from r20_6g_tsn.research.kj1_td_vq_public_v1 import (
    PublicDebtAdapter, FreeRoot31, ListMenu31, FEATURE_NAMES)


def adapter(use_vq):
    return PublicDebtAdapter(use_vq=use_vq, protocol_bytes=23,
        deadline_ticks=2*A.MS, source_end_tick=1000*A.MS)


def positive(ue=5):
    return dict(ue=ue, kind='PUSCH', crc='OK', grant_id='synthetic_public',
        bsr=[dict(lcg=1, lower_bytes=23)], rlc=[], complete_protocols=[])


class PublicIntegrationTests(unittest.TestCase):
    def test_same_full_root_and_conditional_permissions(self):
        before = old.FactorizedAdapter()
        after = adapter(True)
        for owner in (before, after):
            owner.observe(A.MS, [(A.MS-1, positive())])
        a, b = old.FreeRoot(before), FreeRoot31(after)
        self.assertEqual(a.cohorts, b.cohorts)
        self.assertEqual(a.menu.options, b.menu.options)
        for index in (0, next(i for i,c in enumerate(b.cohorts) if c.ue_ids == (5,)), len(b.cohorts)):
            ca, cb = a.conditional(index), b.conditional(index)
            if ca is None:
                self.assertIsNone(cb)
            else:
                self.assertEqual(ca.options, cb.options)
                self.assertEqual(len(ca.options), sum(cb.counts))
                self.assertTrue(all(action in after.menu() for action in cb.options))
        self.assertEqual(after.rule_select(), before.rule_select())

    def test_same_base_features_and_only_three_masked_channels(self):
        with_vq, without = adapter(True), adapter(False)
        for owner in (with_vq, without):
            owner.observe(A.MS, [(A.MS-1, positive())])
            owner.observe(A.MS+A.EDGES[8])
        actions = tuple(with_vq.menu().for_ue(5))
        left, right = with_vq.features(actions), without.features(actions)
        self.assertEqual(with_vq.debt.snapshot(), without.debt.snapshot())
        self.assertEqual(len(FEATURE_NAMES), 31)
        self.assertTrue(any(row[28] > 0 for row in left))
        for a,b in zip(left,right):
            self.assertEqual(a[:28], b[:28])
            self.assertEqual(b[28:], (0.,0.,0.))
        self.assertEqual(with_vq.rule_select(actions, left), without.rule_select(actions, right))

    def test_pending_commit_does_not_clear_debt_and_stale_menu_rejected(self):
        owner = adapter(True)
        owner.observe(A.MS, [(A.MS-1, positive())])
        owner.observe(A.MS+A.EDGES[8])
        actions = tuple(owner.menu().for_ue(5))
        menu = ListMenu31(owner, actions)
        debt = owner.debt.snapshot()
        owner.commit(actions[0])
        self.assertEqual(owner.debt.snapshot(), debt)
        with self.assertRaises(RuntimeError): menu.action(0)
        pending = tuple(owner.menu().for_ue(5))
        self.assertTrue(pending)
        for row in owner.features(pending):
            self.assertGreater(row[17], 0)
            self.assertEqual(row[26:28], (0.,0.))

    def test_restore_and_public_visibility_rejection(self):
        owner = adapter(True)
        owner.observe(A.MS, [(A.MS-1, positive())])
        restored = pickle.loads(pickle.dumps(owner))
        point = A.MS+A.EDGES[8]
        for item in (owner, restored): item.observe(point)
        self.assertEqual(owner.debt.snapshot(), restored.debt.snapshot())
        actions = tuple(owner.menu().for_ue(5))
        self.assertEqual(owner.features(actions), restored.features(actions))
        with self.assertRaises(ValueError): owner.observe(point, [(point, positive())])
        with self.assertRaises(Exception):
            owner.observe(point, [(point-1, dict(positive(), private_birth=0))])


if __name__ == '__main__': unittest.main()
