"""Focused public-interface checks; no stored business tape or optimizer use.

These tests use one tiny deterministic event fixture. They do not establish
business improvement, train a learner, or access DEV/confirmation data.
"""
import copy
from dataclasses import replace
import pickle
import unittest

import torch

from r20_6g_tsn.research import kj1_pending_small_followup_v1 as N
from r20_6g_tsn.research import kj1_scenario_padding_bsr_v1 as P
from r20_6g_tsn.research.standard_nr_kj1_shared_distribution_v1 import pack

Q, M, R = P.Q, P.Q.M, P.Q.R


def source():
    return (M.C.SourceMessage(11, 'E2', R.MS, 'pending-small-fixture', bytes(range(20))),)


def episode(*, enabled=True, predecessor=False):
    cls = P.LearningEpisode if predecessor else N.LearningEpisode
    kwargs = {} if predecessor else {'followup_enabled': enabled}
    ep = cls(source(), phase=0, horizon=6*R.MS, scope='technical_subset',
             role='TECHNICAL', **kwargs)
    tick = R.span(1, 0, 8)[0]
    ep.runtime.advance(tick)
    ep.public.observe(tick, ep.port.drain())
    return ep


def physical(public):
    return tuple(N.build_menu(public, use_vq=False)[0])


def submit(ep, grant):
    ep.port.submit(grant)
    ep.public.commit(grant)


def pending_fixture(*, latest=False):
    ep = episode()
    smalls = [g for g in physical(ep.public) if g is not None and g.width == 2]
    if not smalls:
        raise AssertionError('fixture must expose a real legal small grant')
    key = lambda g: (g.interval[0], g.rb, g.pid)
    grant = (max if latest else min)(smalls, key=key)
    submit(ep, grant)
    return ep, grant


def dense(menu):
    return menu.features[torch.tensor(menu.inverse, dtype=torch.int64)]


def add_public_request(public, ue, *, urgent=False):
    """Public-state unit fixture; no hidden source/deadline lookup."""
    state = public.ue(ue)
    state.lo = state.hi = 1
    state.first_sr = public.tick-100
    count = public.profile['mac_and_bearer']['sr_trans_max']-1 if urgent else 1
    state.request_times = tuple(public.tick-100-j for j in range(count))
    return state


class PendingSmallFollowupTests(unittest.TestCase):
    def test_disabled_menu_distribution_and_rule_preserve_predecessor(self):
        old, new = episode(predecessor=True), episode(enabled=False)
        for stage in range(2):
            for use_vq in (False, True):
                ao, a, _, a_scope = P.build_menu(old.public, use_vq=use_vq)
                bo, b, _, b_scope = N.build_menu(new.public, use_vq=use_vq)
                self.assertEqual(tuple(ao), tuple(bo))
                self.assertEqual(a_scope, b_scope)
                self.assertEqual(pack(a), pack(b))
            self.assertEqual(M.CausalPolicy('DEADLINE').choose(old.public),
                             N.DeadlinePolicy().choose(new.public))
            if stage == 0:
                small = next(g for g in ao if g is not None and g.width == 2)
                submit(old, small)
                submit(new, small)

    def test_only_one_full_different_pid_after_pending_small(self):
        ep, small = pending_fixture()
        self.assertIn(11, N.pending_small_ues(ep.public))
        options = physical(ep.public)
        followups = [g for g in options if g is not None and g.ue == 11]
        self.assertTrue(followups)
        for grant in followups:
            self.assertEqual(grant.width, 12)
            self.assertNotEqual(grant.pid, small.pid)
            self.assertGreaterEqual(grant.interval[0], small.interval[1])
            self.assertTrue(ep.public.legal_reference(grant))
            self.assertTrue(N.action_allowed(ep.public, grant))
            self.assertFalse(N.action_allowed(ep.public, replace(grant, pid=small.pid)))
        submit(ep, followups[0])
        self.assertNotIn(11, N.pending_small_ues(ep.public))
        self.assertFalse(any(g is not None and g.ue == 11 for g in physical(ep.public)))

    def test_same_dci_reverse_order_is_not_a_followup(self):
        ep, small = pending_fixture(latest=True)
        earlier_physical = []
        for row in ep.public.rows():
            if row[4] != 12:
                continue
            grant = ep.public.grant(11, row)
            if grant is not None and grant.interval[1] <= small.interval[0]:
                if ep.public.legal_reference(grant):
                    earlier_physical.append(grant)
        self.assertTrue(earlier_physical, 'same-DCI reverse-order witness is required')
        exposed = physical(ep.public)
        for grant in earlier_physical:
            self.assertNotIn(grant, exposed)
            self.assertFalse(N.action_allowed(ep.public, grant))
        for grant in exposed:
            if grant is not None and grant.ue == 11:
                self.assertGreaterEqual(grant.interval[0], small.interval[1])

    def test_actual_runtime_accepts_followup_before_small_feedback(self):
        ep, small = pending_fixture()
        full = next(g for g in physical(ep.public) if g is not None and g.ue == 11)
        self.assertLess(ep.public.tick, small.interval[1]+R.DECODE)
        submit(ep, full)
        ep.runtime.advance(4*R.MS)
        ep.public.observe(4*R.MS, ep.port.drain())
        ep.settle()
        self.assertTrue(ep.journal['pending-small-fixture'][1])
        self.assertLessEqual(ep.journal['pending-small-fixture'][0], 3*R.MS)
        self.assertEqual(ep.runtime.costs['DCI'], 2)
        self.assertEqual(ep.runtime.costs['DG_reserved_PRB_symbols'], 28)
        self.assertEqual(ep.public.request_debt.entries[11].octet_mask.bit_count(), 23)

    def test_resource_overlap_and_existing_reservations_remain_binding(self):
        ep, small = pending_fixture()
        followup = next(g for g in physical(ep.public) if g is not None and g.ue == 11)
        add_public_request(ep.public, 13)
        blocker = replace(followup, ue=13, pid=1, ndi=0,
                          grant_id=f'E1:{ep.public.serial}')
        self.assertTrue(ep.public.legal_reference(blocker))
        submit(ep, blocker)
        target_on_reserved_resource = replace(blocker, ue=11, pid=2,
                                              grant_id=f'E1:{ep.public.serial}')
        self.assertFalse(N.action_allowed(ep.public, target_on_reserved_resource))
        for grant in physical(ep.public):
            if grant is None:
                continue
            self.assertTrue(ep.public.legal_reference(grant))
            if grant.ue == 11:
                overlap = (max(grant.interval[0], blocker.interval[0]) <
                           min(grant.interval[1], blocker.interval[1]))
                rb_overlap = max(grant.rb, blocker.rb) < min(
                    grant.rb+grant.width, blocker.rb+blocker.width)
                self.assertFalse(overlap and rb_overlap)
                self.assertGreaterEqual(grant.interval[0], small.interval[1])

    def test_completed_or_unrequested_or_mixed_ue_cannot_extend(self):
        ep, _ = pending_fixture()
        done = copy.deepcopy(ep.public)
        done.ues[11].completed = True
        self.assertNotIn(11, N.pending_small_ues(done))
        unknown = copy.deepcopy(ep.public)
        unknown.ues[11].request_times = ()
        unknown.ues[11].positive_bsr = False
        self.assertNotIn(11, N.pending_small_ues(unknown))
        mixed = copy.deepcopy(ep.public)
        mixed.ues[0] = copy.deepcopy(mixed.ues[11])
        mixed.active = [replace(g, ue=0) for g in mixed.active]
        self.assertNotIn(0, N.pending_small_ues(mixed))
        for public in (done, unknown):
            self.assertFalse(any(g is not None and g.ue == 11
                                 for g in physical(public)))

    def test_pending_full_and_multiple_pending_small_do_not_extend(self):
        ep, small = pending_fixture()
        full = copy.deepcopy(ep.public)
        full.active = [replace(small, width=12)]
        self.assertNotIn(11, N.pending_small_ues(full))
        multiple = copy.deepcopy(ep.public)
        multiple.active.append(replace(small, grant_id='fixture:99', pid=2))
        self.assertNotIn(11, N.pending_small_ues(multiple))

    def test_ordinary_urgent_maintenance_is_identical_and_pending_is_not_urgent(self):
        ep, _ = pending_fixture()
        old_count = ep.public.profile['mac_and_bearer']['sr_trans_max']-1
        ep.public.ues[11].request_times = tuple(ep.public.tick-100-j for j in range(old_count))
        options, menu, _, scope = N.build_menu(ep.public, use_vq=False)
        self.assertGreater(menu.size, 1)
        self.assertNotEqual(scope, 'common_urgent_SR_maintenance')
        self.assertTrue(any(g is not None and g.ue == 11 for g in options))
        add_public_request(ep.public, 13, urgent=True)
        reference = M.CausalPolicy('DEADLINE').choose(N.ordinary_view(ep.public))
        options, menu, _, scope = N.build_menu(ep.public, use_vq=False)
        self.assertEqual(scope, 'common_urgent_SR_maintenance')
        self.assertEqual(menu.size, 1)
        self.assertEqual(tuple(options), (reference,))
        self.assertEqual(N.DeadlinePolicy().choose(ep.public), reference)

    def test_pending_public_channels_are_common_without_fictitious_service_credit(self):
        ep = episode()
        before_confirmed = ep.public.debt.snapshot()
        before_request = ep.public.request_debt.snapshot()
        small = next(g for g in physical(ep.public) if g is not None and g.width == 2)
        submit(ep, small)
        self.assertEqual(ep.public.debt.snapshot(), before_confirmed)
        self.assertEqual(ep.public.request_debt.snapshot(), before_request)
        ao, a, _, _ = N.build_menu(ep.public, use_vq=False)
        bo, b, _, _ = N.build_menu(ep.public, use_vq=True)
        self.assertEqual(tuple(ao), tuple(bo))
        fa, fb = dense(a), dense(b)
        self.assertTrue(torch.equal(fa[:, :21], fb[:, :21]))
        self.assertTrue(torch.equal(fa[:, 22:], fb[:, 22:]))
        self.assertFalse(bool(fa[:, 21].any()))
        indices = [i for i, grant in enumerate(bo) if grant is not None and grant.ue == 11]
        self.assertTrue(indices)
        expected_wait = max(0, small.interval[1]+R.DECODE+1-ep.public.tick)/(2*R.MS)
        for index in indices:
            self.assertEqual(float(fb[index, 17]), 0.)
            self.assertEqual(float(fb[index, 19]), 0.)
            self.assertEqual(float(fb[index, 20]), 0.)
            self.assertEqual(float(fb[index, 22]), 1.)
            self.assertAlmostEqual(float(fb[index, 23]), expected_wait, places=6)
        self.assertGreater(float(fb[indices, 21].max()), 0.)

    def test_menu_is_detached_from_private_sources_and_runtime(self):
        ep, _ = pending_fixture()
        before = pack(N.build_menu(ep.public, use_vq=True)[1])
        ep.runtime._messages.clear()
        ep.runtime._ues.clear()
        after = pack(N.build_menu(ep.public, use_vq=True)[1])
        self.assertEqual(before, after)
        numeric = N.build_menu(ep.public, use_vq=True)[1]
        self.assertFalse(hasattr(numeric, 'runtime'))
        self.assertFalse(hasattr(numeric, 'public'))

    def test_rule_chosen_action_is_in_shared_complete_menu(self):
        ep, _ = pending_fixture()
        add_public_request(ep.public, 13)
        options = physical(ep.public)
        action = N.DeadlinePolicy().choose(ep.public)
        self.assertIn(action, options)
        self.assertIsNotNone(action)
        reference = Q.L.NumericMenu(N.public_features(ep.public, options, use_vq=True))
        compressed = N.build_menu(ep.public, use_vq=True)[1]
        self.assertEqual(pack(reference), pack(compressed))

    def test_checkpoint_explicit_successor_binding(self):
        ep, _ = pending_fixture()
        old = episode(predecessor=True)
        with self.assertRaises(ValueError):
            N.LearningEpisode.restore_bytes(old.checkpoint_bytes())
        data = ep.checkpoint_bytes()
        bundle = pickle.loads(data)
        self.assertEqual(bundle['feature_schema'], N.FEATURE_NAMES)
        restored = N.LearningEpisode.restore_bytes(data)
        self.assertIsInstance(restored.public, N.PublicState)
        self.assertEqual(pack(N.build_menu(ep.public, use_vq=True)[1]),
                         pack(N.build_menu(restored.public, use_vq=True)[1]))
        self.assertEqual(ep.public.request_debt.snapshot(), restored.public.request_debt.snapshot())
        self.assertEqual(ep.public.debt.snapshot(), restored.public.debt.snapshot())

    def test_ppo_update_and_world_settlement_not_replaced(self):
        self.assertIs(N.ScenarioPPO.update, Q.ScenarioPPO.update)
        self.assertIs(N.LearningEpisode.step, P.LearningEpisode.step)
        self.assertIs(N.LearningEpisode.settle, P.LearningEpisode.settle)


if __name__ == '__main__':
    unittest.main()
