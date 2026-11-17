"""Necessary finite fixtures only; no business source, rollout or optimizer update."""
import copy
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from r20_6g_tsn.research import kj1_window_obligation_selector_v1 as W


def sr(ue):
    return dict(kind='SR', ue=ue, epoch_observed=2)


def receive(ue, ready, *, complete=False, partial=False, positive=False):
    return dict(kind='PUSCH', ue=ue, crc='OK', receive_tick=ready,
        complete_protocols=((4, 0),) if complete else (),
        rlc=(dict(lcid=4, si=1, offset=0, data_octets=5),) if partial else (),
        bsr=(dict(lcg=1, lower_bytes=10),) if positive else ())


class ObligationTests(unittest.TestCase):
    def ledger(self):
        return W.WindowObligations(deadline_ticks=100, source_end_tick=1000, cycle=10, phase=3)

    def test_unique_admission_pending_partial_service_and_migration(self):
        q = self.ledger()
        q.observe(11, ((10, sr(4)),), {4: 90})
        self.assertEqual(q.queues, {83: 1})
        first = q.snapshot()
        for _ in range(5):
            self.assertEqual(q.pressure(4, 2), .5)
        self.assertEqual(first, q.snapshot())  # Query/decision frequency creates no debt.
        q.observe(12, ((10, sr(4)),), {4: 90})
        self.assertEqual(q.metrics['unique_arrivals'], 1)
        q.observe(20, (), {4: 70})
        self.assertEqual(q.queues, {63: 1})
        self.assertEqual(q.metrics['window_migrations'], 1)
        q.observe(21, ((20, receive(4, 20, partial=True)),), {4: 80})
        self.assertEqual(q.entries[4].latest_deadline, 70)
        self.assertEqual(q.queues, {63: 1})
        q.observe(31, ((30, receive(4, 30, complete=True)),), {4: 70})
        self.assertEqual(q.queues, {})
        self.assertEqual(q.metrics['visible_wireless_complete__not_CQF_success'], 1)
        q.observe(40, ((30, receive(4, 30, complete=True)), (39, sr(4))), {4: 100})
        self.assertEqual(q.metrics['unique_arrivals'], 1)
        self.assertEqual(len(q.active), 0)

    def test_mixed_sr_ambiguity_and_confirmation(self):
        q = self.ledger()
        q.observe(11, ((10, sr(1)),), {1: 90})
        self.assertNotIn(1, q.entries)
        q.observe(21, ((20, receive(1, 20, positive=True)),), {1: 90})
        self.assertEqual(q.metrics['unique_arrivals'], 1)
        self.assertEqual(q.queues, {83: 1})

    def test_expiry_is_failure_and_does_not_reopen(self):
        q = self.ledger()
        q.observe(11, ((10, sr(4)),), {4: 30})
        q.observe(30, (), {})
        self.assertEqual(q.metrics['expired_public_upper_bound__not_service'], 1)
        self.assertEqual(q.metrics['visible_wireless_complete__not_CQF_success'], 0)
        q.observe(41, ((40, receive(4, 40, complete=True)),), {4: 90})
        self.assertEqual(q.metrics['unique_arrivals'], 1)
        self.assertEqual(q.metrics['visible_wireless_complete__not_CQF_success'], 0)

    def test_visible_completion_processed_before_later_observation_expiry(self):
        q = self.ledger()
        q.observe(11, ((10, sr(4)),), {4: 30})
        q.observe(41, ((20, receive(4, 20, complete=True)),), {4: 30})
        self.assertEqual(q.metrics['visible_wireless_complete__not_CQF_success'], 1)
        self.assertEqual(q.metrics['expired_public_upper_bound__not_service'], 0)
        other = self.ledger()
        other.observe(11, ((10, sr(4)),), {4: 30})
        other.observe(41, ((40, receive(4, 40, complete=True)),), {4: 30})
        self.assertEqual(other.metrics['expired_public_upper_bound__not_service'], 1)
        self.assertEqual(other.metrics['visible_wireless_complete__not_CQF_success'], 0)

    def test_causality_and_private_field_rejection(self):
        for ready in (11, 12):
            with self.assertRaises(ValueError):
                self.ledger().observe(11, ((ready, sr(4)),), {4: 90})
        row = sr(4)
        row['true_application_deadline'] = 50
        with self.assertRaises(ValueError):
            self.ledger().observe(11, ((10, row),), {4: 90})

    def test_window_integer_boundaries_and_global_conservation(self):
        q = self.ledger()
        self.assertEqual([q.last_window(d) for d in (2, 3, 12, 13, 14)], [-7, 3, 3, 13, 13])
        q.observe(11, tuple((10, sr(u)) for u in (4, 6, 8)), {4: 90, 6: 90, 8: 60})
        q.observe(21, ((20, receive(4, 20, complete=True)),), {4: 90, 6: 60})
        self.assertEqual(sum(q.queues.values()), 2)
        self.assertEqual(q.queues, {53: 2})
        q.observe(100, (), {})
        self.assertEqual(q.metrics['unique_arrivals'], 3)
        self.assertEqual(q.metrics['visible_wireless_complete__not_CQF_success'], 1)
        self.assertEqual(q.metrics['expired_public_upper_bound__not_service'], 2)
        self.assertEqual(sum(q.queues.values()), 0)


class SelectorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def learner(self, arm):
        return W.ScenarioPPO(use_vq=arm, seed=0, max_buffer_bytes=1024*1024,
                             allow_updates=False)

    def test_initial_models_outputs_physical_rng_and_codec(self):
        a, b = self.learner(False), self.learner(True)
        for key, value in a.model.state_dict().items():
            self.assertTrue(torch.equal(value, b.model.state_dict()[key]), key)
        rows = [tuple([0.]*21+[2., .5, 0.])]*2
        vq_rows = [rows[0][:-1]+(.25,), rows[1][:-1]+(2.,)]
        no, yes = W.NumericMenu(rows), W.NumericMenu(vq_rows)
        self.assertEqual(list(no.counts), [1, 1])
        self.assertEqual(list(yes.counts), [1, 1])
        self.assertEqual(list(no.inverse), [0, 1])
        self.assertEqual(list(yes.inverse), [0, 1])
        for model, menu in ((a, no), (b, yes)):
            self.assertEqual(model.select_menu(menu, deterministic=True)[0], 0)
        for _ in range(16):
            ai, al, av = a.select_menu(no)
            bi, bl, bv = b.select_menu(yes)
            self.assertEqual((ai, al, av), (bi, bl, bv))
            self.assertTrue(torch.equal(a.generator.get_state(), b.generator.get_state()))
        index, log_prob, value = b.select_menu(yes, record=True)
        from r20_6g_tsn.research.standard_nr_kj1_shared_distribution_v1 import unpack
        features, counts, inverse = unpack(b.buffer[-1]['payload'])
        self.assertTrue(torch.equal(features, yes.features))
        self.assertEqual(list(counts), [1, 1])
        self.assertEqual(list(inverse), [0, 1])
        self.assertEqual(b.buffer[-1]['action'], index)
        self.assertEqual(b.buffer[-1]['log_prob'], log_prob)
        self.assertEqual(a.updates+b.updates, 0)

    def test_physical_dedup_and_window_first(self):
        g = W.R.Grant('E1:0', 4, 3, 0, 3, 36, 12, 1, 0, 3, 'first', 0)
        h = W.R.Grant('E1:0', 4, 3, 0, 3, 24, 12, 1, 0, 3, 'first', 0)
        public = SimpleNamespace(legal_reference=lambda x: x in (g, h))
        view = SimpleNamespace(ues={4: SimpleNamespace(request_times=())},
            profile={'mac_and_bearer': {'sr_trans_max': 4}}, candidates=lambda: [4], score=lambda x: 1.)
        graph = SimpleNamespace(choice=lambda kind, base: {'WINDOW': h, 'SCARCITY': h, 'MATCH': g}[kind])
        with patch.object(W.Q.QueryView, 'from_public', return_value=view), \
             patch.object(W.M, 'CausalPolicy', return_value=SimpleNamespace(choose=lambda v: g)), \
             patch.object(W.Q, 'DemandGraph', return_value=graph):
            options, scope, _, choices = W.candidate_choices(public)
        self.assertEqual(options, (h, g))  # Same UE, different physical position retained.
        self.assertEqual(choices['WINDOW'], h)
        self.assertEqual(len(options), 2)
        view.ues[4].request_times = (1, 2, 3)
        with patch.object(W.Q.QueryView, 'from_public', return_value=view), \
             patch.object(W.M, 'CausalPolicy', return_value=SimpleNamespace(choose=lambda v: g)), \
             patch.object(W.Q, 'DemandGraph') as constructor:
            options, scope, _, _ = W.candidate_choices(public)
        self.assertEqual(options, (g,))
        self.assertEqual(scope, 'common_urgent_SR_maintenance')
        constructor.assert_not_called()

    def test_real_public_fixture_common_features_mask_only23(self):
        law, endpoint = W.M.binding(1920)
        public = W.N.Q.PublicState.promote(W.M.PublicState(law, endpoint, 1005*W.R.MS))
        public = W.PublicState.promote(public)
        ready, tick = 5*W.R.MS//2, 3*W.R.MS
        public.observe(tick, ((ready, sr(4)), (ready, sr(6))))
        options, no, stamp, scope = W.build_menu(public, use_vq=False)
        other, yes, other_stamp, other_scope = W.build_menu(public, use_vq=True)
        self.assertEqual(options, other)
        self.assertEqual((stamp, scope), (other_stamp, other_scope))
        self.assertTrue(torch.equal(no.features[:, :23], yes.features[:, :23]))
        self.assertTrue(bool((no.features[:, 23] == 0).all()))
        self.assertGreater(float(yes.features[:, 23].sum()), 0.)
        self.assertTrue(all(g is None or public.legal_reference(g) for g in options))
        self.assertEqual(options[0], W.Q.decide(public, 'WINDOW')[0])
        self.assertEqual(public.window_obligations.metrics['unique_arrivals'], 2)
        before = copy.deepcopy(public.window_obligations.snapshot())
        learner = self.learner(False)
        policy = W.ModelPolicy(learner, collect=True, deterministic=True)
        selected = policy.choose(public)
        self.assertEqual(selected, options[0])
        self.assertEqual(before, public.window_obligations.snapshot())
        self.assertEqual(len(learner.buffer), int(len(options) > 1))

    def test_new_schema_empty_technical_checkpoint(self):
        episode = W.LearningEpisode([], phase=0, role='TECHNICAL', scope='technical_subset')
        restored = W.LearningEpisode.restore_bytes(episode.checkpoint_bytes())
        self.assertEqual(restored.public.window_obligations.snapshot(), episode.public.window_obligations.snapshot())
        self.assertEqual(restored.public.tick, 0)
        self.assertEqual(restored.index, 0)


if __name__ == '__main__':
    unittest.main()
