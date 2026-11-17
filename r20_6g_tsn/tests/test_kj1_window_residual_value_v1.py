"""Synthetic public fixtures and fitted-value checks; no business source."""
import copy
import json
import unittest
import uuid
from pathlib import Path
from types import SimpleNamespace

import torch

from r20_6g_tsn.research import kj1_window_residual_value_v1 as V


def fixture():
    law, endpoint = V.M.binding(1920)
    public = V.N.N.Q.PublicState.promote(V.M.PublicState(law, endpoint, 1005*V.R.MS))
    public = V.N.PublicState.promote(public)
    ready, tick = 5*V.R.MS//2, 3*V.R.MS
    public.observe(tick, tuple((ready, dict(kind='SR', ue=u, epoch_observed=2)) for u in (4, 6)))
    grants = []
    for u in (4, 6):
        grant = next(g for row in public.rows() if row[4] == 12
                     for g in [public.grant(u, row)] if public.legal_reference(g))
        grants.append(grant)
    return public, tuple(grants)


class ResidualTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_public_postcommit_independence_no_service_or_clock_advance(self):
        public, options = fixture()
        before = copy.deepcopy(public.__dict__)
        after = V.post_commit(public, options[0])
        self.assertEqual(public.tick, after.tick)
        self.assertEqual(after.serial, public.serial+1)
        self.assertEqual(public.window_obligations.snapshot(), after.window_obligations.snapshot())
        for name in ('ledger', 'grants', 'active', 'last_pid', 'ues', 'metrics', '_forecast_cache'):
            self.assertIsNot(getattr(after, name), getattr(public, name), name)
        self.assertFalse(public.ues[4].touched)
        self.assertTrue(after.ues[4].touched)
        self.assertIn(4, public.candidates())
        self.assertNotIn(4, after.candidates())
        self.assertEqual(before['serial'], public.serial)
        self.assertEqual(before['grants'], public.grants)
        self.assertEqual(before['active'], public.active)
        self.assertEqual(before['last_pid'], public.last_pid)
        self.assertEqual(before['ledger'].grants, public.ledger.grants)
        self.assertEqual(before['ledger'].controls, public.ledger.controls)
        self.assertEqual(before['ledger'].book.reservations, public.ledger.book.reservations)
        self.assertEqual(before['ledger'].last_pid_end, public.ledger.last_pid_end)
        self.assertEqual(before['ledger'].last_dci_pusch, public.ledger.last_dci_pusch)
        for name in ('grants', 'controls', 'last_pid_end', 'last_dci_pusch'):
            self.assertIsNot(getattr(after.ledger, name), getattr(public.ledger, name), name)
        self.assertIsNot(after.ledger.book, public.ledger.book)
        self.assertIsNot(after.ledger.book.reservations, public.ledger.book.reservations)
        self.assertIs(after.ledger.parent, public.ledger.parent)
        self.assertIn((4, options[0].pid), after.ledger.last_pid_end)
        self.assertNotIn((4, options[0].pid), public.ledger.last_pid_end)
        self.assertEqual(before['window_obligations'].snapshot(), public.window_obligations.snapshot())

    def test_full_shared_raw_information_and_vq_pending_not_cleared(self):
        public, options = fixture()
        encoded = V.encode_menu(public, options)
        json.dumps(encoded, allow_nan=False)
        self.assertEqual(len(encoded['after']), 2)
        for state in encoded['after']:
            self.assertEqual(len(state['ue_rows']), 2)
            self.assertTrue(all(row[18] == 1 and row[21] == 1 for row in state['ue_rows']))
            self.assertAlmostEqual(sum(row[1] for row in state['vq_rows']), 2/3)
            self.assertAlmostEqual(sum(row[2] for row in state['vq_rows']), 1/3)
            self.assertAlmostEqual(sum(row[3] for row in state['vq_rows']), 1/3)
        self.assertEqual(public.serial, 0)

    def test_private_poison_and_public_shadow_frame(self):
        public, options = fixture()
        reference = V.encode_menu(public, options)
        public._messages = object()
        public._cqf = object()
        public._future_feedback = object()
        self.assertEqual(reference, V.encode_menu(public, options))
        # A decoded PUBLIC shadow reservation is represented with public clocks.
        public.shadow._pending[('fixture',)] = SimpleNamespace(
            arrival=public.tick-2, eligible=public.tick+10, wire_bytes=84)
        encoded = V.encode_menu(public, options)
        self.assertEqual(len(encoded['after'][0]['resource_rows']), 2)

    def test_same_initial_parameters_and_true_window_reference(self):
        public, options = fixture()
        encoded = V.encode_menu(public, options)
        no, yes = V.ResidualValue(1, False), V.ResidualValue(1, True)
        for key, value in no.model.state_dict().items():
            self.assertTrue(torch.equal(value, yes.model.state_dict()[key]), key)
        for model in (no, yes):
            self.assertEqual(model.predict(encoded), [0., 0.])
            self.assertEqual(model.choose_index(encoded), 0)

    def test_no_vq_is_independent_of_aggregate_not_raw_context(self):
        public, options = fixture()
        encoded = V.encode_menu(public, options)
        model = V.ResidualValue(0, False)
        with torch.no_grad():
            model.model.head[-1].weight.fill_(.1)
        altered = copy.deepcopy(encoded)
        for i, state in enumerate(altered['after']):
            state['vq_rows'] = [[.7, 200.+i, 100.+i, 100.]]
        self.assertEqual(model.predict(encoded), model.predict(altered))

    def test_whole_menu_loss_not_weighted_by_candidate_count(self):
        public, options = fixture()
        encoded = V.encode_menu(public, options)
        expanded = copy.deepcopy(encoded)
        expanded['after'].append(copy.deepcopy(expanded['after'][1]))
        model = V.ResidualValue()
        samples = [dict(encoded=encoded, targets=[0, 1]),
                   dict(encoded=expanded, targets=[0, 2, 2])]
        self.assertEqual(float(model._loss(samples, [0, 1]).detach()), 2.5)

    def test_synthetic_fit_selection_guard_and_checkpoint(self):
        public, options = fixture()
        encoded = V.encode_menu(public, options)
        samples = [dict(encoded=copy.deepcopy(encoded), targets=[0, 0]) for _ in range(4)]
        recipe = dict(epochs=2, checkpoints=[1, 2], minibatch_size=2)
        model = V.ResidualValue(0, True, recipe)
        calls = []
        receipt = model.fit(samples, [0, 1, 2], [3], guard=lambda: calls.append(1))
        self.assertEqual(receipt['selected_epoch'], 1)  # exact tie prefers earlier
        self.assertEqual(receipt['optimizer_steps'], 4)
        self.assertGreaterEqual(len(calls), 6)
        self.assertEqual(model.predict(encoded)[0], 0.)
        workspace = Path(__file__).resolve().parents[2]
        folder = workspace/'tmp'
        folder.mkdir(exist_ok=True)
        path = folder/('residual_fixture_'+uuid.uuid4().hex+'.pt')
        path.resolve().relative_to(workspace)
        try:
            model.save(path)
            restored = V.ResidualValue.load(path)
            self.assertEqual(model.predict(encoded), restored.predict(encoded))
            self.assertEqual(restored.fit_receipt, receipt)
        finally:
            path.unlink(missing_ok=True)
        with self.assertRaises(ValueError):
            model.fit(samples, [0, 1], [1])

    def test_epoch_selection_uses_heldout_only_and_negative_labels_retained(self):
        public, options = fixture()
        encoded = V.encode_menu(public, options)
        model = V.ResidualValue(config=dict(epochs=1, checkpoints=[1], minibatch_size=1))
        samples = [dict(encoded=encoded, targets=[0, -1]), dict(encoded=encoded, targets=[0, 1])]
        receipt = model.fit(samples, [0], [1])
        self.assertEqual(receipt['train_indices'], [0])
        self.assertEqual(receipt['validation_indices'], [1])
        self.assertEqual(receipt['optimizer_steps'], 1)
        self.assertEqual(model.predict(encoded)[0], 0.)


if __name__ == '__main__':
    unittest.main()
