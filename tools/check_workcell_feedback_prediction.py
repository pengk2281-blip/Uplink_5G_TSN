"""Optional, pre-registered public-feedback diagnostic on frozen history actions."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import json
from math import log1p
from pathlib import Path

from r20_6g_tsn.research.standard_nr_kj1_bearer_v1 import SHORT_LIMITS
from tools import replay_workcell_service_debt as service
from tools.replay_workcell_service_debt import core


NO_REPORT = len(SHORT_LIMITS) + 1
CLASS_COUNT = NO_REPORT + 1
OUT = service.DEST / 'aux_prediction.json'


@dataclass
class GrantSample:
    transaction: tuple[int, int, int]
    key: tuple[int, int, bool, int]
    features: list[float]
    in_window: bool
    label: int = NO_REPORT


def public_features(cut_ns, position, state, debt_snapshot, capacity_bytes):
    """Pre-booking features of an eligible (gateway, slot) option."""
    cut, debt = cut_ns, debt_snapshot
    previous = -1 if state.index is None else state.index
    grants = state.issued - state.bsr_serial
    new_sr = state.sr_sample > state.bsr_sample
    relative = (debt.deadline_ns - cut) / (500 * core.MS) if debt.deadline_ns is not None else -1
    features = [float(i == previous) for i in range(-1, NO_REPORT)]
    features += [
        log1p(capacity_bytes), float(position), float(new_sr), log1p(grants),
        log1p(state.estimate()[0]), log1p(state.capacity_after_bsr()),
        log1p(max(0, cut-state.sr_public) / core.PERIOD) if state.sr_public >= 0 else -1,
        log1p(max(0, cut-state.bsr_public) / core.PERIOD) if state.bsr_public >= 0 else -1,
        max(-1., relative), log1p(debt.remaining_lower), log1p(debt.remaining_upper),
        log1p(debt.older_lower), log1p(debt.older_upper), log1p(debt.pending_capacity)]
    return (capacity_bytes, previous, new_sr, min(2, grants)), features, 0 < relative <= 1


class PublicFeedbackHead:
    """Read-only frozen head. Probability index 32 denotes absent feedback."""

    def __init__(self, mean, scale, weights):
        self.mean, self.scale, self.weights = mean, scale, weights

    @classmethod
    def from_json(cls, payload):
        import numpy as np
        return cls(*(np.asarray(payload[name]) for name in ('mean', 'scale', 'weights')))

    def probabilities(self, feature_vector):
        import numpy as np
        from scipy.special import softmax
        x = (np.asarray(feature_vector)-self.mean)/self.scale
        return softmax(x @ self.weights[:-1] + self.weights[-1], axis=-1)


class PublicFeedbackCollector(service.Controller):
    """Labels arrive from the normal published BSR callback, after feature capture."""

    def __init__(self, profile):
        super().__init__(profile, 'history')
        self.samples = {}

    def choose(self, cut, pos, last_free, candidates, states, prefix_hash):
        gw = super().choose(cut, pos, last_free, candidates, states, prefix_hash)
        if gw is None:
            return None
        state = states[gw]
        debt = self.books[gw].snapshot(cut)
        serial = state.issued + 1
        capacity = self.capacity(gw, cut // core.PERIOD)
        key, features, in_window = public_features(cut, pos, state, debt, capacity)
        entry = GrantSample((cut, gw, serial), key, features, in_window)
        if (gw, serial) in self.samples:
            raise ValueError('duplicate training identity')
        self.samples[gw, serial] = entry
        return gw

    def observe_bsr(self, gw, public, sample, serial, index):
        super().observe_bsr(gw, public, sample, serial, index)
        row = self.samples[gw, serial]
        if row.label != NO_REPORT or public != sample + core.SLOT + core.FEEDBACK:
            raise ValueError('unexpected, duplicate or mistimed public feedback')
        row.label = index


def collect(part, profile):
    source = service.SOURCE / f'source_{part}.csv'
    base = 'native' if profile == 'native' else 'wide'
    directory = service.SOURCE / part / base
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    if digest != json.loads((directory / 'summary.json').read_text(encoding='utf-8'))['input_sha256']:
        raise ValueError('unexpected development source')
    collector = PublicFeedbackCollector(profile)
    rows, info = core.run(core.read_source(source), base, 'controlled', controller=collector)
    if profile in ('native', 'wide'):
        service.verify_archive(rows, info['costs'], directory, 'history')
    samples = list(collector.samples.values())
    no_reply = sum(row.label == NO_REPORT for row in samples)
    if (len(samples), no_reply) != (info['costs']['grants'], info['costs']['empty_grants']):
        raise ValueError('missing label or grant')
    return samples, digest


def fit_and_score():
    import numpy as np
    from scipy.optimize import minimize
    from scipy.special import logsumexp, softmax

    train, sources = [], {}
    for profile in ('native', 'wide'):
        portion, sources['q1'] = collect('q1', profile)
        train.extend(portion)
    labels = np.array([row.label for row in train])
    raw = np.array([row.features for row in train])
    mean, scale = raw.mean(axis=0), raw.std(axis=0)
    scale[scale < 1e-9] = 1.

    def design(values):
        return np.column_stack(((values-mean)/scale, np.ones(len(values))))

    x = design(raw)
    targets = np.eye(CLASS_COUNT)[labels]
    prior = (targets.sum(axis=0)+1) / (len(labels)+CLASS_COUNT)
    transition = defaultdict(lambda: prior.copy())
    for row in train:
        transition[row.key][row.label] += 1.
    trans_probs = {key: counts/counts.sum() for key, counts in transition.items()}

    def objective(flat):
        weights = flat.reshape(x.shape[1], CLASS_COUNT)
        logits = x @ weights
        likelihood = np.mean(logsumexp(logits, axis=1) - logits[np.arange(len(labels)), labels])
        grad = x.T @ (softmax(logits, axis=1)-targets) / len(x)
        grad[:-1] += .001 * weights[:-1]
        return likelihood + .0005 * np.sum(weights[:-1]**2), grad.ravel()

    result = minimize(objective, np.zeros(x.shape[1]*CLASS_COUNT), method='L-BFGS-B', jac=True,
                      options={'maxiter': 150})
    weights = result.x.reshape(x.shape[1], CLASS_COUNT)

    def scores(rows, probabilities):
        truth = np.array([r.label for r in rows])
        targets = np.eye(CLASS_COUNT)[truth]
        return {'grants': len(rows), 'label_counts': dict(sorted(Counter(truth.tolist()).items())),
                'brier': float(np.mean(np.sum((probabilities-targets)**2, axis=1))),
                'accuracy': float(np.mean(np.argmax(probabilities, axis=1) == truth))}

    output = {}
    for profile in ('native', 'wide', 'matched', 'swing0', 'swing1'):
        rows, sources['q3'] = collect('q3', profile)
        output[profile] = {}
        for scope, group in [('all', rows), ('periodic_window', [r for r in rows if r.in_window])]:
            predictions = {
                'persistence': np.array([prior if r.key[1] == -1 else np.eye(CLASS_COUNT)[r.key[1]]
                                         for r in group]),
                'public_transition': np.array([trans_probs.get(r.key, prior) for r in group]),
                'linear_head': PublicFeedbackHead(mean, scale, weights).probabilities([r.features for r in group])}
            output[profile][scope] = {name: scores(group, p) for name, p in predictions.items()}
            # Always show the first sample in each registered scope. No selection
            # by correctness, confidence, or agreement with later outcomes.
            first = group[0]
            output[profile][scope]['first_grant'] = {
                'cut_ns_gateway_serial': first.transaction, 'public_group': first.key,
                'later_public_label': first.label,
                'predicted': {name: int(np.argmax(p[0])) for name, p in predictions.items()}}
    passed = all(output[p]['all']['linear_head']['brier'] < output[p]['all'][baseline]['brier']
                 for p in ('native', 'wide') for baseline in ('persistence', 'public_transition'))
    return {'training_segment': 'q1', 'scoring_segment': 'q3', 'source_sha256': sources,
            'fit_label_counts': dict(sorted(Counter(labels.tolist()).items())),
            'transfer_only': ['matched', 'swing0', 'swing1'], 'passed_two_profile_prediction_gate': passed,
            'model': {'mean': mean.tolist(), 'scale': scale.tolist(), 'weights': weights.tolist()},
            'release': 'development only; same production model; history-selected grants',
            'optimizer': {'converged': bool(result.success), 'steps': int(result.nit),
                          'reason': str(result.message)}, 'scores': output}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fit-after-q1-trigger', action='store_true',
                        help='run only after the registered q1 decision in AUX_PROTOCOL.md')
    parser.add_argument('--output', default=OUT, type=Path)
    args = parser.parse_args()
    if not args.fit_after_q1_trigger:
        print('No fit requested. See AUX_PROTOCOL.md for the conditional entrypoint.')
        return
    if args.output.exists():
        parser.error('output already exists; use a distinct path for an independent repeat')
    outcome = fit_and_score()
    with args.output.open('x', encoding='utf-8') as stream:
        json.dump(outcome, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write('\n')


if __name__ == '__main__':
    main()
