"""Public post-decision value representation and fitted WINDOW improvement.

Only a known grant commitment is simulated by the encoder. It never advances
the environment or observes future feedback. Both arms receive identical raw
public per-UE facts; VQ adds an explicit aggregate of that same public history.
Training targets are supplied complete-return differences, not graph scores.
"""
from collections import Counter
import copy
from dataclasses import asdict
import io
import json
import math
from pathlib import Path
import time

import torch
from torch import nn

from r20_6g_tsn.research import kj1_window_obligation_selector_v1 as N

Q, M, R = N.Q, N.M, N.R
IDENTITY = 'KJ1_WINDOW_RESIDUAL_VALUE_V1'
UE_DIM, RESOURCE_DIM, VQ_DIM, CONTEXT_DIM = 29, 8, 4, 15
DEFAULT_CONFIG = dict(epochs=256, checkpoints=[32, 64, 128, 256],
    learning_rate=3e-4, weight_decay=1e-4, minibatch_size=16,
    hidden_dims=[32, 16], embedding_dim=16, max_grad_norm=.5)


def _relative(value, scale):
    """Bounded monotone encoding with the unchanged deadline as time scale."""
    return float(value)/(float(scale)+abs(float(value)))


def post_commit(public, grant):
    """Independent mutable admission state; observer histories remain read-only.

    commit() mutates the ledger, grants, active, last_pid, target UE, candidate
    set, serial and forecast cache. All those objects are independent here.
    profile/law/shadow/debt/window_obligations are read-only in this operation.
    """
    result = copy.copy(public)
    # Mirror the frozen legal_reference() admission clone. Configuration and
    # immutable Grant/Reservation values are shared; every admission-mutated
    # collection is independent, including historical PID/order dictionaries.
    result.ledger = copy.copy(public.ledger)
    result.ledger.grants = list(public.ledger.grants)
    result.ledger.controls = public.ledger.controls.copy()
    result.ledger.last_pid_end = dict(public.ledger.last_pid_end)
    result.ledger.last_dci_pusch = dict(public.ledger.last_dci_pusch)
    result.ledger.book = copy.copy(public.ledger.book)
    result.ledger.book.reservations = list(public.ledger.book.reservations)
    result.grants = dict(public.grants)
    result.active = list(public.active)
    result.last_pid = dict(public.last_pid)
    result.ues = dict(public.ues)
    if grant is not None and grant.ue in result.ues:
        result.ues[grant.ue] = copy.copy(result.ues[grant.ue])
    result.metrics = Counter(public.metrics)
    result._forecast_cache = dict(public._forecast_cache)
    if hasattr(public, '_candidate_ues'):
        result._candidate_ues = set(public._candidate_ues)
    if grant is not None:
        result.commit(grant)
    return result


def _state(public, grant):
    tick, scale = public.tick, public.debt.D
    capacity = min(public.shadow.frame_cap, public.shadow.bit_cap//(84*8))
    if capacity <= 0:
        raise ValueError('unchanged positive physical window capacity required')
    pending = {}
    for g in public.active:
        pending.setdefault(g.ue, []).append(g)
    entries = public.window_obligations.entries
    # Includes publicly expired requests which can still require maintenance.
    # This same raw-information selection is used by BOTH arms.
    relevant = set(pending)
    relevant.update(u for u, s in public.ues.items()
                    if s.request_times or s.positive_bsr and not s.completed)
    relevant.update(u for u, e in entries.items()
                    if e.closed_tick is None and e.first_visible_tick <= tick < e.latest_deadline)
    rows = []
    sr_max = public.profile['mac_and_bearer']['sr_trans_max']
    for u in sorted(relevant):
        s = public.ues[u]
        e = entries.get(u)
        active = pending.get(u, ())
        start = min((g.interval[0] for g in active), default=tick)
        end = max((g.interval[1] for g in active), default=tick)
        row = [float(u < 4), float(s.completed), float(s.touched), float(s.positive_bsr),
            len(s.request_times)/sr_max, float(s.first_sr >= 0),
            _relative(tick-s.first_sr, scale) if s.first_sr >= 0 else 0.,
            _relative(tick-s.lo*R.MS, scale), _relative(tick-s.hi*R.MS, scale),
            float(s.served_cutoff >= 0),
            _relative(tick-s.served_cutoff, scale) if s.served_cutoff >= 0 else 0.,
            _relative(tick-min(s.request_times), scale) if s.request_times else 0.,
            _relative(tick-max(s.request_times), scale) if s.request_times else 0.,
            sum(g.width == 12 for g in active)/8., sum(g.width == 2 for g in active)/8.,
            _relative(start-tick, scale), _relative(end-tick, scale),
            float(grant is not None and u == grant.ue), float(e is not None),
            _relative(tick-e.first_visible_tick, scale) if e else 0.,
            _relative(e.latest_deadline-tick, scale) if e else 0.,
            float(e is not None and e.active),
            float(e is not None and e.closed_reason == 'visible_wireless_complete__not_CQF_success'),
            float(e is not None and e.closed_reason == 'expired_public_upper_bound__not_service'),
            _relative(tick-e.closed_tick, scale) if e and e.closed_tick is not None else 0.,
            float(e is not None and bool(e.protocol_ids)),
            float(len(s.request_times) >= sr_max-1),
            float(not active and bool(s.request_times or s.positive_bsr and not s.completed)),
            _relative(public.law.assembly(start).tick-tick, scale) if active else 0.]
        rows.append(row)
    reservations = []
    for g in public.active:
        reservations.append([1., float(g.width == 12), g.width/12.,
            _relative(g.interval[0]-tick, scale), _relative(g.interval[1]-tick, scale),
            _relative(public.law.assembly(g.interval[0]).tick-tick, scale),
            float(g.ue < 4), float(grant is not None and g.grant_id == grant.grant_id)])
    # This is the existing PUBLIC gateway shadow, not runtime._cqf.
    for frame in public.shadow._pending.values():
        reservations.append([0., 0., frame.wire_bytes/84.,
            _relative(frame.arrival-tick, scale),
            _relative(frame.eligible-tick, scale), 0., 0., 0.])
    for at, key in public.arrivals:
        reservations.append([0., 1., 1., _relative(at-tick, scale),
                             _relative(at-tick, scale), 0., float(key[0] < 4), 0.])
    buckets = {}
    for u in public.window_obligations.active:
        e = entries[u]
        counts = buckets.setdefault(e.window, [0, 0, 0])
        counts[0] += 1
        counts[1 if u in pending else 2] += 1
    vq = [[_relative(w-tick, scale), *(n/capacity for n in counts)]
          for w, counts in sorted(buckets.items())]
    epoch = tick//R.MS
    occasion = {R.span(epoch, 0, sy)[0]: name
                for name, sy in (('first', 0), ('middle', 8), ('late', 12))}.get(tick)
    remaining = max(0, 8-public.ledger.controls[epoch, occasion]) if occasion else 0
    context = [tick/public.horizon, ((tick-public.shadow.phase) % public.shadow.cycle)/public.shadow.cycle,
        remaining/8., len(relevant)/capacity, len(public.active)/capacity,
        len(public.shadow._pending)/capacity, len(public.arrivals)/capacity,
        float(grant is None), float(grant is not None and grant.width == 12),
        grant.width/12. if grant else 0.,
        _relative(grant.interval[0]-tick, scale) if grant else 0.,
        _relative(grant.interval[1]-tick, scale) if grant else 0.,
        float(grant is not None and grant.ue < 4),
        math.log1p(len(rows)), math.log1p(len(reservations))]
    result = dict(context=context, ue_rows=rows, resource_rows=reservations, vq_rows=vq)
    for key, dim in [('context', CONTEXT_DIM), ('ue_rows', UE_DIM),
                     ('resource_rows', RESOURCE_DIM), ('vq_rows', VQ_DIM)]:
        values = [result[key]] if key == 'context' else result[key]
        if any(len(row) != dim or not all(math.isfinite(v) for v in row) for row in values):
            raise ValueError('invalid public residual feature '+key)
    return result


def encode_menu(public, options, graph=None):
    """JSON-safe shared public representation; no outcome, ID embedding or future."""
    options = tuple(options)
    if not options or len(options) > 4 or len(set(options)) != len(options):
        raise ValueError('expected distinct registered rule candidates')
    return dict(schema=IDENTITY, tick=public.tick, serial=public.serial,
        options=[asdict(g) if g is not None else None for g in options],
        after=[_state(post_commit(public, g), g) for g in options])


class _SetEncoder(nn.Module):
    def __init__(self, width, embedding):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(width, embedding), nn.Tanh(),
                                 nn.Linear(embedding, embedding), nn.Tanh())
        self.embedding = embedding

    def forward(self, rows, lengths):
        encoded = self.net(rows)
        mask = torch.arange(rows.shape[1])[None, :] < lengths[:, None]
        total = (encoded*mask[:, :, None]).sum(1)/lengths.clamp(min=1)[:, None]
        maximum = encoded.masked_fill(~mask[:, :, None], -torch.inf).max(1).values
        maximum = torch.where((lengths > 0)[:, None], maximum, torch.zeros_like(maximum))
        return torch.cat((total, maximum), 1)


class _ValueModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        e = config['embedding_dim']
        self.ue = _SetEncoder(UE_DIM, e)
        self.resource = _SetEncoder(RESOURCE_DIM, e)
        self.vq = _SetEncoder(VQ_DIM, e)
        layers, width = [], CONTEXT_DIM+6*e
        for hidden in config['hidden_dims']:
            layers += [nn.Linear(width, hidden), nn.Tanh()]
            width = hidden
        layers.append(nn.Linear(width, 1))
        self.head = nn.Sequential(*layers)
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    @staticmethod
    def _pack(states, key, width):
        lengths = torch.tensor([len(s[key]) for s in states], dtype=torch.long)
        rows = torch.zeros((len(states), max(1, int(lengths.max())), width))
        for i, state in enumerate(states):
            if state[key]:
                rows[i, :len(state[key])] = torch.tensor(state[key], dtype=torch.float32)
        return rows, lengths

    def forward(self, states, use_vq):
        context = torch.tensor([s['context'] for s in states], dtype=torch.float32)
        ue = self.ue(*self._pack(states, 'ue_rows', UE_DIM))
        resource = self.resource(*self._pack(states, 'resource_rows', RESOURCE_DIM))
        vq = self.vq(*self._pack(states, 'vq_rows', VQ_DIM)) if use_vq else torch.zeros_like(ue)
        return self.head(torch.cat((context, ue, resource, vq), 1)).squeeze(-1)


class ResidualValue:
    def __init__(self, seed=0, use_vq=False, config=None):
        if type(use_vq) is not bool:
            raise ValueError('explicit matched arm required')
        self.seed, self.use_vq = int(seed), use_vq
        self.config = copy.deepcopy(DEFAULT_CONFIG)
        self.config.update(config or {})
        if 'batch_size' in self.config:
            self.config['minibatch_size'] = self.config['batch_size']
        with torch.random.fork_rng():
            torch.manual_seed(self.seed)
            self.model = _ValueModel(self.config)
        self.fit_receipt = None
        self.selected_epoch = 0

    def _values(self, encoded):
        if encoded['schema'] != IDENTITY or not encoded['after']:
            raise ValueError('wrong residual feature schema')
        values = self.model(encoded['after'], self.use_vq)
        return values-values[0]

    def predict(self, encoded):
        self.model.eval()
        with torch.no_grad():
            values = self._values(encoded).tolist()
        if not all(math.isfinite(x) for x in values) or values[0] != 0.:
            raise ValueError('nonfinite or nonzero WINDOW residual')
        return values

    def choose_index(self, encoded):
        values = self.predict(encoded)
        return max(range(len(values)), key=lambda i: (values[i], -i))

    def _loss(self, samples, indices):
        states, sizes, targets = [], [], []
        for i in indices:
            sample = samples[i]
            encoded, target = sample['encoded'], sample['targets']
            if encoded['schema'] != IDENTITY or len(encoded['after']) != len(target) or target[0] != 0:
                raise ValueError('invalid paired complete-return labels')
            if len(target) < 2 or not all(math.isfinite(float(t)) for t in target):
                raise ValueError('only finite disagreement menus train')
            states.extend(encoded['after'])
            sizes.append(len(target))
            targets.append(torch.tensor(target, dtype=torch.float32))
        output = self.model(states, self.use_vq)
        offset, losses = 0, []
        for size, target in zip(sizes, targets):
            values = output[offset:offset+size]
            residual = values-values[0]
            losses.append((residual[1:]-target[1:]).square().mean())
            offset += size
        return torch.stack(losses).mean()

    def fit(self, samples, train_indices, validation_indices, config=None, guard=None):
        recipe = copy.deepcopy(self.config)
        recipe.update(config or {})
        if 'batch_size' in recipe:
            recipe['minibatch_size'] = recipe['batch_size']
        train, validation = list(train_indices), list(validation_indices)
        if not train or not validation or set(train) & set(validation):
            raise ValueError('nonempty disjoint whole-menu train/validation required')
        if any(i < 0 or i >= len(samples) for i in train+validation):
            raise ValueError('sample index outside shared labels')
        checks = list(recipe['checkpoints'])
        if checks != sorted(set(checks)) or checks[-1] != recipe['epochs']:
            raise ValueError('fixed ordered checkpoints ending at last epoch required')
        optimizer = torch.optim.Adam(self.model.parameters(), lr=recipe['learning_rate'],
                                     weight_decay=recipe['weight_decay'])
        generator = torch.Generator().manual_seed(self.seed)
        history, best_state, best_loss, steps = [], None, math.inf, 0
        start = time.perf_counter()
        for epoch in range(1, recipe['epochs']+1):
            if guard:
                guard()
            order = [train[i] for i in torch.randperm(len(train), generator=generator).tolist()]
            self.model.train()
            for at in range(0, len(order), recipe['minibatch_size']):
                if guard:
                    guard()
                optimizer.zero_grad(set_to_none=True)
                loss = self._loss(samples, order[at:at+recipe['minibatch_size']])
                if not torch.isfinite(loss):
                    raise ValueError('nonfinite fitted MC loss')
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), recipe['max_grad_norm'])
                optimizer.step()
                steps += 1
            if epoch in checks:
                self.model.eval()
                with torch.no_grad():
                    train_loss = float(self._loss(samples, train))
                    validation_loss = float(self._loss(samples, validation))
                if not math.isfinite(validation_loss):
                    raise ValueError('nonfinite heldout MSE')
                history.append(dict(epoch=epoch, train_MSE=train_loss, validation_MSE=validation_loss,
                                    optimizer_steps=steps))
                if validation_loss < best_loss:
                    best_loss, self.selected_epoch = validation_loss, epoch
                    best_state = copy.deepcopy(self.model.state_dict())
        self.model.load_state_dict(best_state)
        self.model.eval()
        self.fit_receipt = dict(schema=IDENTITY, seed=self.seed, use_vq=self.use_vq,
            train_indices=train, validation_indices=validation, checkpoints=history,
            selected_epoch=self.selected_epoch, selection='minimum TRAIN0 heldout whole-menu MSE; earliest exact tie',
            optimizer_steps=steps, epochs_completed=recipe['epochs'], seconds=time.perf_counter()-start,
            label_semantics='candidate complete total timely count minus WINDOW continuation; no graph reward',
            config=recipe)
        return copy.deepcopy(self.fit_receipt)

    def save(self, path):
        buffer = io.BytesIO()
        torch.save(dict(schema=IDENTITY, seed=self.seed, use_vq=self.use_vq, config=self.config,
                        state=self.model.state_dict(), selected_epoch=self.selected_epoch,
                        fit_receipt=self.fit_receipt), buffer)
        Path(path).write_bytes(buffer.getvalue())

    @classmethod
    def load(cls, path):
        bundle = torch.load(io.BytesIO(Path(path).read_bytes()), map_location='cpu', weights_only=True)
        if bundle.get('schema') != IDENTITY:
            raise ValueError('wrong residual checkpoint schema')
        result = cls(bundle['seed'], bundle['use_vq'], bundle['config'])
        result.model.load_state_dict(bundle['state'])
        result.selected_epoch, result.fit_receipt = bundle['selected_epoch'], bundle['fit_receipt']
        result.model.eval()
        return result


class ModelPolicy:
    def __init__(self, model):
        self.model = model
        self.metrics, self.decisions, self.triggers = Counter(), [], []

    def choose(self, public):
        start = time.perf_counter()
        options, scope, graph, choices = N.candidate_choices(public)
        if len(options) > 1:
            encoded = encode_menu(public, options, graph)
            values = self.model.predict(encoded)
            index = max(range(len(values)), key=lambda i: (values[i], -i))
            self.metrics['learned_decisions'] += 1
        else:
            values, index = [0.], 0
        chosen = options[index]
        self.metrics['menus'] += 1
        self.metrics['non_WINDOW_choices'] += int(index != 0)
        self.metrics['selection_seconds'] += time.perf_counter()-start
        self.decisions.append(dict(tick=public.tick, serial=public.serial, scope=scope,
            forced=scope == 'common_urgent_SR_maintenance', candidate_count=len(options),
            choices={k: asdict(g) if g else None for k, g in choices.items()},
            grant=asdict(chosen) if chosen else None, baseline=asdict(options[0]) if options[0] else None,
            selected_index=index, residual_values=values, learned=len(options) > 1,
            candidate_grants=[asdict(g) if g else None for g in options]))
        return chosen


class ResidualEpisode(N.LearningEpisode):
    def __init__(self, sources, *, phase, model, role='TRAIN', **kwargs):
        super().__init__(sources, phase=phase, learner=None, role=role, **kwargs)
        self.policy = ModelPolicy(model)
        self.name = 'WINDOW_RESIDUAL_VQ' if model.use_vq else 'WINDOW_RESIDUAL_noVQ'

    def result(self):
        result = super().result()
        result.update(identity=IDENTITY, seed=self.policy.model.seed, use_vq=self.policy.model.use_vq,
                      selected_epoch=self.policy.model.selected_epoch,
                      policy_work=dict(self.policy.metrics),
                      value_target='WINDOW complete continuation residual')
        return result
