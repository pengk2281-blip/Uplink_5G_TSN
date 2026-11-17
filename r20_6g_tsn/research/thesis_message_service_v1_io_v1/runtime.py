"""I/O-only successor. It cannot start/replay an experiment by itself.

Future authorized scheduler: load a verified full bundle, restore all learners,
then use durable Budget and Session. Frozen PPO, rewards and sampling stay in
the original module. Legacy model-only weights are deliberately not resumable.
"""
import copy
import hashlib
import io
import json
from pathlib import Path
import random
import time

import numpy as np
import torch

from .storage import Journal, ProgressView, atomic_bytes, atomic_json, unique_name


class BudgetStop(RuntimeError):
    pass


class Budget:
    def __init__(self, directory, prior, *, progress=None):
        self.directory = Path(directory)
        self.journal = Journal(self.directory/'ledger')
        if self.journal.latest is not None:
            raise RuntimeError('existing ledger requires explicit reconciliation, not reset')
        self.data = copy.deepcopy(prior)
        self.base_seconds = prior['compute_seconds']
        self.begin = time.perf_counter()
        self.last_save = self.begin
        self.current = None
        self.stage = 'io_ready_not_resumed'
        self.confirmation_unsealed = False
        self.progress = progress or ProgressView(self.directory)
        self.save()

    def elapsed(self):
        return self.base_seconds+time.perf_counter()-self.begin

    def _commit(self, kind, data, current, outcome=None):
        data = copy.deepcopy(data)
        data['compute_seconds'] = self.elapsed()
        if data['completed']+data['failed']+int(current is not None) != data['starts']:
            raise RuntimeError('execution accounting mismatch')
        self.journal.append(kind, {'budget':data, 'active_execution':current,
            'stage':self.stage, 'confirmation_unsealed':self.confirmation_unsealed,
            'outcome':outcome})
        self.data, self.current = data, copy.deepcopy(current)
        self.last_save = time.perf_counter()
        self.progress.write(self.journal.latest['payload'])

    def save(self):
        self._commit('snapshot', self.data, self.current)

    def check(self):
        if self.elapsed() >= 7198:
            raise BudgetStop('120min cumulative cap; two-second stop reserve')
        if time.perf_counter()-self.last_save >= 15:
            self.save()

    def node(self, kind, n=1):
        self.check()
        field = 'projection_branches' if kind == 'projection' else 'model_transitions'
        self.data[field] += n

    def start(self, name):
        self.check()
        if self.current is not None:
            raise RuntimeError('unclosed execution')
        if self.data['starts'] >= 1100:
            raise BudgetStop('1100 cumulative starts cap')
        data = copy.deepcopy(self.data)
        data['starts'] += 1
        current = {'start':data['starts'], 'name':name, 'begin_seconds':self.elapsed()}
        self._commit('start', data, current)  # Critical durable reservation precedes environment work.
        return current['start']

    def finish(self, error=None):
        if self.current is None:
            return False  # Original execute's exception path must not charge a second finish.
        data = copy.deepcopy(self.data)
        data['failed' if error is not None else 'completed'] += 1
        current = copy.deepcopy(self.current)
        self._commit('finish', data, None, {'start':current['start'], 'error':error})
        return True


def rng_state():
    npstate = np.random.get_state()
    return {'python':random.getstate(), 'numpy':(npstate[0], npstate[1].tolist(),
            npstate[2], npstate[3], npstate[4]), 'torch':torch.get_rng_state().clone()}


def restore_rng(state):
    random.setstate(state['python'])
    npstate = state['numpy']
    np.random.set_state((npstate[0], np.asarray(npstate[1], dtype=np.uint32), *npstate[2:]))
    torch.set_rng_state(state['torch'])


def validate_learner(learner):
    model, opt = learner['model'], learner['optimizer']
    pars = list(model.parameters())
    optpars = [p for group in opt.param_groups for p in group['params']]
    if len(pars) != len(optpars) or any(a is not b for a,b in zip(pars,optpars)):
        raise RuntimeError('Adam parameter ordering differs from model')
    if learner['episodes'] != learner['updates'] or learner['episodes'] % 4:
        raise RuntimeError('not at registered four-episode/four-epoch boundary')
    if learner['updates']:
        if len(opt.state) != len(pars):
            raise RuntimeError('missing Adam state; no reset fallback')
        for p in pars:
            moment = opt.state[p]
            if set(moment) != {'step','exp_avg','exp_avg_sq'}:
                raise RuntimeError('unexpected or incomplete Adam state')
            if int(moment['step']) != learner['updates']:
                raise RuntimeError('Adam step and logical cursor differ')
            for name in ('exp_avg','exp_avg_sq'):
                if (moment[name].shape != p.shape or moment[name].dtype != p.dtype or
                        not torch.isfinite(moment[name]).all()):
                    raise RuntimeError('invalid Adam moments')
                if name == 'exp_avg_sq' and (moment[name] < 0).any():
                    raise RuntimeError('negative Adam variance')


def _tree_equal(a, b):
    if isinstance(a, torch.Tensor):
        return isinstance(b, torch.Tensor) and a.dtype == b.dtype and torch.equal(a,b)
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_tree_equal(a[k],b[k]) for k in a)
    if isinstance(a, (tuple,list)):
        return len(a) == len(b) and all(_tree_equal(x,y) for x,y in zip(a,b))
    return a == b


class FullStateStore:
    def __init__(self, directory):
        self.directory = Path(directory)
        self.commits = Journal(self.directory/'commits')

    def save(self, learners, state, cursor, hashes, *, expected_keys, origin='unverified_not_resumable'):
        if set(learners) != set(expected_keys) or state.budget.current is not None:
            raise RuntimeError('all learners and an idle execution boundary required')
        if cursor.get('pending_batch') != [] or not cursor.get('next_task'):
            raise RuntimeError('only empty-batch boundaries are supported; never discard a batch silently')
        saved = {}
        for key, learner in learners.items():
            validate_learner(learner)
            saved[key] = {'model':copy.deepcopy(learner['model'].state_dict()),
                'optimizer':copy.deepcopy(learner['optimizer'].state_dict()),
                'parameter_names':list(dict(learner['model'].named_parameters())),
                'multipliers':copy.deepcopy(learner['multipliers']),
                'episodes':learner['episodes'], 'updates':learner['updates']}
        state.budget.save()
        payload = {'schema':'message-service-full-training-state-v1', 'learners':saved,
            'state_origin':origin,
            'state':{'records':state.records, 'updates':state.updates, 'reference':state.reference,
                'reference_name':state.reference_name, 'gate':state.gate, 'chosen':state.chosen},
            'cursor':cursor, 'rng':rng_state(), 'budget':copy.deepcopy(state.budget.data),
            'ledger_sequence':state.budget.journal.sequence,
            'ledger_sha256':state.budget.journal.digest, 'source_hashes':hashes,
            'runtime':{'torch':str(torch.__version__), 'numpy':np.__version__,
                       'threads':torch.get_num_threads(), 'device':'cpu'}}
        blob = io.BytesIO()
        torch.save(payload, blob)
        data = blob.getvalue()
        name = unique_name('full')+'.pt'
        path = self.directory/name
        atomic_bytes(path, data)
        decoded = torch.load(io.BytesIO(path.read_bytes()), weights_only=True, map_location='cpu')
        if not _tree_equal(payload, decoded):
            raise RuntimeError('full-state readback mismatch; not committed')
        receipt = {'file':name, 'sha256':hashlib.sha256(data).hexdigest(),
                   'ledger_sequence':payload['ledger_sequence'], 'source_hashes':hashes}
        self.commits.append('checkpoint', receipt)  # Orphan files never qualify as checkpoints.
        return path

    @staticmethod
    def read(path, expected_hashes, *, allow_synthetic_fixture=False):
        path = Path(path)
        if not (path.parent/'commits').is_dir():
            raise RuntimeError('no committed full-state receipt; legacy weights cannot resume Adam')
        journal = Journal(path.parent/'commits')
        entries = [json.loads(p.read_bytes())['payload'] for p in (path.parent/'commits').glob('*.json')]
        receipts = [x for x in entries if x['file'] == path.name]
        if not receipts:
            raise RuntimeError('no committed full-state receipt; legacy weights cannot resume Adam')
        data = path.read_bytes()
        if receipts[-1]['sha256'] != hashlib.sha256(data).hexdigest():
            raise RuntimeError('checkpoint checksum mismatch')
        payload = torch.load(io.BytesIO(data), weights_only=True, map_location='cpu')
        if payload.get('schema') != 'message-service-full-training-state-v1':
            raise RuntimeError('model-only state has no exact optimizer recovery')
        if (payload.get('state_origin') != 'verified_training_session' and not
                (allow_synthetic_fixture and payload.get('state_origin') == 'synthetic_fixture_not_resumable')):
            raise RuntimeError('unverified/synthetic state cannot resume a research run')
        if payload['source_hashes'] != expected_hashes:
            raise RuntimeError('frozen protocol/source mismatch')
        return payload

    @staticmethod
    def restore_into(payload, learners, *, allow_synthetic_fixture=False):
        """Explicit restoration into supplied objects; never initializes missing moments."""
        if (payload.get('state_origin') != 'verified_training_session' and not
                (allow_synthetic_fixture and payload.get('state_origin') == 'synthetic_fixture_not_resumable')):
            raise RuntimeError('unverified/synthetic state cannot resume a research run')
        if set(learners) != set(payload['learners']):
            raise RuntimeError('learner roster mismatch')
        if (payload['runtime']['torch'] != str(torch.__version__) or
                payload['runtime']['numpy'] != np.__version__ or
                payload['runtime']['threads'] != torch.get_num_threads()):
            raise RuntimeError('runtime differs; exact continuation is not certified')
        for key, saved in payload['learners'].items():
            learner = learners[key]
            if list(dict(learner['model'].named_parameters())) != saved['parameter_names']:
                raise RuntimeError('parameter names/order mismatch')
            learner['model'].load_state_dict(saved['model'], strict=True)
            learner['optimizer'].load_state_dict(saved['optimizer'])
            for name in ('multipliers','episodes','updates'):
                learner[name] = copy.deepcopy(saved[name])
            validate_learner(learner)
        restore_rng(payload['rng'])


class Session:
    """Shared original-runner I/O binding; no scheduler and no automatic execution."""
    def __init__(self, frozen, state, learners, directory, hashes, *, origin='unverified_not_resumable'):
        self.frozen, self.state, self.learners = frozen, state, learners
        self.directory, self.hashes = Path(directory), hashes
        self.origin = origin
        self.store = FullStateStore(self.directory/'full_state')

    def save_boundary(self, next_task):
        return self.store.save(self.learners, self.state,
            {'next_task':next_task, 'pending_batch':[], 'sampler':'frozen-hash-quantiles-v1',
             'stage':self.state.budget.stage,
             'confirmation_unsealed':self.state.budget.confirmation_unsealed},
            self.hashes, expected_keys={f'{a}/{s}' for a in self.frozen.ARMS for s in self.frozen.SEEDS},
            origin=self.origin)

    def install(self):
        """Redirect writes only in an explicit isolated session; retain business functions."""
        if self.directory.resolve() == self.frozen.ART.resolve():
            raise RuntimeError('cannot overwrite frozen interrupted run')
        if self.state.budget.directory.resolve() != self.directory.resolve():
            raise RuntimeError('budget and artifact destinations differ')
        session = self
        class Binding:
            def __enter__(self):
                self.old = (session.frozen.ART, session.frozen.atomic_json,
                            session.frozen.E.BUDGET, session.frozen.checkpoint)
                session.frozen.ART = session.directory
                session.frozen.atomic_json = atomic_json
                session.frozen.E.BUDGET = session.state.budget
                def checkpoint(model, arm, seed, episode):
                    learner = session.learners[f'{arm}/{seed}']
                    if learner['model'] is not model or learner['episodes'] != episode:
                        raise RuntimeError('checkpoint cursor/model mismatch')
                    # Explicit next scheduler task must be supplied; never infer from weights.
                    if not getattr(session, 'next_task', None):
                        raise RuntimeError('next-task cursor required before full checkpoint')
                    path = session.save_boundary(session.next_task)
                    return {'path':str(path), 'sha256':session.frozen.model_sha(model)}
                session.frozen.checkpoint = checkpoint
                return session
            def __exit__(self, *_):
                (session.frozen.ART, session.frozen.atomic_json,
                 session.frozen.E.BUDGET, session.frozen.checkpoint) = self.old
        return Binding()


if __name__ == '__main__':
    raise SystemExit('I/O support only: training/replay/resume is not authorized by this module.')
