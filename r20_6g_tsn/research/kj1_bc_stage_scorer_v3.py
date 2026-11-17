"""Independent bounded BC candidate: separate FREE-root and grant scorers.

Only actor parameter sharing changes. Both actors start from the same original
common initialization. Teacher targets, counted menus, per-record joint NLL,
minibatches, epoch/order/RNG, optimizer settings and critic are inherited.
No execution, artifact access, rollout, implicit training, or tuning on import.
"""
from collections import Counter, defaultdict
import copy
import math
from types import SimpleNamespace

import torch
from torch import nn

from r20_6g_tsn.research.kj1_causal_teacher_bc_v1 import (
    _heads, _head_terms, common_initial_model)
from r20_6g_tsn.research.kj1_td_joint_learner_v1 import (
    Counted31Distribution, content_digest)


FORMAT = 'KJ1_COMMON_STAGE_SCORER_BC_BOUNDARY_V3'
ROUTING = {'FREE_FACTORIZED/root': 'root_actor',
           'FREE_FACTORIZED/child': 'grant_actor',
           'MAINTENANCE/root': 'grant_actor'}


class StageModel(nn.Module):
    def __init__(self, source_model):
        super().__init__()
        common = common_initial_model(source_model)
        self.source_initial_digest = content_digest(common.state_dict())
        self.root_actor = copy.deepcopy(common.actor)
        self.grant_actor = common.actor
        self.critic = common.critic
        if ({id(p) for p in self.root_actor.parameters()} &
                {id(p) for p in self.grant_actor.parameters()}):
            raise ValueError('stage actors must have independent parameters')

    def view(self, mode, head):
        try:
            actor = getattr(self, ROUTING[mode + '/' + head])
        except KeyError as exc:
            raise ValueError('unregistered stage/head routing') from exc
        # This transient view does not register duplicate parameter names.
        return SimpleNamespace(actor=actor, critic=self.critic)

    def actor_parameters(self):
        return tuple(self.root_actor.parameters()) + tuple(self.grant_actor.parameters())


def first_logical_argmax(logits, inverse):
    """Vectorized original first logical index with maximal individual logit."""
    logical = torch.tensor(tuple(inverse), dtype=torch.long, device=logits.device)
    winners = torch.nonzero(logits[logical] == logits.max(), as_tuple=False)
    if not len(winners):
        raise ValueError('complete menu has no logical maximum')
    return int(winners[0, 0])


def evaluate(model, samples, guard=lambda: None):
    """Original evaluate_bc schema, plus descriptive mode/head totals.

    Child menus are teacher-forced. These metrics do not report closed-loop
    delivery or the child selected after a model-chosen, different FREE root.
    """
    samples = tuple(samples)
    accum, by_mode = defaultdict(Counter), defaultdict(Counter)
    losses = []
    with torch.no_grad():
        for sample in samples:
            guard()
            sample_loss = 0.
            for head in _heads(sample):
                view = model.view(sample['mode'], head['name'])
                dist, target_lp, exact_lp = _head_terms(view, head)
                if not torch.isfinite(target_lp):
                    raise FloatingPointError('nonfinite stage BC evaluation')
                picked = first_logical_argmax(dist.logits, head['inverse'])
                values = dict(count=1, priority_target_mass=math.exp(float(target_lp)),
                    exact_index_mass=math.exp(float(exact_lp)),
                    priority_top1=int(picked in head['targets']),
                    exact_top1=int(picked == head['exact']), nll=-float(target_lp))
                accum[head['name']].update(values)
                by_mode[sample['mode'] + '/' + head['name']].update(values)
                sample_loss -= float(target_lp)
            losses.append(sample_loss)
    def means(source):
        return {name: {key: (value if key == 'count' else value / row['count'])
                       for key, value in row.items()} for name, row in source.items()}
    return dict(samples=len(samples),
        teacher_forced_chain_nll=sum(losses) / len(losses) if losses else None,
        heads=means(accum), mode_heads=means(by_mode),
        scope='Teacher-forced menu imitation only; independent stage actors; no business result.')


def evaluate_stratified(model, *, reused_fit, new_fit, heldout, guard=lambda: None):
    """Same source/action strata and weights as the frozen v2 report."""
    groups = dict(reused_fit=tuple(reused_fit), new_fit=tuple(new_fit), heldout=tuple(heldout))
    result = {}
    for name, samples in groups.items():
        guard()
        subsets = dict(all=samples,
            advance=tuple(s for s in samples if s['action_kind'] == 'advance'),
            nonadvance=tuple(s for s in samples if s['action_kind'] != 'advance'))
        result[name] = dict(samples=len(samples),
            action_kinds=dict(Counter(s['action_kind'] for s in samples)),
            metrics={key: evaluate(model, subset, guard) for key, subset in subsets.items()})
    count = len(groups['reused_fit']) + len(groups['new_fit'])
    total = sum(result[name]['samples'] *
                result[name]['metrics']['all']['teacher_forced_chain_nll']
                for name in ('reused_fit', 'new_fit') if result[name]['samples'])
    return dict(source_groups=result, combined_fit_samples=count,
        combined_fit_chain_nll=total / count if count else None,
        changed_training_weights=False, selected_best_epoch=False,
        scope='Fixed teacher-forced stage-scoring menus; not closed-loop delivery or VQ benefit.')


def routing_equivalence(model, common_reference, samples, guard=lambda: None):
    """Before fitting, compare every supplied complete head to legacy scoring.

    The reference must be the same common (VQ-neutral) initial model. This is
    initialization/dispatch verification; subsequent optimization is intended
    to differ. No actor sampling or optimizer is invoked.
    """
    guard()
    before = content_digest(model.state_dict())
    reference_before = content_digest(common_reference.state_dict())
    if model.source_initial_digest != reference_before:
        raise ValueError('routing reference is not the common source initialization')
    if (content_digest(model.root_actor.state_dict()) != content_digest(common_reference.actor.state_dict())
            or content_digest(model.grant_actor.state_dict()) != content_digest(common_reference.actor.state_dict())
            or content_digest(model.critic.state_dict()) != content_digest(common_reference.critic.state_dict())):
        raise ValueError('routing validation must precede any stage training')
    rng = torch.random.get_rng_state().clone()
    counts = Counter()
    with torch.no_grad():
        for sample in samples:
            for head in _heads(sample):
                guard()
                left = Counted31Distribution(common_reference, head['features'], head['counts'])
                right = Counted31Distribution(model.view(sample['mode'], head['name']),
                                             head['features'], head['counts'])
                for field in ('logits', 'group_probs', 'individual_log_probs', 'value'):
                    if not torch.equal(getattr(left, field), getattr(right, field)):
                        raise ValueError('initial routing differs: ' + field)
                maximum = left.logits.max()
                legacy = next(i for i, g in enumerate(head['inverse']) if left.logits[int(g)] == maximum)
                if first_logical_argmax(right.logits, head['inverse']) != legacy:
                    raise ValueError('vectorized argmax differs from first original logical maximum')
                counts[sample['mode'] + '/' + head['name']] += 1
    if before != content_digest(model.state_dict()) or reference_before != content_digest(common_reference.state_dict()):
        raise ValueError('routing validation changed weights')
    if not torch.equal(rng, torch.random.get_rng_state()):
        raise ValueError('routing validation consumed RNG')
    return dict(passed=True, heads=dict(counts), complete_probabilities_values_bitwise_equal=True,
        first_logical_argmax_equal=True, independent_actor_parameters=True,
        model_unchanged=True, RNG_unchanged=True, optimizer_updates=0)


class BoundedStageBC:
    """One inherited finite schedule with separate actor parameter ownership."""
    def __init__(self, source_model, samples, config, *, seed, training_identity,
                 guard=lambda: None):
        required = ('learning_rate', 'adam_eps', 'max_grad_norm', 'minibatch_size', 'update_epochs')
        if any(key not in config for key in required) or not training_identity:
            raise ValueError('explicit frozen stage BC configuration and identity required')
        self.config = {key: config[key] for key in required}
        if any(not math.isfinite(self.config[k]) or self.config[k] <= 0 for k in required[:3]):
            raise ValueError('invalid inherited optimizer parameter')
        if any(type(self.config[k]) is not int or self.config[k] <= 0 for k in required[3:]):
            raise ValueError('invalid inherited schedule parameter')
        if not samples or any(s['source'].get('role') != 'TRAIN' or
                              s['source'].get('split') == 'heldout' for s in samples):
            raise ValueError('nonempty registered fit TRAIN labels required')
        self.samples = tuple(copy.deepcopy(samples))
        self.dataset_digest = content_digest(self.samples)
        self.training_identity, self.seed, self.guard = training_identity, seed, guard
        self.model = StageModel(source_model)
        self.initial_digest = content_digest(self.model.state_dict())
        self.critic_digest = content_digest(self.model.critic.state_dict())
        self.parameters = self.model.actor_parameters()
        self.optimizer = torch.optim.Adam(self.parameters, lr=self.config['learning_rate'],
                                          eps=self.config['adam_eps'])
        self.generator = torch.Generator(device='cpu').manual_seed(seed)
        self.epoch, self.order, self.offset, self.updates = 0, None, 0, 0
        self.inflight, self.logs = False, []

    @property
    def complete(self):
        return self.epoch >= self.config['update_epochs']

    def step(self):
        if self.complete: return None
        self.guard()
        if self.order is None:
            self.order = torch.randperm(len(self.samples), generator=self.generator).tolist()
            self.offset = 0
        indices = self.order[self.offset:self.offset + self.config['minibatch_size']]
        losses = []
        self.optimizer.zero_grad(set_to_none=True)
        for index in indices:
            self.guard()
            sample = self.samples[index]
            terms = [-_head_terms(self.model.view(sample['mode'], head['name']), head)[1]
                     for head in _heads(sample)]
            losses.append(sum(terms))
        loss = torch.stack(losses).mean()
        if not torch.isfinite(loss): raise FloatingPointError('nonfinite stage BC loss')
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(self.parameters, self.config['max_grad_norm'])
        if not torch.isfinite(norm): raise FloatingPointError('nonfinite stage BC gradient')
        self.guard()
        self.inflight = True
        self.optimizer.step()
        self.updates += 1
        self.offset += len(indices)
        log = dict(update=self.updates, epoch=self.epoch, examples=len(indices),
                   nll=float(loss.detach()), gradient_norm=float(norm))
        self.logs.append(log)
        if self.offset >= len(self.samples):
            self.epoch += 1
            self.order, self.offset = None, 0
        self.inflight = False
        if content_digest(self.model.critic.state_dict()) != self.critic_digest:
            raise RuntimeError('stage actor-only BC unexpectedly changed critic')
        return log

    def snapshot(self):
        if self.inflight: raise ValueError('cannot checkpoint incomplete stage optimizer step')
        return copy.deepcopy(dict(format=FORMAT, routing=ROUTING,
            training_identity=self.training_identity, dataset_digest=self.dataset_digest,
            config=self.config, seed=self.seed, model=self.model.state_dict(),
            source_initial_digest=self.model.source_initial_digest,
            optimizer=self.optimizer.state_dict(), generator=self.generator.get_state(),
            epoch=self.epoch, order=self.order, offset=self.offset, updates=self.updates,
            initial_digest=self.initial_digest, critic_digest=self.critic_digest,
            logs=self.logs, inflight=False))

    def restore_snapshot(self, state):
        expected = dict(format=FORMAT, routing=ROUTING, inflight=False,
            training_identity=self.training_identity, dataset_digest=self.dataset_digest,
            config=self.config, seed=self.seed, initial_digest=self.initial_digest,
            critic_digest=self.critic_digest, source_initial_digest=self.model.source_initial_digest)
        if any(state.get(key) != value for key, value in expected.items()):
            raise ValueError('stage BC checkpoint identity/source/routing/boundary mismatch')
        self.model.load_state_dict(state['model'])
        self.optimizer.load_state_dict(state['optimizer'])
        self.generator.set_state(state['generator'])
        self.epoch, self.order = state['epoch'], copy.deepcopy(state['order'])
        self.offset, self.updates = state['offset'], state['updates']
        self.logs, self.inflight = copy.deepcopy(state['logs']), False
        if content_digest(self.model.critic.state_dict()) != self.critic_digest:
            raise ValueError('restored stage critic differs from common initialization')
