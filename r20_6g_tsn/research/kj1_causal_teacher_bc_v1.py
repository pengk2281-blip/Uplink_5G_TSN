"""Bounded, public-teacher BC utilities for a separately registered package.

No runner, private endpoint, tape, or optimizer is accessed at import time.
The caller owns the frozen sources, train/held-out split, wall cap and guard.
Labels retain the exact frozen rule action as well as priority-equivalent
choices. Equivalence here means equal teacher priority before stable physical
tie-breaking, NOT equal future business outcomes. Root and teacher-conditional
child losses are local hierarchical imitation, not the probability of every
globally equivalent two-stage action.
"""
from collections import Counter, defaultdict
import copy
import hashlib
import math
import time

import torch

from r20_6g_tsn.research import standard_nr_kj1_causal_adapter_v1 as A
from r20_6g_tsn.research.kj1_td_vq_public_v1 import (
    PublicDebtAdapter, FreeRoot31, ListMenu31)
from r20_6g_tsn.research.standard_nr_kj1_empty_menu_shortcut_v1 import maintenance_options
from r20_6g_tsn.research.kj1_td_joint_learner_v1 import (
    Counted31Distribution, content_digest, pack31, unpack31)


def _primary_rank(owner, action, *, maintenance=False):
    """Exact frozen teacher's non-stable priority, using public state only."""
    if action.kind == 'advance':
        if maintenance:
            raise ValueError('advance is outside the common maintenance menu')
        return (0., 0., 0., 0.)
    p = dict(action.payload)
    ue = action.ue_ids[0]
    cohort = owner._cohort(ue)
    start, finish = A.span(p['epoch'], p['slot'], p['symbol'])
    row = (p['epoch'], p['slot'], p['symbol'], p['rb'], p['width'],
           p['k2'], start, finish)
    origin = (owner._tb_origins[owner._by_pid[ue, p['pid']].grant_id].interval[0]
              if p['mode'] == 'retx' else start)
    values = owner._rank_scalars(ue, cohort, row, origin, p['width'] == 2)
    if maintenance:
        return (values[0], values[1], -start, -p['width'] * 2)
    return (values[0], values[1], -values[2], -values[3])


def _root_priorities(owner, root, guard):
    """Best public full-child priority per represented cohort; no RB expansion."""
    view = root.view
    out = []
    if view.occasion and view.rows:
        ep, name, _ = view.occasion
        cs, ce = A.span(ep, 0, {'first': 0, 'middle': 8, 'late': 12}[name])
        geometries = {}
        for row in view.rows:
            key = row[0], row[1], row[2], row[4], row[5], row[6], row[7]
            geometries.setdefault(key, row)
        for cohort in root.cohorts:
            guard()
            state = owner._states.get(cohort.ue_ids[0])
            best = None
            for row in geometries.values():
                guard()
                new = owner._new_descriptor(cohort, row, cs, ce)
                if new is None:
                    continue
                ue = new[0]
                variants = [new]
                if state is not None:
                    for old in state.recoveries.values():
                        if owner._tbs(old) != (5 if row[4] == 2 else 32):
                            continue
                        if owner._legal_values(ue, row[0], row[1], row[6], row[7], old.pid, cs, ce):
                            variants.append((ue, row, old.pid, old.ndi, 'retx', old))
                for desc in variants:
                    origin = (row[6] if desc[4] == 'new' else
                              owner._tb_origins[desc[5].grant_id].interval[0])
                    values = owner._rank_scalars(ue, cohort, row, origin, row[4] == 2)
                    rank = values[0], values[1], -values[2], -values[3]
                    if best is None or rank > best:
                        best = rank
            if best is None:
                raise ValueError('root witness cohort has no legal full-child priority')
            out.append(best)
    if len(out) != len(root.cohorts):
        raise ValueError('root priorities do not cover the complete root')
    out.append((0., 0., 0., 0.))  # exact advance priority
    return out


def _masked_payload(menu):
    rows = menu.features.detach().clone()
    rows[:, 28:31] = 0
    return pack31(rows, menu.multiplicities, menu.inverse)


def causal_teacher_label(owner, *, source, root_factory=FreeRoot31,
                         menu_factory=ListMenu31, guard=lambda: None):
    """Return (exact_action, JSON metadata, compressed supervised sample).

    ``source`` must explicitly identify a registered TRAIN asset. The function
    accepts only its public adapter, never the environment/private source.
    Caller additionally verifies the source hash and causal observation cursor.
    """
    if not isinstance(owner, PublicDebtAdapter):
        raise TypeError('bound public debt adapter required')
    if source.get('role') != 'TRAIN' or not source.get('source_id'):
        raise ValueError('explicit registered TRAIN source required')
    guard()
    started = time.perf_counter()
    teacher = owner.rule_select()
    rule_seconds = time.perf_counter() - started
    guard()
    target_ue, options = maintenance_options(owner)
    started = time.perf_counter()
    if options:
        mode = 'MAINTENANCE'
        if teacher not in options:
            raise ValueError('exact public teacher bypasses common maintenance')
        root = None
        menu = menu_factory(owner, options)
        i = menu.options.index(teacher)
        ranks = [_primary_rank(owner, a, maintenance=True) for a in menu.options]
        best = max(ranks)
        accepted = tuple(j for j, rank in enumerate(ranks) if rank == best)
        child = None
        j = None
        child_accepted = ()
        child_priority = None
    else:
        mode = 'FREE_FACTORIZED'
        root = root_factory(owner)
        menu = root.menu
        if teacher.kind == 'advance':
            i = len(root.cohorts)
        else:
            matches = [k for k, cohort in enumerate(root.cohorts)
                       if teacher.ue_ids[0] in cohort.ue_ids]
            if len(matches) != 1:
                raise ValueError('exact teacher is not uniquely represented by root cohort')
            i = matches[0]
        ranks = _root_priorities(owner, root, guard)
        best = max(ranks)
        accepted = tuple(k for k, rank in enumerate(ranks) if rank == best)
        child = root.conditional(i)
        if child is None:
            if menu.action(i) != teacher:
                raise ValueError('advance teacher mapping mismatch')
            j, child_accepted, child_priority = None, (), None
        else:
            try:
                j = child.options.index(teacher)
            except ValueError as exc:
                raise ValueError('exact teacher absent from complete conditional menu') from exc
            child_ranks = [_primary_rank(owner, a) for a in child.options]
            child_priority = max(child_ranks)
            child_accepted = tuple(k for k, rank in enumerate(child_ranks)
                                   if rank == child_priority)
            if child_priority != ranks[i]:
                raise ValueError('quotiented and complete conditional teacher ranks disagree')
    if i not in accepted or (child is not None and j not in child_accepted):
        raise ValueError('exact stable teacher is absent from priority-equivalent target set')
    # Options are constructed from the original legal menu. Explicitly verify
    # the exact teacher; tie sets are indexes into those same complete options.
    if teacher not in owner.menu():
        raise ValueError('public teacher generated a nonphysical action')
    sample = dict(mode=mode, source=copy.deepcopy(source), tick=owner.tick, used=owner.used,
                  action_id=teacher.action_id, action_kind=teacher.kind,
                  root_payload=_masked_payload(menu), root_index=i,
                  root_targets=accepted,
                  child_payload=None if child is None else _masked_payload(child),
                  child_index=j, child_targets=child_accepted)
    sample['identity'] = content_digest(sample)
    metadata = dict(source=copy.deepcopy(source), tick=owner.tick, used=owner.used,
                    mode=mode, action_id=teacher.action_id, action_kind=teacher.kind,
                    target_ue=target_ue, root_index=i, root_rows=menu.size,
                    root_target_count=len(accepted), root_priority=list(best),
                    child_index=j, child_rows=0 if child is None else child.size,
                    child_target_count=len(child_accepted),
                    child_priority=None if child_priority is None else list(child_priority),
                    exact_teacher_in_target=True, complete_physical_target_sets=True,
                    vq_masked=True, source_role='TRAIN', private_inputs=False,
                    teacher_rule_seconds=rule_seconds,
                    mapping_and_tie_seconds=time.perf_counter() - started,
                    sample_identity=sample['identity'])
    return teacher, metadata, sample


def _heads(sample):
    for name in ('root', 'child'):
        payload = sample[name + '_payload']
        if payload is None:
            continue
        features, counts, inverse = unpack31(payload)
        if bool(features[:, 28:31].ne(0).any()):
            raise ValueError('common BC sample has nonzero VQ channels')
        targets = tuple(sample[name + '_targets'])
        exact = sample[name + '_index']
        if not targets or exact not in targets or any(not 0 <= j < len(inverse) for j in targets):
            raise ValueError('invalid teacher targets')
        target_counts = torch.zeros(len(counts), dtype=torch.int64)
        for j in targets:
            target_counts[int(inverse[j])] += 1
        if bool((target_counts > counts).any()):
            raise ValueError('teacher targets do not preserve logical multiplicity')
        yield dict(name=name, features=features, counts=counts, inverse=inverse,
                   targets=targets, exact=exact, target_counts=target_counts)


def representation_audit(samples, *, guard=lambda: None):
    """Finite exact-binary32 alias audit; no universal identifiability claim.

    Identical common feature rows receive identical individual logits. Thus
    max_g(target_members_g / members_g) is a true per-menu upper bound on
    priority-target mass for any scorer with the unchanged representation.
    Stable ID ties alone reduce exact-ID mass but do not count as priority
    alias when all members of that feature group have equal teacher priority.
    """
    details = []
    ceilings = defaultdict(list)
    for si, sample in enumerate(samples):
        guard()
        for head in _heads(sample):
            raw = head['features'].contiguous().numpy().tobytes()
            width = 31 * 4
            total, accepted = Counter(), Counter()
            for g, count in enumerate(head['counts'].tolist()):
                bits = raw[g * width:(g + 1) * width]
                total[bits] += count
                accepted[bits] += int(head['target_counts'][g])
            selected_bits = raw[int(head['inverse'][head['exact']]) * width:
                                (int(head['inverse'][head['exact']]) + 1) * width]
            maximum = max(accepted[b] / n for b, n in total.items())
            exact_ceiling = 1 / total[selected_bits]
            ceilings[head['name']].append(maximum)
            details.append(dict(sample=si, identity=sample['identity'], head=head['name'],
                                logical_rows=len(head['inverse']),
                                common_feature_groups=len(total),
                                exact_target_group_members=total[selected_bits],
                                target_members_same_features=accepted[selected_bits],
                                exact_index_probability_ceiling=exact_ceiling,
                                priority_mass_ceiling=maximum,
                                genuine_priority_alias=maximum < 1.,
                                rank_equivalent_ties=len(head['targets'])))
    return dict(samples=len(samples), heads=len(details),
                genuine_priority_alias_heads=sum(x['genuine_priority_alias'] for x in details),
                ceilings={name: dict(minimum=min(xs), mean=sum(xs) / len(xs),
                                     alias_count=sum(x < 1. for x in xs), count=len(xs))
                          for name, xs in ceilings.items()},
                scope='Observed menus only; shared-scorer cross-menu/global identifiability is not proven.',
                stable_id_ties_are_not_reported_as_priority_conflicts=True, details=details)


def common_initial_model(source_model):
    """Independent common starting weights; both VQ input columns neutralized."""
    model = copy.deepcopy(source_model).cpu()
    with torch.no_grad():
        for network in (model.actor, model.critic):
            first = next(layer for layer in network if isinstance(layer, torch.nn.Linear))
            if first.in_features != 31:
                raise ValueError('common BC requires unchanged 31-column network')
            first.weight[:, 28:31].zero_()
    return model


def _head_terms(model, head):
    dist = Counted31Distribution(model, head['features'], head['counts'], need_value=False)
    positive = head['target_counts'] > 0
    target_log_mass = torch.logsumexp(
        dist.individual_log_probs[positive] +
        head['target_counts'][positive].to(torch.float64).log(), dim=0)
    exact_lp = dist.log_prob(head['exact'], head['inverse'])
    return dist, target_log_mass, exact_lp


def evaluate_bc(model, samples, *, guard=lambda: None):
    accum = defaultdict(Counter)
    losses = []
    with torch.no_grad():
        for sample in samples:
            guard()
            sample_loss = 0.
            for head in _heads(sample):
                dist, target_lp, exact_lp = _head_terms(model, head)
                if not torch.isfinite(target_lp):
                    raise FloatingPointError('nonfinite BC evaluation')
                # Shared scorer deterministic deployment uses the first
                # logical index attaining the maximum individual logit.
                maximum = dist.logits.max()
                picked = next(i for i, g in enumerate(head['inverse']) if dist.logits[int(g)] == maximum)
                row = accum[head['name']]
                row['count'] += 1
                row['priority_target_mass'] += math.exp(float(target_lp))
                row['exact_index_mass'] += math.exp(float(exact_lp))
                row['priority_top1'] += int(picked in head['targets'])
                row['exact_top1'] += int(picked == head['exact'])
                row['nll'] -= float(target_lp)
                sample_loss -= float(target_lp)
            losses.append(sample_loss)
    return dict(samples=len(samples), teacher_forced_chain_nll=(sum(losses) / len(losses) if losses else None),
                heads={name: {key: (value if key == 'count' else value / row['count'])
                              for key, value in row.items()} for name, row in accum.items()},
                scope='Teacher-forced menu imitation only; no rollout or business delivery result.')


class BoundedBC:
    """One frozen actor-only BC pass schedule with exact optimizer boundaries.

    The registered caller supplies configuration from the inherited learner:
    learning_rate, adam_eps, max_grad_norm, minibatch_size and update_epochs.
    No search, retry, value loss, entropy bonus, or stop-on-positive rule occurs.
    """
    def __init__(self, source_model, samples, config, *, seed, training_identity,
                 guard=lambda: None):
        required = ('learning_rate', 'adam_eps', 'max_grad_norm', 'minibatch_size', 'update_epochs')
        if any(key not in config for key in required) or not training_identity:
            raise ValueError('explicit frozen BC configuration and identity required')
        self.config = {key: config[key] for key in required}
        for key in required[:3]:
            if not math.isfinite(self.config[key]) or self.config[key] <= 0:
                raise ValueError('invalid inherited optimizer parameter')
        for key in required[3:]:
            if type(self.config[key]) is not int or self.config[key] <= 0:
                raise ValueError('invalid inherited schedule parameter')
        if not samples or any(x['source'].get('role') != 'TRAIN' for x in samples):
            raise ValueError('nonempty registered TRAIN labels required')
        self.samples = tuple(copy.deepcopy(samples))
        self.dataset_digest = content_digest(self.samples)
        self.training_identity = training_identity
        self.seed = seed
        self.guard = guard
        self.model = common_initial_model(source_model)
        self.initial_digest = content_digest(self.model.state_dict())
        self.critic_digest = content_digest(self.model.critic.state_dict())
        self.optimizer = torch.optim.Adam(self.model.actor.parameters(),
            lr=self.config['learning_rate'], eps=self.config['adam_eps'])
        self.generator = torch.Generator(device='cpu').manual_seed(seed)
        self.epoch, self.order, self.offset, self.updates = 0, None, 0, 0
        self.inflight = False
        self.logs = []

    @property
    def complete(self):
        return self.epoch >= self.config['update_epochs']

    def step(self):
        if self.complete:
            return None
        self.guard()
        if self.order is None:
            self.order = torch.randperm(len(self.samples), generator=self.generator).tolist()
            self.offset = 0
        indices = self.order[self.offset:self.offset + self.config['minibatch_size']]
        losses = []
        self.optimizer.zero_grad(set_to_none=True)
        for index in indices:
            self.guard()
            heads = list(_heads(self.samples[index]))
            # Joint log likelihood sums the two conditional decisions;
            # average over teacher decision records, not physical menu rows.
            losses.append(sum(-_head_terms(self.model, head)[1] for head in heads))
        loss = torch.stack(losses).mean()
        if not torch.isfinite(loss):
            raise FloatingPointError('nonfinite BC loss')
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(self.model.actor.parameters(), self.config['max_grad_norm'])
        if not torch.isfinite(norm):
            raise FloatingPointError('nonfinite BC gradient')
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
            raise RuntimeError('actor-only BC unexpectedly changed critic')
        return log

    def snapshot(self):
        if self.inflight:
            raise ValueError('cannot checkpoint an incomplete BC optimizer step')
        return copy.deepcopy(dict(format='KJ1_COMMON_BC_BOUNDARY_V1',
            training_identity=self.training_identity, dataset_digest=self.dataset_digest,
            config=self.config, seed=self.seed, model=self.model.state_dict(),
            optimizer=self.optimizer.state_dict(), generator=self.generator.get_state(),
            epoch=self.epoch, order=self.order, offset=self.offset, updates=self.updates,
            initial_digest=self.initial_digest, critic_digest=self.critic_digest,
            logs=self.logs, inflight=False))

    def restore_snapshot(self, state):
        if (state.get('format') != 'KJ1_COMMON_BC_BOUNDARY_V1' or state.get('inflight') is not False
                or state.get('training_identity') != self.training_identity
                or state.get('dataset_digest') != self.dataset_digest
                or state.get('config') != self.config or state.get('seed') != self.seed
                or state.get('initial_digest') != self.initial_digest
                or state.get('critic_digest') != self.critic_digest):
            raise ValueError('BC checkpoint identity/source/boundary mismatch')
        self.model.load_state_dict(state['model'])
        self.optimizer.load_state_dict(state['optimizer'])
        self.generator.set_state(state['generator'])
        self.epoch = state['epoch']
        self.order = copy.deepcopy(state['order'])
        self.offset, self.updates = state['offset'], state['updates']
        self.logs = copy.deepcopy(state['logs'])
        self.inflight = False
        if content_digest(self.model.critic.state_dict()) != self.critic_digest:
            raise ValueError('BC restored critic differs from common initialization')

