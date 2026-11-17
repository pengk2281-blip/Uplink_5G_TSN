"""Bounded offline diagnostics for already saved common-BC labels/models.

Importing defines functions only. No files, environment, optimizer, sampling,
or experiment configuration are accessed. The caller binds source identities,
fixed sample selection, wall budget and output. Rank constraints are necessary
only for the explicitly reported single-target-feature subset; mixed target
membership across different menus alone is NOT a contradiction.
"""
from collections import Counter, defaultdict
import copy
import hashlib
import itertools
import math

import torch

from r20_6g_tsn.research.kj1_causal_teacher_bc_v1 import _heads, _head_terms
from r20_6g_tsn.research.kj1_td_joint_learner_v1 import content_digest
from r20_6g_tsn.research.kj1_td_vq_public_v1 import FEATURE_NAMES


def _identity(sample, index, head):
    return dict(sample=index, identity=sample['identity'], head=head,
                mode=sample['mode'], action_kind=sample['action_kind'],
                source=copy.deepcopy(sample['source']))


def _summary(values):
    values = list(values)
    return dict(count=len(values), minimum=min(values) if values else None,
                maximum=max(values) if values else None,
                mean=sum(values) / len(values) if values else None)


def _bits(features):
    raw = features.detach().cpu().contiguous().numpy().tobytes()
    width = features.shape[1] * features.element_size()
    return tuple(raw[i:i + width] for i in range(0, len(raw), width))


def _feature_hash(bits):
    return hashlib.sha256(bits).hexdigest()


def _partition(mode, head):
    return 'free_root' if mode == 'FREE_FACTORIZED' and head == 'root' else 'grant_or_maintenance'


def _rank_one(model, head):
    dist, target_log_mass, _ = _head_terms(model, head)
    scores = dist.logits.detach()
    inverse = tuple(map(int, head['inverse']))
    targets = set(head['targets'])
    maximum = scores.max()
    # Exactly SharedMenu.deterministic_index: highest individual logit,
    # followed by earliest logical index. Counted group mass is not argmax.
    picked = next(i for i, group in enumerate(inverse) if scores[group] == maximum)
    best_target = max(head['targets'], key=lambda i: (float(scores[inverse[i]]), -i))
    rejected = [i for i in range(len(inverse)) if i not in targets]
    best_rejected = (max(rejected, key=lambda i: (float(scores[inverse[i]]), -i))
                     if rejected else None)
    margin = (float(scores[inverse[best_target]] - scores[inverse[best_rejected]])
              if best_rejected is not None else None)
    counts = head['counts'].double()
    mean = (scores.double() * counts).sum() / counts.sum()
    variance = ((scores.double() - mean).square() * counts).sum() / counts.sum()
    positive = head['target_counts'] > 0
    target_posterior = torch.zeros_like(dist.group_probs)
    target_posterior[positive] = (
        dist.individual_log_probs[positive] +
        head['target_counts'][positive].double().log() - target_log_mass).exp()
    # Exact derivative of this head's -log(sum target probability) w.r.t.
    # grouped logits, not a parameter gradient or a training step.
    dlogits = dist.group_probs - target_posterior
    result = dict(priority_top1=picked in targets, exact_top1=picked == head['exact'],
        picked_index=picked, best_target_index=best_target,
        best_rejected_index=best_rejected, target_minus_rejected_margin=margin,
        target_mass=math.exp(float(target_log_mass)), nll=-float(target_log_mass),
        logit_minimum=float(scores.min()), logit_maximum=float(scores.max()),
        logical_weighted_logit_std=float(variance.sqrt()),
        analytical_logit_gradient_l1=float(dlogits.abs().sum()),
        entire_menu_is_target=not rejected,
        picked_features=head['features'][inverse[picked]].tolist(),
        best_target_features=head['features'][inverse[best_target]].tolist(),
        best_rejected_features=(head['features'][inverse[best_rejected]].tolist()
                                if best_rejected is not None else None))
    # This is a read-only scale/activation diagnostic on the same sequential
    # actor. No threshold or clipping policy is proposed or applied.
    activation = head['features']
    tanh = []
    for layer in model.actor:
        activation = layer(activation)
        if isinstance(layer, torch.nn.Tanh):
            derivative = 1 - activation.double().square()
            weights = counts[:, None]
            tanh.append(dict(max_abs_output=float(activation.abs().max()),
                logical_weighted_mean_derivative=float(
                    (derivative * weights).sum() / (counts.sum() * activation.shape[1]))))
    if not torch.equal(activation.squeeze(-1), scores):
        raise ValueError('actor traversal differs from registered scorer')
    result['tanh_layers'] = tanh
    return result


def audit_ranks(before_model, after_model, samples, *, guard=lambda: None,
                example_limit=20):
    """One fixed before/after forward audit; no updates or sample selection.

    ``example_limit`` limits only written evidence examples, never cases tested.
    All passed samples and both complete heads are analyzed. No heldout labels
    can cause a change of model, epoch, weights, targets, or audit selection.
    """
    if type(example_limit) is not int or example_limit < 0:
        raise ValueError('nonnegative output-example bound required')
    samples = tuple(samples)
    guard()
    original = [content_digest(m.state_dict()) for m in (before_model, after_model)]
    rng = torch.random.get_rng_state().clone()
    details, strata = [], defaultdict(list)
    membership, same_menus, constraints = {}, defaultdict(list), {}
    contradictions = {}
    partition_constraints, partition_contradictions = {}, {}
    feature_min, feature_max, feature_sum, feature_square, total_rows = None, None, None, None, 0
    with torch.no_grad():
        for si, sample in enumerate(samples):
            guard()
            for head in _heads(sample):
                identity = _identity(sample, si, head['name'])
                before, after = (_rank_one(model, head) for model in (before_model, after_model))
                row = dict(**identity, logical_rows=len(head['inverse']),
                    feature_groups=len(head['features']), target_rows=len(head['targets']),
                    before=before, after=after,
                    target_mass_delta=after['target_mass'] - before['target_mass'],
                    nll_delta=after['nll'] - before['nll'],
                    lost_top1=before['priority_top1'] and not after['priority_top1'],
                    gained_top1=after['priority_top1'] and not before['priority_top1'])
                details.append(row)
                key = '/'.join((str(sample['source'].get('split', 'unspecified')),
                                sample['mode'], head['name']))
                strata[key].append(row)
                features, counts = head['features'].double(), head['counts'].double()
                low, high = features.min(0).values, features.max(0).values
                sum_ = (features * counts[:, None]).sum(0)
                sq = (features.square() * counts[:, None]).sum(0)
                feature_min = low if feature_min is None else torch.minimum(feature_min, low)
                feature_max = high if feature_max is None else torch.maximum(feature_max, high)
                feature_sum = sum_ if feature_sum is None else feature_sum + sum_
                feature_square = sq if feature_square is None else feature_square + sq
                total_rows += len(head['inverse'])
                bits = _bits(head['features'])
                target_counts = head['target_counts'].tolist()
                all_counts = head['counts'].tolist()
                target_bits = {b for b, n in zip(bits, target_counts) if n}
                nontarget_bits = {b for b, n, all_n in zip(bits, target_counts, all_counts) if n < all_n}
                token = (si, head['name'])
                for b in set(bits):
                    item = membership.setdefault(b, dict(target=set(), nontarget=set(), scopes=set()))
                    if b in target_bits: item['target'].add(token)
                    if b in nontarget_bits: item['nontarget'].add(token)
                    item['scopes'].add(sample['mode'] + '/' + head['name'])
                # Exact ordered feature sequence implies the same deterministic
                # scorer decision, independent of grouping/packing conventions.
                logical_bits = tuple(bits[int(g)] for g in head['inverse'])
                same_menus[logical_bits].append((identity, set(head['targets'])))
                # If ALL accepted logical rows share one pure feature vector,
                # that vector must beat every rejected vector. Equal scores
                # suffice only when its first logical index precedes the other.
                if len(target_bits) == 1:
                    a = next(iter(target_bits))
                    if a not in nontarget_bits:
                        first = {}
                        for index, b in enumerate(logical_bits): first.setdefault(b, index)
                        for b in nontarget_bits:
                            required = dict(witness=identity, strict=first[b] < first[a],
                                            partition=_partition(sample['mode'], head['name']))
                            old = constraints.get((a, b))
                            if old is None or (required['strict'] and not old['strict']):
                                constraints[a, b] = required
                            reverse = constraints.get((b, a))
                            if reverse is not None and (required['strict'] or reverse['strict']):
                                pair = tuple(sorted((a, b)))
                                proof = dict(feature_a_sha256=_feature_hash(a),
                                    feature_b_sha256=_feature_hash(b), a_ge_b=required, b_ge_a=reverse,
                                    impossible_shared_deterministic_top1=True,
                                    removed_by_free_root_vs_grant_split=(
                                        required['partition'] != reverse['partition']))
                                # Preserve a within-partition contradiction if
                                # available; a split cannot remove that evidence.
                                previous = contradictions.get(pair)
                                if previous is None or not proof['removed_by_free_root_vs_grant_split']:
                                    contradictions[pair] = proof
                            partition = required['partition']
                            pkey = partition, a, b
                            previous = partition_constraints.get(pkey)
                            if previous is None or (required['strict'] and not previous['strict']):
                                partition_constraints[pkey] = required
                            reverse = partition_constraints.get((partition, b, a))
                            if reverse is not None and (required['strict'] or reverse['strict']):
                                pair = tuple(sorted((a, b)))
                                partition_contradictions[partition, pair] = dict(
                                    partition=partition, feature_a_sha256=_feature_hash(a),
                                    feature_b_sha256=_feature_hash(b), a_ge_b=required, b_ge_a=reverse)
    if original != [content_digest(m.state_dict()) for m in (before_model, after_model)]:
        raise ValueError('rank audit changed model state')
    if not torch.equal(rng, torch.random.get_rng_state()):
        raise ValueError('rank audit consumed random stream')
    conflicting_menus = []
    for occurrences in same_menus.values():
        for (left, left_targets), (right, right_targets) in itertools.combinations(occurrences, 2):
            if left_targets.isdisjoint(right_targets):
                conflicting_menus.append(dict(left=left, right=right,
                    reason='identical_ordered_features_with_disjoint_accepted_logical_indices'))
    mixed = [(b, item) for b, item in membership.items() if item['target'] and item['nontarget']]
    summaries = {}
    for key, rows in strata.items():
        summaries[key] = dict(heads=len(rows), lost_top1=sum(r['lost_top1'] for r in rows),
            gained_top1=sum(r['gained_top1'] for r in rows),
            before_top1=sum(r['before']['priority_top1'] for r in rows),
            after_top1=sum(r['after']['priority_top1'] for r in rows),
            before_nll=_summary(r['before']['nll'] for r in rows),
            after_nll=_summary(r['after']['nll'] for r in rows),
            before_margin=_summary(r['before']['target_minus_rejected_margin'] for r in rows
                                   if r['before']['target_minus_rejected_margin'] is not None),
            after_margin=_summary(r['after']['target_minus_rejected_margin'] for r in rows
                                  if r['after']['target_minus_rejected_margin'] is not None))
    scale = []
    if total_rows:
        means = feature_sum / total_rows
        std = (feature_square / total_rows - means.square()).clamp_min(0).sqrt()
        scale = [dict(index=i, name=name, minimum=float(feature_min[i]), maximum=float(feature_max[i]),
                      logical_weighted_mean=float(means[i]), logical_weighted_std=float(std[i]))
                 for i, name in enumerate(FEATURE_NAMES)]
    remaining_pairs = {pair for _, pair in partition_contradictions}
    for pair, proof in contradictions.items():
        proof['removed_by_free_root_vs_grant_split'] = pair not in remaining_pairs
    proofs = list(contradictions.values())
    return dict(samples=len(samples), heads=len(details), strata=summaries, details=details,
        feature_scales=scale, model_unchanged=True, RNG_unchanged=True,
        optimizer_updates=0, environment_steps=0, output_example_limit=example_limit,
        mixed_target_membership=dict(feature_rows=len(mixed), proves_conflict=False,
            explanation='Target membership may change with competitors; this alone is not inconsistent.',
            examples=[dict(feature_sha256=_feature_hash(b), target_heads=len(v['target']),
                           nontarget_heads=len(v['nontarget']), scopes=sorted(v['scopes']))
                      for b, v in mixed[:example_limit]]),
        identical_ordered_menu_conflicts=dict(count=len(conflicting_menus),
                                             examples=conflicting_menus[:example_limit]),
        necessary_pair_constraints=dict(directed=len(constraints), contradictory_pairs=len(proofs),
            contradictory_pairs_remaining_if_free_root_separated=len(remaining_pairs),
            remaining_by_partition=dict(Counter(p for p, _ in partition_contradictions)),
            remaining_examples=list(partition_contradictions.values())[:example_limit],
            examples=proofs[:example_limit],
            scope='Single pure accepted feature only; pairwise cycles only. No conflict does not prove realizability.'),
        scope='Fixed teacher-forced ranks; no closed-loop quality or causal improvement claim.')


def gradient_conflicts(model, fit_samples, *, guard=lambda: None, per_group_limit=16):
    """Fixed first-N TRAIN-only per-head gradient means, with no optimizer.

    Uses autograd.grad on an independent actor copy. The caller prospectively
    binds N and time. Groups overlap by design; cosine is a local diagnostic,
    not proof of causation or an alternative training/weighting objective.
    """
    if type(per_group_limit) is not int or per_group_limit <= 0:
        raise ValueError('prospectively bound positive first-N count required')
    samples = tuple(fit_samples)
    if any(s['source'].get('role') != 'TRAIN' or s['source'].get('split') == 'heldout' for s in samples):
        raise ValueError('fit TRAIN labels only; heldout cannot supply gradients')
    guard()
    before = content_digest(model.state_dict())
    rng = torch.random.get_rng_state().clone()
    work = copy.deepcopy(model).cpu()
    parameters = tuple(work.actor.parameters())
    for parameter in parameters: parameter.requires_grad_(True)
    groups = defaultdict(list)
    for si, sample in enumerate(samples):
        guard()
        for name in ('root', 'child'):
            if sample[name + '_payload'] is None: continue
            keys = [sample['mode'] + '/' + name]
            if (sample['source'].get('split') == 'fit' and sample['action_kind'] == 'advance'
                    and sample['mode'] == 'FREE_FACTORIZED'
                    and name == 'root'):
                keys.append('reused_wait/FREE_FACTORIZED/root')
            if (sample['source'].get('split') == 'new_fit' and sample['action_kind'] != 'advance'
                    and sample['mode'] == 'FREE_FACTORIZED' and name == 'root'):
                keys.append('new_grant/FREE_FACTORIZED/root')
            for key in keys:
                if len(groups[key]) < per_group_limit:
                    groups[key].append((si, name))
    gradients, norms, selections = {}, {}, {}
    # One computation per selected head even if it belongs to two diagnostic groups.
    needed = sorted({entry for values in groups.values() for entry in values})
    for si, name in needed:
        guard()
        head = next(h for h in _heads(samples[si]) if h['name'] == name)
        _, lp, _ = _head_terms(work, head)
        parts = torch.autograd.grad(-lp, parameters, allow_unused=True)
        gradients[si, name] = torch.cat([
            (torch.zeros_like(p) if g is None else g.detach()).reshape(-1).double()
            for p, g in zip(parameters, parts)])
        if not torch.isfinite(gradients[si, name]).all():
            raise FloatingPointError('nonfinite diagnostic gradient')
    means = {}
    for key, entries in groups.items():
        mean = torch.stack([gradients[entry] for entry in entries]).mean(0)
        means[key] = mean
        norms[key] = float(torch.linalg.vector_norm(mean))
        selections[key] = [_identity(samples[i], i, name) for i, name in entries]
    pairs = []
    for left, right in itertools.combinations(sorted(means), 2):
        denom = norms[left] * norms[right]
        pairs.append(dict(left=left, right=right,
            cosine=float(torch.dot(means[left], means[right]) / denom) if denom else None,
            zero_mean_gradient=not bool(denom)))
    if content_digest(model.state_dict()) != before or not torch.equal(rng, torch.random.get_rng_state()):
        raise ValueError('gradient audit changed original model or random stream')
    return dict(per_group_limit=per_group_limit, selection='first_fixed_N_in_input_order_per_named_group',
        selected_heads=selections, mean_gradient_norms=norms, pairs=pairs,
        unique_head_backward_calls=len(needed), optimizer_updates=0,
        original_model_unchanged=True, original_gradients_untouched=True, RNG_unchanged=True,
        scope='Local TRAIN-only per-head gradient conflict; overlapping groups; not a causal proof.')
