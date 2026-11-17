"""Read-only, stratified BC diagnostics; no fitting or policy alteration.

These functions reuse the original bounded BC likelihood and its complete
counted menus.  Advance/nonadvance is reported, never reweighted, discarded,
resampled, or used to stop training.  The synthetic VQ-column check is an
algebraic initialization test, not an additional business observation.
"""
from collections import Counter

import torch

from r20_6g_tsn.research.kj1_causal_teacher_bc_v1 import evaluate_bc
from r20_6g_tsn.research.kj1_td_joint_learner_v1 import (
    Counted31Distribution, content_digest, unpack31)


def evaluate_stratified(model, *, reused_fit, new_fit, heldout,
                        guard=lambda: None):
    """Evaluate one fixed model on three source groups and their action strata.

    Caller invokes once before and once after the frozen single BC schedule.
    No best-epoch selection is implemented.  The combined fitting metric is
    exactly the example-count-weighted likelihood of the two fitting sources,
    rather than an extra model evaluation or a differently weighted objective.
    """
    groups = {'reused_fit': tuple(reused_fit), 'new_fit': tuple(new_fit),
              'heldout': tuple(heldout)}
    result = {}
    for name, samples in groups.items():
        guard()
        strata = {
            'all': samples,
            'advance': tuple(x for x in samples if x['action_kind'] == 'advance'),
            'nonadvance': tuple(x for x in samples if x['action_kind'] != 'advance'),
        }
        result[name] = dict(
            samples=len(samples),
            action_kinds=dict(Counter(x['action_kind'] for x in samples)),
            metrics={stratum: evaluate_bc(model, subset, guard=guard)
                     for stratum, subset in strata.items()},
        )
    fit_count = len(groups['reused_fit'])+len(groups['new_fit'])
    total_loss = sum(
        result[name]['samples'] * result[name]['metrics']['all']['teacher_forced_chain_nll']
        for name in ('reused_fit', 'new_fit') if result[name]['samples'])
    return dict(source_groups=result, combined_fit_samples=fit_count,
                combined_fit_chain_nll=total_loss/fit_count if fit_count else None,
                changed_training_weights=False, selected_best_epoch=False,
                scope='Fixed teacher-forced menus; not closed-loop delivery, global identifiability, or VQ benefit.')


def common_mask_fork_check(model, samples, *, guard=lambda: None):
    """Check exact distribution/value independence of neutral VQ columns.

    Two later arms can share this model without different initial behavior.
    Actual future RL may learn nonzero VQ weights; this check does not impose
    permanent masking or claim that VQ already changes choices beneficially.
    The caller separately compares complete saved model/Adam/RNG fork content.
    """
    guard()
    before = content_digest(model.state_dict())
    rng = torch.random.get_rng_state().clone()
    for name, network in (('actor', model.actor), ('critic', model.critic)):
        first = next(layer for layer in network if isinstance(layer, torch.nn.Linear))
        if first.in_features != 31 or bool(first.weight[:, 28:31].ne(0).any()):
            raise ValueError(name+' is not a common VQ-neutral initialization')
    heads = 0
    with torch.no_grad():
        for sample in samples:
            guard()
            for name in ('root', 'child'):
                payload = sample[name+'_payload']
                if payload is None:
                    continue
                features, counts, _ = unpack31(payload)
                if bool(features[:, 28:31].ne(0).any()):
                    raise ValueError('common supervised features must have masked VQ columns')
                probe = features.clone()
                # Deliberately synthetic finite values, not new debt parameters.
                probe[:, 28:31] = 1.
                masked = Counted31Distribution(model, features, counts, need_value=True)
                visible = Counted31Distribution(model, probe, counts, need_value=True)
                for field in ('logits', 'group_probs', 'individual_log_probs', 'value'):
                    if not torch.equal(getattr(masked, field), getattr(visible, field)):
                        raise ValueError('common fork mask changed '+field)
                heads += 1
    if not torch.equal(rng, torch.random.get_rng_state()):
        raise ValueError('read-only common mask check consumed RNG')
    if before != content_digest(model.state_dict()):
        raise ValueError('read-only common mask check changed weights')
    return dict(passed=True, checked_heads=heads, initial_VQ_columns_zero=True,
                complete_group_and_individual_probabilities_equal=True,
                values_equal=True, model_unchanged=True, RNG_unchanged=True,
                synthetic_probe_only=True, business_steps=0, optimizer_steps=0,
                PPO_checkpoint_import_verified=False)
