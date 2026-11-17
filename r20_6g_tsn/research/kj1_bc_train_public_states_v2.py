"""Reconstruct fixed TRAIN decision roots from recorded PUBLIC inputs only.

This is an offline public-adapter reconstruction, not an environment replay.
The caller must first use K.load_checkpoint for the registered complete and
rolling artifacts. The callback receives only the public adapter and source
identity/decision metadata. Private arrivals, endpoint rewards, learner values,
and future feedback are never supplied to it. Recorded behavior actions, not
teacher labels, advance this public reconstruction.

Importing this module does not load artifacts or run a reconstruction.
"""
from collections import Counter
import time

from r20_6g_tsn.research import kj1_deterministic_recovery_core_v1 as K
from r20_6g_tsn.research.kj1_td_vq_public_v1 import PublicDebtAdapter


ACTION_FIELDS = ('tick', 'used', 'kind', 'ue_ids', 'action_id', 'action_payload')
FORMAT = 'KJ1_COMPLETE_RECONSTRUCTED_ENVIRONMENT_V1'


class PublicReconstructionError(ValueError):
    def __init__(self, message, audit=None):
        super().__init__(message)
        self.audit = audit or {}


def _require(condition, message):
    if not condition:
        raise PublicReconstructionError(message)


def action_metadata(row):
    """Project away reward/value/policy payloads before a label callback."""
    _require(all(key in row for key in ACTION_FIELDS), 'incomplete action journal metadata')
    return dict(tick=row['tick'], used=row['used'], kind=row['kind'],
                ue_ids=tuple(row['ue_ids']), action_id=row['action_id'],
                action_payload=dict(row['action_payload']))


def fixed_window_indices(rows, *, thresholds_ms, per_window):
    """First N recorded decisions at each predeclared time; no outcome filter.

    The caller freezes thresholds and counts before this function is run.
    Returned provenance includes exact row indices and their source timestamps.
    Windows must be ordered, nonoverlapping, and wholly present in the journal.
    """
    thresholds_ms = tuple(thresholds_ms)
    _require(type(per_window) is int and per_window > 0, 'explicit positive window count required')
    _require(thresholds_ms and all(type(x) is int and 0 <= x < 1000
                                  for x in thresholds_ms), 'fixed TRAIN source times required')
    _require(tuple(sorted(set(thresholds_ms))) == thresholds_ms,
             'time windows must be unique and increasing')
    indices, windows, cursor = [], [], 0
    for threshold in thresholds_ms:
        target = threshold * K.A.MS
        while cursor < len(rows) and rows[cursor]['tick'] < target:
            cursor += 1
        stop = cursor + per_window
        _require(stop <= len(rows), 'registered time window is incomplete')
        selected = tuple(range(cursor, stop))
        _require(not indices or indices[-1] < selected[0], 'registered windows overlap')
        indices.extend(selected)
        windows.append(dict(threshold_ms=threshold, row_indices=list(selected),
                            first_tick=rows[cursor]['tick'], last_tick=rows[stop - 1]['tick'],
                            action_kinds=dict(Counter(rows[i]['kind'] for i in selected))))
        # Keep the previous first index, not its end: an overlapping next
        # threshold must be rejected, rather than silently shifted later.
    return dict(indices=tuple(indices), windows=windows,
                selection_rule='first_fixed_count_of_recorded_decisions_at_or_after_each_fixed_time',
                teacher_actions_committed=False, outcomes_used_for_selection=False)


def public_fingerprint(owner):
    """Exact established public core and causal debt; no private runtime hash."""
    return dict(public_core_sha256=K.state_hash(
                    {key: getattr(owner, key) for key in K.PUBLIC_CORE}),
                debt_sha256=K.state_hash(owner.debt.snapshot()),
                tick=owner.tick, used=owner.used,
                geometry_ues=len(owner._geometry),
                charged_end_tick=owner.charged_end_tick,
                use_vq=owner.use_vq)


def _validate_binding(bundle, binding, *, complete):
    _require(bundle.get('format') == FORMAT and bundle.get('binding') == binding,
             'caller must supply hash-bound complete-checkpoint payload')
    _require(bundle.get('private_not_actor_input') is True and bundle.get('technical') is False,
             'only scientific TRAIN checkpoint transport is eligible')
    role = binding.get('role')
    _require(role in ('TRAIN/0', 'TRAIN/1'), 'only registered TRAIN/0 or TRAIN/1 is eligible')
    _require(binding.get('stage') == 'TRAIN' + role.rsplit('/', 1)[1],
             'source stage/role mismatch')
    _require(binding.get('arm') in ('no_vq', 'vq'), 'explicit source arm required')
    for key in ('protocol_sha256', 'namespace', 'tape_sha256', 'training_identity',
                'behavior_policy_digest'):
        _require(bool(binding.get(key)), 'missing registered source identity: ' + key)
    runner = bundle['runner']
    _require(runner.role == role and not runner.technical, 'TRAIN runner identity mismatch')
    _require(runner.public.use_vq == (binding['arm'] == 'vq'), 'source arm/public mask mismatch')
    _require(bundle['end_tick'] == K.C.CHARGED_END and
             runner.public.charged_end_tick == K.C.CHARGED_END,
             'fixed complete endpoint must be retained')
    _require(len(runner.public._geometry) == 10000, '10000 UE public contract required')
    _require((runner.public.debt.B, runner.public.debt.D, runner.public.debt.source_end) ==
             (23, 2 * K.A.MS, 1000 * K.A.MS), 'unbound public bearer/deadline contract')
    _require(bundle['loop']['journal_rows'] == len(bundle['rows']),
             'checkpoint journal cursor mismatch')
    if complete:
        _require(bundle['loop']['complete'] is True and
                 runner.public.tick == K.C.CHARGED_END, 'full TRAIN checkpoint required')
        # Count only: no generation time, class, deadline or endpoint is read.
        _require(len(runner._source_rows) == 11500, 'full 11500 source denominator required')


def reconstruct_public_train(complete_bundle, binding, *, selected_indices,
                             guard, on_state, rolling_bundle, rolling_receipt,
                             adapter_transform=None):
    """Visit fixed public roots, then verify the registered rolling boundary.

    ``on_state(public_owner, metadata)`` is synchronous and may inspect menus
    and features, but may not commit, observe, change the arm, or retain the
    mutable owner as a snapshot. Save the derived sample before returning.
    ``adapter_transform`` may install an independently validated equivalent
    engineering adapter once at initialization; it cannot change the contract.
    The returned audit is successful only after the public core AND full debt
    state equal the original rolling checkpoint. Samples produced before a
    failed check are not admitted for BC by the caller.
    """
    start = time.perf_counter()
    guard()
    _validate_binding(complete_bundle, binding, complete=True)
    _validate_binding(rolling_bundle, binding, complete=False)
    _require(rolling_receipt.get('binding') == binding and
             rolling_receipt.get('completed_commit_boundary') is True,
             'registered rolling receipt required')
    _require(rolling_bundle['loop'] == rolling_receipt.get('loop'),
             'rolling payload/receipt loop mismatch')
    _require(rolling_bundle['runner'].public.tick == rolling_receipt['tick'] and
             rolling_bundle['runner'].public.used == rolling_receipt['used'],
             'rolling payload/receipt public boundary mismatch')
    selected_indices = tuple(selected_indices)
    _require(selected_indices and all(type(i) is int and i >= 0 for i in selected_indices),
             'explicit nonempty recorded decision selection required')
    _require(tuple(sorted(set(selected_indices))) == selected_indices,
             'selected decisions must be unique and ordered')
    rows = complete_bundle['rows']
    boundary = rolling_bundle['loop']['journal_rows']
    _require(0 <= boundary <= len(rows) and selected_indices[-1] < boundary,
             'selected decision must precede the registered validation boundary')
    # A hash-verified source pair must also name the same original prefix.
    # These are action metadata only: do not hash private rewards or old values.
    source_prefix_hash = K.state_hash([action_metadata(row) for row in rows[:boundary]])
    rolling_prefix_hash = K.state_hash([action_metadata(row) for row in rolling_bundle['rows']])
    _require(source_prefix_hash == rolling_prefix_hash, 'rolling/full TRAIN action prefixes differ')
    guard()
    old_owner = complete_bundle['runner'].public
    owner = PublicDebtAdapter(use_vq=old_owner.use_vq,
        protocol_bytes=old_owner.debt.B, deadline_ticks=old_owner.debt.D,
        source_end_tick=old_owner.debt.source_end,
        charged_end_tick=old_owner.charged_end_tick, guard=guard)
    _require(owner._source_cdf == old_owner._source_cdf,
             'source prior differs from existing constructor; no implicit injection allowed')
    if adapter_transform is not None:
        transformed = adapter_transform(owner)
        if transformed is not None:
            owner = transformed
    _require(owner.tick == -1 and owner.used == 0 and not owner._grants and
             owner.use_vq == old_owner.use_vq and len(owner._geometry) == 10000,
             'adapter transform changed initial public contract')
    # This transporter retains future feedback, exactly as the runner did.
    # The public adapter receives only the newly visible chronological prefix.
    records = complete_bundle['runner'].runtime._public
    ticks = tuple(K.C.control_ticks(complete_bundle['end_tick']))
    loop = dict(control_index=0, open=False, grants=0, journal_rows=0)
    cursor, observations, delivered = 0, 0, 0
    callback_seconds = 0.0
    selected = set(selected_indices)

    def open_control():
        nonlocal cursor, observations
        _require(loop['control_index'] < len(ticks), 'extra recorded control occasion')
        point = ticks[loop['control_index']]
        additions = []
        while cursor < len(records) and records[cursor][0] < point:
            additions.append(records[cursor])
            cursor += 1
        owner.observe(point, additions)
        loop['open'] = True
        observations += 1

    for index in range(boundary):
        guard()
        if not loop['open']:
            open_control()
        row = action_metadata(rows[index])
        _require(row['tick'] == owner.tick and row['used'] == owner.used,
                 'recorded tick/DCI cursor differs at row ' + str(index))
        action = K.decode(row)
        if index in selected:
            marker = (owner.tick, owner.used, owner._sequence, len(owner._grants),
                      len(owner._active), owner.use_vq, owner.debt.tick,
                      owner.debt.unique_octets, len(owner.debt.records_seen))
            stamp = time.perf_counter()
            on_state(owner, dict(source_binding=dict(binding), row_index=index,
                     **row, public_only=True, visible_public_record_count=cursor,
                     future_feedback_passed=False, behavior_action_committed=False))
            callback_seconds += time.perf_counter() - stamp
            _require(marker == (owner.tick, owner.used, owner._sequence, len(owner._grants),
                     len(owner._active), owner.use_vq, owner.debt.tick,
                     owner.debt.unique_octets, len(owner.debt.records_seen)),
                     'label callback mutated public transition state')
            delivered += 1
        if action.kind == 'advance':
            _require(action == owner.menu().advance, 'recorded wait/control destination mismatch')
            loop['open'] = False
            loop['control_index'] += 1
        else:
            # The original adapter performs physical admission, registration,
            # paid-cleanup accounting and cache invalidation itself.
            owner.commit(action)
            loop['grants'] += 1
        loop['journal_rows'] += 1
    target_loop = rolling_bundle['loop']
    if target_loop['open'] and not loop['open']:
        open_control()
    _require(all(loop[key] == target_loop[key] for key in loop),
             'public rolling control/commit boundary mismatch')
    _require(cursor == rolling_bundle['runner'].cursor,
             'rolling public feedback append cursor mismatch')
    guard()
    observed = public_fingerprint(owner)
    expected = public_fingerprint(rolling_bundle['runner'].public)
    audit = dict(source_binding=dict(binding), full_source_denominator=11500,
        selected_indices=list(selected_indices), selected_roots=delivered,
        replayed_original_action_rows=boundary, original_grants=loop['grants'],
        observations=observations, visible_public_record_count=cursor,
        source_action_prefix_sha256=source_prefix_hash,
        rolling_receipt_sha256=rolling_receipt.get('sha256'),
        expected_public=expected, reconstructed_public=observed,
        public_core_and_debt_equal=observed == expected,
        callback_seconds=callback_seconds,
        wall_seconds=time.perf_counter() - start,
        environment_steps=0, optimizer_updates=0, teacher_actions_committed=0,
        private_arrivals_rewards_or_values_passed=False,
        future_feedback_passed=False, full_business_comparison=False)
    if observed != expected:
        audit['mismatched_public_core_fields'] = [key for key in K.PUBLIC_CORE
            if K.state_hash(getattr(owner, key)) !=
               K.state_hash(getattr(rolling_bundle['runner'].public, key))]
        raise PublicReconstructionError('public-only reconstruction differs from registered rolling state', audit)
    _require(delivered == len(selected_indices), 'incomplete fixed decision selection')
    audit['status'] = 'PASS_RECORDED_TRAIN_PUBLIC_RECONSTRUCTION'
    return audit
