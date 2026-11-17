"""Immutable private development data for the registered fixed K-J1 probe.

Importing this module generates no messages and writes no files.  A separately
registered root harness calls materialize/validate before any actor.  The rows,
namespace/hash key and manifest are evaluator-side data, never actor inputs.
The only source-law implementation is the inherited float Beta-grid function.
"""
from __future__ import annotations

from bisect import bisect_right
from collections import Counter
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path

from r20_6g_tsn.research.standard_nr_kj1_controllers_v1 import beta_grid_prior
from r20_6g_tsn.research.standard_nr_kj1_minimal_preflight_v1 import MS

NAMESPACE = 'KJ1_E1_STRUCTURAL_DEV_V2/0'
CLASSES = ('A0', 'A1', 'B0', 'B1', 'E2')
EXPECTED_COUNTS = {'A0': 500, 'A1': 500, 'B0': 250, 'B1': 250, 'E2': 10000}
PERIODIC = {'A0': (0, 2, 0), 'A1': (1, 2, 1),
            'B0': (2, 4, 0), 'B1': (3, 4, 2)}
APPLICATION_HEX = bytes(range(20)).hex()
ROW_FIELDS = frozenset(('token', 'ue', 'class_id', 'generation_tick',
                        'deadline_tick', 'application_hex'))
TAPE_NAME = 'private_tape.jsonl'
MANIFEST_NAME = 'private_manifest.json'


class TapeQualificationError(ValueError):
    pass


def _require(condition, reason):
    if not condition:
        raise TapeQualificationError(reason)


def _guard(callback):
    if callback is not None:
        callback()


def _canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(',', ':'), allow_nan=False).encode('utf-8')


def _sha_bytes(raw):
    return hashlib.sha256(raw).hexdigest()


def _sha_file(path):
    return _sha_bytes(Path(path).read_bytes())


@lru_cache(maxsize=1)
def _law():
    prior = tuple(beta_grid_prior())
    _require(len(prior) == 1000 and all(math.isfinite(p) and p >= 0 for p in prior),
             'invalid_inherited_float_prior')
    cumulative, value = [], 0.0
    for probability in prior:
        value += probability
        cumulative.append(value)
    _require(value > 0 and all(a <= b for a, b in zip(cumulative, cumulative[1:])),
             'invalid_inherited_CDF')
    last_positive = max(i for i, probability in enumerate(prior) if probability > 0)
    return prior, tuple(cumulative), last_positive


def _inverse_uniform(uniform, prior, cumulative, last_positive):
    """Half-open CDF bins; close float endpoint error on positive support only."""
    _require(math.isfinite(uniform) and 0 <= uniform < 1, 'uniform_not_in_halfopen_unit_interval')
    index = bisect_right(cumulative, uniform)
    closed_tail = index >= len(prior)
    if closed_tail:
        # The inherited probabilities use binary64 arithmetic.  Their cumulative
        # sum may be fractionally below one; do not assign that numerical tail
        # to the final zero-probability endpoint or introduce a new source epoch.
        index = last_positive
    _require(0 <= index < 1000 and prior[index] > 0, 'inverse_selected_zero_or_invalid_bin')
    return index, closed_tail


def _event_mapping(ue):
    _require(type(ue) is int and 0 <= ue < 10000, 'event_UE_out_of_range')
    key = (NAMESPACE + '/' + str(ue)).encode('utf-8')
    word = int.from_bytes(hashlib.sha256(key).digest()[:8], 'big')
    uniform = word / 2**64
    rounded_one = uniform == 1.0
    if rounded_one:
        uniform = math.nextafter(1.0, 0.0)
    epoch, closed_tail = _inverse_uniform(uniform, *_law())
    return epoch, rounded_one, closed_tail


def _order(row):
    return (row['generation_tick'], CLASSES.index(row['class_id']),
            row['ue'], row['token'])


def _row(ue, class_id, epoch, token):
    return {'token': token, 'ue': ue, 'class_id': class_id,
            'generation_tick': epoch * MS,
            'deadline_tick': (epoch + (2 if class_id == 'E2' else 1)) * MS,
            'application_hex': APPLICATION_HEX}


def generate_rows(*, guard=None):
    """Generate the one already-planned tape, without selecting/scanning seeds."""
    rows = []
    for ue in range(10000):
        if ue % 256 == 0:
            _guard(guard)
        epoch, _, _ = _event_mapping(ue)
        # The token contains a public device identity, not a source time.  It is
        # private evaluator metadata regardless and is never an actor argument.
        rows.append(_row(ue, 'E2', epoch, f'E2:{ue:05d}'))
    for class_id, (ue, period, phase) in PERIODIC.items():
        for sequence, epoch in enumerate(range(phase, 1000, period)):
            rows.append(_row(ue, class_id, epoch, f'{class_id}:{sequence:04d}'))
    _guard(guard)
    return tuple(sorted(rows, key=_order))


def validate_rows(rows, *, guard=None):
    """Verify business identity and exact deterministic source mapping privately."""
    _require(len(rows) == 11500, 'wrong_total_generated')
    counts, event_ues, periodic_epochs, tokens = Counter(), set(), {}, set()
    last_order = None
    clamps = closed_tails = window_events = 0
    for index, row in enumerate(rows):
        if index % 256 == 0:
            _guard(guard)
        _require(isinstance(row, dict) and frozenset(row) == ROW_FIELDS, 'tape_row_schema')
        ue, class_id = row['ue'], row['class_id']
        generation, deadline = row['generation_tick'], row['deadline_tick']
        _require(type(ue) is int and 0 <= ue < 10000 and class_id in CLASSES, 'class_or_UE')
        _require(type(generation) is int and generation % MS == 0 and
                 0 <= generation < 1000 * MS, 'source_time_domain')
        epoch = generation // MS
        _require(type(deadline) is int and deadline == generation + (2 if class_id == 'E2' else 1) * MS,
                 'deadline_changed')
        _require(row['application_hex'] == APPLICATION_HEX, 'fixed20B_application_changed')
        _require(type(row['token']) is str and row['token'] not in tokens, 'duplicate_or_invalid_token')
        tokens.add(row['token'])
        order = _order(row)
        _require(last_order is None or last_order <= order, 'noncanonical_message_order')
        last_order = order
        counts[class_id] += 1
        if class_id == 'E2':
            _require(ue not in event_ues, 'more_than_one_event_for_UE')
            event_ues.add(ue)
            expected_epoch, one, tail = _event_mapping(ue)
            _require(epoch == expected_epoch and row['token'] == f'E2:{ue:05d}',
                     'event_hash_CDF_mapping_changed')
            clamps += int(one); closed_tails += int(tail)
            window_events += int(250 <= epoch <= 749)
        else:
            owner, period, phase = PERIODIC[class_id]
            _require(ue == owner and epoch >= phase and (epoch-phase) % period == 0,
                     'periodic_binding_changed')
            sequence = (epoch-phase)//period
            _require(row['token'] == f'{class_id}:{sequence:04d}', 'periodic_token_changed')
            epochs = periodic_epochs.setdefault(class_id, set())
            _require(epoch not in epochs, 'duplicate_periodic_message')
            epochs.add(epoch)
    _require(dict(counts) == EXPECTED_COUNTS, 'five_class_counts_changed')
    _require(event_ues == set(range(10000)), 'event_UE_population_changed')
    for class_id, (_, period, phase) in PERIODIC.items():
        _require(periodic_epochs.get(class_id) == set(range(phase, 1000, period)),
                 'periodic_source_calendar_changed')
    _guard(guard)
    return {'qualified': True, 'class_counts': {c: counts[c] for c in CLASSES},
            'total_generated': 11500, 'event_UE_count': 10000, 'events_per_UE': 1,
            'source_epoch_domain_half_open': [0, 1000],
            'charged_domain_ms_half_open': [0, 1005], 'drain_epochs': 5,
            'new_source_messages_in_drain': 0,
            'private_window_event_count_n_I': window_events,
            'hash_binary64_one_clamps': clamps, 'CDF_tail_roundoff_closures': closed_tails,
            'same_tape_static_capacity_upper_counts': {
                'all_classes': min(11500, 11500-(window_events+750)+7032),
                'E2_if_window_periodic750_protected': min(10000, 10000-window_events+6282)},
            'sample_bounds_not_ensemble_probability_or_observed_delivery': True,
            'periodic_full_protection_is_condition_not_adopted_SLA': True}


def _generation_convention():
    prior, cumulative, _ = _law()
    return {
        'namespace': NAMESPACE,
        'scope': 'one private development tape planned before actors; not an actor input',
        'event_key_bytes': "UTF-8(namespace + '/' + decimalUE) with no padding or newline",
        'hash': 'SHA256 digest first8bytes as unsigned big-endian64bit integer',
        'uniform': 'binary64 word/2**64; if division rounds to1 use nextafter(1,0)',
        'CDF': 'left-to-right binary64 cumulative sum of inherited beta_grid_prior()',
        'inverse': 'bisect_right(cumulative,u): first cumulative strictly greater thanu',
        'CDF_tail_guard': 'overflow from cumulative roundoff closes on last strictly positive probability bin; never zero-mass endpoint',
        'tie_rule': 'half-open CDF bins, boundary belongs to following positive bin',
        'source_identity': 'inherited actual float1000-grid Beta(3,4); these are explicit deterministic discretization/serialization conventions, not a new business parameter',
        'prior_float_hex_sha256': _sha_bytes(_canonical([p.hex() for p in prior])),
        'CDF_float_hex_sha256': _sha_bytes(_canonical([x.hex() for x in cumulative])),
        'CDF_final_float_hex': cumulative[-1].hex(),
        'periodic': {c: {'ue': u, 'period_ms': p, 'phase_ms': phase}
                     for c, (u, p, phase) in PERIODIC.items()},
        'application_hex': APPLICATION_HEX,
        'row_order': ['generation_tick', 'registered_class_order', 'UE', 'token'],
        'class_order': list(CLASSES),
        'serialization': 'UTF-8 JSONL; json sort_keys=True, separators=(comma,colon), ensure_ascii=False, noNaN, LF after every row',
        'MS_ticks': MS,
        'source_implementation_sha256': {
            Path(__file__).name: _sha_file(__file__),
            'standard_nr_kj1_controllers_v1.py': _sha_file(Path(__file__).with_name('standard_nr_kj1_controllers_v1.py')),
            'jf_r20_vq_stagea_service_contract_v1_2.py': _sha_file(Path(__file__).with_name('jf_r20_vq_stagea_service_contract_v1_2.py')),
        },
    }


def materialize(folder, *, guard=None):
    """Write once; manifest is the final qualification commit, never overwrite."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    tape, manifest_path = folder/TAPE_NAME, folder/MANIFEST_NAME
    if tape.exists() or manifest_path.exists():
        raise FileExistsError('development tape attempted already; immutable/no seed retries')
    rows = generate_rows(guard=guard)
    summary = validate_rows(rows, guard=guard)
    raw = b''.join(_canonical(row)+b'\n' for row in rows)
    _guard(guard)
    manifest = {
        'id': 'KJ1_COMMON_DEVELOPMENT_TAPE_V1', 'kind': 'private materialized development data only',
        'namespace': NAMESPACE, 'generation_convention': _generation_convention(),
        'tape_file': TAPE_NAME, 'tape_sha256': _sha_bytes(raw), 'tape_bytes': len(raw),
        'validation': summary,
        'privacy': {'tape_manifest_namespace_hash_key_and_validation_not_actor_inputs': True,
                    'private_rows_or_tokens_not_exported_as_public_reports': True,
                    'tokens_do_not_encode_event_generation_epoch': True},
        'business_controllers_executed': 0, 'channel_draws': 0,
        'training_updates': 0, 'old_data_or_confirmation_access': False,
        'data_generation_is_not_business_comparison': True,
    }
    # Exclusive creation also fails closed after an interrupted partial attempt.
    # Actors must use load_validated; a tape without its manifest is unqualified.
    with tape.open('xb') as stream:
        stream.write(raw)
    with manifest_path.open('xb') as stream:
        stream.write(_canonical(manifest)+b'\n')
    _guard(guard)
    return manifest


def load_validated(folder, *, guard=None):
    """Return evaluator-private rows and manifest after byte and source checks."""
    folder = Path(folder)
    raw = (folder/TAPE_NAME).read_bytes()
    manifest = json.loads((folder/MANIFEST_NAME).read_text(encoding='utf-8'))
    _require(manifest.get('id') == 'KJ1_COMMON_DEVELOPMENT_TAPE_V1' and
             manifest.get('namespace') == NAMESPACE and manifest.get('tape_file') == TAPE_NAME,
             'wrong_tape_manifest_identity')
    _require(manifest.get('tape_sha256') == _sha_bytes(raw) and
             manifest.get('tape_bytes') == len(raw), 'private_tape_byte_hash_mismatch')
    _require(manifest.get('generation_convention') == _generation_convention(),
             'source_generation_convention_or_implementation_changed')
    rows = tuple(json.loads(line) for line in raw.decode('utf-8').splitlines())
    _require(raw == b''.join(_canonical(row)+b'\n' for row in rows), 'noncanonical_tape_bytes')
    summary = validate_rows(rows, guard=guard)
    _require(manifest.get('validation') == summary, 'manifest_validation_mismatch')
    _require(manifest.get('privacy', {}).get('tape_manifest_namespace_hash_key_and_validation_not_actor_inputs') is True,
             'missing_private_data_boundary')
    return rows, manifest


def technical_cases(rows=None, *, guard=None):
    """Finite source/boundary/corruption checks, invoked only by root budget."""
    rows = generate_rows(guard=guard) if rows is None else rows
    summary = validate_rows(rows, guard=guard)
    prior, cumulative, last = _law()
    low, _ = _inverse_uniform(0.0, prior, cumulative, last)
    high, _ = _inverse_uniform(math.nextafter(1.0, 0.0), prior, cumulative, last)
    _require(prior[low] > 0 and prior[high] > 0, 'endpoint_zero_mass_guard')
    tie = cumulative[500]
    tied, _ = _inverse_uniform(tie, prior, cumulative, last)
    _require(tied > 500, 'CDF_boundary_side_changed')
    corrupt = list(rows)
    event_index = next(i for i, row in enumerate(corrupt) if row['class_id'] == 'E2')
    corrupt[event_index] = dict(corrupt[event_index], deadline_tick=corrupt[event_index]['deadline_tick']+1)
    try:
        validate_rows(corrupt, guard=guard)
    except TapeQualificationError:
        pass
    else:
        raise AssertionError('corrupt deadline accepted')
    return {'full11500_fiveclass_manifest_checked': True, 'one_event_per10000UE_checked': True,
            'exact_hash_to_inherited_CDF_checked': True, 'CDF_halfopen_boundary_checked': True,
            'zero_probability_endpoints_not_populated': True, 'corrupt_deadline_rejected': True,
            'source_summary_private': summary, 'business_comparisons': 0, 'training': 0}
