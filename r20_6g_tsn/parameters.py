"""Stage-2 provenance and dimensional checks; no radio or learning defaults."""
from decimal import Decimal, InvalidOperation
import hashlib
import json
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parent
ROOT = WORKSPACE.parent
EVIDENCE_TYPES = {'3gpp_given', 'derived_from_3gpp', 'literature_model',
                  'research_assumption', 'unknown'}
RECORD_KEYS = {'value', 'unit', 'evidence_type', 'source_id', 'version', 'clause',
               'assumption_reason', 'sensitivity_range', 'status', 'mapping_ids'}

# These are independent model inputs, not numeric defaults. Optional protocol
# detail is explicitly outside the first model; mandatory unresolved fields fail G2.
SPEC = {
    'architecture': ('text', '1', True),
    'scenario': ('text', '1', True),
    'carrier_frequency_ghz': ('positive', 'GHz', True),
    'duplex': ('text', '1', True),
    'subcarrier_spacing_khz': ('positive', 'kHz', True),
    'cyclic_prefix': ('text', '1', True),
    'frame_duration_ms': ('positive', 'ms', True),
    'subframe_duration_ms': ('positive', 'ms', True),
    'symbols_per_slot': ('integer_positive', 'symbol', True),
    'subcarriers_per_rb': ('integer_positive', 'subcarrier', True),
    'physical_slot_ms': ('positive', 'ms', True),
    'rb_occupied_bandwidth_mhz': ('positive', 'MHz', True),
    'application_deadlines_ms': ('positive_list', 'ms', True),
    'cqf_cycle_ms': ('positive', 'ms', True),
    'access_mechanism': ('text', '1', True),
    'scheduling_interval_ms': ('positive', 'ms', True),
    'bandwidth_mhz': ('positive', 'MHz', True),
    'available_rb_budget': ('integer_positive', 'RB', True),
    'ul_resource_calendar': ('calendar', 'ms/RB/symbol', True),
    'transmission_symbols': ('integer_positive', 'symbol', True),
    'packet_size_bytes': ('integer_positive', 'byte', True),
    'l2_overhead_bytes': ('integer_nonnegative', 'byte', True),
    'capacity_mapping': ('text', '1', True),
    'periods_ms': ('positive_list', 'ms', True),
    'traffic_phases_ms': ('nonnegative_list', 'ms', True),
    'link_abstraction': ('text', '1', True),
    'link_model_reference': ('text', '1', True),
    'error_correlation': ('text', '1', True),
    'decode_delay_ms': ('nonnegative', 'ms', True),
    'ack_delay_ms': ('nonnegative', 'ms', True),
    'max_attempts': ('integer_positive', 'attempt', True),
    'retransmission_policy': ('text', '1', True),
    'forwarding_delay_ms': ('nonnegative', 'ms', True),
    'cqf_hops': ('integer_positive', 'hop', True),
    'tsn_link_rate_mbps': ('positive', 'Mbit/s', True),
    'cqf_batch_capacity_packets': ('integer_positive', 'packet/cycle', True),
    'cqf_buffer_capacity_packets': ('integer_positive', 'packet', True),
    'cqf_phase_ms': ('nonnegative', 'ms', True),
    'hop_forwarding_delay_ms': ('nonnegative', 'ms', True),
    'background_arrivals': ('text', '1', True),
    'timestamp_error_ms': ('nonnegative', 'ms', True),
    'downstream_observation_policy': ('text', '1', True),
    'observation_delay_ms': ('nonnegative', 'ms', True),
    'channel_model': ('text', '1', False),
    'geometry': ('text', '1', False),
    'ue_power_dbm': ('finite', 'dBm', False),
    'noise_figure_db': ('nonnegative', 'dB', False),
    'mcs_cqi_model': ('text', '1', False),
    'dynamic_grant_wait_ms': ('nonnegative', 'ms', False),
    'competitive_access_model': ('text', '1', False),
    'six_g_qos_mapping': ('text', '1', False),
    'prediction_calibration': ('text', '1', False),
    'long_term_virtual_queue': ('text', '1', False),
    'rl_interface': ('text', '1', False),
    'reliability_sample_plan': ('text', '1', False),
}


def load_study_profile(path=None):
    return json.loads(Path(path or WORKSPACE / 'configs/study_profile.json').read_text(encoding='utf-8'))


def load_sources():
    return json.loads((WORKSPACE / 'configs/source_registry.json').read_text(encoding='utf-8'))


def _number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError('expected a numeric value')
    try:
        result = Decimal(str(value))
    except InvalidOperation as exc:
        raise ValueError('invalid numeric value') from exc
    if not result.is_finite():
        raise ValueError('value must be finite')
    return result


def _check_value(value, kind):
    if kind == 'text':
        if not isinstance(value, str) or not value.strip():
            raise ValueError('expected nonempty description/reference')
        return
    if kind == 'calendar':
        if not isinstance(value, list) or not value:
            raise ValueError('expected nonempty resource calendar')
        for item in value:
            if not isinstance(item, dict) or set(item) != {'start_ms', 'end_ms', 'rb_indices', 'symbols'}:
                raise ValueError('calendar needs start/end, RB indices and symbol count')
            start, end = _number(item['start_ms']), _number(item['end_ms'])
            if not 0 <= start < end:
                raise ValueError('invalid resource interval')
            rbs = item['rb_indices']
            if not isinstance(rbs, list) or not rbs or any(type(rb) is not int or rb < 0 for rb in rbs):
                raise ValueError('invalid RB set')
            if len(set(rbs)) != len(rbs):
                raise ValueError('duplicate RB index')
            _check_value(item['symbols'], 'integer_positive')
        return
    if kind.endswith('_list'):
        if not isinstance(value, list) or not value:
            raise ValueError('expected nonempty numeric list')
        for element in value:
            _check_value(element, kind[:-5])
        return
    result = _number(value)
    if kind in ('positive', 'integer_positive') and result <= 0:
        raise ValueError('value must be positive')
    if kind in ('nonnegative', 'integer_nonnegative') and result < 0:
        raise ValueError('value must be nonnegative')
    if kind in ('integer_positive', 'integer_nonnegative') and result != result.to_integral_value():
        raise ValueError('value must be integer')


def validate_study(profile, sources=None):
    """Validate available facts; an empty errors list does NOT close model gaps."""
    sources = load_sources() if sources is None else sources
    errors, pending, deferred = [], [], []
    checked_sources = {}
    for source in sources:
        sid = source.get('source_id')
        if not sid or sid in checked_sources:
            errors.append('missing/duplicate source_id')
            continue
        checked_sources[sid] = source
        location = (ROOT / source.get('path', '')).resolve()
        if ROOT.resolve() not in location.parents or not location.is_file():
            errors.append(f'{sid}: source missing/outside repository')
        elif hashlib.sha256(location.read_bytes()).hexdigest() != source.get('sha256'):
            errors.append(f'{sid}: source version changed')
    if profile.get('schema_version') != 1:
        errors.append('unsupported study schema')
    if profile.get('model_scope') != 'rel20_study_nr_starting_point':
        errors.append('study scope must not claim a frozen 6G specification')
    records = profile.get('parameters', {})
    if not isinstance(records, dict):
        return {'valid': False, 'errors': errors + ['parameters must be an object'],
                'pending_required': list(SPEC), 'deferred': [], 'parameter_fields_complete': False}
    if set(records) != set(SPEC):
        errors.append('study parameter names differ from schema')
    usable = {}
    for name, (kind, unit, required) in SPEC.items():
        item = records.get(name)
        if not isinstance(item, dict) or not RECORD_KEYS.issubset(item):
            errors.append(f'{name}: incomplete provenance record')
            if required:
                pending.append(name)
            continue
        if item['unit'] != unit:
            errors.append(f'{name}: expected unit {unit}')
        evidence, status, value = item['evidence_type'], item['status'], item['value']
        if evidence not in EVIDENCE_TYPES:
            errors.append(f'{name}: invalid evidence_type')
        if (not isinstance(item['mapping_ids'], list) or not item['mapping_ids']
                or any(pid not in {f'P{i:02d}' for i in range(1, 37)} for pid in item['mapping_ids'])):
            errors.append(f'{name}: missing parameter-gap mapping')
        if value is None:
            (pending if required else deferred).append(name)
            if evidence != 'unknown' or status not in ('pending', 'deferred'):
                errors.append(f'{name}: unresolved value incorrectly labelled as known')
            if required and status == 'deferred':
                errors.append(f'{name}: required input cannot bypass gate by deferral')
            continue
        if evidence == 'unknown' or status != 'selected':
            errors.append(f'{name}: populated value lacks selected evidence status')
        try:
            _check_value(value, kind)
            usable[name] = value
        except ValueError as exc:
            errors.append(f'{name}: {exc}')
        sid = item['source_id']
        source = checked_sources.get(sid)
        if source is None:
            errors.append(f'{name}: unknown source_id')
        else:
            if item['version'] != source['version']:
                errors.append(f'{name}: source revision mismatch')
            if evidence in ('3gpp_given', 'derived_from_3gpp') and source['kind'] != '3gpp':
                errors.append(f'{name}: non-3GPP source labelled as standard evidence')
            if evidence == 'literature_model' and source['kind'] != 'paper':
                errors.append(f'{name}: literature value needs paper provenance')
            if not item['clause']:
                errors.append(f'{name}: no clause/table/definition locator')
        if evidence == 'research_assumption' and (
                not item['assumption_reason'] or item['sensitivity_range'] is None):
            errors.append(f'{name}: assumption needs rationale and sensitivity specification')
        if evidence == 'derived_from_3gpp' and not item['assumption_reason']:
            errors.append(f'{name}: derived value needs derivation')
    # Starting-point identities are conditional; no equal-symbol approximation.
    def number(name):
        try:
            return _number(usable[name])
        except (KeyError, ValueError):
            return None
    scs, slot = number('subcarrier_spacing_khz'), number('physical_slot_ms')
    if scs is not None and slot is not None and scs * slot != 15:
        errors.append('NR starting point: physical slot and SCS inconsistent')
    rb, occupied = number('subcarriers_per_rb'), number('rb_occupied_bandwidth_mhz')
    if None not in (rb, scs, occupied) and rb * scs / 1000 != occupied:
        errors.append('RB occupied bandwidth inconsistent with SCS')
    budget, bandwidth = number('available_rb_budget'), number('bandwidth_mhz')
    if None not in (budget, occupied, bandwidth) and budget * occupied > bandwidth:
        errors.append('RB allocation exceeds bandwidth even before guard overhead')
    frame, subframe = number('frame_duration_ms'), number('subframe_duration_ms')
    if None not in (frame, subframe) and frame != 10 * subframe:
        errors.append('NR starting point: frame must have ten subframes')
    for name, expected in [('frame_duration_ms', 10), ('subframe_duration_ms', 1),
                           ('subcarriers_per_rb', 12), ('symbols_per_slot', 14)]:
        if name in usable and number(name) != expected:
            errors.append(f'NR normal-CP starting point: inconsistent {name}')
    if 'cyclic_prefix' in usable and usable['cyclic_prefix'] != 'normal':
        errors.append('selected starting point requires normal CP')
    phase, cycle = number('cqf_phase_ms'), number('cqf_cycle_ms')
    if None not in (phase, cycle) and phase >= cycle:
        errors.append('CQF phase outside one cycle')
    capacity, buffer = number('cqf_batch_capacity_packets'), number('cqf_buffer_capacity_packets')
    if None not in (capacity, buffer) and capacity > buffer:
        errors.append('CQF batch capacity exceeds buffer capacity')
    payload, overhead, rate = number('packet_size_bytes'), number('l2_overhead_bytes'), number('tsn_link_rate_mbps')
    if None not in (capacity, payload, overhead, rate, cycle):
        if capacity * (payload + overhead) * 8 > rate * 1000 * cycle:
            errors.append('CQF batch data exceeds per-cycle link capacity')
    periods, phases = usable.get('periods_ms'), usable.get('traffic_phases_ms')
    if isinstance(periods, list) and isinstance(phases, list):
        if len(periods) != len(phases) or any(ph >= pe for ph, pe in zip(phases, periods)):
            errors.append('traffic phases and periods inconsistent')
    calendar = usable.get('ul_resource_calendar')
    if isinstance(calendar, list) and budget is not None:
        for window in calendar:
            if max(window['rb_indices']) >= budget:
                errors.append('resource calendar uses RB outside configured budget')
    abstraction = usable.get('link_abstraction')
    if abstraction is not None and abstraction not in ('physical_bler_table', 'sourced_service_probability'):
        errors.append('unsupported link abstraction branch')
    if abstraction == 'physical_bler_table':
        for key in ('channel_model', 'geometry', 'ue_power_dbm', 'noise_figure_db', 'mcs_cqi_model'):
            if records.get(key, {}).get('value') is None:
                pending.append(key)
    # This is a parameter gate, not G3's feasibility proof or a training permit.
    return {'valid': not errors, 'errors': errors,
            'pending_required': sorted(set(pending)), 'deferred': sorted(set(deferred) - set(pending)),
            'selected_parameter_count': len(usable),
            'parameter_fields_complete': not errors and not pending,
            'source_count': len(checked_sources)}
