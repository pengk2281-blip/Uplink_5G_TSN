"""Validate the fixed G2 study profile, test it, and optionally register evidence.

This is a deterministic parameter-budget check for one periodic flow, not the
G3 five-case hand calculation or a simulator. Run as a module with --write-evidence
to freeze a passing G2 record. No simulator or training gate is granted here.
"""
import argparse
from datetime import date
from collections import Counter
from dataclasses import asdict
from decimal import Decimal
import hashlib
import json
from pathlib import Path
import subprocess
import sys

from .parameters import WORKSPACE, ROOT, load_study_profile, validate_study
from .g2_models import (radio_capacity, failure_probability, retry_opportunity,
                        cqf_capacity, cqf_earliest_completion)


def _ticks(value, resolution):
    amount = Decimal(str(value)) * resolution
    rounded = amount.to_integral_value()
    if abs(amount - rounded) > Decimal('0.000001'):
        raise ValueError('time cannot be represented by configured integer ticks')
    return int(rounded)


def assess_g2_inputs(profile=None):
    profile = load_study_profile() if profile is None else profile
    check = validate_study(profile)
    errors = list(check['errors'])
    errors.extend('unresolved required parameter: ' + key for key in check['pending_required'])
    result = {'profile_ready': False, 'parameter_check': check, 'errors': errors}
    if errors:
        return result
    p = {key: item['value'] for key, item in profile['parameters'].items()}
    try:
        if p['number_of_flows'] != 1 or p['arrival_pattern'] != 'strict_periodic':
            raise ValueError('G2 fixed-profile proof requires one strict periodic flow')
        if len(p['periods_ms']) != 1 or len(p['traffic_phases_ms']) != 1:
            raise ValueError('one flow needs one period and one phase')
        if p['baseline_deadline_ms'] not in p['application_deadlines_ms']:
            raise ValueError('the active G2 deadline must match a registered application class')
        if p['background_arrivals'] != 'none' or p['observation_error_model'] != 'none':
            raise ValueError('G2 baseline proof is limited to no background and perfect observation')
        if p['timestamp_error_ms'] != 0 or p['observation_delay_ms'] != 0:
            raise ValueError('none observation model requires zero timestamp/report error')
        if p['downstream_observation_policy'] != 'local_and_published_configuration_only':
            raise ValueError('G2 observation policy must exclude hidden/future state')
        if p['error_correlation'] != 'iid_attempts' or p['link_abstraction'] != 'sourced_service_probability':
            raise ValueError('G2 Bernoulli proof requires the declared iid probability branch')
        if p['retransmission_policy'] != 'feedback_triggered_next_opportunity':
            raise ValueError('unsupported G2 retry policy')
        probability = failure_probability(tb_per=p['tb_error_probability'])
        if profile['parameters']['tb_error_probability']['evidence_type'] != 'research_assumption':
            raise ValueError('uncalibrated service probability must remain a research assumption')
        if probability == 1:
            raise ValueError('p=1 has no possible delivered path')
        if p['mcs_cqi_model'] != 'fixed_NR_MCS_table1_row12_no_dynamic_CQI':
            raise ValueError('fixed G2 proof needs its declared NR MCS row')
        if p['modulation_order'] != 4 or p['target_code_rate'] != 434 / 1024:
            raise ValueError('selected MCS12 requires Qm=4 and R=434/1024')
        resolution = p['timebase_ticks_per_ms']
        t = lambda key: _ticks(p[key], resolution)
        period = _ticks(p['periods_ms'][0], resolution)
        generation = _ticks(p['traffic_phases_ms'][0], resolution)
        deadline = t('baseline_deadline_ms')
        calendar_period, slot = t('ul_calendar_period_ms'), t('physical_slot_ms')
        cycle, cqf_phase = t('cqf_cycle_ms'), t('cqf_phase_ms')
        preparation, decode, feedback = t('ue_preparation_ms'), t('decode_delay_ms'), t('ack_delay_ms')
        conditions = p['nr_reuse_conditions']
        if (conditions['dl_scs_khz'] != p['subcarrier_spacing_khz'] or conditions['layers'] != 1
                or conditions['carrier_count'] != 1 or conditions['timing_advance_ticks'] != 0
                or any(conditions[k] for k in ('transform_precoding', 'frequency_hopping',
                    'bwp_switch', 'shared_spectrum', 'pucch_overlap', 'carrier_switch', 'uci_multiplexing', 'ptrs_enabled'))):
            raise ValueError('NR source conditions outside the declared single-carrier/no-extra-delay branch')
        capability = p['ue_processing_capability']
        if capability not in (1, 2) or conditions['processing_type2_enabled'] != (capability == 2):
            raise ValueError('NR capability2 requires processingType2Enabled')
        if (p['pusch_mapping_type'] != 'B' or p['dmrs_configuration_type'] != 1
                or p['dmrs_symbols_per_transmission'] != 1
                or p['dmrs_cdm_groups_without_data'] not in (1, 2)):
            raise ValueError('unsupported PUSCH mapping/DMRS source conditions')
        dmrs_re = 6 * p['dmrs_cdm_groups_without_data'] * p['dmrs_symbols_per_transmission']
        if p['overhead_re_per_rb'] != dmrs_re:
            raise ValueError('DMRS source conditions disagree with RE overhead')
        first_mode = 'dmrs_only' if dmrs_re == p['subcarriers_per_rb'] else 'mixed_dmrs_data'
        if p['first_pusch_symbol_mode'] != first_mode:
            raise ValueError('d2,1 source condition disagrees with first-symbol data REs')
        d21 = int(first_mode != 'dmrs_only')
        n2 = Decimal('5.5') if capability == 2 else Decimal(12)
        derived_bound = int((n2 + d21) * 1096)
        bound_record = profile['parameters']['nr_preparation_bound_ms']
        if (bound_record['evidence_type'] != 'standard_derived'
                or bound_record['source_id'] != 'STD_NR_38214_1640'
                or t('nr_preparation_bound_ms') != derived_bound):
            raise ValueError('NR preparation source condition/derived bound mismatch')
        if p['preparation_application_model'] != 'reuse_nr_capability_bound_per_attempt':
            raise ValueError('unsupported preparation application model')
        if profile['parameters']['ue_preparation_ms']['evidence_type'] != 'research_assumption':
            raise ValueError('application/retry UE preparation is a research reuse, not a universal standard latency')
        if preparation < derived_bound:
            raise ValueError('UE preparation violates NR source condition capability budget')
        forwarding, interhop = t('forwarding_delay_ms'), t('hop_forwarding_delay_ms')
        if min(period, calendar_period, slot, cycle) <= 0:
            raise ValueError('time periods must be positive')
        if period % calendar_period or period % cycle or calendar_period % slot:
            raise ValueError('periodic proof requires repeating UL/CQF phases across business periods')
        lengths = p['symbol_lengths_ticks']
        if resolution != 30720 or lengths != [1112] + [1096] * 13:
            raise ValueError('fixed mu=1 proof requires exact NR normal-CP timebase')
        boundaries = [0]
        for length in lengths:
            boundaries.append(boundaries[-1] + length)
        directions = p['tdd_symbol_directions']
        calendar_slots = calendar_period // slot
        if len(directions) not in (len(lengths), calendar_slots * len(lengths)) or any(x not in 'UDG' for x in directions):
            raise ValueError('invalid TDD symbol directions')
        windows, capacities = [], []
        feedback_windows = []
        for window in p['ul_resource_calendar']:
            start, end = (_ticks(window[key], resolution) for key in ('start_ms', 'end_ms'))
            if not 0 <= start < end <= calendar_period:
                raise ValueError('UL window lies outside repeating calendar')
            slot_start = start // slot * slot
            slot_index = start // slot
            slot_directions = directions if len(directions) == len(lengths) else directions[slot_index * len(lengths):(slot_index + 1) * len(lengths)]
            offsets = start - slot_start, end - slot_start
            if offsets[0] not in boundaries or offsets[1] not in boundaries:
                raise ValueError('UL window does not match exact CP symbol boundaries')
            first, last = (boundaries.index(x) for x in offsets)
            if not 0 <= first <= 13 or not 1 <= last - first <= 14 or last > 14:
                raise ValueError('PUSCH mapping B S/L allocation outside TS38.214 table6.1.2.1-1')
            if last - first != window['symbols'] or any(x != 'U' for x in slot_directions[first:last]):
                raise ValueError('UL symbol count/direction mismatch')
            ack_start, ack_end = end + decode, end + decode + feedback
            ack_offsets = ack_start - slot_start, ack_end - slot_start
            if any(x not in boundaries for x in ack_offsets):
                raise ValueError('feedback must align to DL symbol boundaries')
            dl_first, dl_last = (boundaries.index(x) for x in ack_offsets)
            if any(x != 'D' for x in slot_directions[dl_first:dl_last]):
                raise ValueError('feedback falls outside reserved DL symbols')
            if dl_first <= last or any(x != 'G' for x in slot_directions[last:dl_first]):
                raise ValueError('UL-to-DL switch needs the declared unused/guard symbols')
            feedback_windows.append([ack_start, ack_end])
            capacity = radio_capacity(
                rbs=len(window['rb_indices']), symbols=window['symbols'],
                subcarriers_per_rb=p['subcarriers_per_rb'],
                modulation_order=p['modulation_order'], target_code_rate=p['target_code_rate'],
                overhead_re_per_rb=p['overhead_re_per_rb'], tb_crc_bits=p['tb_crc_bits'],
                l2_overhead_bytes=p['l2_overhead_bytes'], packet_size_bytes=p['packet_size_bytes'])
            if capacity.packets < 1:
                raise ValueError('a configured UL opportunity cannot carry the study packet')
            pdu_bits = 8 * (p['packet_size_bytes'] + p['l2_overhead_bytes'])
            if capacity.payload_budget_bits < Decimal(pdu_bits) * (1 + Decimal(str(p['radio_capacity_headroom_fraction']))):
                raise ValueError('radio capacity does not meet the declared headroom criterion')
            if window['symbols'] * p['subcarriers_per_rb'] - p['overhead_re_per_rb'] > 156:
                raise ValueError('study RE budget exceeds NR per-PRB TBS RE cap')
            if capacity.information_bits > 3824 or p['tb_crc_bits'] != 16:
                raise ValueError('the fixed small-TB profile requires its CRC16 branch')
            windows.append((start, end))
            capacities.append(capacity)
        order = sorted(range(len(windows)), key=windows.__getitem__)
        windows, capacities = ([windows[i] for i in order], [capacities[i] for i in order])
        if not windows:
            raise ValueError('no UL opportunities')
        if any(windows[i + 1][0] < windows[i][1] for i in range(len(windows) - 1)):
            raise ValueError('same UE cannot use two simultaneous configured opportunities')
        intervals = [windows[i + 1][0] - windows[i][0] for i in range(len(windows) - 1)]
        intervals.append(calendar_period + windows[0][0] - windows[-1][0])
        spacing = p['calendar_spacing_model']
        if spacing not in ('uniform', 'explicit_nonuniform'):
            raise ValueError('unsupported calendar spacing model')
        if (t('scheduling_interval_ms') * len(windows) != calendar_period
                or (spacing == 'uniform' and any(interval != t('scheduling_interval_ms') for interval in intervals))):
            raise ValueError('scheduling interval disagrees with cyclic UL calendar')
        absolute = sorted((a + k * calendar_period, b + k * calendar_period)
                          for k in range((generation + deadline) // calendar_period + 3)
                          for a, b in windows)
        ms = lambda ticks: Decimal(ticks) / resolution
        path_config = dict(cycle_ms=p['cqf_cycle_ms'], phase_ms=p['cqf_phase_ms'],
                           hops=p['cqf_hops'], interhop_delay_ms=p['hop_forwarding_delay_ms'])
        paths = []
        terminal_feedback = None
        for preceding_failures in range(p['max_attempts']):
            ready = generation + preparation
            attempts = []
            for attempt in range(1, preceding_failures + 2):
                candidate = next(((a, b) for a, b in absolute if a >= ready), None)
                if candidate is None:
                    raise ValueError('no legal UL opportunity after preparation')
                start, end = candidate
                decoded, ack_ready = end + decode, end + decode + feedback
                attempts.append({'attempt': attempt, 'tx_start_ticks': start,
                                 'tx_end_ticks': end, 'decode_ready_ticks': decoded,
                                 'feedback_ready_ticks': ack_ready})
                if attempt <= preceding_failures:
                    helper = retry_opportunity(
                        tx_end_ms=ms(end), decode_delay_ms=ms(decode), feedback_delay_ms=ms(feedback),
                        opportunities=[(ms(a), ms(b)) for a, b in absolute], attempt_number=attempt,
                        max_attempts=p['max_attempts'], deadline_ms=ms(generation + deadline),
                        post_radio_min_ms=ms(forwarding), cqf_path=path_config,
                        ue_preparation_ms=ms(preparation))
                    if helper is None:
                        raise ValueError('allowed retry cannot meet feedback/preparation/deadline budget')
                    ready = ack_ready + preparation
            entry = decoded + forwarding
            cqf_start = cqf_phase + ((entry - cqf_phase) // cycle + 1) * cycle
            completion = cqf_start + cycle
            for _ in range(1, p['cqf_hops']):
                next_entry = completion + interhop
                completion = cqf_phase + ((next_entry - cqf_phase) // cycle + 2) * cycle
            helper_completion = cqf_earliest_completion(entry_ms=ms(entry), **path_config)
            if _ticks(helper_completion, resolution) != completion:
                raise ValueError('CQF helper disagrees with integer boundary budget')
            if completion - generation > deadline:
                raise ValueError('allowed delivery path exceeds active deadline')
            paths.append({'preceding_failures': preceding_failures, 'attempts': attempts,
                          'generation_ticks': generation, 'initial_preparation_ticks': preparation,
                          'gateway_entry_ticks': entry, 'cqf_service_start_ticks': cqf_start,
                          'completion_ticks': completion, 'total_ticks': completion - generation,
                          'total_ms': float(ms(completion - generation)),
                          'cqf_entry_margin_ticks': cqf_start - entry,
                          'deadline_slack_ticks': generation + deadline - completion})
            terminal_feedback = ack_ready
        packet_wire_bits = 8 * (p['packet_size_bytes'] + p['tsn_wire_overhead_bytes'])
        physical_cqf_packets = int(Decimal(str(p['tsn_link_rate_mbps'])) * 1000 * Decimal(str(p['cqf_cycle_ms']))) // packet_wire_bits
        service_packets = cqf_capacity(link_rate_mbps=p['tsn_link_rate_mbps'], cycle_ms=p['cqf_cycle_ms'],
                                       packet_size_bytes=p['packet_size_bytes'], l2_overhead_bytes=p['tsn_wire_overhead_bytes'],
                                       buffer_packets=p['cqf_buffer_capacity_packets'],
                                       gate_limit_packets=p['cqf_batch_capacity_packets'])
        radio_pps = sum(c.packets for c in capacities) * resolution * 1000 / calendar_period
        cqf_pps = service_packets * resolution * 1000 / cycle
        business_pps = resolution * 1000 / period
        if service_packets < 1 or radio_pps > cqf_pps or business_pps * p['max_attempts'] > radio_pps:
            raise ValueError('business/radio/CQF rates do not satisfy capacity bounds')
        radio_batches = Counter()
        for (a, b), capacity in zip(windows, capacities):
            radio_batches[(b + decode + forwarding - cqf_phase) // cycle] += capacity.packets
        if max(radio_batches.values()) > min(service_packets, p['cqf_buffer_capacity_packets']):
            raise ValueError('radio burst exceeds per-cycle CQF service/buffer')
        entry_times = sorted(b + decode + forwarding for a, b in windows)
        entry_gaps = [entry_times[i + 1] - entry_times[i] for i in range(len(entry_times) - 1)]
        entry_gaps.append(calendar_period + entry_times[0] - entry_times[-1])
        if min(entry_gaps) <= 2 * cycle:
            raise ValueError('CQF finite-buffer proof requires arrival spacing above two cycles')
        pregrant_end = windows[-1][1] + decode + feedback - calendar_period
        first_tx = paths[0]['attempts'][0]['tx_start_ticks']
        if pregrant_end > generation or first_tx - pregrant_end < derived_bound:
            raise ValueError('published pregrant cannot satisfy the initial NR capability budget')
        result.update(profile_ready=True, paths=paths,
                      preparation={'d21': d21, 'N2': float(n2), 'capability_bound_ticks': derived_bound,
                                   'applied_per_attempt_ticks': preparation, 'application_is_research_reuse': True},
                      calendar={'spacing_model': spacing, 'cyclic_start_gaps_ticks': intervals,
                                'minimum_gateway_arrival_gap_ticks': min(entry_gaps),
                                'nominal_mean_interval_ticks': t('scheduling_interval_ms')},
                      timebase_ticks_per_ms=resolution,
                      radio_capacity=[asdict(c) for c in capacities],
                      feedback_windows_ticks=feedback_windows,
                      control={'initial_pregrant_end_ticks': pregrant_end,
                               'initial_grant_to_UL_ticks': first_tx - pregrant_end,
                               'scope': 'Prepublished initial allocation; feedback/regrant follows decode. Abstract reliable control, not full DCI/CG implementation.'},
                      capacity={'physical_cqf_packets_per_cycle': physical_cqf_packets,
                                'configured_cqf_packets_per_cycle': service_packets,
                                'wire_bits_per_packet': packet_wire_bits,
                                'radio_max_packets_per_second': radio_pps,
                                'cqf_packets_per_second': cqf_pps,
                                'business_packets_per_second': business_pps,
                                'worst_case_required_attempts_per_second': business_pps * p['max_attempts']},
                      failures={'tb_error_probability': float(probability),
                                'one_attempt_success_probability': float(1 - probability),
                                'on_time_delivery_probability_under_iid': float(1 - probability ** p['max_attempts']),
                                'metric_scope': 'All generated packets; complete<=deadline; both permitted paths checked. No empirical reliability guarantee.',
                                'max_attempts': p['max_attempts'], 'max_retries': p['max_attempts'] - 1,
                                'all_attempts_fail_probability_under_iid': float(probability ** p['max_attempts']),
                                'all_fail_terminal_feedback_ticks': terminal_feedback,
                                'delivery_time_for_all_fail': None})
    except (ValueError, TypeError, KeyError, ArithmeticError) as exc:
        errors.append(str(exc))
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--write-evidence', action='store_true')
    args = parser.parse_args(argv)
    from .check_migration import load_stage_status, verified_gate, validate, load_profile
    from .parameters import load_sources
    result = assess_g2_inputs()
    result.update(gate='G2', date=date.today().isoformat())
    stages = load_stage_status()
    result['G1_verified'] = verified_gate(1, stages)
    result['errors'] += validate(load_profile())
    if load_profile()['source_files'] != load_sources():
        result['errors'].append('preparation sources differ from canonical registry')
    if not result['G1_verified']:
        result['errors'].append('G1 source/boundary recheck is not current')
    audit = json.loads((WORKSPACE / 'docs/execution_20260930/G2_initial_audit.json').read_text(encoding='utf-8'))
    result['legacy_source_integrity'] = {
        path: hashlib.sha256((ROOT / path).read_bytes()).hexdigest() == expected
        for path, expected in audit['legacy_source_hashes'].items()}
    if not all(result['legacy_source_integrity'].values()):
        result['errors'].append('original source differs from G2 entry snapshot')
    test = subprocess.run([sys.executable, '-m', 'unittest', 'discover', '-s',
                           str(WORKSPACE / 'tests'), '-v'], cwd=ROOT, capture_output=True, text=True)
    log_name = 'G2_tests.txt' if args.write_evidence else 'G2_last_tests.log'
    log = WORKSPACE / 'docs/execution_20260930' / log_name
    log.write_text(test.stdout + test.stderr, encoding='utf-8', newline='\n')
    result['tests'] = {'passed': test.returncode == 0, 'returncode': test.returncode,
                       'log': 'docs/execution_20260930/' + log_name}
    result['passed'] = result['profile_ready'] and not result['errors'] and test.returncode == 0
    if args.write_evidence:
        paths = {'configs/study_profile.json', 'configs/source_registry.json',
                 'configs/migration_profile.json',
                 'parameters.py', 'g2_models.py', 'validate_g2_readiness.py', 'check_migration.py',
                 'docs/MODEL_BOUNDARY.md', 'docs/EVENT_CONTRACT.md',
                 'docs/execution_20260930/G2_initial_audit.json',
                 'docs/execution_20260930/G2_v2_parameter_closure.json',
                 'docs/G2_MODEL_DECISIONS.md', 'docs/SOURCE_REGISTER.md',
                 'artifacts/reclosure_v2/entry/manifest.json',
                 'artifacts/reclosure_v2/candidate_comparison.json',
                 'verification/evaluate_g2_candidates.py',
                 'docs/execution_20260930/G2_tests.txt'}
        paths.update(str(p.relative_to(WORKSPACE)).replace('\\', '/') for p in (WORKSPACE / 'tests').glob('*.py'))
        paths.update((ROOT / source['path']).relative_to(WORKSPACE).as_posix() for source in load_sources())
        paths.add(stages['gates']['G1']['evidence_path'])
        result['input_hashes'] = {p: hashlib.sha256((WORKSPACE / p).read_bytes()).hexdigest() for p in sorted(paths)}
        evidence_path = WORKSPACE / 'docs/execution_20260930/G2_review.json'
        evidence_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8', newline='\n')
        stages['gates']['G2'] = {'status': 'passed' if result['passed'] else 'blocked', 'evidence_path': 'docs/execution_20260930/G2_review.json',
                                 'evidence_sha256': hashlib.sha256(evidence_path.read_bytes()).hexdigest()}
        (WORKSPACE / 'docs/execution_20260930/stage_status.json').write_text(
            json.dumps(stages, ensure_ascii=False, indent=2) + '\n', encoding='utf-8', newline='\n')
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result['passed'] else 2


if __name__ == '__main__':
    sys.exit(main())
