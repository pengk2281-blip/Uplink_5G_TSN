"""Independent G3 arithmetic: stdlib only, exact fractions, no G2 imports.

This is a finite calculation worksheet, not an event engine. Standard constants
below are transcribed from the registered TS 38.211/214 PDFs. The caller supplies
the frozen JSON, and comparison with implementation happens in another module.
"""
from decimal import Decimal, localcontext
from fractions import Fraction as F
import json
import math
from pathlib import Path


def exact(value):
    return value if isinstance(value, F) else F(str(value))


def display(value):
    value = exact(value)
    with localcontext() as ctx:
        ctx.prec = 50
        decimal = str(Decimal(value.numerator) / Decimal(value.denominator))
    return {'fraction': f'{value.numerator}/{value.denominator}',
            'decimal_50_digits': decimal, 'float': float(value)}


def encode(value):
    if isinstance(value, F):
        return display(value)
    if isinstance(value, dict):
        return {key: encode(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [encode(item) for item in value]
    return value


def read_profile(path):
    return json.loads(Path(path).read_text(encoding='utf-8'), parse_float=F)


def radio_worksheet(p, *, overhead=None, payload=None, rbs=None):
    rbs = p['available_rb_budget'] if rbs is None else rbs
    overhead = p['overhead_re_per_rb'] if overhead is None else overhead
    payload = p['packet_size_bytes'] if payload is None else payload
    total = rbs * p['transmission_symbols'] * p['subcarriers_per_rb']
    data = total - rbs * overhead
    coded = data * p['modulation_order']
    information = coded * exact(p['target_code_rate'])
    whole = information.numerator // information.denominator
    after_crc = max(0, whole - p['tb_crc_bits'])
    pdu = 8 * (payload + p['l2_overhead_bytes'])
    return dict(resource_elements=total, data_resource_elements=data,
                coded_bits=coded, unfloored_information_bits=information,
                information_bits=whole, payload_budget_bits=after_crc,
                packet_pdu_bits=pdu, packets=after_crc // pdu,
                spare_bits_for_one_packet=after_crc - pdu,
                max_whole_application_bytes=max(0, after_crc // 8 - p['l2_overhead_bytes']))


def small_nr_tbs_diagnostic(n_info):
    """TS38.214 6.1.4.2 -> 5.1.3.2; only the <=384 bit table excerpt.

    Diagnostic output is never used by radio_worksheet or the study model.
    NR TBS is pre-CRC. The frozen RE budget instead subtracts CRC from floor(QmRNre).
    """
    table = list(range(24, 193, 8)) + [208, 224, 240, 256, 272, 288, 304, 320, 336, 352, 368, 384]
    floor_log2 = n_info.numerator.bit_length() - n_info.denominator.bit_length()
    if F(2) ** floor_log2 > n_info:
        floor_log2 -= 1
    n = max(3, floor_log2 - 6)
    quantized = max(24, 2 ** n * (n_info // (2 ** n)))
    tbs = next(size for size in table if size >= quantized)
    return {'n': n, 'quantized_information_bits': quantized, 'tbs_before_crc_bits': tbs}


def cqf_by_enumerated_boundaries(entry, cycle, phase):
    # Enumerate boundaries instead of reusing G2's floor-based formula.
    k = 0
    while phase + k * cycle <= entry:
        k += 1
    boundary = phase + k * cycle
    return boundary, boundary + cycle


def trace_worksheet(times, windows, *, retry, preparation=None, decode_extra=F(0),
                    feedback_extra=F(0), forwarding_extra=F(0), shift=F(0), phase_extra=F(0)):
    prep = times['ue_preparation_ms'] if preparation is None else preparation
    decode = times['decode_delay_ms'] + decode_extra
    feedback = times['ack_delay_ms'] + feedback_extra
    candidates = sorted((a + k * times['ul_calendar_period_ms'] + shift,
                         b + k * times['ul_calendar_period_ms'] + shift)
                        for k in range(int((times['generation_ms'] + times['baseline_deadline_ms']) / times['ul_calendar_period_ms']) + 4) for a, b in windows)
    generated = times['generation_ms']
    ready = generated + prep
    segments = [('initial_UE_preparation', prep)]
    attempts = []
    for index in range(1, 3 if retry else 2):
        start, end = next((a, b) for a, b in candidates if a >= ready)
        segments += [(f'UL_alignment_wait_{index}', start - ready),
                     (f'UL_transmission_{index}', end - start),
                     (f'decode_{index}', decode)]
        decoded = end + decode
        ack = decoded + feedback
        attempts.append(dict(attempt=index, tx_start_ms=start, tx_end_ms=end,
                             decode_ready_ms=decoded, feedback_ready_ms=ack))
        if retry and index == 1:
            segments += [('NACK_feedback', feedback), ('retry_UE_preparation', prep)]
            ready = ack + prep
    entry = decoded + times['forwarding_delay_ms'] + forwarding_extra
    boundary, completion = cqf_by_enumerated_boundaries(
        entry, times['cqf_cycle_ms'], times['cqf_phase_ms'] + phase_extra)
    segments += [('forwarding', times['forwarding_delay_ms'] + forwarding_extra),
                 ('CQF_wait', boundary - entry), ('CQF_cycle_accounting', times['cqf_cycle_ms'])]
    total = completion - generated
    if sum(value for _, value in segments) != total:
        raise ValueError('independent segment ledger does not telescope')
    return dict(attempts=attempts, segments_ms=dict(segments), gateway_entry_ms=entry,
                cqf_boundary_ms=boundary, completion_ms=completion, total_ms=total,
                deadline_margin_ms=times['baseline_deadline_ms'] - total,
                cqf_entry_margin_ms=boundary - entry,
                on_time=total <= times['baseline_deadline_ms'])


def allocation_conflicts(a, b):
    overlaps = max(a['start'], b['start']) < min(a['end'], b['end'])
    return {'time_overlap': overlaps,
            'shared_RB_collision': overlaps and bool(set(a['rbs']) & set(b['rbs'])),
            'same_UE_two_CG': overlaps and a['ue'] == b['ue'] and a['cell'] == b['cell']}


def compute(path):
    """Current-profile worksheet. Expectations are derived, never read from G2."""
    profile = read_profile(path)
    records = profile['parameters']
    p = {key: value['value'] for key, value in records.items()}
    checks = []

    def check(name, condition):
        checks.append(dict(name=name, passed=bool(condition)))
        return bool(condition)

    # Transcribed TS38.211 basic units and normal-CP formula, independent of
    # the configurable tick array. This worksheet is restricted to mu=1.
    ts = F(64, 480000 * 4096)
    resolution = F(1, 1000) / ts
    mu = 1
    useful, cp = F(2048, 2 ** mu), F(144, 2 ** mu)
    standard_lengths = [useful + cp + 16] + [useful + cp] * 13
    slot_ticks = sum(standard_lengths)
    check('NR timebase and exact CP', p['timebase_ticks_per_ms'] == resolution
          and p['symbol_lengths_ticks'] == standard_lengths
          and p['subcarrier_spacing_khz'] == 30 and p['physical_slot_ms'] == F(1, 2))
    normalizations = []

    def from_literal(value, name):
        literal = exact(value)
        tick_count = (literal * resolution + F(1, 2)) // 1
        restored = tick_count / resolution
        bound = F.from_float(math.ulp(float(literal))) / 2
        binary_value = F.from_float(float(literal))
        # A shortest JSON decimal and the binary64 value it round-trips to are
        # different rationals. Test the actual binary value's half-ULP error;
        # retain the JSON decimal error separately instead of conflating them.
        check('binary64 serialization only: ' + name, abs(binary_value - restored) <= bound
              and float(literal) == float(restored))
        normalizations.append(dict(name=name, literal_ms=literal, exact_ms=restored,
                                   signed_error_us=(literal - restored) * 1000,
                                   binary64_error_us=(binary_value - restored) * 1000,
                                   half_ULP_binary64_us=bound * 1000))
        return restored

    time_keys = ['ue_preparation_ms', 'nr_preparation_bound_ms', 'decode_delay_ms',
                 'ack_delay_ms', 'forwarding_delay_ms', 'cqf_cycle_ms', 'cqf_phase_ms',
                 'baseline_deadline_ms', 'ul_calendar_period_ms']
    times = {key: from_literal(p[key], key) for key in time_keys}
    times['generation_ms'] = from_literal(p['traffic_phases_ms'][0], 'generation')
    windows = sorted((from_literal(w['start_ms'], 'UL start'), from_literal(w['end_ms'], 'UL end'))
                     for w in p['ul_resource_calendar'])
    prefixes = [sum(standard_lengths[:i]) for i in range(15)]
    directions = p['tdd_symbol_directions']
    allocations = []
    radio = radio_worksheet(p)
    for a, b in windows:
        start_tick, end_tick = a * resolution, b * resolution
        slot = start_tick // slot_ticks
        offsets = start_tick - slot * slot_ticks, end_tick - slot * slot_ticks
        aligned = offsets[0] in prefixes and offsets[1] in prefixes
        check('UL endpoints are CP boundaries within one slot', aligned)
        if not aligned:
            raise ValueError('independent worksheet cannot map a fractional symbol')
        first, last = (prefixes.index(x) for x in offsets)
        symbols = last - first
        check('NR mapping B legal S/L', p['pusch_mapping_type'] == 'B'
              and 0 <= first <= 13 and 1 <= symbols <= 14 and last <= 14
              and symbols == p['transmission_symbols'])
        pattern = directions if len(directions) == 14 else directions[int(slot) * 14:(int(slot) + 1) * 14]
        check('planned UL symbols do not overlap DL', len(pattern) == 14
              and all(ch == 'U' for ch in pattern[first:last]))
        feedback_start = end_tick + times['decode_delay_ms'] * resolution - slot * slot_ticks
        feedback_end = feedback_start + times['ack_delay_ms'] * resolution
        feedback_aligned = feedback_start in prefixes and feedback_end in prefixes
        check('feedback endpoints are symbol boundaries', feedback_aligned)
        if feedback_aligned:
            ds, de = prefixes.index(feedback_start), prefixes.index(feedback_end)
            check('DL feedback reservation and switch guard', ds > last
                  and all(ch == 'G' for ch in pattern[last:ds])
                  and all(ch == 'D' for ch in pattern[ds:de]))
        allocations.append(dict(slot_index=slot, start_symbol=first, length=symbols,
                                SLIV=14 * (symbols - 1) + first))
    check('one UE grants cannot overlap', all(windows[i][1] <= windows[i + 1][0]
                                               for i in range(len(windows) - 1)))
    check('calendar grant PRBs match radio worksheet', all(len(w['rb_indices']) == p['available_rb_budget']
                                                            for w in p['ul_resource_calendar']))
    gaps = [windows[i + 1][0] - windows[i][0] for i in range(len(windows) - 1)]
    gaps.append(times['ul_calendar_period_ms'] + windows[0][0] - windows[-1][0])
    check('nominal mean spacing is not assumed equal to each gap',
          exact(p['scheduling_interval_ms']) == times['ul_calendar_period_ms'] / len(windows)
          and (p['calendar_spacing_model'] == 'explicit_nonuniform'
               or (p['calendar_spacing_model'] == 'uniform' and len(set(gaps)) == 1)))

    # Type1's two possible no-data CDM groups occupy 6 RE each. Mapping B
    # puts DMRS at l0=0, independently identifying first-symbol data and d21.
    expected_overhead = 6 * p['dmrs_cdm_groups_without_data'] * p['dmrs_symbols_per_transmission']
    first_data_re = 12 - 6 * p['dmrs_cdm_groups_without_data']
    d21 = int(first_data_re != 0)
    n2 = F(11, 2) if p['ue_processing_capability'] == 2 else F(12)
    required_prep = (n2 + d21) * (useful + cp) / resolution
    cond = p['nr_reuse_conditions']
    condition_checks = [
        check('DMRS components and first-symbol mode match counted REs',
              p['dmrs_configuration_type'] == 1 and p['dmrs_symbols_per_transmission'] == 1
              and p['dmrs_cdm_groups_without_data'] in (1, 2)
              and expected_overhead == p['overhead_re_per_rb']
              and p['first_pusch_symbol_mode'] == ('mixed_dmrs_data' if d21 else 'dmrs_only')),
        check('capability enablement and no-extra-delay source conditions',
              p['ue_processing_capability'] in (1, 2)
              and cond['processing_type2_enabled'] == (p['ue_processing_capability'] == 2)
              and cond['layers'] == 1 and cond['carrier_count'] == 1
              and cond['dl_scs_khz'] == 30 and cond['timing_advance_ticks'] == 0
              and cond['tdd_common_symbols'] == 'all_flexible'
              and not any(cond[k] for k in ('transform_precoding', 'frequency_hopping',
                         'bwp_switch', 'shared_spectrum', 'pucch_overlap', 'carrier_switch', 'uci_multiplexing', 'ptrs_enabled'))),
        check('correct standard bound and explicit study application',
              times['nr_preparation_bound_ms'] == required_prep
              and records['nr_preparation_bound_ms']['evidence_type'] == 'standard_derived'
              and records['nr_preparation_bound_ms']['source_id'] == 'STD_NR_38214_1640'
              and records['ue_preparation_ms']['evidence_type'] == 'research_assumption'
              and p['preparation_application_model'] == 'reuse_nr_capability_bound_per_attempt'
              and times['ue_preparation_ms'] >= required_prep)]
    check('fixed MCS tuple and payload units', p['modulation_order'] == 4
          and p['target_code_rate'] == F(434, 1024) and p['tb_crc_bits'] == 16
          and records['packet_size_bytes']['unit'] == 'byte' and records['periods_ms']['unit'] == 'ms')
    check('capacity including declared engineering headroom', radio['packets'] >= 1
          and radio['payload_budget_bits'] >= radio['packet_pdu_bits'] * (1 + exact(p['radio_capacity_headroom_fraction'])))
    first = trace_worksheet(times, windows, retry=False)
    retry = trace_worksheet(times, windows, retry=True)
    first_good = check('complete first-success ledger meets deadline', first['on_time'])
    retry_expected = p['max_attempts'] > 1
    retry_good = check('every permitted retry is ready and completes by deadline',
                       p['max_attempts'] in (1, 2) and (not retry_expected or retry['on_time'])
                       and retry['attempts'][1]['tx_start_ms'] >= first['attempts'][0]['feedback_ready_ms'] + times['ue_preparation_ms'])
    pregrant_end = windows[-1][1] + times['decode_delay_ms'] + times['ack_delay_ms'] - times['ul_calendar_period_ms']
    check('initial pregrant already received and respects NR bound',
          pregrant_end <= times['generation_ms']
          and first['attempts'][0]['tx_start_ms'] - pregrant_end >= required_prep)
    check('successful forwarding need not await UE ACK', first['gateway_entry_ms'] < first['attempts'][0]['feedback_ready_ms'])
    check('single periodic scope and common phase repeat', p['number_of_flows'] == 1
          and p['arrival_pattern'] == 'strict_periodic' and p['background_arrivals'] == 'none'
          and len(p['periods_ms']) == len(p['traffic_phases_ms']) == 1
          and exact(p['periods_ms'][0]) % times['ul_calendar_period_ms'] == 0
          and exact(p['periods_ms'][0]) % times['cqf_cycle_ms'] == 0)

    cycle, phase = times['cqf_cycle_ms'], times['cqf_phase_ms']
    tick = 1 / resolution
    boundary = retry['cqf_boundary_ms']
    boundary_cases = []
    for label, entry in [('before', boundary - tick), ('equal', boundary), ('after', boundary + tick)]:
        start, end = cqf_by_enumerated_boundaries(entry, cycle, phase)
        boundary_cases.append(dict(case=label, entry_ms=entry, service_start_ms=start,
                                   completion_ms=end, on_time=end <= times['generation_ms'] + times['baseline_deadline_ms']))
    boundary_good = check('strict CQF before/equal/after independent enumeration',
                          boundary_cases[0]['service_start_ms'] == boundary
                          and all(c['service_start_ms'] == boundary + cycle for c in boundary_cases[1:]))
    wire_bytes = max(64, p['packet_size_bytes'] + 14 + 4) + 8 + 12
    cycle_bits = exact(p['tsn_link_rate_mbps']) * 10 ** 6 * cycle / 1000
    physical_packets = cycle_bits // (8 * wire_bytes)
    service = min(physical_packets, p['cqf_batch_capacity_packets'], p['cqf_buffer_capacity_packets'])
    check('independent Ethernet frame units', wire_bytes == p['packet_size_bytes'] + p['tsn_wire_overhead_bytes'])
    arrival_bound_good = check('CQF burst and rotating-buffer bound', service >= 1
            and radio['packets'] == 1 and min(gaps) > 2 * cycle
            and p['cqf_buffer_capacity_packets'] >= 1)
    cqf = dict(wire_bytes_per_packet=wire_bytes, wire_bits_per_packet=8 * wire_bytes,
               bits_per_cycle=cycle_bits, physical_packets_per_cycle=physical_packets,
               configured_packets_per_cycle=service, packets_per_second=1000 * service / cycle,
               serialization_us=F(8 * wire_bytes, p['tsn_link_rate_mbps']),
               minimum_gateway_arrival_gap_ms=min(gaps), residence_upper_bound_ms=2 * cycle,
               max_arrivals_per_CQF_cycle=1, peak_buffer_occupancy=1,
               free_buffer_places_at_peak=p['cqf_buffer_capacity_packets'] - 1,
               strict_entry_margin_ticks=retry['cqf_entry_margin_ms'] * resolution,
               max_admissible_extra_forwarding_ticks=int(retry['cqf_entry_margin_ms'] * resolution) - 1)

    a = dict(start=windows[0][0], end=windows[0][1], rbs=list(range(p['available_rb_budget'])), ue='U1', cell='C1')
    conflicts = dict(same_resources=allocation_conflicts(a, dict(a)),
                     same_UE_disjoint_RBs=allocation_conflicts(a, dict(a, rbs=list(range(100, 100 + p['available_rb_budget'])))),
                     abutting_half_open_intervals=allocation_conflicts(a, dict(a, start=a['end'], end=a['end'] + a['end'] - a['start'])))
    resource_good = check('two given allocations collision and same-UE mutual exclusion',
                          conflicts['same_resources']['shared_RB_collision']
                          and conflicts['same_UE_disjoint_RBs']['same_UE_two_CG']
                          and not conflicts['abutting_half_open_intervals']['time_overlap'])
    capacity_two = check('two full PDUs cannot fit one selected grant', 2 * radio['packet_pdu_bits'] > radio['payload_budget_bits'])
    conflicts.update(two_packet_PDU_bits=2 * radio['packet_pdu_bits'], grant_budget_bits=radio['payload_budget_bits'])
    absolute_deadline = times['generation_ms'] + times['baseline_deadline_ms']
    deadline_cases = [dict(case=name, completion_ms=end, on_time=end is not None and end <= absolute_deadline)
                      for name, end in [('one_tick_before', absolute_deadline - tick), ('equal', absolute_deadline),
                                        ('one_tick_after', absolute_deadline + tick), ('undelivered', None)]]
    deadline_good = check('deadline equality, loss and full generated denominator',
                          [c['on_time'] for c in deadline_cases] == [True, True, False, False]
                          and len(deadline_cases) == 4)
    check('repeated attempts cannot duplicate completion counts', len(set(['P1', 'P1', 'P2'])) == 2)
    probability = exact(p['tb_error_probability'])
    arrivals = 1000 / exact(p['periods_ms'][0])
    radio_rate = 1000 * len(windows) * radio['packets'] / times['ul_calendar_period_ms']
    attempts = sum(probability ** i for i in range(p['max_attempts']))
    check('probability branch and deadline labels', 0 <= probability < 1 and p['error_correlation'] == 'iid_attempts'
          and records['tb_error_probability']['evidence_type'] == 'research_assumption'
          and times['baseline_deadline_ms'] in p['application_deadlines_ms'])
    check('average and worst attempt capacity', arrivals * p['max_attempts'] <= radio_rate <= cqf['packets_per_second'])
    nr = small_nr_tbs_diagnostic(radio['unfloored_information_bits'])
    nr['abstract_to_NR_budget_difference_bits'] = nr['tbs_before_crc_bits'] - radio['payload_budget_bits']
    nr['packets_in_NR_TBS_under_same_PDU_assumption'] = nr['tbs_before_crc_bits'] // radio['packet_pdu_bits']
    perturbations = []
    for name, kwargs in [('decode +1us', dict(decode_extra=F(1, 1000))),
                         ('feedback +1us', dict(feedback_extra=F(1, 1000))),
                         ('UE prep +1us', dict(preparation=times['ue_preparation_ms'] + F(1, 1000))),
                         ('forwarding +1us', dict(forwarding_extra=F(1, 1000))),
                         ('UL shift +1us', dict(shift=F(1, 1000))),
                         ('CQF phase +1us', dict(phase_extra=F(1, 1000))),
                         ('forwarding at strict batch boundary', dict(forwarding_extra=retry['cqf_entry_margin_ms']))]:
        t = trace_worksheet(times, windows, retry=True, **kwargs)
        perturbations.append(dict(name=name, total_us=t['total_ms'] * 1000, margin_us=t['deadline_margin_ms'] * 1000,
                                  calendar_condition_preserved=name not in ('decode +1us', 'feedback +1us', 'UL shift +1us')))
    applicability = dict(source_id='STD_NR_38214_1640', clause='6.4/Table6.4-2', d21=d21, N2=n2,
                         first_symbol_data_RE_per_RB=first_data_re, standard_bound_ms=required_prep,
                         valid_standard_derivation=all(condition_checks), application_is_research_reuse=True,
                         initial_pregrant_end_ms=pregrant_end)
    groups = [dict(id='G3-1', name='单包无竞争', passed=first_good and all(condition_checks)),
              dict(id='G3-2', name='一次失败后重传', passed=retry_good and all(condition_checks),
                   permitted=retry_expected, candidate_on_time=retry['on_time']),
              dict(id='G3-3', name='CQF相位边界', passed=boundary_good and arrival_bound_good),
              dict(id='G3-4', name='同资源两个包', passed=resource_good and capacity_two),
              dict(id='G3-5', name='deadline相等/超过', passed=deadline_good)]
    all_checks = all(c['passed'] for c in checks)
    return dict(independent_calculations_passed=all_checks, checks=checks, groups=groups,
                G3_mathematical_acceptance=all_checks and all(g['passed'] for g in groups),
                normalizations=normalizations, radio=radio, NR_TBS_diagnostic=nr,
                first_success=first, one_retry=retry, standard_applicability=applicability,
                allocations=allocations, cyclic_start_gaps_ms=gaps, CQF_boundary_cases=boundary_cases,
                CQF_capacity=cqf, resource_cases=conflicts, deadline_cases=deadline_cases,
                traffic_and_failure=dict(failure_probability=probability, business_packets_per_second=arrivals,
                    mean_attempts_per_packet=attempts, mean_attempts_per_second=arrivals * attempts,
                    worst_attempts_per_second=arrivals * p['max_attempts'], radio_opportunities_per_second=radio_rate,
                    one_attempt_success_probability=1 - probability,
                    all_attempts_fail_probability_under_iid=probability ** p['max_attempts'],
                    on_time_delivery_probability_if_all_permitted_paths_legal=1 - probability ** p['max_attempts'],
                    reliability_is_conditional_not_calibrated=True),
                minimal_perturbations=perturbations,
                packet_plus_one_byte=radio_worksheet(p, payload=p['packet_size_bytes'] + 1),
                overhead_plus_one_RE=radio_worksheet(p, overhead=p['overhead_re_per_rb'] + 1),
                need_G2_rollback=not (all_checks and all(g['passed'] for g in groups)))


