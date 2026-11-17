"""One-way adapter from the frozen profile to immutable integer model inputs."""
from dataclasses import dataclass, replace
from fractions import Fraction
import hashlib
import json
from pathlib import Path
from ..g2_models import radio_capacity
from ..parameters import validate_study
from .resources import Opportunity
from .timebase import integer_tick, ms_to_ticks, symbol_boundaries

WORKSPACE = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class ModelConfig:
    profile_sha256: str
    ticks_per_ms: int
    symbol_lengths: tuple
    calendar_period_ticks: int
    windows: tuple
    preparation_ticks: int
    decode_ticks: int
    feedback_ticks: int
    forwarding_ticks: int
    max_attempts: int
    tb_failure_probability: Fraction
    deadline_ticks: int
    traffic_period_ticks: int
    payload_bytes: int
    radio_overhead_bytes: int
    wire_overhead_bytes: int
    cqf_cycle_ticks: int
    cqf_phase_ticks: int
    cqf_buffer_packets: int
    cqf_gate_packets: int
    cqf_cycle_bits: int
    normalizations: tuple

    def __post_init__(self):
        for name in ('ticks_per_ms', 'calendar_period_ticks', 'preparation_ticks',
                     'decode_ticks', 'feedback_ticks', 'forwarding_ticks',
                     'deadline_ticks', 'traffic_period_ticks', 'cqf_cycle_ticks',
                     'cqf_phase_ticks', 'cqf_cycle_bits'):
            integer_tick(getattr(self, name))
        if min(self.ticks_per_ms, self.calendar_period_ticks, self.deadline_ticks,
               self.traffic_period_ticks, self.cqf_cycle_ticks) <= 0:
            raise ValueError('positive clock periods/deadline required')
        if not 0 <= self.cqf_phase_ticks < self.cqf_cycle_ticks:
            raise ValueError('CQF phase must be inside its cycle')
        if type(self.max_attempts) is not int or not 1 <= self.max_attempts <= 2:
            raise ValueError('first kernel supports one or two attempts')
        if self.cqf_buffer_packets != 1 or self.cqf_gate_packets != 1:
            raise ValueError('first kernel requires one-packet rotating buffers/gate')
        if not 0 <= self.tb_failure_probability <= 1:
            raise ValueError('invalid link probability')

    def pdu_bits(self, payload_bytes):
        return (payload_bytes + self.radio_overhead_bytes) * 8

    def wire_bits(self, payload_bytes):
        return (payload_bytes + self.wire_overhead_bytes) * 8

    def opportunities(self, last_start_tick):
        for cycle in range(last_start_tick // self.calendar_period_ticks + 1):
            offset = cycle * self.calendar_period_ticks
            for window in self.windows:
                if offset + window.start_tick <= last_start_tick:
                    yield replace(window, opportunity_id=f'{cycle}:{window.opportunity_id}',
                                  start_tick=offset + window.start_tick, end_tick=offset + window.end_tick)

    def cqf_boundary(self, entry_tick):
        return self.cqf_phase_ticks + ((entry_tick - self.cqf_phase_ticks) // self.cqf_cycle_ticks + 1) * self.cqf_cycle_ticks

    def optimistic_delivery(self, tx_end_tick):
        return self.cqf_boundary(tx_end_tick + self.decode_ticks + self.forwarding_ticks) + self.cqf_cycle_ticks


def load_model_config(path=None, *, require_verified_gates=True):
    path = WORKSPACE / 'configs/study_profile.json' if path is None else Path(path)
    raw = path.read_bytes()
    study = json.loads(raw.decode('utf-8'))
    result = validate_study(study)
    if not result['valid'] or not result['parameter_fields_complete']:
        raise ValueError('profile is not complete/valid: ' + repr(result['errors']))
    if require_verified_gates:
        from ..check_migration import assess_readiness
        ready = assess_readiness()
        if ready['errors'] or not all(ready['verified_gates'][g] for g in ('G1', 'G2', 'G3')):
            raise ValueError('current G1/G2/G3 receipts required')
        if raw != (WORKSPACE / 'configs/study_profile.json').read_bytes():
            raise ValueError('alternate profile has no current G2/G3 certificate')
    p = {key: record['value'] for key, record in study['parameters'].items()}
    if p['cqf_hops'] != 1 or p['background_arrivals'] != 'none' or p['error_correlation'] != 'iid_attempts':
        raise ValueError('only frozen single-hop/no-background/iid scope implemented')
    if p['number_of_flows'] != 1 or p['arrival_pattern'] != 'strict_periodic':
        raise ValueError('only single periodic baseline profile implemented; finite counterexamples use explicit traces')
    if p['cqf_buffer_capacity_packets'] != 1 or p['cqf_batch_capacity_packets'] != 1:
        raise ValueError('first kernel implements frozen one-packet rotating buffers/gate')
    if p['timestamp_error_ms'] or p['observation_delay_ms'] or p['observation_error_model'] != 'none':
        raise ValueError('first kernel requires perfect observation scope')
    resolution = p['timebase_ticks_per_ms']
    normalized = []
    def tick(key, value=None):
        value = p[key] if value is None else value
        output = ms_to_ticks(value, resolution)
        normalized.append((key, str(value), output))
        return output
    period = tick('ul_calendar_period_ms')
    boundaries = symbol_boundaries(p['symbol_lengths_ticks'])
    starts = {offset + t for offset in range(0, period, boundaries[-1]) for t in boundaries}
    windows = []
    for i, item in enumerate(p['ul_resource_calendar']):
        start, end = tick(f'window{i}.start', item['start_ms']), tick(f'window{i}.end', item['end_ms'])
        if start not in starts or end not in starts:
            raise ValueError('UL window must follow exact symbol boundaries')
        capacity = radio_capacity(rbs=len(item['rb_indices']), symbols=item['symbols'],
            subcarriers_per_rb=p['subcarriers_per_rb'], modulation_order=p['modulation_order'],
            target_code_rate=p['target_code_rate'], overhead_re_per_rb=p['overhead_re_per_rb'],
            tb_crc_bits=p['tb_crc_bits'], l2_overhead_bytes=p['l2_overhead_bytes'], packet_size_bytes=p['packet_size_bytes'])
        windows.append(Opportunity(str(i), start, end, tuple(item['rb_indices']), item['symbols'], capacity.payload_budget_bits))
    cycle = tick('cqf_cycle_ms')
    bits = Fraction(str(p['tsn_link_rate_mbps'])) * 1000 * Fraction(cycle, resolution)
    config = ModelConfig(hashlib.sha256(raw).hexdigest(), resolution, tuple(p['symbol_lengths_ticks']),
        period, tuple(sorted(windows, key=lambda w: (w.start_tick, w.opportunity_id))),
        tick('ue_preparation_ms'), tick('decode_delay_ms'), tick('ack_delay_ms'), tick('forwarding_delay_ms'),
        p['max_attempts'], Fraction(str(p['tb_error_probability'])), tick('baseline_deadline_ms'),
        tick('periods_ms[0]', p['periods_ms'][0]), p['packet_size_bytes'], p['l2_overhead_bytes'], p['tsn_wire_overhead_bytes'],
        cycle, tick('cqf_phase_ms'), p['cqf_buffer_capacity_packets'], p['cqf_batch_capacity_packets'],
        bits.numerator // bits.denominator, ())
    return replace(config, normalizations=tuple(normalized))
