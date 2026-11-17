"""Bounded K-J1 technical fixtures only; no traffic, policy comparison or learning.

This is a small technical adapter, not the future K-J1 business runtime.
Capability values in positive fixtures are explicit test inputs, not adopted UE
capabilities. Unsupported MAC branches stop rather than manufacture a report.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import time
import tracemalloc

from r20_6g_tsn.model.resources import Opportunity, ResourceBook
from r20_6g_tsn.model.timebase import symbol_boundaries
from r20_6g_tsn.research.jf_r20_channel_aware_profile_compatibility_v1 import calculate_tbs
from r20_6g_tsn.research.jf_r20_vq_stagea_message_kernel_v1_5_1 import MessageSpec, schedule_cqf, MessageState
from r20_6g_tsn.research.jf_r20_causal_cqf_projection_v1 import CausalCqfSnapshot
from r20_6g_tsn.research.jf_r20_causal_cqf_projection_v2 import EventBucketCqfService

ROOT = Path(__file__).resolve().parents[2]
PARENT = ROOT / 'r20_6g_tsn/artifacts/standard_nr_joint_calendar_small_bsr_readonly_v1_20261027/review.json'
PARENT_SHA = '012d8bff3fc062ae1bcf5ea073b5e3f9fa8baef474969ae7f3cffd71be121cea'
PROTOCOL = ROOT / 'r20_6g_tsn/configs/standard_nr_kj1_e1_probe_design_v1.json'
OUTPUT = ROOT / 'r20_6g_tsn/artifacts/standard_nr_kj1_minimal_preflight_v1_20261028/results.json'
MS, SLOT, PREP, DECODE, FORWARD, CYCLE = 30720, 15360, 7124, 1096, 1536, 3840
EDGES = symbol_boundaries((1112,) + (1096,) * 13)
SS = {'first': 0, 'middle': 8, 'late': 12}
CQF_ADAPTER = {'tsn_adapter': {'cycle_ticks': CYCLE, 'per_switch_frame_count_cap': 3,
                            'cycle_bit_budget': 12500, 'hop_count_classes': [1]}}


class NotQualified(ValueError):
    pass


def require(value, message):
    if not value:
        raise NotQualified(message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def span(epoch, slot, start, length=2):
    return epoch * MS + slot * SLOT + EDGES[start], epoch * MS + slot * SLOT + EDGES[start + length]


def expect_reject(function, reason):
    try:
        function()
    except NotQualified as error:
        assert reason in str(error), (reason, str(error))
        return str(error)
    raise AssertionError('negative control was unexpectedly accepted: ' + reason)


@dataclass(frozen=True)
class FixtureCapability:
    three_occasions: bool | None = None
    different_tb_per_slot: int | None = None


@dataclass(frozen=True)
class Grant:
    grant_id: str
    ue: int
    epoch: int
    slot: int
    symbol: int
    rb: int
    width: int
    pid: int
    ndi: int
    dci_epoch: int
    occasion: str
    k2: int

    @property
    def interval(self):
        return span(self.epoch, self.slot, self.symbol)

    @property
    def control(self):
        return span(self.dci_epoch, 0, SS[self.occasion])

    @property
    def tbs(self):
        return calculate_tbs(18 * self.width, 2, 602)[0] // 8


class TechnicalLedger:
    """Actual resource/CCE/timing guards for the fixed single-pool subdomain."""
    def __init__(self, parent, capability):
        self.parent, self.capability = parent, capability
        self.book, self.grants, self.controls = ResourceBook(), [], Counter()
        self.late_shapes = {(x['slot'], x['start_symbol'], x['start_PRB'], x['PRBs'])
                            for x in parent['late_full_TBs']}

    def admit(self, grant):
        require(self.capability.three_occasions is True, 'monitoring_capability_unknown_or_unsupported')
        require(self.capability.different_tb_per_slot in (1, 2, 4, 7), 'different_TB_capability_unknown')
        require(0 <= grant.ue < 10000 and 0 <= grant.pid < 16, 'identity_or_HARQ_range')
        require(grant.occasion in SS, 'unknown_occasion')
        require(not (grant.dci_epoch % 20 == 0 and grant.occasion == 'middle'), 'SSB_removes_middle')
        key = grant.dci_epoch, grant.occasion
        require(self.controls[key] < 8, 'CCE_exhausted')
        shape = grant.slot, grant.symbol, grant.rb, grant.width
        early = (grant.slot, grant.symbol) == (0, 3) and (
            (grant.width == 12 and grant.rb == 36) or
            (grant.width == 2 and grant.rb in range(36, 48, 2)))
        require(early or shape in self.late_shapes, 'not_in_fixed_KJ1_directory')
        require(grant.k2 in (0, 1, 2), 'unregistered_K2')
        require(2 * grant.epoch + grant.slot - 2 * grant.dci_epoch == grant.k2, 'TDRA_K2_mismatch')
        a, b = grant.interval
        _, control_end = grant.control
        require(a - control_end >= PREP, 'N2_not_ready')
        same = [old for old in self.grants if old.ue == grant.ue]
        for old in same:
            if old.control[1] < control_end:
                require(a >= old.interval[1], 'single_pool_out_of_order')
            if old.pid == grant.pid:
                require(grant.control[0] >= old.interval[1], 'HARQ_PID_preissued_before_previous_end')
        count = sum(old.epoch == grant.epoch and old.slot == grant.slot for old in same)
        require(count < self.capability.different_tb_per_slot, 'different_TB_capability_exceeded')
        opportunity = Opportunity(grant.grant_id, a, b, tuple(range(grant.rb, grant.rb + grant.width)), 2, grant.tbs * 8)
        reason = self.book.admit(opportunity, grant.grant_id, str(grant.ue), grant.tbs * 8)
        require(reason is None, reason or '')
        self.grants.append(grant)
        self.controls[key] += 1
        return grant


class UeMacFixture:
    """Typed PDU state only: a full NR byte codec/RLC segmenter is not supplied."""
    def __init__(self, generation=None):
        self.generation = generation
        self.queue_bytes = 20 if generation is not None else 0
        self.bsr_pending = generation is not None
        self.sr_pending = self.bsr_pending
        self.buffers = {}

    def new_transmission(self, pid, ndi, tbs, start):
        if pid in self.buffers:
            require(ndi != self.buffers[pid]['ndi'], 'new_transmission_requires_new_NDI')
        if self.queue_bytes == 0:
            self.buffers.pop(pid, None)
            return None  # Explicit skip fixture: reservation remains in ledger.
        require(start >= self.generation + PREP, 'application_generation_not_ready')
        if tbs == 5:
            require(self.bsr_pending, 'small_PDU_without_pending_BSR_requires_RLC_qualification')
            body = ('ShortBSR', 1, 'quantized_buffer_range', 'padding_budget3_includes_header')
            payload = False
        elif tbs == 32:
            body = ('complete20B', 'actual_headers6B', 'optional_BSR2B')
            payload = True
            self.queue_bytes = 0
        else:
            raise NotQualified('unqualified_TBS')
        pdu = {'ndi': ndi, 'tbs': tbs, 'body': body, 'business_complete_PDU': payload}
        self.buffers[pid] = pdu
        self.bsr_pending = self.sr_pending = False
        return pdu

    def retransmission(self, pid, ndi, tbs):
        require(pid in self.buffers, 'empty_HARQ_buffer')
        pdu = self.buffers[pid]
        require(ndi == pdu['ndi'] and tbs == pdu['tbs'], 'HARQ_TBS_or_NDI_changed')
        return pdu


class PublicReleases:
    def __init__(self):
        self.events = []

    def receive(self, ue, pid, kind, crc_ok, end):
        fields = ('quantized_LCG_range',) if crc_ok and kind == 'small' else ()
        self.events.append((end + DECODE, ue, pid, 'CRC_OK' if crc_ok else 'CRC_FAIL_OR_DTX', fields))

    def before_decision(self, tick):
        # Strictly positive compute time; equal-tick results are unavailable.
        return tuple(x for x in self.events if x[0] < tick)


def suppress_sr_only_overlap(grant, sr_start, sr_end, *, same_priority=True, no_other_uci=True):
    require(same_priority and no_other_uci, 'other_UCI_or_priority_needs_separate_qualification')
    a, b = grant.interval
    require(min(a, sr_start) - grant.control[1] >= PREP, 'overlap_timeline_not_ready')
    overlap = max(a, sr_start) < min(b, sr_end)
    return {'SR_PHY_suppressed': overlap, 'SR_UCI_bits_in_PUSCH': 0,
            'MAC_pending_cancelled_by_PHY_suppression': False, 'SR_union_still_charged': 417}


class BoundedCqfFixture:
    """Finite EDF admission around the existing exact event-bucket primitive."""
    def __init__(self):
        self.core = EventBucketCqfService(CQF_ADAPTER, 0)

    def add(self, spec, gateway):
        require(spec.payload_bytes == 20, 'fixed_payload_changed')
        self.core.add(spec, gateway)
        if len(self.core.pending) > 48:
            snapshot = self.core.snapshot()
            victim = max(snapshot.frames, key=lambda x: (x.deadline_tick, x.generation_tick, x.message_id))
            kept = tuple(x for x in snapshot.frames if x.message_id != victim.message_id)
            new = EventBucketCqfService(CQF_ADAPTER, 0, CausalCqfSnapshot(snapshot.last_processed_boundary, kept))
            new.records, new.deliveries, new.dropped = self.core.records, self.core.deliveries, self.core.dropped
            new.dropped[victim.message_id] = (gateway, 'finite_EDF_buffer_overflow')
            self.core = new


def spec(name, generation=0, deadline=MS, class_id='E2'):
    return MessageSpec(name, class_id, 'event' if class_id == 'E2' else 'periodic', generation, deadline, 20, 1)


def fixtures(parent, guard):
    rows = []
    def check(name, function):
        guard()
        started = time.perf_counter()
        detail = function()
        rows.append({'case': name, 'passed': True, 'seconds': time.perf_counter() - started, 'detail': detail})

    def resource_partition():
        sr = {(x['slot'], s, r) for x in parent['SR']['ranges'] for s in x['symbols']
              for r in range(x['PRB_inclusive'][0], x['PRB_inclusive'][1] + 1)}
        early = {(0, s, r) for s in (3, 4) for r in range(36, 48)}
        full = [{(1, s, r) for s in range(t['start_symbol'], t['start_symbol'] + 2)
                 for r in range(t['start_PRB'], t['start_PRB'] + 12)} for t in parent['late_full_TBs']]
        assert sum(map(len, full)) == len(set.union(*full)) == 312
        assert not sr & (early | set.union(*full))
        assert len(sr) == 417 and len(early) == 24 and 417 + 24 + 312 + 15 == 768
        mapping = {(i % 2, (i // 2) // 12, (i // 2) % 12) for i in range(10000)}
        assert len(mapping) == 10000
        return {'SR': 417, 'early': 24, 'late': 312, 'fragmentation': 15, 'unique_UEs': 10000}
    check('fixed_directory_and_10000_identities', resource_partition)

    def whole_tb_and_conflict():
        assert calculate_tbs(36, 2, 602)[0] == 40
        assert calculate_tbs(216, 2, 602)[0] == 256
        b = ResourceBook()
        op = Opportunity('whole', 100, 200, tuple(range(12)), 2, 256)
        assert b.admit(op, 'a', 'ue0', 256) is None
        assert b.admit(op, 'b', 'ue1', 256) == 'shared_RB_overlap'
        apart = Opportunity('apart', 100, 200, tuple(range(12, 24)), 2, 256)
        assert b.admit(apart, 'c', 'ue0', 256) == 'same_UE_overlap'
        assert b.admit(apart, 'c', 'ue1', 264) == 'radio_capacity_insufficient'
        return {'small_TBS_bits': 40, 'full_TBS_bits': 256, 'real_ResourceBook_negative_controls': 3}
    check('exact_TBS_and_shared_resource_guards', whole_tb_and_conflict)

    def controls():
        cap = FixtureCapability(True, 1)
        ledger = TechnicalLedger(parent, cap)
        grants = [Grant(f'p{i}', 4000 + 2*i, 2, 0, 3, 36 + 2*i, 2, 0, 0, 1, 'late', 2) for i in range(6)]
        for g in grants: ledger.admit(g)
        assert ledger.controls[1, 'late'] == 6
        require(sum(x.width * 2 for x in ledger.grants) == 24, 'wrong_early_charge')
        for i in range(2):
            ledger.admit(Grant(f'd{i}', 5000+i, 1, 1, 7+2*i, 36, 12, 1, 0, 1, 'late', 1))
        expect_reject(lambda: ledger.admit(Grant('ninth', 6000, 2, 0, 3, 36, 2, 1, 0, 1, 'late', 2)), 'CCE_exhausted')
        expect_reject(lambda: TechnicalLedger(parent, cap).admit(Grant('ssb', 4000, 20, 1, 3, 36, 12, 0, 0, 20, 'middle', 1)), 'SSB_removes_middle')
        expect_reject(lambda: TechnicalLedger(parent, cap).admit(Grant('early', 4000, 1, 0, 3, 36, 2, 0, 0, 1, 'first', 0)), 'N2_not_ready')
        return {'six_probes_plus_two_current_grants_share_eight_DCI': True, 'SSB_mid_removed': True}
    check('CCE_empty_grants_and_SSB', controls)

    def capabilities_and_order():
        first = Grant('first', 4000, 1, 1, 4, 0, 12, 0, 0, 1, 'first', 1)
        second = Grant('second', 4000, 1, 1, 6, 0, 12, 1, 0, 1, 'middle', 1)
        expect_reject(lambda: TechnicalLedger(parent, FixtureCapability()).admit(first), 'monitoring_capability_unknown')
        expect_reject(lambda: TechnicalLedger(parent, FixtureCapability(True, None)).admit(first), 'different_TB_capability_unknown')
        one = TechnicalLedger(parent, FixtureCapability(True, 1)); one.admit(first)
        expect_reject(lambda: one.admit(second), 'different_TB_capability_exceeded')
        two = TechnicalLedger(parent, FixtureCapability(True, 2)); two.admit(first); two.admit(second)
        same_pid = Grant('samepid', 4000, 1, 1, 6, 0, 12, 0, 1, 1, 'middle', 1)
        expect_reject(lambda: two.admit(same_pid), 'HARQ_PID_preissued_before_previous_end')
        backward = TechnicalLedger(parent, FixtureCapability(True, 2))
        backward.admit(Grant('future', 4000, 1, 1, 6, 0, 12, 0, 0, 1, 'first', 1))
        expect_reject(lambda: backward.admit(Grant('back', 4000, 1, 1, 4, 12, 12, 1, 0, 1, 'middle', 1)), 'single_pool_out_of_order')
        return {'mu1_same_slot_two_PUSCH_allowed_with_explicit_fixture_capability': True, 'adopted_scientific_capabilities': None}
    check('UE_capability_and_single_pool_order', capabilities_and_order)

    def sr_overlap():
        g = Grant('overlap', 5, 1, 0, 3, 36, 2, 0, 0, 0, 'late', 2)
        result = suppress_sr_only_overlap(g, *span(1, 0, 3, 1))
        assert result['SR_PHY_suppressed'] and not result['MAC_pending_cancelled_by_PHY_suppression']
        assert result['SR_UCI_bits_in_PUSCH'] == 0 and result['SR_union_still_charged'] == 417
        expect_reject(lambda: suppress_sr_only_overlap(g, *span(1, 0, 3, 1), no_other_uci=False), 'other_UCI')
        return result
    check('positive_SR_only_overlap_without_free_reclaim', sr_overlap)

    def mac_and_harq():
        ue = UeMacFixture(0); release = PublicReleases()
        expect_reject(lambda: ue.new_transmission(0, 0, 32, EDGES[3]), 'application_generation_not_ready')
        report = ue.new_transmission(0, 0, 5, MS+EDGES[3])
        assert report['business_complete_PDU'] is False and not ue.bsr_pending and not ue.sr_pending
        release.receive(4, 0, 'small', False, MS+EDGES[5])
        assert release.before_decision(MS+EDGES[8])[0][3] == 'CRC_FAIL_OR_DTX'
        assert release.before_decision(MS+EDGES[8])[0][4] == ()
        expect_reject(lambda: ue.new_transmission(1, 0, 5, MS+EDGES[3]), 'small_PDU_without_pending_BSR')
        expect_reject(lambda: ue.retransmission(0, 0, 32), 'HARQ_TBS_or_NDI_changed')
        assert ue.retransmission(0, 0, 5) is report
        full = ue.new_transmission(1, 0, 32, span(1, 1, 3)[0])
        assert full['business_complete_PDU'] and full['tbs'] == 32 and ue.queue_bytes == 0
        assert ue.retransmission(1, 0, 32) is full
        expect_reject(lambda: ue.new_transmission(1, 0, 32, 2*MS), 'new_transmission_requires_new_NDI')
        assert ue.new_transmission(1, 1, 32, 2*MS) is None
        expect_reject(lambda: ue.retransmission(1, 0, 32), 'empty_HARQ_buffer')
        empty = UeMacFixture(); assert empty.new_transmission(0, 0, 5, MS) is None
        return {'BSR_cancels_at_transmit_despite_CRC_failure': True, 'new_small_without_pending_BSR_blocks_instead_of_fabricating': True,
                '5_to_32_new_PDU_and_original_TB_retry_separated': True, 'empty_new_grant_flushes_old_HARQ_buffer': True,
                'NR_byte_codec_and_RLC_segmenter_implemented': False}
    check('BSR_cancel_failure_empty_and_HARQ_identity', mac_and_harq)

    def releases_and_isolation():
        a, b = UeMacFixture(0), UeMacFixture(MS)
        x, y = PublicReleases(), PublicReleases()
        for r in (x, y): r.receive(4, 0, 'small', True, MS+EDGES[5])
        ready = MS+EDGES[5]+DECODE
        assert x.before_decision(ready) == ()
        assert x.before_decision(ready+1) == y.before_decision(ready+1)
        assert a.generation != b.generation
        encoded = json.dumps(x.before_decision(ready+1))
        assert all(s not in encoded for s in ('generation', 'deadline', 'message_id', 'CQF'))
        return {'equal_public_projection_despite_different_private_generation': True, 'zero_compute_slack_not_exposed': True,
                'whole_controller_noninterference_tested': False}
    check('public_release_boundary_and_private_state_isolation', releases_and_isolation)

    def timing_and_endpoint():
        probe_end = span(1, 0, 3)[1]
        dci = span(1, 0, 8)
        full = span(1, 1, 3)
        assert dci[0] - probe_end - DECODE == 2192
        assert full[0] - dci[1] - PREP == 564
        service = BoundedCqfFixture(); service.add(spec('old', 0, 2*MS), full[1]+DECODE+FORWARD)
        service.core.drain(); assert service.core.deliveries['old'] == 2*MS
        cg = BoundedCqfFixture(); cg.add(spec('A', MS, 2*MS, 'A1'), span(1, 1, 2)[1]+DECODE+FORWARD)
        cg.core.drain(); assert cg.core.deliveries['A'] == MS+26880
        assert span(1, 1, 2)[0] >= MS+PREP
        return {'old_E2_CQF': 61440, 'periodic_CQF_relative': 26880, 'positive_report_compute_slack': 2192,
                'periodic_D1_feedback_recovery_reachable': False}
    check('generation_preparation_and_complete_E2_CQF_chain', timing_and_endpoint)

    def cqf_cases():
        reference = {}
        service = BoundedCqfFixture()
        for i in range(4):
            s = spec(f'e{i}'); service.add(s, 26776)
            reference[s.message_id] = MessageState(s, [], gateway_entry_tick=26776)
        service.core.drain()
        _, offline = schedule_cqf(reference, CQF_ADAPTER, 0)
        assert service.core.deliveries == offline and len(offline) == 3
        for g, timely in ((26879, True), (26880, False), (26881, False)):
            c = BoundedCqfFixture(); c.add(spec('boundary'), g); c.core.drain()
            assert ('boundary' in c.core.deliveries) == timely
        c = BoundedCqfFixture()
        for i in range(49): c.add(spec(f'b{i:02}', 0, 2*MS+i), 100)
        assert len(c.core.pending) == 48 and 'b48' in c.core.dropped
        try:
            c.add(spec('b00', 0, 2*MS), 101)
        except ValueError:
            pass
        else:
            raise AssertionError('duplicate gateway message accepted')
        return {'last_batch_timely_cap': 3, 'strict_103_tick_ok_104_tick_miss': True,
                'finite_buffer_frames': 48, 'finite_buffer_bytes': 4032, 'existing_reference_crosscheck': True}
    check('CQF_capacity_strict_boundary_buffer_and_duplicate', cqf_cases)
    return rows


def context_cost(parent, guard):
    """One hand-built 10000-context interface root; no actor/search is run."""
    epoch = 401  # First non-SSB epoch after the inherited epoch400 cost coordinate.
    positive = set(range(5, 52, 2))
    failed = {201, 203}
    cells = [(x['slot'], s, r) for x in parent['SR']['ranges'] for s in x['symbols']
             for r in range(x['PRB_inclusive'][0], x['PRB_inclusive'][1]+1)]
    started = time.perf_counter(); groups = defaultdict(list); contexts = []
    for i in range(10000):
        if i % 256 == 0: guard()
        cell = cells[(i//2)//12]
        history = 'received_SR' if i in positive else ('failed_or_DTX_candidate' if i in failed else 'no_report')
        key = (i % 2, cell, (i // 2) % 12, history, ('periodic', i) if i < 4 else ('event_only',))
        contexts.append((i, key)); groups[key].append(i)
    edges = 0
    for key in groups:
        for t in parent['late_full_TBs']:
            if span(epoch, t['slot'], t['start_symbol'])[0] - span(epoch, 0, 8)[1] >= PREP:
                edges += 1
        guard()
    packed = json.dumps(contexts, separators=(',', ':')).encode()
    elapsed = time.perf_counter()-started
    return {'root_epoch': epoch, 'root_tick': epoch*MS+EDGES[8], 'UE_contexts': len(contexts),
            'hand_positive_SR_UEs': sorted(positive), 'hand_failed_or_DTX_UEs': sorted(failed),
            'public_groups': len(groups), 'time_eligible_group_slot_edges': edges,
            'serialized_context_bytes': len(packed), 'interface_seconds_instrumented': elapsed,
            'search_expanded_transitions': 0, 'complete_rule_or_P2_decision_path_measured': False,
            'whole_comparator_realtime_pass': False, 'business_occurrence_probability_estimated': False}


def run(output):
    require(not output.exists(), 'preflight_output_already_exists_no_automatic_rerun')
    require(not (output.parent/'launch.json').exists(), 'preflight_already_attempted_no_automatic_rerun')
    require(sha(PARENT) == PARENT_SHA, 'fixed_KJ1_parent_changed')
    parent = json.loads(PARENT.read_text(encoding='utf-8'))
    source_snapshot = json.loads((ROOT/parent['provenance']['parent_input_snapshot']).read_text(encoding='utf-8-sig'))
    inputs = dict(source_snapshot['input_sha256'])
    inputs.update(parent['provenance']['extra_input_sha256'])
    dependencies = [ROOT/'r20_6g_tsn'/p for p in (
        'model/resources.py', 'model/timebase.py',
        'research/jf_r20_channel_aware_profile_compatibility_v1.py',
        'research/jf_r20_vq_stagea_message_kernel_v1_5_1.py',
        'research/jf_r20_causal_cqf_projection_v1.py',
        'research/jf_r20_causal_cqf_projection_v2.py')]
    for path in (PARENT, Path(__file__), PROTOCOL, *dependencies):
        inputs[str(path.relative_to(ROOT)).replace('\\', '/')] = sha(path)
    before = {p: sha(ROOT/p) for p in inputs}
    require(all(before[p] == h for p,h in inputs.items()), 'frozen_input_mismatch')
    output.parent.mkdir(parents=True, exist_ok=True)
    (output.parent/'launch.json').write_text(json.dumps({
        'attempt':1, 'kind':'deterministic technical fixtures, no traffic or controller comparison',
        'wallclock_seconds':60, 'extra_memory_bytes':128*1024*1024,
        'max_search_expanded_transitions':100000, 'input_sha256':inputs,
        'business_comparison_authorized':False, 'training_authorized':False
    }, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    started = time.perf_counter(); tracemalloc.start()
    def guard():
        require(time.perf_counter()-started <= 60, 'engineering_wallclock60s_exhausted')
        require(tracemalloc.get_traced_memory()[1] <= 128*1024*1024, 'engineering_extra_memory128MiB_exhausted')
    rows = fixtures(parent, guard)
    cost = context_cost(parent, guard); guard()
    memory_peak = tracemalloc.get_traced_memory()[1]; tracemalloc.stop()
    after = {p: sha(ROOT/p) for p in inputs}; assert before == after
    result = {'id':'STANDARD_NR_KJ1_MINIMAL_TECHNICAL_PREFLIGHT_V1_20261028',
              'decision':'PASS_BOUNDED_TECHNICAL_FIXTURES__NO_E1_EXECUTION',
              'candidate':'K-J1', 'fixture_rows':rows, 'all_fixture_groups_passed':all(x['passed'] for x in rows),
              'context_interface_cost':cost, 'elapsed_seconds':time.perf_counter()-started,
              'python_traced_extra_peak_bytes':memory_peak,
              'budget':{'attempts':1,'wallclock_seconds':60,'extra_traced_memory_bytes':128*1024*1024,
                        'max_search_expanded_transitions':100000,'actual_search_expanded_transitions':0},
              'scope':{'capability_values_are_technical_fixture_only':True,'actual_adopted_capabilities':None,
                       'NR_byte_codec_or_full_RLC_implemented':False,'complete_KJ1_runtime_qualified':False,
                       'full_comparator_cost_qualified':False,'whole_actor_noninterference_qualified':False,
                       'formal_business_comparisons':0,'traffic_draws':0,'channel_draws':0,'old_replays':0,
                       'training_updates':0,'NOMA':False,'unknown_BLER_filled':False},
              'E1_execution_ready':False,'E1_passed':False,
              'remaining_gates':['adopted_UE_monitoring_and_differentTB_capability_binding',
                                 'complete_UE_MAC_RLC_and_HARQ_runtime_integration',
                                 'actual_R_H_R_E_P2_full_path_cost_and_causal_isolation',
                                 'prospective_data_contract_meaning_and_total_budget_registration',
                                 'separate_formal_business_execution_authorization'],
              'input_sha256':inputs,'preservation':{'all_inputs_unchanged':True,'checked_count':len(inputs)}}
    output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    return result


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--output',type=Path,default=OUTPUT)
    args=parser.parse_args()
    try:
        result=run(args.output)
    except Exception as error:
        if (args.output.parent/'launch.json').exists() and not args.output.exists():
            (args.output.parent/'failure.json').write_text(json.dumps({
                'decision':'TECHNICAL_PREFLIGHT_FAILED__NO_E1_EXECUTION',
                'error_type':type(error).__name__, 'error':str(error),
                'business_comparisons':0, 'training':0
            }, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
        raise
    print(json.dumps({'decision':result['decision'],'fixture_groups':len(result['fixture_rows']),
                      'UE_contexts':result['context_interface_cost']['UE_contexts'],
                      'elapsed_seconds':result['elapsed_seconds'],'E1_execution_ready':False}))


if __name__ == '__main__':
    main()
