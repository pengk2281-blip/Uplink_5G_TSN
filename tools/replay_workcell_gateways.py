"""Paired gateway grants for continuous press traffic; times are integer ns."""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import heapq
import json
from collections import Counter, deque
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

from r20_6g_tsn.research import kj1_industrial_mixed_v1 as kj1
from r20_6g_tsn.research.jf_r20_channel_aware_profile_compatibility_v1 import MCS_TABLE_1, calculate_tbs
from r20_6g_tsn.research.standard_nr_kj1_bearer_v1 import bsr_index, bsr_range
from tools import check_mira_uplink_service as mira

MS = 1_000_000
SECOND = 1_000 * MS
GATEWAYS = 9
SOURCE_END = 600 * SECOND
DRAIN_END = SOURCE_END + 5 * SECOND
PERIOD = kj1.CYCLE
SLOT = kj1.SLOT
FEEDBACK = 500_000
GATE = mira.Gate(PERIOD, kj1.GATE_START, kj1.GATE_WIDTH)
MODES = ('fixed', 'round_robin', 'history')
CLASSES = ('async', 'periodic')
PROFILES = {'native': (51, 7), 'wide': (106, 28)}
POSITION_OFFSETS = tuple(kj1.Grant(0, offset, 0, 1, 0).interval[0] for offset in range(2))
SEGMENT = 60 * SECOND // PERIOD


@dataclass(frozen=True)
class Record(mira.Message):
    gateway: int
    deadline: int
    origin: str = ''
    destination: str = ''

    @property
    def key(self):
        return self.seq

    @property
    def due(self):
        return self.deadline

    @property
    def traffic_class(self):
        # The always-open priority queue of the original port is named HEAT.
        return 'async' if self.flow == mira.HEAT else 'periodic'


def read_source(path):
    records = []
    with path.open(encoding='utf-8-sig', newline='') as stream:
        for row in csv.DictReader(stream):
            if row['flow'] not in CLASSES:
                raise ValueError(f"unknown traffic class {row['flow']}")
            record = Record(mira.HEAT if row['flow'] == 'async' else mira.MONITOR,
                            int(row['id']), int(row['born_ns']), int(row['payload_B']),
                            int(row['gateway']), int(row['deadline_ns']), row['src'], row['dst'])
            if not (0 <= record.born < SOURCE_END and record.born < record.due
                    and 0 <= record.gateway < GATEWAYS and record.size > 0):
                raise ValueError(f'invalid source record {record}')
            records.append(record)
    if len({record.key for record in records}) != len(records) or not records:
        raise ValueError('expected unique source identities and a nonempty input')
    return sorted(records, key=lambda r: (r.born, r.seq))


class DataPlane:
    """Only the executor sees queues, per-message membership and physical work."""
    def __init__(self, records, gateways):
        self.future = deque(records)
        self.queues = [[deque(), deque()] for _ in range(gateways)]
        self.bytes = [[0, 0] for _ in range(gateways)]
        self.packets = []

    def release(self, now):
        while self.future and self.future[0].born <= now:
            msg = self.future.popleft()
            traffic = int(msg.flow != mira.HEAT)
            self.queues[msg.gateway][traffic].append(mira.Upload(msg))
            self.bytes[msg.gateway][traffic] += msg.radio_bytes

    def serve(self, gateway, capacity, ready):
        remaining = capacity
        for traffic, queue in enumerate(self.queues[gateway]):
            while queue and remaining:
                head = queue[0]
                taken = head.send(remaining, ready, self.packets)
                self.bytes[gateway][traffic] -= taken
                remaining -= taken
                if head.sent == head.msg.radio_bytes:
                    queue.popleft()
        return capacity - remaining

    def unsent(self):
        return [[len(queue) for queue in pair] for pair in self.queues]


class Demand:
    """Aggregate SR/BSR and one's own issued grants, with no application metadata."""
    def __init__(self, capacity):
        self.capacity = capacity
        self.issued = 0
        self.last_issue_ns = -1
        self.sr_sample = self.bsr_sample = -1
        self.sr_public = self.bsr_public = -1
        self.bsr_serial = self.sr_serial = 0
        self.lower = self.upper = 0
        self.index = None
        self.since = None

    def estimate(self):
        reserved = self.capacity_after_bsr()
        remainder = max(0, self.upper - reserved)
        if remainder:
            return remainder, 'bsr'
        if self.sr_sample > self.bsr_sample and self.sr_serial == self.issued:
            return 1, 'sr'
        return 0, None

    def capacity_after_bsr(self):
        return (self.issued - self.bsr_serial) * self.capacity

    def update_since(self, now):
        if not self.estimate()[0]:
            self.since = None
        elif self.since is None:
            self.since = now

    def observe(self, public_ns, sample_ns, kind, serial, value):
        if kind == 'sr' and sample_ns > self.sr_sample:
            self.sr_sample, self.sr_public, self.sr_serial = sample_ns, public_ns, serial
        elif kind == 'bsr' and sample_ns > self.bsr_sample:
            self.bsr_sample, self.bsr_public, self.bsr_serial = sample_ns, public_ns, serial
            self.index = value
            self.lower, self.upper = bsr_range(value, 5)
            if self.upper is None:
                self.upper = self.lower  # plan only from the saturated bucket's known lower bound
        self.update_since(public_ns)

    def commit(self, start):
        self.issued += 1
        self.last_issue_ns = start
        self.update_since(start)

    def priority_time(self):
        return max(self.since, self.last_issue_ns)

    def snapshot(self):
        estimate, kind = self.estimate()
        return {'source': kind, 'planned_uncovered_IP_B': estimate, 'pending_since_ns': self.since,
                'latest_granted_start_ns': self.last_issue_ns, 'sr_sample_ns': self.sr_sample,
                'sr_public_ns': self.sr_public, 'bsr_sample_ns': self.bsr_sample,
                'bsr_public_ns': self.bsr_public, 'bsr_bin': self.index,
                'bsr_interval_B': list(bsr_range(self.index, 5)) if self.index is not None else None,
                'grants_after_bsr': self.issued - self.bsr_serial}


def eligible(states, slot, policy):
    active = []
    for delta in range(len(states)):
        gw = (slot + delta) % len(states)
        if states[gw].estimate()[0]:
            active.append(gw)
    if policy == 'history':
        active.sort(key=lambda gw: states[gw].priority_time())  # stable circular tie-break
    return active


def mask(gateways):
    return sum(1 << gw for gw in gateways)


def write_line(stream, record):
    stream.write(json.dumps(record, separators=(',', ':'), ensure_ascii=False) + '\n')


def endpoints(records, packets):
    gated = mira.transmit_port(packets, GATE, 'work_conserving')
    opened = mira.transmit_port(packets, GATE, 'open')
    arrivals = {(p.msg.key, p.index): p.ready for p in packets}
    output = {}
    for msg in records:
        key = msg.key, (msg.size - 1) // mira.MTU_PAYLOAD
        output[msg.key] = {'id': msg.key, 'gateway': msg.gateway, 'flow': msg.traffic_class,
                           'src': msg.origin, 'dst': msg.destination,
                           'born_ns': msg.born, 'deadline_ns': msg.due, 'payload_B': msg.size,
                           'last_packet_port_ns': arrivals[key], 'end_ns': gated[key], 'open_end_ns': opened[key],
                           'timely': gated[key] <= msg.due, 'open_timely': opened[key] <= msg.due}
    return output


def contention_streaks(counts, current, tags):
    for key, flag in tags.items():
        if flag:
            if current[key] == 0:
                counts[key + '_runs'] += 1
            current[key] += 1
            counts[key + '_batches'] += 1
            counts[key + '_longest_run'] = max(counts[key + '_longest_run'], current[key])
        else:
            current[key] = 0


def snapshot(data):
    return {'remaining_IP_B_async_periodic': [list(pair) for pair in data.bytes],
            'unfinished_at_radio_async_periodic': data.unsent()}


def source_witness(states):
    return {str(gw): state.snapshot() for gw, state in enumerate(states) if state.estimate()[0]}


def run(records, profile, policy, journal=None, force=None, source_end=SOURCE_END,
        drain_end=DRAIN_END, gateways=GATEWAYS, skip_idle=True, occupied=None, controller=None,
        sr_available=None):
    prbs, mcs = PROFILES[profile]
    tbs = calculate_tbs(132 * prbs, *MCS_TABLE_1[mcs])[0] // 8
    capacity = tbs - mira.TB_HEAD
    source_batches = source_end // PERIOD
    end_batch = drain_end // PERIOD
    if occupied is not None:
        occupied = bytes(occupied)
        if len(occupied) != end_batch or any(value > 3 for value in occupied):
            raise ValueError('expected one two-bit occupancy value per batch including the drain')
        if policy == 'fixed':
            skip_idle = False  # a masked fixed rotation still pays each unblocked empty grant
    data = DataPlane(records, gateways)
    states = [Demand(capacity) for _ in range(gateways)]
    if controller is not None:
        if policy == 'fixed' or force is not None:
            raise ValueError('the dynamic controller owns its choices and any paired intervention')
        states = controller.make_demands(gateways, capacity)
    reports, nominations = [], []
    used_labels, capture = set(), set()
    if force:
        capture.update(range(force['batch'], force['batch'] + 5))
    snapshots = {}
    costs, counts, current = Counter(), Counter(), Counter()
    period_costs = {'source': Counter(), 'drain': Counter()}
    grant_totals, sr_totals = Counter(), Counter()
    public_hash = hashlib.sha256(b'KJ1-gateway-requests-and-issued-grants-v1\n')
    info = {}
    batch = 0
    while batch < end_batch:
        cut = batch * PERIOD
        blocked = 0 if occupied is None else occupied[batch]
        free_count = 2 - blocked.bit_count()
        last_free = 1 if not blocked & 2 else (0 if not blocked & 1 else -1)
        while reports and reports[0][0] < cut:
            pub, sample, gw, kind, serial, value = heapq.heappop(reports)
            states[gw].observe(pub, sample, kind, serial, value)
            if controller is not None and kind == 'bsr':
                controller.observe_bsr(gw, pub, sample, serial, value)
            public_hash.update(f'R/{pub}/{sample}/{gw}/{kind}/{serial}/{value}\n'.encode())
        data.release(cut)
        actual = [g for g in range(gateways) if any(data.bytes[g])]
        first_candidates = eligible(states, 2 * batch, policy)
        if skip_idle and not reports and not actual and not first_candidates and batch not in capture:
            # Private future is used ONLY to skip a demonstrably idle interval.
            # No policy learns the presence, absence, time or sender of that arrival.
            stop = min(end_batch, data.future[0].born // PERIOD if data.future else end_batch)
            if capture:
                stop = min(stop, min((k for k in capture if k > batch), default=stop))
            if stop > batch:
                if occupied is not None:
                    # Quiescent batches expose only their masks, sequentially. A
                    # bulk update is byte-identical to one update at every cut.
                    public_hash.update(occupied[batch:stop])
                if policy == 'fixed':
                    costs['empty_grants'] += 2 * (stop - batch)
                    costs['grants'] += 2 * (stop - batch)
                    nsource = max(0, min(stop, source_batches) - batch)
                    for name, number in (('source', nsource), ('drain', stop - batch - nsource)):
                        period_costs[name]['grants'] += 2 * number
                        period_costs[name]['empty_grants'] += 2 * number
                    for gw, state in enumerate(states):
                        last = 2 * stop - 1 - (2 * stop - 1 - gw) % gateways
                        amount = (last - 2 * batch) // gateways + 1
                        if amount > 0:
                            grant_totals[gw] += amount
                            state.issued += amount
                            state.last_issue_ns = last // 2 * PERIOD + POSITION_OFFSETS[last % 2]
                current.clear()
                batch = stop
                continue
        if occupied is not None:
            public_hash.update(bytes((blocked,)))
        if controller is None:
            demand_slots = sum((states[g].estimate()[0] + capacity - 1) // capacity for g in first_candidates)
            true_slots = sum((sum(data.bytes[g]) + capacity - 1) // capacity for g in actual)
        else:
            public_caps = [controller.capacity(g, batch) for g in range(gateways)]
            demand_slots = sum((states[g].estimate()[0] + public_caps[g] - 1) // public_caps[g]
                               for g in first_candidates)
            true_slots = sum((sum(data.bytes[g]) + public_caps[g] - 1) // public_caps[g] for g in actual)
        if batch < source_batches:
            tags = {'public_active': bool(first_candidates), 'public_multi': len(first_candidates) >= 2,
                    'public_three_or_more': len(first_candidates) >= 3,
                    'actual_active': bool(actual), 'actual_multi': len(actual) >= 2,
                    'actual_three_or_more': len(actual) >= 3,
                    'public_multi_exceeds_two_slots': len(first_candidates) >= 2 and demand_slots > 2,
                    'actual_multi_exceeds_two_slots': len(actual) >= 2 and true_slots > 2}
            if occupied is not None:
                tags.update({'public_oversubscribed_gws_with_choice': 0 < free_count < len(first_candidates),
                             'actual_oversubscribed_gws_with_choice': 0 < free_count < len(actual),
                             'zero_free_with_public_demand': not free_count and bool(first_candidates),
                             'zero_free_with_actual_demand': not free_count and bool(actual)})
            contention_streaks(counts, current, tags)
        initial_support = None
        labels = []
        if occupied is None and policy == 'history' and len(first_candidates) >= 3 and batch < source_batches and not force:
            names = ['first_3_public']
            if {states[g].estimate()[1] for g in first_candidates} == {'sr', 'bsr'}:
                names.append('first_3_public_mixed_sr_bsr')
            labels = [s for s in names if (batch // SEGMENT, s) not in used_labels]
            if labels:
                initial_support = source_witness(states)
        if (occupied is not None and policy == 'history' and not force and batch < source_batches
                and free_count and len(first_candidates) >= 2
                and (batch // SEGMENT, 'last_free_disagreement') not in used_labels):
            initial_support = source_witness(states)

        assignments = []
        serials = []
        grant_capacities = []
        fork_candidate = None
        other_choices = []
        for pos, offset in enumerate(POSITION_OFFSETS):
            slot = 2 * batch + pos
            if blocked & (1 << pos):
                assignments.append(None)
                grant_capacities.append(0)
                serials.append(None)
                other_choices.append(None)
                continue
            candidates = first_candidates if pos == 0 else eligible(states, slot, policy)
            chosen = slot % gateways if policy == 'fixed' else next(iter(candidates), None)
            if controller is not None:
                chosen = controller.choose(cut, pos, last_free, candidates, states, public_hash)
                if chosen is not None and chosen not in candidates:
                    raise ValueError('controller selected a gateway outside the public menu')
            alternate_order = []
            if occupied is not None and policy in ('history', 'round_robin'):
                other = 'round_robin' if policy == 'history' else 'history'
                alternate_order = eligible(states, slot, other)
            other_first = next(iter(alternate_order), None)
            other_choices.append(other_first)
            if initial_support is not None and occupied is not None and pos == last_free and len(candidates) >= 2:
                names = ['last_free_contested']
                if chosen != other_first:
                    names.append('last_free_disagreement')
                tags_here = [s for s in names if (batch // SEGMENT, s) not in used_labels]
                if tags_here:
                    alt = other_first if chosen != other_first else candidates[1]
                    fork_candidate = {'batch': batch, 'cut_ns': cut, 'slot': slot,
                                      'decision_position': pos, 'blocked_mask': blocked, 'baseline_policy': policy,
                                      'baseline_gw': chosen, 'alternative_gw': alt, 'labels': tags_here,
                                      'earlier_scheduled': list(assignments), 'actual_gws_at_cut': actual,
                                      'public_prefix_sha256': public_hash.hexdigest(), 'initial_public': initial_support,
                                      'remaining_candidates': candidates, 'other_policy_order': alternate_order,
                                      'decision_public': source_witness(states)}
                    nominations.append(fork_candidate)
                    used_labels.update((batch // SEGMENT, label) for label in tags_here)
                    capture.update(range(batch, batch + 5))
            if pos == 1 and labels and chosen is not None:
                alt = next((g for g in candidates if g not in (assignments[0], chosen)), None)
                if alt is not None:
                    fork_candidate = {'batch': batch, 'cut_ns': cut, 'slot': slot,
                                      'baseline_gw': chosen, 'alternative_gw': alt,
                                      'U0_gw': assignments[0], 'labels': labels,
                                      'public_prefix_sha256': public_hash.hexdigest(),
                                      'initial_public': initial_support, 'actual_gws_at_cut': actual,
                                      'U1_candidates_in_priority_order': candidates,
                                      'U1_public_after_booking_U0': source_witness(states)}
                    nominations.append(fork_candidate)
                    used_labels.update((batch // SEGMENT, label) for label in labels)
                    capture.update(range(batch, batch + 5))
            if force and batch == force['batch'] and pos == force.get('decision_position', 1):
                assert public_hash.hexdigest() == force['public_prefix_sha256']
                assert chosen == force['baseline_gw']
                if 'earlier_scheduled' in force:
                    assert assignments == force['earlier_scheduled'] and force['blocked_mask'] == blocked
                    assert force['baseline_policy'] == policy
                else:
                    assert assignments[0] == force['U0_gw'] and force['alternative_gw'] != assignments[0]
                chosen = force['alternative_gw']
                assert chosen in candidates and chosen != force['baseline_gw']
                info['forced_gateway'] = chosen
            assignments.append(chosen)
            if chosen is None:
                grant_capacities.append(0)
                serials.append(None)
                continue
            state = states[chosen]
            grant_capacity = capacity
            if controller is None:
                state.commit(cut + offset)
            else:
                grant_capacity = controller.capacity(chosen, batch)
                state.commit_capacity(cut + offset, grant_capacity)
                controller.issue(chosen, state.issued, cut + offset, grant_capacity,
                                 cut + offset + SLOT + FEEDBACK)
            grant_capacities.append(grant_capacity)
            serials.append(state.issued)
            grant_totals[chosen] += 1
            public_hash.update(f'G/{batch}/{pos}/{chosen}\n'.encode())
        if batch in capture:
            snapshots[batch] = {'batch': batch, 'cut_ns': cut, 'at_cut': snapshot(data),
                                'scheduled_gws_U0_U1': assignments}
            if occupied is not None:
                snapshots[batch]['blocked_mask'] = blocked
        work = []
        before_u1 = None
        part = period_costs['source' if batch < source_batches else 'drain']
        for pos, offset in enumerate(POSITION_OFFSETS):
            start = cut + offset
            data.release(start)
            if pos == last_free and (fork_candidate or (force and batch == force['batch'])):
                before_u1 = [g for g, pair in enumerate(data.bytes) if any(pair)]
            gw = assignments[pos]
            if gw is None:
                work.append(0)
                continue
            ready = start + SLOT + FEEDBACK
            size = data.serve(gw, grant_capacities[pos], ready)
            work.append(size)
            costs['grants'] += 1
            costs['used_IP_B'] += size
            part['grants'] += 1
            part['used_IP_B'] += size
            if size:
                costs['nonempty_grants'] += 1
                part['nonempty_grants'] += 1
                idx = bsr_index(sum(data.bytes[gw]), 5)
                heapq.heappush(reports, (ready, start, gw, 'bsr', serials[pos], idx))
            else:
                costs['empty_grants'] += 1
                part['empty_grants'] += 1
        # SR is sampled after local U1 packing; the previous batch's end exactly
        # at a cut cannot be read at that cut. A new positive may reopen a UE.
        for gw, pair in enumerate(data.bytes):
            if any(pair) and (sr_available is None or sr_available(gw, cut)):
                heapq.heappush(reports, (cut + PERIOD, cut + POSITION_OFFSETS[1],
                                          gw, 'sr', states[gw].issued, 1))
                sr_totals[gw] += 1
                part['positive_SR'] += 1
        if fork_candidate is not None:
            key = 'actual_gws_before_U1' if occupied is None else 'actual_gws_before_selected_position'
            fork_candidate[key] = before_u1
        if batch in capture:
            snapshots[batch].update({'after_U1': snapshot(data), 'actual_IP_B_in_U0_U1': work})
        if journal is not None and (actual or first_candidates or any(work)):
            entry = {'profile': profile, 'policy': policy, 'batch': batch,
                     'public_gateway_mask': mask(first_candidates), 'actual_gateway_mask': mask(actual),
                     'public_requested_positions': demand_slots, 'actual_required_positions': true_slots,
                     'assigned': assignments, 'used_IP_B': work}
            if controller is not None:
                entry.update(profile=controller.profile, policy=controller.policy,
                             committed_capacity_IP_B=grant_capacities)
            if occupied is not None:
                entry.update({'blocked_mask': blocked, 'other_policy_first_same_prefix': other_choices})
            write_line(journal, entry)
        batch += 1
    if data.future or any(any(pair) for pair in data.bytes):
        raise RuntimeError(f'{profile}/{policy} has undrained workload at the registered horizon')
    if force and 'forced_gateway' not in info:
        raise RuntimeError('branch never reached the registered decision')
    total_payload = sum(msg.radio_bytes for msg in records)
    assert costs['used_IP_B'] == total_payload
    assert costs['grants'] == costs['empty_grants'] + costs['nonempty_grants'] == sum(grant_totals.values())
    assert len(data.packets) == sum((m.size + mira.MTU_PAYLOAD - 1) // mira.MTU_PAYLOAD for m in records)
    unavailable = 0 if occupied is None else sum(value.bit_count() for value in occupied)
    if policy == 'fixed':
        assert costs['grants'] == 2 * end_batch - unavailable
    counts['source_batches'] = source_batches
    for tag in ('public_active', 'public_multi', 'public_three_or_more', 'actual_active', 'actual_multi',
                'actual_three_or_more', 'public_multi_exceeds_two_slots', 'actual_multi_exceeds_two_slots'):
        for suffix in ('_batches', '_runs', '_longest_run'):
            counts[tag + suffix] += 0
    costs.update({'all_batches_including_drain': end_batch, 'available_positions': 2 * end_batch,
                  'PUSCH_PRB_symbols_granted': costs['grants'] * 12 * prbs,
                  'PUSCH_PRB_symbols_nonempty': costs['nonempty_grants'] * 12 * prbs,
                  'PUSCH_PRB_symbols_available': end_batch * 2 * 12 * prbs,
                  'CCE_charged': costs['grants'] * 4, 'CCE_available': end_batch * 8,
                  'PUCCH_SR_PRB_symbols_reserved': end_batch * gateways * 2,
                  'positive_SR': sum(sr_totals.values()), 'BSR_B_in_TB': 2 * costs['nonempty_grants']})
    if occupied is not None:
        costs['raw_positions'] = 2 * end_batch
        costs['external_full_positions'] = unavailable
        costs['available_positions'] -= unavailable
        costs['PUSCH_PRB_symbols_available'] -= unavailable * 12 * prbs
        costs['PUSCH_PRB_symbols_occupied_by_other_services'] = unavailable * 12 * prbs
        costs['CCE_cell_budget'] = end_batch * 8
        costs['CCE_occupied_by_other_services'] = unavailable * 4
        costs['CCE_available'] -= costs['CCE_occupied_by_other_services']
        assert costs['grants'] <= costs['available_positions']
        assert costs['CCE_charged'] <= costs['CCE_available']
        for tag in ('public_oversubscribed_gws_with_choice', 'actual_oversubscribed_gws_with_choice',
                    'zero_free_with_public_demand', 'zero_free_with_actual_demand'):
            for suffix in ('_batches', '_runs', '_longest_run'):
                counts[tag + suffix] += 0
    for ledger in (costs, *period_costs.values()):
        for key in ('grants', 'nonempty_grants', 'empty_grants', 'used_IP_B', 'positive_SR'):
            ledger[key] += 0
    info.update({'TBS_B': tbs, 'IP_B_per_position': capacity, 'contention': dict(counts),
                 'costs': dict(costs), 'grants_by_gateway': dict(grant_totals),
                 'positive_SR_by_gateway': dict(sr_totals), 'nominations': nominations,
                 'source_costs': dict(period_costs['source']), 'drain_costs': dict(period_costs['drain']),
                 'snapshots': snapshots})
    if controller is not None:
        info['public_capacity_profile'] = controller.profile
        info['IP_B_per_position'] = controller.constant_capacity
        info['TBS_B'] = (controller.constant_capacity + mira.TB_HEAD
                         if controller.constant_capacity is not None else None)
    return endpoints(records, data.packets), info


def delivery(rows):
    ordered = sorted(rows, key=lambda row: (row['born_ns'], row['id']))
    counts = Counter()
    consecutive = maximum = 0
    for row in ordered:
        counts['generated'] += 1
        counts['timely'] += int(row['timely'])
        counts['open_timely'] += int(row['open_timely'])
        counts['gated_only'] += int(row['timely'] and not row['open_timely'])
        counts['open_only'] += int(row['open_timely'] and not row['timely'])
        consecutive = 0 if row['timely'] else consecutive + 1
        maximum = max(maximum, consecutive)
    if ordered:
        counts['max_delay_ns'] = max(row['end_ns'] - row['born_ns'] for row in ordered)
    counts['max_consecutive_misses_in_list'] = maximum
    return dict(counts)


def describe(rows, info, gateways=GATEWAYS):
    info = {key: val for key, val in info.items() if key not in ('nominations', 'snapshots')}
    info['by_flow'] = {}
    info['by_gateway'] = {}
    streams = {}
    for kind in CLASSES:
        flow_rows = [row for row in rows.values() if row['flow'] == kind]
        total = delivery(flow_rows)
        total.pop('max_consecutive_misses_in_list')  # only defined within one originating stream
        info['by_flow'][kind] = total
        for gw in range(gateways):
            info['by_gateway'].setdefault(str(gw), {})[kind] = delivery(r for r in flow_rows if r['gateway'] == gw)
        for row in flow_rows:
            identity = row['gateway'], kind, row['src'], row['dst']
            streams.setdefault(identity, []).append(row)
    info['by_stream'] = [{'gateway': gw, 'flow': kind, 'src': origin, 'dst': destination, **delivery(items)}
                         for (gw, kind, origin, destination), items in sorted(streams.items())]
    return info


def compare_branch(prefix, baseline, old, branch, new):
    changed = []
    timely_flips = {key: {kind: {'gained': [], 'lost': []} for kind in CLASSES}
                    for key in ('gate', 'open')}
    for key, original in baseline.items():
        revised = branch[key]
        if any(original[field] != revised[field] for field in ('end_ns', 'open_end_ns', 'last_packet_port_ns')):
            changed.append({'id': key, 'flow': original['flow'], 'gateway': original['gateway'],
                            'born_ns': original['born_ns'], 'deadline_ns': original['deadline_ns'],
                            'base_end_ns': original['end_ns'], 'branch_end_ns': revised['end_ns'],
                            'base_open_end_ns': original['open_end_ns'], 'branch_open_end_ns': revised['open_end_ns'],
                            'base_port_ready_ns': original['last_packet_port_ns'],
                            'branch_port_ready_ns': revised['last_packet_port_ns']})
        for gate, field in (('gate', 'timely'), ('open', 'open_timely')):
            if original[field] != revised[field]:
                direction = 'gained' if revised[field] else 'lost'
                timely_flips[gate][original['flow']][direction].append(key)
    snapshots = []
    for index in range(prefix['batch'], prefix['batch'] + 5):
        left, right = old['snapshots'][index], new['snapshots'][index]
        until = (index + 1) * PERIOD
        within = {kind: {'base': 0, 'branch': 0} for kind in CLASSES}
        for row in changed:
            part = within[row['flow']]
            for arm in ('base', 'branch'):
                end = row[arm + '_end_ns']
                part[arm] += int(end <= until and end <= row['deadline_ns'])
        snapshots.append({'batch': index, 'baseline': left, 'alternative': right,
                          'timely_among_changed_by_next_cut': within})
    return {'nomination': prefix, 'changed_messages': changed, 'timely_flips': timely_flips,
            'next_batches': snapshots, 'cost_delta': {key: new['costs'][key] - val
                                                      for key, val in old['costs'].items()}}


def json_file(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def run_profile(records, profile, path, source_sha):
    path.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path) as scratch:
        directory = Path(scratch)
        summary = {'input_sha256': source_sha, 'n_records': len(records), 'profile': profile,
                   'source_end_ns': SOURCE_END, 'common_drain_end_ns': DRAIN_END, 'policies': {}}
        with ExitStack() as stack:
            messages = stack.enter_context(gzip.open(directory / 'messages.jsonl.gz', 'wt', encoding='utf-8',
                                                      compresslevel=3, newline='\n'))
            batches = stack.enter_context(gzip.open(directory / 'batches.jsonl.gz', 'wt', encoding='utf-8',
                                                     compresslevel=3, newline='\n'))
            for name in MODES:
                rows, info = run(records, profile, name, journal=batches)
                summary['policies'][name] = describe(rows, info)
                for msg in rows.values():
                    write_line(messages, dict(profile=profile, policy=name, **msg))
            # The nominal history run is the last one above. Each substitution is
            # independent, returns to that same policy and settles every message.
            counterfactuals = []
            assert name == 'history'
            for prefix in info['nominations']:
                revised, alternative = run(records, profile, 'history', force=prefix)
                counterfactuals.append(compare_branch(prefix, rows, info, revised, alternative))
        summary['fork_count'] = len(counterfactuals)
        json_file(directory / 'summary.json', summary)
        json_file(directory / 'forks.json', counterfactuals)
        for item in directory.iterdir():
            item.replace(path / item.name)
    print(f'{profile}: {len(records)} inputs, {len(counterfactuals)} same-prefix branches', flush=True)


def self_test():
    # No production traffic enters the boundary checks.
    state = Demand(100)
    state.observe(100, 90, 'sr', 0, 1)
    assert state.estimate() == (1, 'sr')
    state.commit(120)
    assert state.estimate()[0] == 0
    state.observe(130, 125, 'sr', 1, 1)
    assert state.estimate() == (1, 'sr')  # fresh nonempty request after a probe
    state.observe(132, 120, 'bsr', 1, bsr_index(0, 5))
    assert state.estimate() == (1, 'sr')  # delayed older BSR cannot hide the newer SR
    state.observe(150, 140, 'bsr', 1, bsr_index(150, 5))
    assert state.estimate()[1] == 'bsr'
    events = [Record(mira.HEAT, g, 0, 1000, g, 40 * MS) for g in range(3)]
    events.extend(Record(mira.MONITOR, 10 + g, 0, 5000, g, 75 * MS) for g in range(3))
    events.append(Record(mira.HEAT, 99, 24 * MS, 100, 0, 49 * MS))
    for policy in MODES:
        rows, info = run(events, 'native', policy, source_end=50 * MS, drain_end=120 * MS, gateways=3)
        assert len(rows) == len(events) and all(r['end_ns'] >= r['last_packet_port_ns'] for r in rows.values())
        assert info['costs']['CCE_charged'] == info['costs']['grants'] * 4
        dense, dense_info = run(events, 'native', policy, source_end=50 * MS, drain_end=120 * MS, gateways=3,
                                skip_idle=False)
        assert dense == rows and all(info[k] == dense_info[k] for k in
                                     ('costs', 'contention', 'source_costs', 'drain_costs', 'grants_by_gateway'))
    assert len(info['nominations']) >= 1
    for p in info['nominations']:
        arm, revised = run(events, 'native', 'history', force=p, source_end=50 * MS, drain_end=120 * MS, gateways=3)
        branch = compare_branch(p, rows, info, arm, revised)
        assert len(branch['next_batches']) == 5
        assert branch['next_batches'][0]['baseline']['at_cut'] == branch['next_batches'][0]['alternative']['at_cut']
        assert branch['changed_messages']
    q = DataPlane([Record(mira.MONITOR, 2, 0, 300, 0, MS),
                   Record(mira.HEAT, 3, 0, 100, 0, MS)], 1)
    q.release(0)
    assert q.serve(0, 200, 1000) == 200
    assert len(q.packets) == 1 and q.packets[0].msg.key == 3
    print('Gateway tests passed (toy traffic only).', flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', type=Path)
    p.add_argument('--out', type=Path)
    p.add_argument('--profiles', nargs='+', choices=PROFILES, default=list(PROFILES))
    p.add_argument('--self-test', action='store_true')
    args = p.parse_args()
    if args.self_test:
        self_test()
        return
    if args.source is None or args.out is None:
        p.error('--source and --out are required')
    records = read_source(args.source)
    source_sha = hashlib.sha256(args.source.read_bytes()).hexdigest()
    for profile in args.profiles:
        run_profile(records, profile, args.out / profile, source_sha)


if __name__ == '__main__':
    main()
