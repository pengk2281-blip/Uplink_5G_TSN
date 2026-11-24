"""Matched-capacity gateway comparison with a preconfigured interruption for G0."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import json
from pathlib import Path

from tools import replay_workcell_service_debt as replay

core = replay.core
TARGET = 0
GAP_PERIOD = 40 * core.MS
GAP_LENGTH = 6 * core.MS
GAP_ADVANCE = core.MS // 2
PRIMARY_OFFSET = 8
PATTERN_BATCHES = GAP_PERIOD // core.PERIOD
DEST = replay.ARTIFACTS / 'workcell_known_gap_v1'


class Calendar:
    """Periodic RF absence starts MGTA before the configured integer-ms offset."""

    def __init__(self, offset_ms):
        if offset_ms is not None and not 0 <= offset_ms < 40:
            raise ValueError('expected a registered RRC offset 0 through 39 ms')
        self.offset_ms = offset_ms
        self.offset = None if offset_ms is None else offset_ms * core.MS - GAP_ADVANCE
        self.menu = []
        self.request = []
        for batch in range(PATTERN_BATCHES):
            cut = batch * core.PERIOD
            # The registered half-ms gap boundaries never cut the half-ms
            # control slot. The +0.5 ms DCI must be receivable by this UE.
            control = self.available(cut + core.kj1.CONTROL)
            self.menu.append(tuple(control and self.available(cut + offset)
                                   for offset in core.POSITION_OFFSETS))
            self.request.append(self.available(cut + core.POSITION_OFFSETS[1]))

    def available(self, slot_start):
        if self.offset is None:
            return True
        phase = (slot_start - self.offset) % GAP_PERIOD
        return phase >= GAP_LENGTH and phase + core.SLOT <= GAP_PERIOD

    def sr_available(self, gateway, cut):
        return gateway != TARGET or self.request[(cut // core.PERIOD) % PATTERN_BATCHES]

    def describe(self):
        blocked = [not any(menu) for menu in self.menu]
        streaks = Counter()
        for index, flag in enumerate(blocked):
            if flag and not blocked[index - 1]:
                size = 1
                while size < len(blocked) and blocked[(index + size) % len(blocked)]:
                    size += 1
                streaks[size] += 1
        return dict(offset_ms=self.offset_ms, period_ms=40, mgta_ms=0.5,
                    duration_ms=0 if self.offset is None else 6,
                    available_U0_U1=self.menu, available_SR=self.request,
                    unavailable_batch_run_histogram_per_40ms=streaks)


@lru_cache(maxsize=2)
def earliest_periodic_end_offset(pos):
    msg = core.mira.Message(core.mira.MONITOR, 0, 0, 100_000)
    tail = (msg.size - 1) % core.mira.MTU_PAYLOAD + 1
    packet = core.mira.Packet(msg, 0, tail, core.POSITION_OFFSETS[pos] + core.SLOT + core.FEEDBACK)
    return core.mira.transmit_port([packet], core.GATE, 'work_conserving')[(msg.key, 0)]


class Controller(replay.Controller):
    def __init__(self, calendar, proactive, forced=None):
        super().__init__('matched', 'history')
        self.calendar = calendar
        self.proactive = proactive
        self.forced_witness = forced
        self.applies = Counter()
        self.conflicts = Counter()
        self.displaced = Counter()
        self.probes = {}

    def choose(self, cut, pos, last_free, candidates, states, public_hash):
        if self.last_cut != cut:
            self.last_cut = cut
            self.committed.clear()
        batch = cut // core.PERIOD
        pattern = batch % PATTERN_BATCHES
        menu = self.calendar.menu[pattern]
        legal = [g for g in candidates if g != TARGET or menu[pos]]
        if not legal:
            return None
        waiting = min(legal, key=lambda g: states[g].priority_time())
        last_target_slot = menu[pos] and not any(menu[pos + 1:])
        if (TARGET not in legal or not last_target_slot or self.committed.get(TARGET, 0)
                or any(self.calendar.menu[(pattern + 1) % PATTERN_BATCHES])):
            return waiting
        debt = self.books[TARGET].snapshot(cut)
        if (debt.deadline_ns is None or not debt.remaining_lower
                or cut + earliest_periodic_end_offset(pos) > debt.deadline_ns):
            return waiting
        block = batch // core.SEGMENT
        self.applies[block] += 1
        if waiting == TARGET:
            return waiting
        self.conflicts[block] += 1
        self.displaced[waiting] += 1
        perform_probe = (self.forced_witness is not None and
                         (batch, pos) == (self.forced_witness['batch'], self.forced_witness['position']))
        if (self.calendar.offset_ms == PRIMARY_OFFSET and block not in self.probes) or perform_probe:
            witness = dict(batch=batch, position=pos, waiting=waiting, periodic=TARGET,
                           candidates=legal, lower_B=debt.remaining_lower, upper_B=debt.remaining_upper,
                           pending_count=debt.pending_count, deadline_ns=debt.deadline_ns,
                           waiting_public=states[waiting].snapshot(), target_public=states[TARGET].snapshot(),
                           public_sha256=public_hash.hexdigest(), commitments_sha256=self.commitment_hash.hexdigest())
            if perform_probe:
                if witness != self.forced_witness or self.intervened:
                    raise AssertionError('divergence at registered common prefix')
                self.intervened = True
                return TARGET
            self.probes[block] = witness
        return TARGET if self.proactive else waiting

    def issue(self, gw, serial, start, capacity, due):
        batch, offset = divmod(start, core.PERIOD)
        pos = core.POSITION_OFFSETS.index(offset)
        if gw == TARGET and not self.calendar.menu[batch % PATTERN_BATCHES][pos]:
            raise AssertionError('grant issued inside the configured interruption')
        super().issue(gw, serial, start, capacity, due)


@dataclass
class Run:
    rows: dict
    info: dict
    controller: Controller


def execute(records, calendar, proactive=False, forced=None):
    controller = Controller(calendar, proactive, forced)
    withheld = 0

    def allow_positive_request(gateway, cut):
        nonlocal withheld
        allowed = calendar.sr_available(gateway, cut)
        if not allowed:
            withheld += 1
        return allowed

    rows, info = core.run(records, 'wide', 'controlled', controller=controller,
                          sr_available=allow_positive_request)
    info['positive_requests_withheld_by_gap'] = withheld
    if forced is not None and not controller.intervened:
        raise AssertionError('registered prefix not reached')
    return Run(rows, info, controller)


def periodic_slack(rows):
    by_gateway = {}
    for identity, row in rows.items():
        if row['flow'] == 'periodic':
            by_gateway.setdefault(row['gateway'], []).append(dict(
                id=identity, deadline_ns=row['deadline_ns'], slack_ns=row['deadline_ns'] - row['end_ns']))
    return by_gateway


def describe(run):
    summary = replay.describe(run.rows, run.info['costs'])
    summary.update(applicable_by_block=run.controller.applies,
                   conflicts_by_block=run.controller.conflicts,
                   waiting_first_during_conflicts_by_gateway=run.controller.displaced,
                   positive_requests_withheld_by_gap=run.info['positive_requests_withheld_by_gap'],
                   periodic_deadline_slack_by_gateway=periodic_slack(run.rows),
                   grants_by_gateway=run.info['grants_by_gateway'],
                   positive_SR_by_gateway=run.info['positive_SR_by_gateway'])
    return summary


def differences(left, right):
    effects = replay.residual.paired_endpoints(left.rows, right.rows)
    changed = sorted({i for outlet in effects.values() for flow in outlet.values()
                      for name in ('gained', 'lost') for i in flow[name]})
    withheld_delta = right.info['positive_requests_withheld_by_gap'] - left.info['positive_requests_withheld_by_gap']
    return dict(flips=effects, cost_delta=replay.delta_cost(left.info['costs'], right.info['costs']),
                withheld_requests_delta=withheld_delta,
                flipped_endpoints={i: [left.rows[i]['gateway'], left.rows[i]['born_ns'],
                                       left.rows[i]['deadline_ns'], left.rows[i]['end_ns'],
                                       right.rows[i]['end_ns']] for i in changed})


def compare(segment):
    source = replay.SOURCE / f'source_{segment}.csv'
    records = core.read_source(source)
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    archive = json.loads((replay.DEST / 'comparison.json').read_text(encoding='utf8'))
    old, = (case for case in archive['cases'] if case['segment'] == segment and
            case['profile'] == 'matched' and case['background'] is None)
    anchor = execute(records, Calendar(None))
    summary = replay.describe(anchor.rows, anchor.info['costs'])
    # Compare the common metrics and all original resource keys. Extra counters
    # specific to the SR gate, if provided by the executor, must be zero here.
    expected = old['policies']['history']
    for field in ('async', 'periodic_by_gateway', 'open_vs_gate'):
        if summary[field] != expected[field]:
            raise AssertionError(f'no-gap matched baseline differs: {field}')
    if digest != old['source_sha256'] or any(summary['costs'].get(k) != v
                                              for k, v in expected['costs'].items()):
        raise AssertionError('no-gap source or original costs differ')
    for field in summary['costs'].keys() - expected['costs'].keys():
        if summary['costs'][field]:
            raise AssertionError(f'unexpected charged no-gap cost: {field}')
    cases = []
    for offset in range(40):
        calendar = Calendar(offset)
        history = execute(records, calendar)
        advanced = execute(records, calendar, proactive=True)
        case = dict(calendar=calendar.describe(), history=describe(history), proactive=describe(advanced),
                    gap_effect_on_history=differences(anchor, history), proactive_minus_history=differences(history, advanced))
        if offset == PRIMARY_OFFSET:
            case['prefix_forks'] = []
            for block, witness in sorted(history.controller.probes.items()):
                alt = execute(records, calendar, forced=witness)
                cut = witness['batch'] * core.PERIOD
                current = {}
                for identity, row in history.rows.items():
                    if row['flow'] == 'periodic' and row['born_ns'] <= cut < row['deadline_ns']:
                        current[row['gateway']] = dict(id=identity, deadline_ns=row['deadline_ns'],
                            before_slack_ns=row['deadline_ns'] - row['end_ns'],
                            after_slack_ns=row['deadline_ns'] - alt.rows[identity]['end_ns'])
                case['prefix_forks'].append(dict(block=block, prefix=witness, **differences(history, alt),
                                                affected_period_reports=current,
                                                periodic_by_gateway=replay.residual.periodic_contract(alt.rows)))
        cases.append(case)
    return dict(segment=segment, source_sha256=digest, no_gap_history=describe(anchor), cases=cases)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--segment', choices=('q1', 'q3'))
    parser.add_argument('--output-dir', type=Path, default=DEST)
    args = parser.parse_args()
    for segment in [args.segment] if args.segment else ['q1', 'q3']:
        result = compare(segment)
        args.output_dir.mkdir(exist_ok=True, parents=True)
        path = args.output_dir / f'{segment}.json'
        receipt = json.dumps(result, ensure_ascii=False, allow_nan=False, separators=(',', ':')) + '\n'
        if path.exists():
            if path.read_text(encoding='utf8') != receipt:
                raise ValueError(f'archived result differs: {path}')
        else:
            with path.open('x', encoding='utf8', newline='\n') as stream:
                stream.write(receipt)
        print(segment, 'offsets', len(result['cases']), 'offset-8 forks',
              len(result['cases'][PRIMARY_OFFSET]['prefix_forks']), flush=True)


if __name__ == '__main__':
    main()
