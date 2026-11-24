"""Development comparison of public gateway scheduling and periodic-service debt."""
from __future__ import annotations

import argparse
from collections import Counter
import gzip
import hashlib
import json
import os
import tempfile
from pathlib import Path

from r20_6g_tsn.research.workcell_service_debt import PeriodicServiceDebt
from tools import replay_workcell_gateways as core
from tools import replay_workcell_residual as residual


ARTIFACTS = Path(__file__).resolve().parents[1] / 'r20_6g_tsn/artifacts'
SOURCE = ARTIFACTS / 'workcell_gateways_v1_20261115'
BACKGROUND = ARTIFACTS / 'workcell_residual_v1_20261115'
DEST = ARTIFACTS / 'workcell_service_debt_v1'
REPORT_BYTES = core.mira.Message(core.mira.MONITOR, 0, 0, 100_000).radio_bytes


def net_capacity(prbs, mcs):
    return core.calculate_tbs(132 * prbs, *core.MCS_TABLE_1[mcs])[0] // 8 - core.mira.TB_HEAD


NATIVE = net_capacity(51, 7)
LOW = net_capacity(106, 7)
HIGH = net_capacity(106, 28)
MATCHED = net_capacity(106, 20)


def slot_capacity(profile, gw, batch):
    if profile == 'native':
        return NATIVE
    if profile == 'wide':
        return HIGH
    if profile == 'matched':
        return MATCHED
    if profile not in ('swing0', 'swing1'):
        raise ValueError(profile)
    high = (batch + gw * 10 // core.GATEWAYS) % 10 >= 5
    return HIGH if high == (profile == 'swing0') else LOW


class GrantDemand(core.Demand):
    """Keep the actual sum of commitments between aggregate buffer reports."""

    def __init__(self, capacity):
        super().__init__(capacity)
        self.capacity_by_serial = [0]

    def commit_capacity(self, start_ns, capacity):
        self.capacity_by_serial.append(self.capacity_by_serial[-1] + capacity)
        self.commit(start_ns)

    def capacity_after_bsr(self):
        return self.capacity_by_serial[-1] - self.capacity_by_serial[self.bsr_serial]


class Controller:
    def __init__(self, profile, policy, forced=None):
        if policy not in ('round_robin', 'history', 'capacity', 'debt'):
            raise ValueError(policy)
        self.profile, self.policy = profile, policy
        self.constant_capacity = {'native': NATIVE, 'wide': HIGH, 'matched': MATCHED}.get(profile)
        self.booked_capacities = Counter()
        self.forced = forced
        self.intervened = False
        self.nominations = {}
        self.disagreements = 0
        self.contested_last_slots = 0
        self.interval_reversals = 0
        self.first_interval_reversal = None
        self.interval_examples = {}
        self.last_cut = None
        self.committed = {}
        self.commitment_hash = hashlib.sha256(b'workcell-public-capacities-v1\n')

    def make_demands(self, gateways, capacity):
        self.books = [PeriodicServiceDebt(core.SECOND, 60 * core.SECOND, 500 * core.MS,
                                          REPORT_BYTES, core.SOURCE_END) for _ in range(gateways)]
        self.peak = {'native': NATIVE, 'matched': MATCHED}.get(self.profile, HIGH)
        return [GrantDemand(capacity) for _ in range(gateways)]

    def capacity(self, gateway, batch):
        return slot_capacity(self.profile, gateway, batch)

    def issue(self, gw, serial, start, capacity, due):
        self.books[gw].issue(serial, start, capacity, due)
        self.booked_capacities[capacity] += 1
        self.commitment_hash.update(f'{gw}/{serial}/{start}/{capacity}/{due}\n'.encode())
        self.committed[gw] = self.committed.get(gw, 0) + capacity

    def observe_bsr(self, gw, public, sample, serial, index):
        self.books[gw].observe_bsr(public, sample, serial, index)

    def choose(self, cut, pos, last_free, candidates, states, prefix_hash):
        if self.last_cut != cut:
            self.last_cut = cut
            self.committed.clear()
        if not candidates:
            return None
        if self.policy == 'round_robin':
            return candidates[0]
        by_history = sorted(candidates, key=lambda gw: states[gw].priority_time())
        if self.policy == 'history':
            return by_history[0]
        batch = cut // core.PERIOD
        baseline = max(by_history, key=lambda gw: min(self.capacity(gw, batch), states[gw].estimate()[0]))
        if pos != last_free or len(candidates) < 2:
            return baseline

        self.contested_last_slots += 1
        gaps = {}
        upper_gaps = {}
        intervals = {}
        for gw in candidates:
            book = self.books[gw].snapshot(cut)
            if book.deadline_ns is None or cut >= book.deadline_ns or not book.remaining_upper:
                continue
            # Whole future batches whose last radio output could still reach the port.
            last_ready = cut + core.POSITION_OFFSETS[-1] + core.SLOT + core.FEEDBACK
            whole_batches = max(0, (book.deadline_ns - 1 - last_ready) // core.PERIOD)
            fair_slots = (2 * whole_batches + len(states) - 1) // len(states)
            budget = fair_slots * self.peak + self.committed.get(gw, 0)
            gap, upper_gap = book.capacity_shortfall(budget)
            if book.remaining_lower and gap:
                gaps[gw] = gap
            if upper_gap:
                upper_gaps[gw] = upper_gap
                intervals[gw] = [book.remaining_lower, book.remaining_upper, book.older_lower,
                                 book.older_upper, self.committed.get(gw, 0), fair_slots]
        def preferred(scores):
            return max(by_history, key=lambda gw: (scores.get(gw, 0),
                       min(self.capacity(gw, batch), states[gw].estimate()[0])))

        chosen = preferred(gaps)
        upper_choice = preferred(upper_gaps)
        if upper_choice != chosen:
            self.interval_reversals += 1
            block = batch // core.SEGMENT
            if cut < core.SOURCE_END and block not in self.interval_examples:
                self.interval_examples[block] = dict(batch=batch, position=pos, lower_choice=chosen,
                    upper_choice=upper_choice, lower_gaps=gaps, upper_gaps=upper_gaps,
                    base=baseline, intervals=intervals, public_sha256=prefix_hash.hexdigest(),
                    booked_capacities_sha256=self.commitment_hash.hexdigest())
                if self.first_interval_reversal is None:
                    self.first_interval_reversal = self.interval_examples[block]
        if chosen != baseline:
            self.disagreements += 1
            block = batch // core.SEGMENT
            if cut < core.SOURCE_END and block not in self.nominations:
                self.nominations[block] = dict(batch=batch, position=pos, base=baseline, alternative=chosen,
                    public_sha256=prefix_hash.hexdigest(), candidates=list(candidates),
                    booked_capacities_sha256=self.commitment_hash.hexdigest(),
                    shortfall_lower=gaps, intervals=intervals)
        if self.forced and (batch, pos) == (self.forced['batch'], self.forced['position']):
            if 'bound' in self.forced:
                if (baseline, chosen, upper_choice, prefix_hash.hexdigest(), self.commitment_hash.hexdigest()) != (
                        self.forced['base'], self.forced['lower_choice'], self.forced['upper_choice'],
                        self.forced['public_sha256'], self.forced['booked_capacities_sha256']):
                    raise AssertionError('interval test lost its common public prefix')
                self.intervened = True
                return {'lower': chosen, 'upper': upper_choice}[self.forced['bound']]
            if (baseline, chosen, prefix_hash.hexdigest(), self.commitment_hash.hexdigest()) != (
                    self.forced['base'], self.forced['alternative'], self.forced['public_sha256'],
                    self.forced['booked_capacities_sha256']):
                raise AssertionError('paired intervention lost its common public prefix')
            self.intervened = True
            return chosen
        return chosen if self.policy == 'debt' else baseline


def execute(records, profile, policy, mask, forced=None):
    controller = Controller(profile, policy, forced)
    base = 'native' if profile == 'native' else 'wide'
    rows, info = core.run(records, base, 'controlled', occupied=mask, controller=controller)
    if forced and not controller.intervened:
        raise AssertionError('registered branch missing')
    return rows, info['costs'], controller


def describe(rows, costs):
    return {'async': core.delivery(row for row in rows.values() if row['flow'] == 'async'),
            'periodic_by_gateway': residual.periodic_contract(rows), 'costs': costs,
            'open_vs_gate': {kind: {
                direction: [k for k, row in rows.items() if row['flow'] == kind and
                            row['timely'] == gate_ok and row['open_timely'] != gate_ok]
                for direction, gate_ok in [('gated_only', True), ('open_only', False)]}
                for kind in core.CLASSES}}


def delta_cost(a, b):
    return {k: b[k] - v for k, v in a.items() if b[k] != v}


def verify_archive(rows, costs, directory, policy):
    summary = json.loads((directory / 'summary.json').read_text(encoding='utf8'))['policies'][policy]
    if summary['costs'] != costs:
        raise AssertionError('original resource accounts differ')
    seen = set()
    with gzip.open(directory / 'messages.jsonl.gz', 'rt', encoding='utf8') as stream:
        for line in stream:
            entry = json.loads(line)
            if entry.pop('policy') != policy:
                continue
            entry.pop('profile')
            identity = entry['id']
            if rows[identity] != entry or identity in seen:
                raise AssertionError(f'original message mismatch: {identity}')
            seen.add(identity)
    if rows.keys() != seen:
        raise AssertionError('archive has a different source')


def compare(segment, profile, background):
    source_file = SOURCE / f'source_{segment}.csv'
    records = core.read_source(source_file)
    directory = SOURCE / segment / profile
    mask = None
    if background:
        filename = 'nist.bin' if background == 'nist' else f'agv_{segment}.bin'
        mask = (BACKGROUND / 'inputs' / filename).read_bytes()
        directory = BACKGROUND / background / segment
    arms = {}
    output = {'segment': segment, 'profile': profile, 'background': background,
              'source_sha256': hashlib.sha256(source_file.read_bytes()).hexdigest(),
              'occupancy_sha256': hashlib.sha256(mask).hexdigest() if mask else None,
              'policies': {}, 'verified_legacy': [], 'branches': []}
    for policy in ('round_robin', 'history', 'capacity', 'debt'):
        rows, costs, controller = execute(records, profile, policy, mask)
        arms[policy] = rows, costs
        output['policies'][policy] = describe(rows, costs)
        output['policies'][policy]['grants_by_capacity_B'] = dict(controller.booked_capacities)
        if policy in ('round_robin', 'history') and profile in ('native', 'wide'):
            verify_archive(rows, costs, directory, policy)
            output['verified_legacy'].append(policy)
        if policy == 'capacity':
            nominations = controller.nominations
            output['base_path_disagreements'] = controller.disagreements
            output['contested_last_slots'] = controller.contested_last_slots
            output['interval_reversals'] = controller.interval_reversals
            output['first_interval_reversal'] = controller.first_interval_reversal
    base, old_cost = arms['capacity']
    output['debt_vs_capacity'] = residual.paired_endpoints(base, arms['debt'][0])
    output['cost_delta'] = delta_cost(old_cost, arms['debt'][1])
    for nomination in nominations.values():
        rows, costs, _ = execute(records, profile, 'capacity', mask, nomination)
        output['branches'].append({'prefix': nomination, 'flips': residual.paired_endpoints(base, rows),
                                   'periodic_by_gateway': residual.periodic_contract(rows),
                                   'cost_delta': delta_cost(old_cost, costs)})
    return output


def prediction_trigger():
    """Q1 only: do interval-induced ranking changes affect completed messages?"""
    records = core.read_source(SOURCE / 'source_q1.csv')
    cases = {}
    for profile, bg in [('native', None), ('wide', None), ('wide', 'agv'), ('wide', 'nist'),
                        ('matched', None), ('swing0', None), ('swing1', None)]:
        mask = None
        if bg:
            name = 'agv_q1.bin' if bg == 'agv' else 'nist.bin'
            mask = (BACKGROUND / 'inputs' / name).read_bytes()
        _, _, ctrl = execute(records, profile, 'capacity', mask)
        probes = []
        for witness in ctrl.interval_examples.values():
            paths = {}
            for bound in ('lower', 'upper'):
                rows, costs, _ = execute(records, profile, 'capacity', mask, dict(witness, bound=bound))
                paths[bound] = (rows, costs)
            lo, lc = paths['lower']
            hi, hc = paths['upper']
            probes.append(dict(prefix=witness, upper_minus_lower=residual.paired_endpoints(lo, hi),
                               lower_contract=residual.periodic_contract(lo),
                               upper_contract=residual.periodic_contract(hi), cost_delta=delta_cost(lc, hc)))
        cases[f'{profile}/{bg or "none"}'] = dict(contested_last_slots=ctrl.contested_last_slots,
                                                   reversals=ctrl.interval_reversals, probes=probes)
    return {'segment': 'q1', 'cases': cases}


def publish_or_verify(path, result):
    """Publish a complete receipt once; a repeat verifies the existing payload."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile('w', dir=path.parent, delete=False, encoding='utf8') as tmp:
        temp_path = Path(tmp.name)
    try:
        with temp_path.open('w', encoding='utf8') as stream:
            json.dump(result, stream, ensure_ascii=False, allow_nan=False, separators=(',', ':'))
        try:
            os.link(temp_path, path)
        except FileExistsError:
            if json.loads(path.read_text(encoding='utf8')) != json.loads(temp_path.read_text(encoding='utf8')):
                raise ValueError(f'{path} differs from this replay; use --output for a new receipt')
    finally:
        temp_path.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=DEST / 'comparison.json')
    parser.add_argument('--q1-interval-forks', action='store_true')
    args = parser.parse_args()
    if args.q1_interval_forks:
        if args.output == DEST / 'comparison.json':
            args.output = DEST / 'q1_interval_forks.json'
        publish_or_verify(args.output, prediction_trigger())
        return
    cases = []
    for segment in ('q1', 'q3'):
        for profile, background in [('native', None), ('wide', None), ('wide', 'agv'),
                                    ('wide', 'nist'), ('matched', None),
                                    ('swing0', None), ('swing1', None)]:
            result = compare(segment, profile, background)
            cases.append(result)
            print(segment, profile, background, 'prefixes', len(result['branches']), flush=True)
    publish_or_verify(args.output, {'capacity_bytes': {'low': LOW, 'high': HIGH, 'matched': MATCHED},
                                    'cases': cases})


if __name__ == '__main__':
    main()
