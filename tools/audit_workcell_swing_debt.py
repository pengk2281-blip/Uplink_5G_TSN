"""Verify the ledger on eight already-evaluated variable-capacity trajectories.

Each check is one gateway on the public menu of one unmasked scheduling position.
A gateway considered for both slots is counted twice. Unlike audit.json's fixed
profiles, this is not a census over nine gateways at every batch boundary.
"""
from __future__ import annotations

import argparse
from collections import Counter, deque
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

from tools import replay_workcell_service_debt as experiment
from tools.audit_workcell_service_debt import check_contract, check_radio_truth

core = experiment.core


def verify(records, case, policy):
    # This evaluator owns the private queues. The deployed Controller only sees
    # ordinary core callbacks. Quantities from Physical are never passed back.
    physical = None
    sampled_total = {}
    cumulative = Counter()
    confirmed_at_sample = Counter()
    commitments = [deque() for _ in range(core.GATEWAYS)]
    counts = Counter()

    class Physical(core.DataPlane):
        def __init__(self, source, gateways):
            super().__init__(source, gateways)
            nonlocal physical
            physical = self

        def serve(self, gw, capacity, ready):
            before = self.bytes[gw][1]
            taken = super().serve(gw, capacity, ready)
            cumulative[gw] += before - self.bytes[gw][1]
            if taken:
                sampled_total[gw, ready - core.SLOT - core.FEEDBACK] = cumulative[gw]
            return taken

    base = experiment.Controller(case['profile'], policy)
    # Two controllers receive identical public events; only the uninstrumented
    # base proposes actions. The second ledger is queried after each choice.
    observer = experiment.Controller(case['profile'], policy)

    class Audited:
        profile = base.profile
        constant_capacity = base.constant_capacity

        def make_demands(self, gateways, capacity):
            observer.make_demands(gateways, capacity)
            return base.make_demands(gateways, capacity)

        def capacity(self, gw, batch):
            return base.capacity(gw, batch)

        def issue(self, gw, serial, start, capacity, due):
            base.issue(gw, serial, start, capacity, due)
            observer.books[gw].issue(serial, start, capacity, due)
            commitments[gw].append((due, capacity))

        def observe_bsr(self, gw, public, sample, serial, index):
            base.observe_bsr(gw, public, sample, serial, index)
            observer.books[gw].observe_bsr(public, sample, serial, index)
            confirmed_at_sample[gw] = sampled_total.pop((gw, sample))

        def choose(self, cut, position, last_free, candidates, states, prefix):
            chosen = base.choose(cut, position, last_free, candidates, states, prefix)
            for gw in candidates:
                snapshot = observer.books[gw].snapshot(cut)
                check_radio_truth(physical, gw, snapshot, cut)
                if snapshot.release_ns is not None:
                    older_bytes = ((snapshot.release_ns-core.SECOND) // (60*core.SECOND)
                                   * experiment.REPORT_BYTES)
                    truth = max(0, confirmed_at_sample[gw] - older_bytes)
                    assert snapshot.confirmed_lower <= truth <= snapshot.confirmed_upper
                queue = commitments[gw]
                while queue and queue[0][0] < cut:
                    queue.popleft()
                assert snapshot.pending_count == len(queue)
                assert snapshot.pending_capacity == sum(capacity for _, capacity in queue)
                if position == 1:
                    assert base.committed.get(gw, 0) <= snapshot.pending_capacity
                counts['eligible_gateway_positions'] += 1
                counts['with_pending'] += bool(queue)
            return chosen

    with patch.object(core, 'DataPlane', Physical):
        rows, info = core.run(records, 'wide', 'controlled', controller=Audited())
    assert not sampled_total
    measured = experiment.describe(rows, info['costs'])
    measured['grants_by_capacity_B'] = dict(base.booked_capacities)
    measured = json.loads(json.dumps(measured))
    assert measured == case['policies'][policy], (case['segment'], case['profile'], policy)
    return {'segment': case['segment'], 'profile': case['profile'], 'policy': policy,
            'message_count': len(rows), **counts}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=experiment.DEST / 'swing_audit.json')
    args = parser.parse_args()
    comparison = experiment.DEST / 'comparison.json'
    results = []
    for case in json.loads(comparison.read_text(encoding='utf-8'))['cases']:
        if case['profile'] not in ('swing0', 'swing1') or case['background'] is not None:
            continue
        source = experiment.SOURCE / f"source_{case['segment']}.csv"
        assert hashlib.sha256(source.read_bytes()).hexdigest() == case['source_sha256']
        records = core.read_source(source)
        check_contract(records)
        for policy in ('capacity', 'debt'):
            results.append(verify(records, case, policy))
    assert len(results) == 8
    assert {(r['segment'], r['profile'], r['policy']) for r in results} == {
        (seg, prof, rule) for seg in ('q1', 'q3') for prof in ('swing0', 'swing1')
        for rule in ('capacity', 'debt')}
    total = {key: sum(r[key] for r in results) for key in ('eligible_gateway_positions', 'with_pending')}
    payload = {'comparison_sha256': hashlib.sha256(comparison.read_bytes()).hexdigest(),
               'denominator': 'eligible gateways at each scheduling position, counted separately per trajectory',
               'scope': 'complete 600s source and 5s drain; public ledger shadow after the frozen choice',
               'checks': ['current and older FIFO bounds', 'as-of-public-BSR service bounds',
                          'pending grant count and capacity with strict feedback clock',
                          'archived policy endpoint summaries and all resource counts'],
               'runs': results, 'total': total}
    output = json.dumps(payload, indent=2) + '\n'
    if args.output.exists():
        if args.output.read_text(encoding='utf-8') != output:
            raise ValueError('Existing audit differs; use --output for a separate comparison.')
    else:
        with args.output.open('x', encoding='utf-8') as stream:
            stream.write(output)
    print(json.dumps(total))


if __name__ == '__main__':
    main()
