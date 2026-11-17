"""Reproduce the common-prefix industrial HARQ diagnostic (no learned policy)."""
import argparse
from collections import Counter
import csv
from fractions import Fraction
import gzip
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from r20_6g_tsn.research import kj1_industrial_event_harq_v1 as h
from r20_6g_tsn.research.kj1_industrial_flow_profile_v1 import make_traffic
from tools import check_industrial_oai_trace as oai

OUT = ROOT / 'r20_6g_tsn/artifacts/kj1_industrial_event_harq_v1_20261114'
PROFILE = h.air.Profile.create('control', 7)
RULES = ('retry_first', 'lookahead')


def source_counts(raw):
    pending, previous = {}, {}
    counts = Counter()
    for now, kind, (ue, slot, pid, round_no, tbs) in oai.parse(raw):
        key = ue, slot, pid, tbs
        if kind == 'pusch.sched':
            if key in pending and now - pending[key][0] < 5120000:
                raise ValueError('ambiguous physical attempt in source')
            pending[key] = now, round_no
            counts['grants'] += 1
            continue
        issued = pending.pop(key, None)
        if issued is None or not 0 <= now - issued[0] < 5120000:
            counts['unmatched_phy'] += 1
            continue
        stamp, r = issued
        bad = kind == 'phy.nok'
        counts['matched'] += 1
        counts['phy_round_differs'] += r != round_no
        if r == 0:
            counts['first'] += 1
            counts['first_fail'] += bad
        if r == 1:
            last = previous.get((ue, pid))
            if last and last[:3] == (0, tbs, True) and 0 <= stamp - last[3] < 5120000:
                counts['linked_second'] += 1
                counts['linked_second_fail'] += bad
            else:
                counts['unlinked_second'] += 1
        previous[ue, pid] = r, tbs, bad, now
    counts['unmatched_grant'] = counts['grants'] - counts['matched']
    return dict(sorted(counts.items()))


def calibrate(directory, output):
    registered = json.loads(oai.OUT.read_text('utf-8'))
    rows = []
    index = None
    for i, (name, old) in enumerate(sorted(registered.items())):
        if directory:
            raw = (directory / f'bs_{i}.lseq').read_bytes()
        else:
            if index is None:
                index = oai.archive_index()
            raw = oai.fetch_entry(index[name])
        digest = hashlib.sha256(raw).hexdigest()
        if digest != old['sha256']:
            raise ValueError('original source hash mismatch')
        rows.append(dict(file=name, sha256=digest, counts=source_counts(raw)))
    output.write_text(json.dumps(rows, indent=2) + '\n', encoding='utf-8')


def failure_rates(rows):
    counts = Counter()
    for row in rows:
        counts.update(row['counts'])
    return (Fraction(counts['first_fail'], counts['first']),
            Fraction(counts['linked_second_fail'], counts['linked_second']))


def action(g):
    return [g.ue, g.slot, g.rb, g.width, g.pid, g.ndi, int(g.retry)]


def public_record(s):
    def reqs(items):
        return {u: [r.first_us, r.low_us, r.high_us] for u, r in items.items()}
    return dict(clock_cutoff_ns=s.tick - s.clock.freeze_us * h.air.US,
                history=s.history_digest.hex(), requests=reqs(s.pending),
                retries=reqs(s.retry_requests), last_rx=dict(s.last_rx),
                in_flight=[action(g) for g in s.inflight_at_start],
                menu=[action(g) for g in s.legal_actions()])


class Controller:
    def __init__(self, rule, switch=None, audit=False):
        self.rule, self.switch, self.audit = rule, switch, audit
        self.tick = None
        self.actions = ()
        self.divergences = {}
        self.mix_batches = 0

    def choose(self, state):
        if state.tick != self.tick:
            self.tick = state.tick
            batch = self.tick // h.air.CYCLE
            self.actions = h.plan(state, self.rule)
            menu = state.legal_actions()
            if state.retry_requests and any(not g.retry for g in menu):
                self.mix_batches += 1
            if state.retry_requests and (self.audit or batch == self.switch):
                alt = h.plan(state, 'lookahead')
                if self.actions != alt:
                    self.divergences[batch] = dict(public=public_record(state),
                                                  base=list(map(action, self.actions)),
                                                  alt=list(map(action, alt)))
                if batch == self.switch:
                    if batch not in self.divergences:
                        raise ValueError('branch does not differ at matched prefix')
                    self.actions = alt
        if not self.actions:
            return None
        g, *rest = self.actions
        self.actions = tuple(rest)
        if g not in state.legal_actions():
            raise ValueError('invalid selected plan')
        return g


def execute(messages, radio, clock, rule, switch=None, audit=False):
    ctrl = Controller(rule, switch, audit)
    ep = h.Episode(PROFILE, messages, ctrl, clock, radio)
    while not ep.complete:
        ep.step()
    journal = ep.result()
    return capture(ep, journal, messages, ctrl.mix_batches, ctrl.divergences)


def capture(ep, journal, messages, mixed_batches, divergences):
    runtime = ep.runtime
    a = runtime.attempts
    cost = runtime.resource.copy()
    if (cost['dci_cce'] != 4 * len(a) or cost['dg_reserved_prb_symbols'] != 180 * len(a) or
            cost['dg_actual_prb_symbols'] != 180 * sum(bool(row[5]) for row in a) or
            len(a) != len(ep.grant_log) or cost['empty_dg'] != sum(not row[5] for row in a)):
        raise ValueError('DCI, actual and reserved resources do not reconcile')
    by_msg = {}
    for row in a:
        slot, ue, retry, pid, ndi, attempt, seq, ok = row
        if seq is not None:
            by_msg.setdefault((ue, seq), []).append(row)
    outcomes = {}
    per_flow = []
    for m in messages:
        end, timely = journal[m]
        physically_open = runtime.egress.always_open.get(m)
        attempts = by_msg.get((m.ue, m.seq), [])
        if not m.periodic:
            if [r[5] for r in attempts] != list(range(1, len(attempts) + 1)) or len(attempts) > 2:
                raise ValueError('original message attempt sequence')
            if (end is not None) != any(r[7] for r in attempts):
                raise ValueError('successful whole TB did not settle exactly once')
        outcomes[(m.ue, m.seq)] = (m.born, m.due, end, timely, physically_open, attempts)
    for ue in range(12):
        series = [v[3] for (u, seq), v in sorted(outcomes.items()) if u == ue]
        per_flow.append([len(series), sum(series), sum(not (x or y) for x, y in zip(series, series[1:]))])
    ev = [v for (u, _), v in outcomes.items() if u >= 12]
    metrics = dict(events=len(ev), timely=sum(v[3] for v in ev), periodic=per_flow,
                   gate_flips=sum(v[3] != (v[4] is not None and v[4] <= v[1] * 1000) for v in ev),
                   recovered=sum(v[3] and len(v[5]) == 2 for v in ev),
                   grants=len(a), max_sr=runtime.max_run, costs=dict(cost), mix=mixed_batches,
                   divergences=len(divergences))
    return metrics, outcomes, a, divergences


def compare(left, right, sink, where):
    saved = lost = states_changed = 0
    if left[1].keys() != right[1].keys():
        raise ValueError('source mismatch')
    for k, v in left[1].items():
        w = right[1][k]
        if v[:2] != w[:2]:
            raise ValueError('original generation or deadline changed')
        if k[0] < 12:
            states_changed += v[2:4] != w[2:4]
        elif v[3] != w[3]:
            saved += w[3]
            lost += v[3]
            sink.writerow([*where, *k, v[0], v[1], 'saved' if w[3] else 'lost',
                           v[2], w[2], json.dumps(v[5]), json.dumps(w[5])])
    if right[0]['timely'] - left[0]['timely'] != saved - lost:
        raise ValueError('message-wise and aggregate endpoint mismatch')
    c0, c1 = Counter(left[0]['costs']), Counter(right[0]['costs'])
    return dict(saved=saved, lost=lost, net=saved-lost, changed_status=states_changed,
                cost_delta={k: c1[k]-c0[k] for k in sorted(c0.keys() | c1.keys())})


def record(logs, stamps, rule, arm):
    endpoints = [[u, n, *v[:5]] for (u, n), v in sorted(arm[1].items())]
    logs.write(json.dumps([stamps, rule, arm[0], arm[2], endpoints], separators=(',', ':')) + '\n')


def replay_grid(folder, cal, start):
    first, second = failure_rates(cal)
    summary = []
    with (folder / 'event_differences.csv').open('w', newline='', encoding='utf-8') as f, \
            gzip.GzipFile(str(folder / 'episodes.jsonl.gz'), 'wb', mtime=0) as compressed, \
            io.TextIOWrapper(compressed, encoding='utf-8', newline='\n') as logs:
        sink = csv.writer(f)
        sink.writerow('condition lag_us seed comparison batch ue seq born_us due_us effect retry_first_end_ns other_end_ns retry_first_attempts other_attempts'.split())
        for name, rate in (('oai', first), ('low', Fraction(1, 100))):
            for lag in (0, 500):
                clock = h.cross.Clock('freeze_500', freeze_us=500, notify_us=lag)
                for seed in range(8200, 8212):
                    if time.monotonic()-start > 1200:
                        raise TimeoutError('registered 20-minute CPU run budget')
                    stamps = [name, lag, seed]
                    radio = h.Radio(seed + 10000, rate, second)
                    status, events = make_traffic('control', seed)
                    messages = status + events
                    base = execute(messages, radio, clock, RULES[0], audit=True)
                    ahead = execute(messages, radio, clock, RULES[1])
                    for rule, arm in zip(RULES, (base, ahead)):
                        record(logs, stamps, rule, arm)
                    item = dict(condition=name, lag_us=lag, seed=seed,
                                retry_first=base[0], lookahead=ahead[0],
                                continuous=compare(base, ahead, sink, [*stamps, 'continuous', '']),
                                candidate_batches=list(base[3]), branches=[])
                    for b, rec in list(base[3].items())[:4]:
                        branch = execute(messages, radio, clock, RULES[0], switch=b)
                        if branch[3][b] != rec or (
                                [v for v in base[2] if v[0]//2 < b] !=
                                [v for v in branch[2] if v[0]//2 < b]):
                            raise ValueError('prefix actions, observations or physical attempts differ')
                        pair = compare(base, branch, sink, [*stamps, 'one_batch', b])
                        record(logs, stamps, f'one_batch_{b}', branch)
                        item['branches'].append(dict(batch=b, **rec, result=pair,
                                                     timely=branch[0]['timely'], max_sr=branch[0]['max_sr'],
                                                     gate_flips=branch[0]['gate_flips']))
                    summary.append(item)
                print(f'{name} lag={lag}: {len(summary)} completed seed cells', flush=True)
    (folder / 'results.json').write_text(json.dumps(summary, ensure_ascii=False, separators=(',', ':'))+'\n',
                                         encoding='utf-8')
    return len(summary)*2, sum(len(c['branches']) for c in summary)


def run(folder):
    start = time.monotonic()
    source_file = folder / 'source_counts.json'
    with tempfile.TemporaryDirectory(dir=folder) as temp:
        stage = Path(temp)
        total, branches = replay_grid(stage, json.loads(source_file.read_text('utf-8')), start)
        outputs = ('episodes.jsonl.gz', 'event_differences.csv', 'results.json')
        files = [OUT/'PROTOCOL.md', source_file, Path(__file__), Path(h.__file__)]
        receipt = dict(continuous=total, branches=branches, seconds=round(time.monotonic()-start, 3),
                       python=sys.version.split()[0],
                       sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                               for p in files + [stage/n for n in outputs]})
        (stage/'run.json').write_text(json.dumps(receipt, indent=2)+'\n', encoding='utf-8')
        for name in (*outputs, 'run.json'):
            (stage/name).replace(folder/name)
    print(f'{total} continuous, {branches} branches, {receipt["seconds"]:.1f} s')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--calibrate', action='store_true')
    parser.add_argument('--source-dir', type=Path)
    parser.add_argument('--output', type=Path, default=OUT)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    if args.calibrate:
        calibrate(args.source_dir, args.output / 'source_counts.json')
    else:
        run(args.output)
