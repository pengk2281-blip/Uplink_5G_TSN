"""Replay one fixed periodic calendar with adjacent whole-group event repetitions."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import sys
from collections import Counter, defaultdict
from itertools import groupby
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from r20_6g_tsn.research import jf_industrial_mixed_access_v1 as air
from r20_6g_tsn.research.jf_industrial_mixed_flow_v1 import build_workload, cqf_settle
from tools.jf_blind_repeat_engine import frame_options, settle

ART = ROOT / 'r20_6g_tsn/artifacts'
FROZEN = ART / 'jf_ctu_allocation_v1'
HERE = ART / 'jf_blind_repeat_opportunity_v1'
ARMS = ('fresh', 'always', 'history', 'held', 'oracle')
MEMBERS = range(air.DATA_SLOTS)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def record(stream, row):
    print(json.dumps(row, separators=(',', ':')), file=stream)


def history_choice(previous, candidates, freeze):
    scores = {}
    for dest in candidates:
        a, b = previous[dest - 1], previous[dest]
        if a is None or b is None:
            continue
        if max(a[2], b[2]) >= freeze:
            raise ValueError('premature aggregate')
        scores[dest] = min(3, a[0] - a[1]) - min(3, b[1])
    improving = [d for d in candidates if scores.get(d, 0) > 0]
    return (max(improving, key=scores.get) if improving else None), scores


def replay(seed, records, flips, frame_log):
    family = 'beta' if seed < 69531200 else 'poisson'
    radio = seed + 10000000
    source = build_workload(family, seed)
    msgs = {m.mid: m for m in source}
    frozen = {r['mid']: r['outcomes']['fixed'] for r in records}
    if len(records) != len(msgs) or frozen.keys() != msgs.keys():
        raise ValueError('source identity mismatch')
    event_ids = {m.mid for m in source if m.kind == 'event'}
    periodic = [m for m in source if m.kind == 'periodic']
    blocked = defaultdict(set)
    releases = defaultdict(list)
    periodic_ingress = {}
    for m in periodic:
        frame, slot, _, _, _, ingress, _, _ = frozen[m.mid]
        blocked[frame].add(slot)
        if ingress is not None:
            periodic_ingress[m.mid] = ingress
    for mid in event_ids:
        m = msgs[mid]
        frame, _ = air.access_frame_slot(m.ready_ns)
        releases[frame].append(m)
    for events in releases.values():
        events.sort(key=lambda m: m.mid)
    baseline_timely = {mid for mid in event_ids if frozen[mid][7] == 'on_time'}
    arrivals = {arm: dict(periodic_ingress) for arm in ARMS}
    reasons = {arm: {} for arm in ARMS}
    counters = {arm: Counter() for arm in ARMS}
    previous = (None,) * air.DATA_SLOTS
    expected_oracle_gain = 0
    for frame in range(1003):
        fresh, copies = frame_options(frame, releases.pop(frame, []), radio)
        opens = [s for s in MEMBERS if s not in blocked[frame]]
        candidates = [s for s in opens if s - 1 in opens]
        freeze = (frame - 1) * air.FRAME_NS + air.FREEZE_OFFSET_NS
        hchoice, scores = history_choice(previous, candidates, freeze)
        # Each group's ingress is in its own CQF collection window. Verify
        # predicted gains against the full end-to-end settlement after replay.
        oracle_scores = {}
        for dest in candidates:
            failed = {a.mid: a.reason for a in fresh[dest - 1] if not a.success}
            newly_received = [a for a in copies[dest] if a.success and a.mid in failed]
            if any(failed[a.mid] != 'sinr' for a in newly_received):
                raise ValueError('same-signature collision rescued')
            receipts = cqf_settle((msgs[a.mid], a.ready_ns) for a in newly_received)
            displaced = sum(a.mid in baseline_timely for a in fresh[dest])
            oracle_scores[dest] = sum(r.on_time for r in receipts.values()) - displaced
        wins = [d for d in candidates if oracle_scores[d] > 0]
        best = max(wins, key=oracle_scores.get) if wins else None
        expected_oracle_gain += oracle_scores.get(best, 0)
        choices = dict(fresh=None, always=next(iter(candidates), None),
                       history=hchoice, held=hchoice, oracle=best)
        record(frame_log, dict(seed=seed, frame=frame, freeze_ns=freeze, opens=opens,
                               previous_history=previous, public_scores=scores, choices=choices,
                               hindsight_gains=oracle_scores))
        obs_time = frame * air.FRAME_NS + air.OBSERVATION_OFFSET_NS
        previous = tuple((sum(a.reason != 'collision' for a in fresh[s]),
                          sum(a.success for a in fresh[s]), obs_time)
                         if s in opens and s != hchoice else None for s in MEMBERS)
        for arm, dest in choices.items():
            c, received, final = counters[arm], arrivals[arm], reasons[arm]
            c['protected_groups'] += len(blocked[frame])
            c['fresh_groups'] += len(opens) - int(dest is not None)
            c['repeat_groups'] += int(dest is not None)
            c['menu_bits'] += 2 if arm in ('history', 'held') and candidates else 0
            for slot in MEMBERS:
                firsts = fresh[slot]
                if slot not in opens or slot == dest:
                    cause = 'closed_by_repeat' if slot == dest else 'periodic_protection'
                    final.update((a.mid, cause) for a in firsts)
                    c[cause] += len(firsts)
                else:
                    c['first_attempts'] += len(firsts)
                    c['occupied_rb'] += len({a.rb for a in firsts})
                    for a in firsts:
                        final[a.mid] = a.reason
                        if a.success:
                            received[a.mid] = a.ready_ns
            if dest is None:
                continue
            # Identical participants/powers under held fading reproduce the
            # first result. Previously decoded copies still transmit and interfere.
            repeats = fresh[dest - 1] if arm == 'held' else copies[dest]
            c['copy_attempts'] += len(repeats)
            c['occupied_rb'] += len({a.rb for a in repeats})
            for a in repeats:
                if a.success:
                    if a.mid in received:
                        c['duplicate_decodes'] += 1
                    else:
                        if arm == 'held' or final[a.mid] != 'sinr':
                            raise ValueError('invalid new copy decode')
                        c['new_radio_receipts'] += 1
                        received[a.mid] = a.ready_ns
                        final[a.mid] = 'copy_decoded'
    if releases:
        raise ValueError('source horizon mismatch')

    rows = {}
    for arm in ARMS:
        c = counters[arm]
        c['occupied_rb'] += len(periodic)
        for key in ('copy_attempts', 'new_radio_receipts', 'duplicate_decodes'):
            c.setdefault(key, 0)
        if c['protected_groups'] != 616 or sum(c[k] for k in
                ('protected_groups', 'fresh_groups', 'repeat_groups')) != 4012:
            raise ValueError('invalid resource budget')
        receipts = settle(source, arrivals[arm])
        timely = {mid for mid in event_ids if mid in receipts and receipts[mid].on_time}
        saved, lost = timely - baseline_timely, baseline_timely - timely
        if len(reasons[arm]) != len(event_ids):
            raise ValueError('incomplete event trace')
        for mid in sorted(saved | lost):
            r = receipts.get(mid)
            record(flips, dict(seed=seed, arm=arm, mid=mid, delta=1 if mid in saved else -1,
                               frame=frozen[mid][0], first_slot=frozen[mid][1],
                               deadline_ns=msgs[mid].deadline_ns, old=frozen[mid],
                               radio=reasons[arm][mid], gateway_ns=arrivals[arm].get(mid),
                               end_ns=r.completion_ns if r else None,
                               reason=r.reason if r else reasons[arm][mid]))
        if arm == 'fresh':
            for mid, old in frozen.items():
                receipt = receipts.get(mid)
                if (arrivals[arm].get(mid) != old[5] or
                    (receipt.completion_ns if receipt else None) != old[6] or
                    (receipt is not None and receipt.on_time) != (old[7] == 'on_time')):
                    raise ValueError(f'baseline mismatch {seed}/{mid}')
        if arm == 'oracle' and len(saved) - len(lost) != expected_oracle_gain:
            raise ValueError('oracle increment differs from entire episode')
        if arm == 'held' and saved:
            raise ValueError('unchanged fading created a timely receipt')
        flows = {}
        for m in periodic:
            f = flows.setdefault(m.ue, dict(n=0, timely=0, max_ns=0))
            r = receipts.get(m.mid)
            f['n'] += 1
            if r and r.completion_ns is not None:
                f['timely'] += int(r.on_time)
                f['max_ns'] = max(f['max_ns'], r.completion_ns - m.generated_ns)
        ends = Counter(receipts[mid].reason if mid in receipts else reasons[arm][mid]
                       for mid in event_ids)
        rows[arm] = dict(events=len(timely), periodic=sum(f['timely'] for f in flows.values()),
                         flows=flows, costs=dict(c), rescued=len(saved), displaced=len(lost),
                         end_reasons=dict(ends))
    return dict(family=family, seed=seed, radio_seed=radio, event_total=len(event_ids), arms=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=HERE)
    out = parser.parse_args().output_dir
    out.mkdir(parents=True, exist_ok=True)
    trace = FROZEN / 'messages.jsonl.gz'
    old = json.loads((FROZEN / 'run.json').read_text(encoding='utf-8'))
    if digest(trace) != old['results'][trace.name]:
        raise ValueError('frozen trace hash changed')
    paths = [HERE / 'PROTOCOL.md', Path(__file__).resolve(), ROOT / 'tools/jf_blind_repeat_engine.py',
             FROZEN / 'run.json', trace]
    for name in ('jf_ctu_radio_v1.py', 'jf_industrial_mixed_access_v1.py', 'jf_industrial_mixed_flow_v1.py'):
        paths.append(ROOT / 'r20_6g_tsn/research' / name)
    inputs = {p.relative_to(ROOT).as_posix(): digest(p) for p in paths}
    results = []
    with gzip.open(trace, 'rt', encoding='utf-8') as raw, gzip.open(out / 'changes.jsonl.gz', 'wt', encoding='utf-8') as flips, gzip.open(out / 'decisions.jsonl.gz', 'wt', encoding='utf-8') as frames:
        for seed, rows in groupby(map(json.loads, raw), key=lambda r: r['seed']):
            results.append(replay(seed, list(rows), flips, frames))
            print(f'{seed}: settled', flush=True)
    seeds = [r['seed'] for r in results]
    if seeds != list(range(69531101, 69531109)) + list(range(69531201, 69531205)):
        raise ValueError('incorrect paired sources')
    (out / 'results.json').write_text(json.dumps(results, indent=2), encoding='utf-8')
    outputs = {n: digest(out / n) for n in ('results.json', 'changes.jsonl.gz', 'decisions.jsonl.gz')}
    (out / 'run.json').write_text(json.dumps(dict(inputs=inputs, outputs=outputs), indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
