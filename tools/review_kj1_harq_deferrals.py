"""Locate the 18 archived choices and separate public opportunities from realized paths.

Reads the frozen development export. No policy, simulator, fitting or new channel draws.
"""
import argparse
from collections import Counter
import csv
from fractions import Fraction
import gzip
import hashlib
from itertools import permutations
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from r20_6g_tsn.research import kj1_industrial_mixed_v1 as air

SOURCE = ROOT / 'r20_6g_tsn/artifacts/kj1_industrial_event_harq_ppo_v1_20261114'
OUTPUT = 'UNDECODED_DEFERRAL_CASES.json'
INPUTS = ('interventions.json', 'vq_decisions.jsonl.gz', 'episodes.jsonl.gz',
          'event_differences.csv', 'run.json', 'audit.json')


def records(path):
    with gzip.open(path, 'rt', encoding='utf-8') as stream:
        yield from map(json.loads, stream)


def finish(slot):
    ready = (slot // 2 + 1) * air.CYCLE + slot % 2 * air.SLOT
    return air.wire_finish(ready, False)


def shares(low, high, ends):
    # Integer birth times. Ratios describe the public support conditional on decoding.
    return [max(0, high - max(low, (end + air.US - 1) // air.US - 20000) + 1)
            / (high - low + 1) for end in ends]


def service_history(rows, ue, batch, earlier_commits, lag_us):
    cutoff = batch * air.CYCLE
    published = []
    prior = [r for r in rows if r[1] == ue and r[0] // 2 < batch]
    for slot, _, retry, _, _, _, _, ok in prior:
        ready = slot // 2 * air.CYCLE + (4500 + 500 * (slot % 2) + lag_us) * air.US
        if ready < cutoff:
            published.append((ready, ok, retry))
    issued = [r[0] for r in prior] + [r[0] for r in earlier_commits if r[1] == ue]
    return dict(last_issued_slot=max(issued, default=None),
                last_report_us=published[-1][0] // air.US if published else None,
                last_report_ok=published[-1][1] if published else None,
                last_report_was_regrant=published[-1][2] if published else None,
                last_decoded_us=max((t // air.US for t, ok, _ in published if ok), default=None))


def two_batch_scores(windows, fresh, old, current, remaining, first_failure):
    """Static match of visible heads. Only the first assignment is fixed.

    Nodes are distinct UEs in these 18 snapshots. Future requests and outcomes
    are not known. Unused slots have zero score; recompute independently for
    each legal first choice. This is an accounting check, not a rollout.
    """
    positions = [*remaining, 2, 3]
    scores = {}
    for use_rates in (False, True):
        value = {}
        for ue, fractions in windows.items():
            success = 1 - (Fraction(1, 7380) if ue == old else first_failure)
            value[ue] = [Fraction(str(v)) * (success if use_rates else 1) for v in fractions]
        best = {}
        for pick in (fresh, old):
            others = [ue for ue in value if ue != pick]
            others.extend([None] * max(0, len(positions) - len(others)))
            # All scores are nonnegative. Empty positions earn zero.
            suffix = max(sum(value[u][p] for u, p in zip(order, positions) if u is not None)
                         for order in permutations(others, len(positions)))
            best[pick] = value[pick][current] + suffix
        scores['window_and_decode' if use_rates else 'window_only'] = {
            'new': float(best[fresh]), 'retry': float(best[old]),
            'new_minus_retry': float(best[fresh] - best[old])}
    return scores


def public_case(view, rows, batch, micro, fresh, old, condition):
    target, failed = fresh // 4 + 12, old // 4 + 12
    tag, lag_us = condition
    ends = [finish(2 * batch + i) for i in range(4)]
    req = {int(u): v for u, v in view['fresh'].items()}
    committed = {int(u): v for u, v in view['commitments'].items()}
    assert not req.keys() & committed.keys()
    earlier_commits = [r for r in rows if r[0] in {g[0] for g in committed.values()}
                       and r[0] // 2 == batch]
    available = sorted({a % 2 for a in view['menu']})
    assert fresh % 2 == old % 2 == micro and available == list(range(micro, 2))
    assert len(earlier_commits) == micro and {int(u) for u in view['unresolved']} == {failed}
    windows = {u: shares(lo, hi, ends) for u, (_, lo, hi) in req.items()}
    weighted = view['ledger'][str(failed)][5]
    assert weighted == [.8996, .7976, 0., 0.]
    q = view['by_action'][str(fresh)]
    assert abs(q[0] - windows[target][micro]) < 1e-6
    assert abs(q[1] - (windows[target][micro] - windows[target][2])) < 1e-6
    # Promises for this batch consume only their current positions. For the
    # next batch, future SR and radio notices are unknown at this cutoff.
    live_others = [u for u, w in windows.items() if u != target and max(w[2:]) > 0]
    others_now_only = [u for u, w in windows.items() if u != target
                       and max(w[i] for i in available) > 0 and max(w[2:]) == 0]
    remaining = [i for i in available if i != old % 2]
    assert failed not in windows
    matching = two_batch_scores({**windows, failed: weighted}, target, failed, micro, remaining,
                                Fraction(7382, 82608) if tag == 'oai' else Fraction(1, 100))
    return dict(cutoff_us=batch * 5000, fresh_ue=target, old_ue=failed,
                fresh_request=req[target], fresh_finish_share=windows[target],
                window_end_ns=ends, current_positions=available,
                positions_after_retry=remaining, visible_two_batch_match=matching,
                next_physical_positions=2, other_fresh_next_eligible=sorted(live_others),
                other_fresh_current_only=sorted(others_now_only),
                old_ledger=view['ledger'][str(failed)], requests=req, commitments=committed,
                fresh_windows=windows,
                service={u: service_history(rows, u, batch, earlier_commits, lag_us)
                         for u in sorted(set(req) | set(committed) | {failed})})


def target_attempts(rows, event):
    return [r for r in rows if (r[1], r[6]) == event]


def next_new_admission(rows, endpoints, target, batch, lag_us):
    """Audit the next batch's new-grant SR and PID conditions before either slot is assigned."""
    cutoff = (batch + 1) * air.CYCLE
    sr_batch = (cutoff - 1) // air.CYCLE - 1
    sample = sr_batch * air.CYCLE + 4500 * air.US
    ue = target[0]
    prior = [r for r in rows if r[1] == ue and r[0] // 2 <= batch]
    times = {r[6]: r[0] // 2 * air.CYCLE + (4000 + 500 * (r[0] % 2)) * air.US
             for r in prior if r[5] == 1}
    queued = [seq for (u, seq), (born, due, _, _) in endpoints.items()
              if u == ue and born * air.US <= sample < due * air.US and times.get(seq, cutoff) > sample]
    assert len(queued) <= 1
    suppressed = any(r[0] // 2 == sr_batch for r in prior)
    last_issue = max((r[0] // 2 * air.CYCLE + air.CONTROL for r in prior), default=-1)
    ready = max((r[0] // 2 * air.CYCLE + (4500 + 500*(r[0] % 2) + lag_us) * air.US
                 for r in prior), default=-1)
    admissible = bool(queued) and not suppressed and last_issue < sample and ready < cutoff
    if any(r[1] == ue and r[0] // 2 == batch + 1 and not r[2] for r in rows):
        assert admissible
    return dict(sample_us=sample // air.US, sr_published_us=(sample + air.SLOT) // air.US,
                original_head_at_sample=target[1] in queued, sr_suppressed=suppressed,
                last_issue_before_sample=last_issue < sample, pid_ready=ready < cutoff,
                fresh_ue_admissible=admissible)


def changed_endpoints(new, retry, public, decision_slot):
    new_air, nj = new
    retry_air, rj = retry
    changes = []
    for event, (born, due, gate, ontime) in nj.items():
        assert (born, due) == rj[event][:2]
        if event[0] < 12 or ontime == rj[event][3]:
            continue
        win, lose = (new_air, retry_air) if ontime else (retry_air, new_air)
        good = [r for r in target_attempts(win, event) if r[0] >= decision_slot]
        bad = [r for r in target_attempts(lose, event) if r[0] >= decision_slot]
        success = [r for r in good if r[7] and finish(r[0]) <= due * air.US]
        in_time = [r for r in bad if finish(r[0]) <= due * air.US]
        assert len(success) == 1 and all(not r[7] for r in in_time)
        if not bad:
            reason = 'no_message_attempt'
        elif not in_time:
            reason = 'only_late_positions'
        elif any(r[5] == success[0][5] for r in in_time):
            reason = 'different_crc_same_round_timely_positions'
        else:
            reason = 'failed_attempt_and_different_retry_service'
        changes.append(dict(event=event, born_us=born, due_us=due,
                            timely_side='new' if ontime else 'retry',
                            observed_path=reason, born_after_cutoff=born > public['cutoff_us'],
                            outside_two_ues=event[0] not in (public['fresh_ue'], public['old_ue']),
                            new_gate_ns=gate, retry_gate_ns=rj[event][2],
                            new_attempts=target_attempts(new_air, event),
                            retry_attempts=target_attempts(retry_air, event)))
    return changes


def inspect_pair(test, history, view, full, alternative, event_rows):
    batch, micro = test['batch'], test['micro']
    on, off = test['vq'], test['alt']
    assert (view['picked'][0], view['picked'][2]) == (on, off)
    assert on in view['menu'] and off in view['menu']
    new_is_full = on % 4 < 2
    fresh, old = (on, off) if new_is_full else (off, on)
    assert fresh % 4 < 2 <= old % 4 and fresh // 4 != old // 4
    new, retry = (full, alternative) if new_is_full else (alternative, full)
    physical_slot = 2 * batch + fresh % 2
    assert [r for r in new[0] if r[0] < physical_slot] == [r for r in retry[0] if r[0] < physical_slot]
    public = public_case(view, new[0], batch, micro, fresh, old, test['case'])
    u, o = public['fresh_ue'], public['old_ue']
    assert public == public_case(view, retry[0], batch, micro, fresh, old, test['case'])
    first, low, high = public['fresh_request']
    assert first < public['cutoff_us']
    # Match the original message independently in the source and the new-first attempt.
    targets = [e for e, (bo, _, _, _) in new[1].items() if e[0] == u and low <= bo <= high]
    assert len(targets) == 1 and new[1].keys() == retry[1].keys()
    target = targets[0]
    old_slot = public['old_ledger'][0]
    before = next(r for r in new[0] if r[0] == old_slot)
    assert before[1] == o and before[5] == 1 and not before[7]
    old_event = (o, before[6])
    new_row = next(r for r in new[0] if r[0] == physical_slot)
    retry_row = next(r for r in retry[0] if r[0] == physical_slot)
    assert (new_row[1], new_row[6]) == target and new_row[5] == 1
    assert (retry_row[1], retry_row[6]) == old_event and retry_row[5] == 2
    windows = {}
    paths = {}
    for label, (rows, endpoints) in (('new', new), ('retry', retry)):
        slots = {r[0]: r for r in rows}
        windows[label] = [slots.get(2 * batch + i) for i in range(4)]
        paths[label] = {}
        for kind, event in (('fresh', target), ('old', old_event)):
            attempts = target_attempts(rows, event)
            end = endpoints[event]
            good = [finish(r[0]) for r in attempts if r[7]]
            assert good == ([] if end[2] is None else [end[2]])
            paths[label][kind] = dict(attempts=attempts, gate_ns=end[2], timely=end[3])
    retried_target = paths['retry']['fresh']['attempts']
    first_slot = retried_target[0][0] if retried_target else None
    if first_slot is None:
        where = 'never_sent'
    elif first_slot // 2 == batch:
        where = 'same_batch'
    elif first_slot // 2 == batch + 1:
        where = 'next_batch'
    else:
        where = 'later_batch'
    changes = changed_endpoints(new, retry, public, physical_slot)
    gain = sum(e['timely_side'] == 'new' for e in changes)
    loss = len(changes) - gain
    registered = test['pair']
    assert (gain, loss) == ((registered['saved'], registered['lost']) if new_is_full else
                            (registered['lost'], registered['saved']))
    identities = {(e['event'], 'saved' if (e['timely_side'] == 'new') == new_is_full else 'lost')
                  for e in changes}
    assert identities == event_rows
    born, due = new[1][target][:2]
    return dict(case=test['case'], source=test['seed'], initialization=test['rep'],
                batch=batch, micro=micro, history_digest=history,
                full_choice='new' if new_is_full else 'retry', full_minus_mask_single=registered['net'],
                new_minus_retry=gain-loss, public=public, actual_new_event=target, actual_old_event=old_event,
                new_born_us=born, new_due_us=due, true_deadline_allows_next=[
                    end <= due * air.US for end in public['window_end_ns'][2:]],
                next_fresh_admission_after_retry=next_new_admission(*retry, target, batch, test['case'][1]),
                new_if_retry_first=where, slots=windows, paths=paths, changed=changes)


def run(source):
    selected = [t for t in json.loads((source/'interventions.json').read_text('utf-8'))
                if 'undecoded' in t['origins']]
    wanted = {}
    for t in selected:
        key = (*t['case'], t['seed'], t['rep'], t['batch'], t['micro'])
        wanted[key] = f"one_{t['batch']}_{t['micro']}_{t['alt']}"
    assert len(wanted) == len(selected) == 18 and air.Profile.create('control', 7).lanes == 1
    wanted_arms = {(key[:4], arm) for key, alt in wanted.items() for arm in ('vq', alt)}
    snapshots, episodes, ids = {}, {}, {key: set() for key in wanted}
    for stamps, choices, views in records(source/'vq_decisions.jsonl.gz'):
        digests = {(b, k): h for b, k, _, _, _, h in choices}
        for b, k, view in views:
            if view['picked'][0] != view['picked'][2]:
                snapshots[(*stamps, b, k)] = digests[b, k], view
    assert snapshots.keys() == wanted.keys()
    for stamps, arm, metrics, rows, journal in records(source/'episodes.jsonl.gz'):
        key = (tuple(stamps), arm)
        if key in wanted_arms:
            events = {(u,n): (bo,du,g,ok) for u,n,bo,du,g,ok,_ in journal}
            assert len(rows) == metrics['grants'] and len(events) == len(journal)
            episodes[key] = rows, events
    assert episodes.keys() == wanted_arms
    with (source/'event_differences.csv').open(encoding='utf-8', newline='') as stream:
        for row in csv.DictReader(stream):
            if row['baseline'] != 'one_action':
                continue
            key = (row['condition'], int(row['lag_us']), int(row['seed']), int(row['replica']),
                   int(row['batch']), int(row['micro']))
            if key in wanted and wanted[key].endswith('_' + row['alternative']):
                ids[key].add(((int(row['ue']), int(row['seq'])), row['effect']))
    cases = []
    for t in selected:
        key = (*t['case'], t['seed'], t['rep'], t['batch'], t['micro'])
        cases.append(inspect_pair(t, *snapshots[key], episodes[key[:4],'vq'],
                                  episodes[key[:4],wanted[key]], ids[key]))
    changed = [event for case in cases for event in case['changed']]
    groups = {}
    for c in cases:
        p = c['public']
        group = ('same_batch_slot' if p['positions_after_retry'] else 'last_slot') + (
            '/possible_next' if max(p['fresh_finish_share'][2:]) > 0 else '/late_next')
        cell = groups.setdefault(group, Counter())
        delta = c['new_minus_retry']
        cell['new_better' if delta > 0 else 'retry_better' if delta < 0 else 'tie'] += 1
    evidence = {}
    for variant in ('window_only', 'window_and_decode', 'earlier_last_service'):
        tally = Counter()
        for c in cases:
            p = c['public']
            if variant == 'earlier_last_service':
                difference = (p['service'][p['old_ue']]['last_decoded_us'] -
                              p['service'][p['fresh_ue']]['last_decoded_us'])
            else:
                difference = p['visible_two_batch_match'][variant]['new_minus_retry']
            if not c['new_minus_retry']:
                tally['observed_tie'] += 1
            elif not difference:
                tally['score_tie_on_nonzero'] += 1
            else:
                tally['agreed_on_nonzero' if difference*c['new_minus_retry'] > 0 else
                      'opposed_on_nonzero'] += 1
        evidence[variant] = tally
    summary = dict(cases=len(cases), distinct_sources=len({c['source'] for c in cases}),
                   distinct_source_batches=len({(c['source'],c['batch']) for c in cases}),
                   fresh_position_if_retry_first=dict(Counter(c['new_if_retry_first'] for c in cases)),
                   observed_paths=dict(Counter(e['observed_path'] for e in changed)),
                   public_deferral_groups=groups, public_scores_vs_episode=evidence,
                   true_timely_next_positions=dict(Counter(
                       sum(c['true_deadline_allows_next']) for c in cases)),
                   next_occupied_positions=sum(r is not None for c in cases for r in c['slots']['retry'][2:]),
                   cases_with_matched_round_crc=sum(any(
                       e['observed_path']=='different_crc_same_round_timely_positions' for e in c['changed'])
                       for c in cases),
                   distinct_matched_round_crc_events=len({(c['source'], tuple(e['event']))
                       for c in cases for e in c['changed']
                       if e['observed_path']=='different_crc_same_round_timely_positions'}),
                   changed_event_appearances=len(changed),
                   born_after_cutoff=sum(e['born_after_cutoff'] for e in changed))
    sha = {name: hashlib.sha256((source/name).read_bytes()).hexdigest() for name in INPUTS}
    return dict(source_sha256=sha, summary=summary, cases=cases)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=SOURCE)
    parser.add_argument('--out', type=Path, default=SOURCE/OUTPUT)
    args = parser.parse_args()
    data = run(args.source)
    args.out.write_text(json.dumps(data, ensure_ascii=False, separators=(',', ':')) + '\n', encoding='utf-8')
    print(json.dumps(data['summary']))
