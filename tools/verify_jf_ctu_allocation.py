"""Reconcile the saved 12-pair CTU allocation benchmark without generating traffic."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import groupby
import gzip
import json
from pathlib import Path

from r20_6g_tsn.research import jf_industrial_mixed_access_v1 as air
from r20_6g_tsn.research.jf_crossframe_evaluation_v1 import _coverage_margin
from r20_6g_tsn.research.jf_industrial_mixed_flow_v1 import Message, cqf_settle, periodic_calendar


DEST = Path(__file__).resolve().parents[1] / 'r20_6g_tsn/artifacts/jf_ctu_allocation_v1'
ARMS = ('fixed', 'debt', 'clock_ctu', 'joint', 'shadow')
CONTRASTS = [(a, 'joint') for a in ARMS if a != 'joint'] + [('fixed', 'debt'), ('debt', 'clock_ctu')]
ROSTER = {69531101+i: ('beta', 79531101+i) for i in range(8)}
ROSTER.update({69531201+i: ('poisson', 79531201+i) for i in range(4)})


def check(condition, detail):
    if not condition:
        raise ValueError(detail)


def grouped_rows(directory, filename):
    with gzip.open(directory / filename, 'rt', encoding='utf-8') as stream:
        yield from groupby(map(json.loads, stream), lambda row: row['seed'])


def verify_arm(name, pair, messages, frames):
    seed = pair['source_seed']
    label = f'{seed}/{name}'
    at_frame = defaultdict(list)
    decoded = []
    periodic_tally = defaultdict(list)
    missed_ids = set()
    event_reasons = Counter()
    good = set()
    losses = 0
    for msg, outcomes in messages.values():
        f, s, rb, code, radio, gateway, end, reason = outcomes[name]
        where = f'{label}/{msg.mid}'
        check(0 <= f < 1003 and 0 <= s < 4, f'Invalid position {where}')
        check((radio == 'decoded') == (gateway is not None), f'Radio arrival {where}')
        if gateway is None:
            check(end is None and reason == radio, f'Wireless loss improperly delivered {where}')
        else:
            check(gateway == air.gateway_ingress_ns(f, s*4 + rb), f'Invalid ingress clock {where}')
            decoded.append((msg, gateway))
        check((reason == 'on_time') == (end is not None and end <= msg.deadline_ns), f'Deadline {where}')
        if msg.kind == 'periodic':
            check(code is None and rb in range(4) and radio in ('decoded', 'sinr'), where)
            check(msg.ready_ns <= f*air.FRAME_NS + s*air.SLOT_NS, f'Premature periodic {where}')
            margin = _coverage_margin(pair['radio_seed'], msg.ue, f, 4*s+rb)
            check((margin >= 1) == (radio == 'decoded'), f'Unexpected coverage result {where}')
            periodic_tally[msg.ue].append((end, msg.generated_ns, reason))
            losses += int(reason != 'on_time')
            if reason != 'on_time':
                missed_ids.add(msg.mid)
        else:
            check(air.access_frame_slot(msg.ready_ns) == (f,s), f'Invalid event access group {where}')
            event_reasons[reason] += 1
            if reason == 'on_time':
                good.add(msg.mid)
        at_frame[f].append((msg, s, rb, code, radio))
    for mid, receipt in cqf_settle(decoded).items():
        end, reason = messages[mid][1][name][-2:]
        check((end, reason) == (receipt.completion_ns, receipt.reason), f'CQF endpoint {label}/{mid}')

    ledger = Counter()
    previous = [None]*4
    for f, all_arms in enumerate(frames):
        row = all_arms[name]
        where = f'{label}/{f}'
        check(row['frame'] == f and row['freeze_ns'] == (f-1)*air.FRAME_NS+air.FREEZE_OFFSET_NS, where)
        check(row['previous_observations'] == previous and row['served_before'] == ledger['periodic_first'], where)
        expected_previous = {str(s): st['decoded'] for s, st in enumerate(previous) if st and st['opened'] == 16}
        check(row['previous_open_decodes'] == expected_previous, f'Public feedback {where}')
        grants = dict(row['grants'])
        check(len(grants) == len(row['grants']), f'Duplicate tile {where}')
        allocations = Counter(tile//4 for tile in grants)
        opened = [s for s in range(4) if s not in allocations]
        check(row['open_slots'] == opened and all(n <= 3 for n in allocations.values()), where)
        labels = {s: set(range(s*4, s*4+4)) for s in opened}
        if row['transfer'] is not None:
            donor, receiver = row['transfer']
            check(name in ('clock_ctu','joint') and donor in opened and receiver in opened and donor != receiver, where)
            labels[donor].remove(donor*4+3)
            labels[receiver].add(donor*4+3)
        if name == 'shadow':
            check(row['grants'] == all_arms['joint']['grants'] and row['transfer'] is None, f'Shadow calendar {where}')
        counts = defaultdict(Counter)
        receptions = Counter()
        seen_grants = {}
        attempts = blocked = 0
        attempted_rows = []
        for msg,s,rb,code,radio in at_frame[f]:
            if msg.kind == 'periodic':
                seen_grants[4*s+rb] = msg.mid
            elif s not in opened:
                check(rb is None and code is None and radio == 'pool_closed', f'Closed group {where}/{msg.mid}')
                blocked += 1
            else:
                check(rb in range(4) and code in labels[s], f'Out-of-catalogue CTU {where}/{msg.mid}')
                counts[s][rb,code] += 1
                receptions[s] += int(radio == 'decoded')
                attempts += 1
                attempted_rows.append((s,rb,code,radio))
        check(seen_grants == grants, f'Grant identity {where}')
        for s,rb,code,radio in attempted_rows:
            check(radio in ('decoded','collision','sinr') and
                  (radio == 'collision') == (counts[s][rb,code] > 1), f'Collision identity {where}')
        expected = [None]*4
        occupied = 0
        ctus = 0
        for s in opened:
            nctu = 4 * len(labels[s])
            occupied += len({rb for rb,_ in counts[s]})
            unique = sum(v == 1 for v in counts[s].values())
            expected[s] = dict(slot=s, opened=nctu, idle=nctu-len(counts[s]), singleton=unique,
                               collision=len(counts[s])-unique, decoded=receptions[s],
                               visible_ns=f*air.FRAME_NS+air.OBSERVATION_OFFSET_NS)
            ctus += nctu
        check(ctus == 16*len(opened) and row['observations'] == expected, f'Current public feedback {where}')
        previous = expected
        ledger.update(dict(data_rb_slots=16, periodic_first=len(grants), periodic_retries=0,
                           directed_grants=len(grants), directed_result_entries=len(grants),
                           muted_rb_slots=4*len(allocations)-len(grants), protected_groups=len(allocations),
                           gf_open_rb_slots=4*len(opened), gf_ctus=ctus, extra_replicas=0,
                           gf_attempts=attempts, gf_blocked=blocked, gf_occupied_rb_slots=occupied,
                           occupied_rb_slots=occupied+len(grants), signaling_slots=3, guard_slots=1,
                           group_summary_reports=1, frame_configurations=1, control_menu_bits=4,
                           transfer_frames=int(row['transfer'] is not None)))
    info = pair['arms'][name]
    check(all(info['costs'][k] == v for k,v in ledger.items()), f'Physical ledger {label}')
    check((ledger['protected_groups'], ledger['periodic_first'], ledger['muted_rb_slots']) == (616,1757,707), label)
    check(ledger['gf_attempts']+ledger['gf_blocked'] == pair['event_total'], f'Event budget {label}')
    check(info['event_timely'] == len(good), label)
    check(event_reasons == info['event_reasons'] and missed_ids == set(info['periodic_misses']), label)
    check(set(info['flows']) == {str(ue) for ue in periodic_tally}, f'Flow count {label}')
    for ue, trace in periodic_tally.items():
        flow = info['flows'][str(ue)]
        check(flow['generated'] == len(trace) and flow['timely'] == sum(r == 'on_time' for _,_,r in trace)
              and flow['max_delay_ns'] == max((end-start for end,start,_ in trace if end is not None), default=None),
              f'Flow summary {label}/{ue}')
    return good, losses


def verify(directory):
    register = json.loads((directory/'registration.json').read_text(encoding='utf-8'))
    check(sha256((directory/'PROTOCOL.md').read_bytes()).hexdigest() == register['protocol_sha256'], 'Protocol hash')
    pairs = json.loads((directory/'pairs.json').read_text(encoding='utf-8'))
    by_seed = {p['source_seed']:p for p in pairs}
    check(len(pairs) == len(ROSTER) and by_seed.keys() == ROSTER.keys(), 'Incomplete registered pairs')
    jobs = {m.mid:m for m in periodic_calendar()}
    closed = set()
    counts = Counter()
    grouped_messages = grouped_rows(directory,'messages.jsonl.gz')
    grouped_frames = grouped_rows(directory,'frames.jsonl.gz')
    grouped_changes = grouped_rows(directory,'changed_ids.jsonl.gz')
    for (seed, records),(fseed, frame_records),(cseed, change_records) in zip(
            grouped_messages, grouped_frames, grouped_changes, strict=True):
        check(seed == fseed == cseed and seed not in closed, 'Trace pair ordering')
        closed.add(seed)
        pair = by_seed[seed]
        check((pair['family'], pair['radio_seed']) == ROSTER[seed], 'Unexpected source/radio')
        messages = {}
        fingerprint = sha256()
        for r in records:
            mid = r['mid']
            check(mid not in messages and set(r['outcomes']) == set(ARMS), f'Unexpected per-ID arms {seed}/{mid}')
            if r['kind'] == 'periodic':
                m = jobs[mid]
            else:
                check(r['kind'] == 'event' and r['deadline_ns'] == r['generated_ns']+2_000_000, mid)
                m = Message(mid,'event',r['ue'],r['generated_ns'],r['generated_ns'],r['deadline_ns'],40)
            check((m.ue,m.generated_ns,m.deadline_ns) == (r['ue'],r['generated_ns'],r['deadline_ns']), mid)
            messages[mid] = (m,r['outcomes'])
            canonical = json.dumps(vars(m), ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)
            fingerprint.update((canonical + '\n').encode())
        check(set(mid for mid,(m,_) in messages.items() if m.kind == 'periodic') == set(jobs), 'Periodic IDs')
        check(fingerprint.hexdigest() == pair['source_sha256'], f'Paired traffic fingerprint {seed}')
        check(len(messages) == 1757+pair['event_total'], 'Source denominator')
        if pair['family'] == 'beta':
            check(pair['event_total'] == 10000, 'Beta denominator')
        frames = []
        for row in frame_records:
            check(row['frame'] == len(frames) and set(row['arms']) == set(ARMS), 'Incomplete frame')
            frames.append(row['arms'])
        check(len(frames) == 1003, 'Incomplete drain')
        good = {}
        for arm in ARMS:
            good[arm], n = verify_arm(arm, pair, messages, frames)
            counts['periodic_misses_including_shadow'] += n
        contrasts = set()
        for row in change_records:
            key = a,b = row['reference'],row['target']
            check(key not in contrasts and key in CONTRASTS, 'Unexpected contrast')
            contrasts.add(key)
            for field, expected in [('rescued',good[b]-good[a]),('displaced',good[a]-good[b])]:
                ids = row[field]
                check(len(ids) == len(expected) and set(ids) == expected, f'{field} {seed}/{a}/{b}')
            contrast = pair['contrasts'][f'{b}_vs_{a}']
            transitions = Counter(out[a][-1] + ' -> ' + out[b][-1]
                                  for m,out in messages.values() if m.kind == 'event')
            check(contrast['transitions'] == dict(transitions)
                  and contrast['net'] == len(good[b])-len(good[a])
                  and contrast['rescued'] == len(row['rescued'])
                  and contrast['displaced'] == len(row['displaced']), f'Transition summary {seed}/{a}/{b}')
        check(contrasts == set(CONTRASTS), 'Missing identity contrasts')
        counts.update(events=pair['event_total'], seed_pairs=1, arms=len(ARMS), contrasts=len(contrasts))
    check(closed == set(ROSTER), 'Missing source trace')
    return dict(counts)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path, nargs='?', default=DEST)
    print(json.dumps(verify(parser.parse_args().directory)))
