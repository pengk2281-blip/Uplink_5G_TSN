"""Check each terminal's first permissible slot against the saved broadcasts."""
import gzip
import json
from bisect import bisect_left
from collections import Counter, defaultdict
from itertools import groupby

from tools.account_jf_deferred_first import CONTRASTS, DEST, HORIZON
from tools.replay_jf_industrial_mixed import file_hash


def groups(path):
    with gzip.open(path, 'rt', encoding='utf8') as f:
        for seed, rows in groupby(map(json.loads, f), key=lambda x:x['seed']):
            yield seed, list(rows)


def check_arm(arm, messages, frames, expected):
    opens, protected, flow_counts = [], set(), defaultdict(Counter)
    open_slots_by_frame = {}
    for row in frames:
        f = row['frame']
        schedule = row['arms'][arm]
        grants = schedule['grants']
        closed = {tile // 4 for tile, _ in grants}
        assert schedule['freeze_ns'] == f * 1000000 - 250000
        open_slots_by_frame[f] = [s for s in range(4) if s not in closed]
        opens.extend(f * 4 + s for s in open_slots_by_frame[f])
        protected.update((f,tile,mid) for tile,mid in grants)
    assert not frames[0]['arms'][arm]['prior']
    assert len(frames) == HORIZON and len(opens) == 3396 and len(protected) == 1757
    used = defaultdict(set)
    totals = Counter()
    sites = set()
    decoded = Counter()
    for m in sorted(messages, key=lambda r:(r['generated_ns'], r['mid'])):
        f,s,rb,code,radio,ingress,tail,why = m['arms'][arm]
        assert (tail is not None and tail <= m['deadline_ns']) == (why == 'on_time')
        if m['kind'] == 'periodic':
            assert (f, 4*s+rb, m['mid']) in protected
            flow_counts[str(m['ue'])]['total'] += 1
            flow_counts[str(m['ue'])]['timely'] += why == 'on_time'
            continue
        if arm.startswith('wait'):
            gen_frame, offset = divmod(m['generated_ns'], 1000000)
            index = bisect_left(opens, 4 * gen_frame + offset // 125000 + 1)
            while index < len(opens) and opens[index] in used[m['ue']]:
                index += 1
            mapped = opens[index] if index < len(opens) else None
            if mapped is None or (mapped // 4) * 1000000 + (mapped % 4) * 125000 >= m['deadline_ns']:
                assert radio == 'expired_unsent'
                continue
            assert mapped == f*4+s
            used[m['ue']].add(mapped)
        if rb is not None:
            assert radio in ('collision', 'sinr', 'decoded')
            assert s in open_slots_by_frame[f] and s*4 <= code < (s+1)*4
            sites.add((f,s,rb))
            totals['attempts'] += 1
            if radio == 'decoded':
                assert ingress is not None
                decoded[f,s] += 1
        totals[why] += 1
    for f in range(1, len(frames)):
        prior = {int(k):v for k,v in frames[f]['arms'][arm]['prior'].items()}
        assert prior == {s:decoded[f-1,s] for s in open_slots_by_frame[f-1]}
    assert len(sites) == expected['costs']['event_occupied_rb']
    assert totals['attempts'] == expected['costs']['event_attempts']
    assert totals['on_time'] == expected['event_reasons']['on_time']
    assert all(x['total'] == expected['flows'][u]['total'] and
               x['timely'] == expected['flows'][u]['timely'] for u,x in flow_counts.items())


def main():
    data = json.loads((DEST / 'results.json').read_bytes())
    assert all(file_hash(DEST / n) == h for n,h in data['trace_hashes'].items())
    arms = defaultdict(lambda:defaultdict(Counter))
    contrasts = defaultdict(lambda:defaultdict(Counter))
    for run, (sm, messages), (sf, frames) in zip(data['results'], groups(DEST/'messages.jsonl.gz'),
                                                 groups(DEST/'frames.jsonl.gz'), strict=True):
        assert run['seed'] == sm == sf
        family = run['family']
        for arm, stats in run['arms'].items():
            check_arm(arm, messages, frames, stats)
            c = arms[family][arm]
            c['event_total'] += sum(stats['event_reasons'].values())
            c['timely_events'] += stats['event_reasons']['on_time']
            c['timely_periodic'] += sum(f['timely'] for f in stats['flows'].values())
            for k in ('event_attempts', 'occupied_rb', 'signalling_slots', 'added_identity_reports',
                      'retransmissions', 'deferred_across_frame'):
                c[k] += stats['costs'].get(k, 0)
            c['timely_after_deferral_to_later_frame'] += stats['crossed_frame_outcomes'].get('on_time', 0)
        for a,b in CONTRASTS:
            e = [m for m in messages if m['kind'] == 'event']
            wins = sum(m['arms'][a][7]!='on_time' and m['arms'][b][7]=='on_time' for m in e)
            losses = sum(m['arms'][a][7]=='on_time' and m['arms'][b][7]!='on_time' for m in e)
            t = contrasts[family][f'{a}_to_{b}']
            t.update(dict(rescued=wins, displaced=losses, net=wins-losses))
            t['positive' if wins>losses else 'negative' if wins<losses else 'even'] += 1
    audit = dict(checked_seeds=len(data['results']), arms=arms, contrasts=contrasts,
                 main_trace_hash=file_hash(DEST / 'messages.jsonl.gz'))
    (DEST/'audit.json').write_text(json.dumps(audit, indent=2), encoding='utf8')


if __name__ == '__main__':
    main()
