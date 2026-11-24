"""Reconcile every changed nomination against the original independent pairwise event export."""
import csv
from collections import Counter, defaultdict
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools import check_kj1_regrant_payload as study


def read(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        yield from csv.DictReader(stream)


def stamp(r, parent=False):
    return (r['condition'], int(r['lag_us']), int(r['seed' if parent else 'source']),
            int(r['rep' if parent else 'initialization']), int(r['batch']))


def diff(lhs, rhs):
    d = Counter(lhs)
    d.subtract(rhs)
    return {k:v for k,v in d.items() if v}


def action_name(a):
    return ('再授' if study.slot.is_retry(a) else '新授') + str(study.slot.grant_ue(a))


def main():
    rows = {stamp(r): r for r in read(study.OUT/'positions.csv') if r['baseline'] != r['enhanced']}
    ours = defaultdict(dict)
    prior = defaultdict(dict)
    for e in read(study.OUT/'events.csv'):
        key, identity = stamp(e), (int(e['ue']), int(e['sequence']))
        assert identity not in ours[key]
        ours[key][identity] = 1 if e['effect'] == 'saved' else -1
    for e in read(study.ARCHIVE/'events.csv'):
        key = stamp(e, True)
        if key in rows:
            prior[key, int(e['fresh']), int(e['retry'])][int(e['ue']), int(e['seq'])] = (
                1 if e['effect'] == 'saved' else -1)
    outcomes = []
    by_payload = defaultdict(Counter)
    same_ue = Counter()
    for st, case in study.records(study.ARCHIVE/'cases.jsonl.gz'):
        key = (*st, case['batch'])
        if st[2] in study.TEST:
            view = study.archived_context(case)
            for retry in (a for a in view['menu'] if study.slot.is_retry(a)):
                newer_sr, _, _ = study.features(view, retry, retry % 2)
                if not newer_sr:
                    continue
                same_ue['newer_sr'] += 1
                fresh = retry - 2
                if fresh in view['menu']:
                    same_ue['also_new_grant_legal'] += 1
                    lhs, rhs = [case['attempts_here'][str(a)] for a in (fresh, retry)]
                    same_ue['same_nonempty_message'] += lhs[6] is not None and lhs[6] == rhs[6]
                    same_ue['same_radio_result'] += lhs[7] == rhs[7]
                    pair = next(p for p in case['pairs'] if (p['fresh'],p['retry']) == (fresh,retry))
                    same_ue['same_total_timely'] += pair['net'] == 0
                    same_ue['same_timely_identities'] += pair['saved'] == pair['lost'] == 0
        if key not in rows:
            continue
        row = rows[key]
        old, new = int(row['baseline']), int(row['enhanced'])
        fresh = next(a for a in case['menu'] if not study.slot.is_retry(a))
        retry = next(a for a in case['menu'] if study.slot.is_retry(a))
        def vs_retry(action):
            if not study.slot.is_retry(action):
                return prior[key, action, retry]
            return diff(prior[key, fresh, retry], prior[key, fresh, action])
        delta = diff(vs_retry(new), vs_retry(old))
        assert delta == ours[key] and all(abs(v) == 1 for v in delta.values())
        saved = sorted(k for k,n in delta.items() if n > 0)
        lost = sorted(k for k,n in delta.items() if n < 0)
        assert (len(saved), len(lost)) == (int(row['saved']), int(row['lost']))
        attempt = case['attempts_here'][str(new)]
        p = study.CLASSES[attempt[5]] if study.slot.is_retry(new) else 'ordinary_grant'
        summary = by_payload[st[0], p]
        summary.update(count=1, saved=len(saved), lost=len(lost),
                       positive=int(len(saved)>len(lost)), negative=int(len(saved)<len(lost)),
                       tied=int(len(saved)==len(lost)))
        ids = lambda xx: ' '.join(f'{u}/{n}' for u,n in xx)
        outcomes.append([*key, 5*case['batch'],action_name(old),action_name(new),p,attempt[6],
                         int(attempt[7]), ids(saved), ids(lost), len(saved)-len(lost)])
    assert len(outcomes) == len(rows)
    study.csv_write('switches.csv', study.SOURCE_COLS + ['batch','freeze_ms','baseline','enhanced',
                    'actual_payload','sequence','decoded','saved_ue_seq','lost_ue_seq','net'], outcomes)
    candidates = list(read(study.OUT/'payloads.csv'))
    observed = defaultdict(Counter)
    unique = defaultdict(set)
    for r in candidates:
        newer = r['newer_sr']
        observed[newer][r['actual']] += 1
        unique[newer].add((int(r['source']), int(r['batch']), study.slot.grant_ue(int(r['action']))))
    record = dict(changed_prefixes_verified=len(outcomes),
                  observed_by_newer_request={k:dict(v) for k,v in observed.items()},
                  distinct_source_batch_ue={k:len(v) for k,v in unique.items()},
                  same_ue_alternatives_with_newer_sr=same_ue,
                  by_selected_payload={f'{k}/{p}':dict(c) for (k,p),c in by_payload.items()},
                  prior_pair_events=study.run.digest(study.ARCHIVE/'events.csv'),
                  script=study.run.digest(Path(__file__)))
    study.run.write(study.OUT/'audit.json', record)
    print(record)


if __name__ == '__main__':
    main()
