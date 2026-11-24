"""Estimate empty-buffer payloads on four complete sources, then audit frozen nominations."""
import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
from statistics import mean
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools import replay_kj1_harq_last_slot as slot
from tools import run_kj1_event_harq_ppo as run

ARCHIVE = slot.OUT
PARENTS = slot.SOURCE
OUT = ARCHIVE.parent / 'kj1_regrant_payload_v1'
PROTOCOL = 'd2bbfb41e9844d45d04e26d046771fa8dfdbf850e10b249d0cf9760aaa4ea9b5'
FIT = tuple(range(93000, 93004))
TEST = tuple(range(93004, 93008))
CASES = run.CASES
REPS = run.REPS
records = slot.previous.records
AIR = slot.previous.air
COSTS = ('dg_reserved_prb_symbols', 'dg_actual_prb_symbols', 'dci_cce', 'empty_dg',
         'positive_sr', 'regrant', 'tb_retry', 'regrant_empty_buffer')
SOURCE_COLS = ['condition', 'lag_us', 'source', 'initialization']
CLASSES = ('empty', 'new', 'old')


def tx_us(absolute_slot):
    return AIR.Grant(12, absolute_slot, 0, 15, 0).interval[0] // AIR.US


def context(batch, menu, requests, ledger, limits, windows, scores):
    """Build the scoring input explicitly. There is no endpoint, realized round or seed."""
    return dict(batch=batch, menu=tuple(menu), requests={int(u): v for u, v in requests.items()},
                ledger={int(u): v for u, v in ledger.items()},
                limits={int(a): v for a, v in limits.items()},
                windows={int(a): v for a, v in windows.items()},
                scores={int(a): v for a, v in scores.items()})


def archived_context(case):
    return context(case['batch'], case['menu'], case['requests'], case['ledger'],
                   case['legal_windows'], case['windows'], case['actor_scores'])


def features(view, action, position):
    ue = slot.grant_ue(action)
    original_slot, original, observed_ns, _, weight, _, stage = view['ledger'][ue]
    first, low, high = original
    cutoff = view['batch'] * AIR.CYCLE
    assert observed_ns < cutoff and stage == 'waiting' and original_slot // 2 < view['batch']
    fresh = view['requests'].get(ue)
    if fresh:
        assert fresh[0] * AIR.US < cutoff
    newer_sr = int(fresh is not None and fresh[0] > first)
    when = tx_us(2 * view['batch'] + position)
    age_bin = (2 * when - low - high) // 10000
    return newer_sr, age_bin, weight


def class_table():
    return {'nonold': 0, 'new_ages_us': []}


def source_births(seeds):
    births = {}
    for stamp, name, _, _, journal in records(PARENTS / 'episodes.jsonl.gz'):
        seed = stamp[2]
        if seed in seeds and seed not in births and name == 'vq':
            births[seed] = {(u, n): born for u, n, born, *_ in journal if u >= 12}
        if len(births) == len(seeds):
            break
    assert births.keys() == set(seeds)
    return births


def fit():
    births = source_births(FIT)
    tables = defaultdict(class_table)
    seen = set()
    totals, unique = Counter(), Counter()
    for stamp, case in records(ARCHIVE / 'cases.jsonl.gz'):
        seed = stamp[2]
        if seed not in FIT:
            continue
        view = archived_context(case)
        for action in view['menu']:
            if not slot.is_retry(action):
                continue
            row = case['attempts_here'][str(action)]
            absolute, ue, _, _, _, attempt, seq, _ = row
            assert slot.action_code(row) == action
            sr, age_bin, weight = features(view, action, action % 2)
            key = (seed, ue, absolute, sr, age_bin, weight, attempt, seq)
            totals[CLASSES[attempt]] += 1
            if key in seen:
                continue
            seen.add(key)
            unique[CLASSES[attempt]] += 1
            if attempt == 2:
                continue
            age = tx_us(absolute) - births[seed][ue, seq] if attempt == 1 else None
            assert age is None or 0 <= age < 20000
            for group in ('all', str(sr), f'{sr}/{age_bin}'):
                table = tables[group]
                table['nonold'] += 1
                if age is not None:
                    table['new_ages_us'].append(age)
    assert 'all' in tables and not set(FIT).intersection(TEST)
    for table in tables.values():
        table['new_ages_us'].sort()
    model = dict(protocol=PROTOCOL, scripts={Path(__file__).name: run.digest(Path(__file__))},
                 sources=FIT, observed=totals, distinct=unique, tables=tables)
    run.write(OUT / 'estimator.json', model)
    print('fit sources', FIT, 'regrant labels', totals, 'distinct', unique)


def new_shares(model, sr, age_bin, max_age):
    """Probability of a new head and of a timely new head, given an empty HARQ buffer."""
    from bisect import bisect_right
    root = model['tables']['all']
    uniform_cdf = min(20000, max(0, max_age + 1)) / 20000
    fraction = (len(root['new_ages_us']) + 1) / (root['nonold'] + 2)
    timely = (bisect_right(root['new_ages_us'], max_age) + uniform_cdf) / (root['nonold'] + 2)
    for key in (str(sr), f'{sr}/{age_bin}'):
        group = model['tables'].get(key)
        if group is None:
            continue
        denominator = group['nonold'] + 4
        fraction = (len(group['new_ages_us']) + 4 * fraction) / denominator
        timely = (bisect_right(group['new_ages_us'], max_age) + 4 * timely) / denominator
    assert 0 <= timely <= fraction <= 1
    return fraction, timely


def nominate(view, model):
    enhanced = {a: list(w) for a, w in view['windows'].items()}
    probs = {}
    for a in view['menu']:
        if not slot.is_retry(a):
            continue
        for j in (a % 2, 2, 3):
            if view['limits'][a][j] <= 0:
                continue
            sr, age_bin, weight = features(view, a, j)
            s = 2 * view['batch'] + j
            finish_us = (slot.previous.finish(s) + AIR.US - 1) // AIR.US
            pn, tn = new_shares(model, sr, age_bin, 20000 - (finish_us - tx_us(s)))
            enhanced[a][j] += (1 - weight) * tn
            assert -1e-12 <= enhanced[a][j] <= 1 + 1e-12
            if j == a % 2:
                probs[a] = ((1 - weight) * (1 - pn), (1 - weight) * pn, weight)
        assert a in probs
    def rank(windows):
        scores = {a: slot.scenario(a, view['menu'], windows)['matched'] for a in view['menu']}
        pick = max(view['menu'], key=lambda a: (round(scores[a], 12), view['scores'][a], -a))
        return pick, scores
    old, base_scores = rank(view['windows'])
    new, new_scores = rank(enhanced)
    return old, new, probs, base_scores, new_scores


def csv_write(name, columns, rows):
    with (OUT / name).open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.writer(f)
        writer.writerow(columns)
        writer.writerows(rows)


def arm_key(st, case, action):
    mode = case['branch_mode'][str(action)]
    if mode == 'forced':
        return (*st, case['batch']), str(action)
    return st, 'vq' if mode == 'original' else f"one_{case['batch']}_1_{action}"


def selected_arms(needed):
    arms = {}
    for path in (PARENTS / 'episodes.jsonl.gz', ARCHIVE / 'branches.jsonl.gz'):
        for stamp, name, metrics, attempts, journal in records(path):
            key = tuple(stamp), str(name)
            if key not in needed:
                continue
            assert key not in arms
            assert metrics['periodic'] == [[100, 100, 0]] * 12
            assert len(attempts) == metrics['grants']
            assert len(attempts) * 180 == metrics['costs']['dg_reserved_prb_symbols']
            assert len(attempts) * 4 == metrics['costs']['dci_cce']
            assert sum(bool(a[5]) for a in attempts) * 180 == metrics['costs']['dg_actual_prb_symbols']
            items = {(u, n): (bo, du, end, ok) for u, n, bo, du, end, ok, _ in journal}
            assert len(items) == 1200 + metrics['events'] == len(journal)
            assert all(ok == (end is not None and end <= du * AIR.US) for bo, du, end, ok in items.values())
            assert sum(v[3] for (u, _), v in items.items() if u >= 12) == metrics['timely']
            arms[key] = metrics, attempts, items
    assert set(arms) == needed
    return arms


def inspect_arms(before, after, batch, first, old, new):
    am, aa, ae = before
    bm, ba, be = after
    first_slot = 2 * batch + first % 2
    focal = 2 * batch + old % 2
    assert first_slot != focal and old % 2 == new % 2
    assert [a for a in aa if a[0] // 2 < batch or a[0] == first_slot] == [
        a for a in ba if a[0] // 2 < batch or a[0] == first_slot]
    assert slot.action_code(next(a for a in aa if a[0] == first_slot)) == first
    assert slot.action_code(next(a for a in aa if a[0] == focal)) == old
    assert slot.action_code(next(a for a in ba if a[0] == focal)) == new
    assert ae.keys() == be.keys()
    changes = []
    for identity, left in ae.items():
        right = be[identity]
        assert left[:2] == right[:2]
        if identity[0] < 12:
            assert left == right and left[3]
        elif left[3] != right[3]:
            changes.append([*identity, left[0], left[1], 'saved' if right[3] else 'lost',
                            left[2], right[2]])
    saved = sum(c[4] == 'saved' for c in changes)
    lost = len(changes) - saved
    assert saved - lost == bm['timely'] - am['timely']
    return saved, lost, changes


def balance(rows, tag, seed):
    values = []
    for lag in (0, 500):
        for rep in REPS:
            nets = [r['net'] for r in rows if r['st'] == (tag, lag, seed, rep)]
            values.append(mean(nets) if nets else 0.)
    return mean(values)


def evaluate():
    model_path = OUT / 'estimator.json'
    model = json.loads(model_path.read_text('utf-8'))
    assert model['sources'] == list(FIT) and model['protocol'] == PROTOCOL
    chosen, needed, predictions = [], set(), []
    for stamp, c in records(ARCHIVE / 'cases.jsonl.gz'):
        st = tuple(stamp)
        if st[2] not in TEST:
            continue
        public = archived_context(c)
        old, new, probs, scores0, scores1 = nominate(public, model)
        assert old == c['matched']
        assert all(abs(scores0[a] - c['actions'][str(a)]['matched']) < 1e-11 for a in c['menu'])
        keys = [arm_key(st, c, a) for a in (old, new)]
        needed.update(keys)
        chosen.append((st, c['batch'], c['first'], c['history'], old, new, *keys,
                       (scores0[old], scores0[new], scores1[old], scores1[new])))
        for a, p in probs.items():
            actual = c['attempts_here'][str(a)][5]
            sr, age_bin, w = features(public, a, a % 2)
            predictions.append([*st, c['batch'], a, sr, age_bin, *p, CLASSES[actual], w])
    arms = selected_arms(needed)
    rows, events, positions, periodic = [], [], [], []
    for st, b, first, history, old, new, key0, key1, scores in chosen:
        a, z = arms[key0], arms[key1]
        saved, lost, changes = inspect_arms(a, z, b, first, old, new)
        costs0, costs1 = a[0]['costs'], z[0]['costs']
        cost_diff = [costs1.get(k, 0) - costs0.get(k, 0) for k in COSTS]
        events.extend([*st, b, old, new, *c] for c in changes)
        positions.append([*st, b, history, first, old, new, *scores, a[0]['events'],
                          a[0]['timely'], z[0]['timely'], saved, lost, *cost_diff])
        rows.append(dict(st=st, net=saved-lost, saved=saved, lost=lost, changed=old!=new,
                         baseline=costs0, enhanced=costs1))
        for ue, (left, right) in enumerate(zip(a[0]['periodic'], z[0]['periodic'])):
            periodic.append([*st, b, ue, *left, *right])
    csv_write('positions.csv', SOURCE_COLS + ['batch','prefix','first','baseline','enhanced',
              'base_score_old','base_score_new','enh_score_old','enh_score_new','all_events',
              'base_timely','enh_timely','saved','lost', *COSTS], positions)
    csv_write('events.csv', SOURCE_COLS + ['batch','baseline','enhanced','ue','sequence','born_us',
              'due_us','effect','baseline_exit_ns','enhanced_exit_ns'], events)
    csv_write('periodic.csv', SOURCE_COLS + ['batch','ue','base_n','base_timely','base_consecutive',
              'enh_n','enh_timely','enh_consecutive'], periodic)
    csv_write('payloads.csv', SOURCE_COLS + ['batch','action','newer_sr','age_bin','p_empty',
              'p_new','p_old','actual','old_weight'], predictions)
    summaries = {}
    source_table = []
    for tag in ('oai', 'low'):
        current = [r for r in rows if r['st'][0] == tag]
        diffs = {s: balance(rows, tag, s) for s in TEST}
        for seed, d in diffs.items():
            sub = [r for r in current if r['st'][2] == seed]
            source_table.append([tag, seed, len(sub), sum(r['changed'] for r in sub),
                                 sum(r['saved'] for r in sub), sum(r['lost'] for r in sub), d])
        totals = {label:{k: sum(r[label].get(k, 0) for r in current) for k in COSTS}
                  for label in ('baseline','enhanced')}
        cost_change = {k: totals['enhanced'][k] / totals['baseline'][k] - 1 for k in COSTS[:3]}
        conditions = {}
        for lag in (0, 500):
            sub = [r for r in current if r['st'][1] == lag]
            conditions[str(lag)] = dict(positions=len(sub), changed=sum(r['changed'] for r in sub),
                                        saved=sum(r['saved'] for r in sub), lost=sum(r['lost'] for r in sub))
        summaries[tag] = dict(source_mean=mean(diffs.values()), per_source=diffs, costs=totals,
                              cost_change=cost_change, by_feedback=conditions)
    main = summaries['oai']
    vals = main['per_source'].values()
    rules = dict(positive=main['source_mean'] > 0, repeated=sum(v>0 for v in vals) >= 2,
                 more_positive=sum(v>0 for v in vals) > sum(v<0 for v in vals),
                 costs=max(main['cost_change'].values()) <= .01, periodic=True)
    csv_write('sources.csv', ['condition','source','positions','changed','saved','lost',
                              'balanced_net_per_prefix'], source_table)
    sources_hash = {str(f.relative_to(ROOT)):run.digest(f) for f in (ARCHIVE/'cases.jsonl.gz',
                    ARCHIVE/'branches.jsonl.gz', PARENTS/'episodes.jsonl.gz', Path(slot.__file__),
                    Path(slot.previous.__file__), Path(__file__), model_path)}
    result = dict(protocol=PROTOCOL, files=sources_hash, cases=len(rows), predicted=len(predictions),
                  unique_selected_arms=len(arms), summary=summaries, criteria=rules,
                  independent_validation=all(rules.values()))
    run.write(OUT / 'screen.json', result)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('fit', 'screen'))
    args = parser.parse_args()
    assert run.digest(OUT/'PROTOCOL.md') == PROTOCOL
    if args.stage == 'fit':
        fit()
    else:
        evaluate()
