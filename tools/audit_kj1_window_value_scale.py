"""Pair registered checkpoints by business source; report in the original units."""
from collections import Counter
import gzip
import json

import numpy as np

from tools import run_kj1_window_value_scale as trial

OUT, base = trial.OUT, trial.base
BUSINESS = ('on', 'flex', 'locked', 'actual', 'grants', 'cce', 'empty', 'tb_retry')
VALUE = ('mae', 'mse', 'bias', 'prediction0', 'return0')


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def reconcile(receipt):
    data = {}
    age_profiles = {}
    assert receipt['status'] == 'complete'
    for files, root in [(receipt['weights'], OUT), (receipt['summaries'], OUT), (receipt['code'], base.ROOT)]:
        assert all(base.checksum(root / file) == digest for file, digest in files.items())
    scale = receipt['scale']
    assert len(receipt['trained']) == 8 and len(receipt['weights']) == 24
    for rep, arm, units in receipt['trained']:
        records = read(OUT / f'train_{rep}_{arm}_s{units}.json')
        assert [r['update'] for r in records] == list(range(1, 17))
        trace = [ep for r in records for ep in r['episodes']]
        assert [(e[0], e[1]) for e in trace] == [(s, base.CLOCKS[i % 2]) for i, s in enumerate(base.TRAIN)]
        if units == 1:
            original = read(base.OUT / 'training.json')['replicas'][str(rep)][arm]
            assert [[e[0], e[1], e[2], e[-1]] for r in original for e in r['episodes']] == trace
    sources = {split: {} for split in ('dev', 'new')}
    for split, seed, count, digest in receipt['evaluated']:
        archive = OUT / f'{split}_{seed}.jsonl.gz'
        assert base.checksum(archive) == digest
        rows = read(OUT / f'metrics_{split}_{seed}.json')
        assert len(rows) == count
        with gzip.open(archive, 'rt', encoding='utf8') as stream:
            for key, stats, flow in rows:
                ident, block = json.loads(next(stream))
                assert ident == key and key[:2] == [split, seed] and tuple(key) not in data
                msgs = block['messages']
                events = msgs[1200:]
                assert [sum(r[5] for r in msgs[j:j + 100]) for j in range(0, 1200, 100)] == flow
                assert base.verify_contract(msgs) == flow and stats['fixed'] == 800
                assert stats['on'] == sum(r[5] for r in events) and len(events) == stats['events']
                assert sources[split].setdefault(seed, len(events)) == len(events)
                # Independent reconstruction from receipt timestamps, including empty drain batches.
                reward = np.zeros(205)
                for _, _, _, due, end, timely, _ in events:
                    settle = end if timely else due * base.AIR.US
                    batch = (settle - 1 - base.AIR.CONTROL) // base.AIR.CYCLE
                    reward[max(0, min(204, batch))] += 2 * timely - 1
                assert np.array_equal(reward, block['batch_rewards'])
                if key[4] != 'window':
                    realized = np.polynomial.polynomial.polyval(.99, reward)
                    discounted = reward.copy()
                    for batch in range(203, -1, -1):
                        discounted[batch] += .99 * discounted[batch + 1]
                    predicted = np.asarray(block['batch_values'])
                    error = predicted - discounted
                    assert np.allclose([abs(error).mean(), (error ** 2).mean(), error.mean(), predicted[0], realized],
                                       [stats[f] for f in VALUE])
                    if key[-1] == 'sample':
                        sample_key = f'{key[4]}/s{key[5]}'
                        rows_by_age = age_profiles.setdefault(sample_key, [])
                        groups = (slice(0, 50), slice(50, 100), slice(100, 150), slice(150, 200), slice(200, 205))
                        rows_by_age.append([[predicted[ix].mean(), discounted[ix].mean()] for ix in groups])
                data[tuple(key)] = stats
            assert not stream.readline()
    assert set(sources['dev']) == set(trial.DEV) and set(sources['new']) == set(trial.NEW)
    assert Counter(k[0] + '/' + k[-1] for k in data) == {'dev/greedy': 416, 'new/greedy': 528, 'new/sample': 160}
    return data, sources, {k: np.mean(v, axis=0).tolist() for k, v in age_profiles.items()}


def values(data, split, mode, form, field):
    arm, units, node = form
    seeds = trial.DEV if split == 'dev' else list(trial.NEW)[:8 if mode == 'sample' else None]
    return np.array([[[data[split, seed, lag, 0 if arm == 'window' else rep, arm, units, node, mode][field]
                       for rep in base.REPLICAS] for lag in base.CLOCKS] for seed in seeds], dtype=float)


def summarize(array):
    cluster = array.mean(axis=(1, 2))
    draw = np.random.default_rng(4096).integers(len(cluster), size=(10000, len(cluster)))
    lo, hi = np.quantile(cluster[draw].mean(axis=1), [.025, .975])
    return dict(mean=float(cluster.mean()), interval=[float(lo), float(hi)],
                replicas=array.mean(axis=(0, 1)).tolist(), clocks=array.mean(axis=(0, 2)).tolist(),
                cells=array.mean(axis=0).tolist(), wins=int((cluster > 0).sum()),
                ties=int((cluster == 0).sum()), losses=int((cluster < 0).sum()), sources=cluster.tolist())


def main():
    receipt = read(OUT / 'run.json')
    data, sources, age_profiles = reconcile(receipt)
    scale = receipt['scale']
    forms = dict(bc=('bc', 1, 0), rule=('window', 1, 0), raw_no=('no_vq', 1, 16),
                 raw_vq=('vq', 1, 16), adj_no=('no_vq', scale, 16), adj_vq=('vq', scale, 16))
    curves = {}
    for group, (arm, units, last) in forms.items():
        if group == 'rule':
            continue
        curves[group] = {}
        for node in (trial.NODES if last else (0,)):
            current = arm, units, node
            endpoint = values(data, 'dev', 'greedy', current, 'on')
            origin = values(data, 'dev', 'greedy', forms['bc'], 'on')
            curves[group][node] = dict(delta=summarize(endpoint - origin), on=float(endpoint.mean()),
                mae=float(values(data, 'dev', 'greedy', current, 'mae').mean()))
    absolute, pairs = {}, {}
    comparisons = [('raw_no', 'bc'), ('raw_vq', 'bc'), ('adj_no', 'bc'), ('adj_vq', 'bc'),
                   ('adj_no', 'raw_no'), ('adj_vq', 'raw_vq'), ('adj_vq', 'adj_no'),
                   ('raw_vq', 'raw_no'), ('adj_no', 'rule'), ('adj_vq', 'rule')]
    for mode in ('greedy', 'sample'):
        groups = {k: f for k, f in forms.items() if mode == 'greedy' or k != 'rule'}
        for group, form in groups.items():
            fields = ('events', 'fixed', *BUSINESS) + (() if group == 'rule' else VALUE)
            means = {f: float(values(data, 'new', mode, form, f).mean()) for f in fields}
            means['rate'] = 100 * means['on'] / means['events']
            if group != 'rule':
                means['rmse'] = float(np.sqrt(means['mse']))
            absolute[mode, group] = means
        for a, b in comparisons:
            if b not in groups:
                continue
            fields = BUSINESS + (() if b == 'rule' else VALUE)
            pairs[mode, a, b] = {f: summarize(values(data, 'new', mode, forms[a], f) -
                                              values(data, 'new', mode, forms[b], f)) for f in fields}
        for f in ('on', 'mae'):
            delta_vq = values(data, 'new', mode, forms['adj_vq'], f) - values(data, 'new', mode, forms['raw_vq'], f)
            delta_no = values(data, 'new', mode, forms['adj_no'], f) - values(data, 'new', mode, forms['raw_no'], f)
            pairs.setdefault((mode, 'interaction', 'scales'), {})[f] = summarize(delta_vq - delta_no)
    result = dict(sources=sources, units=scale, demo_mean=float(np.mean(receipt['demo_initial_returns'])),
                  rollout_counts=dict(Counter(k[0] + '/' + k[-1] for k in data)), curves=curves,
                  means={'/'.join(k): v for k, v in absolute.items()}, pairs={'/'.join(k): v for k, v in pairs.items()},
                  started_from_archived_bc=True, original_training_and_final_tensors_reproduced=True,
                  contracts_checked=True, duration_s=receipt['seconds'], descriptive_batch_age_profiles=age_profiles)
    base.save(OUT / 'audit.json', result)
    print(json.dumps({k: v['rate'] for k, v in result['means'].items()}))


if __name__ == '__main__':
    main()
