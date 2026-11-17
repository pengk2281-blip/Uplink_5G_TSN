import gzip
import hashlib
import json
import math
from pathlib import Path
from fractions import Fraction
import numpy as np
from ..mainline_pair_direction.common import bound_inputs

REPO = Path(__file__).resolve().parents[3]
ROOT = REPO / 'r20_6g_tsn'
OUT = ROOT / 'artifacts/mainline_sample_guidance_v1'
BOUNDARY = ROOT / 'artifacts/mainline_boundary_attribution_v1'
PAIRS = ROOT / 'artifacts/mainline_pair_direction_v1'
PREVIOUS = ROOT / 'artifacts/mainline_repair_feasibility_v1_1'
CONFIG = ROOT / 'configs/mainline_sample_guidance_v1.json'
PROTOCOL = ROOT / 'docs/MAINLINE_SAMPLE_GUIDANCE_V1_PROTOCOL.md'
PLAN = ROOT / 'docs/MAINLINE_AFTER_FEASIBILITY_STOP_NEXT_STEP_20261008.md'


def read(p):
    return json.loads(p.read_text(encoding='utf-8'))


def sha(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write(name, value):
    p = OUT / name; p.parent.mkdir(parents=True, exist_ok=True)
    with p.open('x', encoding='utf-8') as f:
        json.dump(value, f, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        f.write('\n')


def save(name, **values):
    p = OUT / name; p.parent.mkdir(parents=True, exist_ok=True)
    with p.open('xb') as f: np.savez_compressed(f, **values)


def write_rows(name, values):
    p = OUT / name; p.parent.mkdir(parents=True, exist_ok=True)
    with p.open('xb') as raw, gzip.GzipFile(fileobj=raw, mode='wb', mtime=0) as f:
        for value in values:
            f.write(json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':'),
                               allow_nan=False).encode('utf-8') + b'\n')


def rows(p):
    with gzip.open(p, 'rt', encoding='utf-8') as f:
        return [json.loads(line) for line in f]


def bindings():
    entry = read(OUT / 'entry.json')
    bad = [p for p, h in entry['bindings'].items() if sha(REPO / p) != h]
    bad += [p for p, h in entry['external'].items() if sha(Path(p)) != h]
    assert not bad, bad


def pack(data):
    n = len(data); x = np.zeros((n, 9, 27)); p = np.zeros((n, 9), dtype=bool); m = p.copy()
    for i, row in enumerate(data):
        k = len(row['features']); x[i, :k] = row['features']; p[i, :k] = True; m[i, :k] = row['mask']
    return x, p, m, np.array([r['target'] for r in data]), np.array([r['weight'] for r in data])


def numeric_key(x, p, m, t, w):
    # Only identity comparison canonicalizes signed zero; original arrays stay intact.
    a = np.array(x, dtype='<f8', copy=True); a[a == 0.] = 0.
    h = hashlib.sha256(b'full-supervised-input-v1')
    for v in (a, np.asarray(p, dtype=np.uint8), np.asarray(m, dtype=np.uint8),
              np.asarray([t], dtype='<i8'), np.asarray([0. if float(w)==0. else w], dtype='<f8')):
        h.update(v.tobytes())
    return h.hexdigest()


def hidden(theta, x, present):
    assert theta.shape == (2305,) and not theta[2288:].any()
    pooled = (x * present[..., None]).sum(axis=1) / present.sum(axis=1)[:, None]
    u = np.concatenate((x, np.broadcast_to(pooled[:, None, :], x.shape)), axis=2)
    a = np.tanh(u @ theta[:1728].reshape(32, 54).T + theta[1728:1760])
    return np.tanh(a @ theta[1760:2272].reshape(16, 32).T + theta[2272:2288])


def sample_gradient(h, mask, target, weight):
    n = mask.sum(axis=1)
    assert np.all(n > 0) and np.all(mask[np.arange(len(n)), target])
    probability = np.exp(-np.log(n.astype(float)))
    residual = mask.astype(float) * probability[:, None]
    residual[np.arange(len(n)), target] -= 1.
    g = np.empty((len(n), 17))
    g[:, :16] = (residual[..., None] * h).sum(axis=1) * weight[:, None]
    g[:, 16] = residual.sum(axis=1) * weight
    return g


def sources(variant, b):
    if variant == 'B5':
        return [('static_a', b['ids']), ('static_b', b['second'])]
    return [('own', b['idx']), ('static_a', b['ids'])]


def load_bundle(cell):
    names = ('theta_before', 'ids', 'idx', 'x', 'p', 'mask', 't', 'w', 'dx', 'dp', 'dm', 'dt', 'dw',
             'g_own', 'g_static_a', 'g_static_b', 'g_ppo', 'g_total')
    with np.load(BOUNDARY / f'bundles/{cell}.npz', allow_pickle=False) as z:
        b = {k: z[k] for k in names}
        if 'second' in z: b['second'] = z['second']
    for v in b.values(): v.setflags(write=False)
    return b


def raw_sign(v):
    return 'positive' if v > 0 else 'negative' if v < 0 else 'zero'


def sign(v, magnitude=0., terms=256):
    eps = np.finfo(float).eps; gamma = (terms + 4) * eps / (1. - (terms + 4) * eps)
    threshold = 1e-10 + gamma * float(magnitude) / (1. - gamma)
    return 'unresolved' if abs(v) <= threshold else 'positive' if v > 0 else 'negative'


def category(guide, self_part, external, count):
    if guide != 'negative': return 'guide_not_resolved_bad'
    if not count: return 'absent_numeric_class_external_bad'
    if self_part == 'positive' and external == 'negative': return 'self_good_external_bad'
    if self_part == 'negative': return 'self_already_bad'
    return 'mixed_or_unresolved'


def group_keys(r):
    return ('all', 'config:' + r['config'], 'critical:' + str(r['critical']), 'region:' + r['region'],
            'multiplicity:' + r['multiplicity'], 'new_worse:' + str(r['new_worse_selected']),
            'visited_numeric:' + str(r['numeric_occurrences'] > 0),
            'config:' + r['config'] + '|new_worse:' + str(r['new_worse_selected']))


def aggregate(records):
    result = {}
    for r in records:
        for k in group_keys(r):
            q = result.setdefault(k, dict(pairs=0, categories={}, reference={}, guide={}, exact_record_visited=0))
            q['pairs'] += 1; q['exact_record_visited'] += int(r['exact_record_occurrences'] > 0)
            for dest, value in (('categories', r['category']), ('reference', r['directions']['reference']),
                                ('guide', r['directions']['guide'])):
                q[dest][value] = q[dest].get(value, 0) + 1
    for config in ('prospective-v2/dev-normal', 'prospective-v2/dev-joint', 'prospective-v2/dev-stress'):
        for multiplicity in ('single', 'multiple'):
            k = 'config:' + config + '|' + multiplicity
            subset = [r for r in records if r['config'] == config and r['multiplicity'] == multiplicity]
            result[k] = dict(pairs=len(subset), counts=None if not subset else {
                'new_worse_selected': sum(r['new_worse_selected'] for r in subset)},
                note='N/A when no protected pairs in stratum')
    result.setdefault('multiplicity:single', dict(pairs=0, categories=None, reference=None, guide=None))
    return result
