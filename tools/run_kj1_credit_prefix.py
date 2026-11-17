"""Frozen common-prefix probability and endpoint interventions on K-J1."""
import base64
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
import os
from pathlib import Path
import time

import numpy as np
import torch

from tools import replay_kj1_window_last_grant as old
from tools import run_kj1_window_value_scale as scales

base, policy = old.run, old.policy
OUT = old.OUT.with_name('industrial_window_credit_prefix_v1_20261116')
NAMES = ('bc', 'no4', 'vq4', 'no16', 'vq16')
MODELS = {}


def read(path):
    return json.loads(path.read_text('utf8'))


def weights(rep, name):
    if name == 'old':
        return base.OUT / f'vq_{rep}.pt'
    if name == 'bc':
        return base.OUT / f'bc_{rep}.pt'
    return scales.name(rep, 'vq' if name.startswith('vq') else 'no_vq',
                       128, int(name[2:]))


def setup():
    scales.setup()
    for rep in base.REPLICAS:
        for name in (*NAMES, 'old'):
            model = scales.GrantNet(1 if name in ('old', 'bc') else 128)
            model.load_state_dict(torch.load(weights(rep, name), weights_only=True))
            MODELS[rep, name] = model.eval()


def queues(name):
    return name.startswith('vq') or name == 'old'


def probabilities(state, context, menu, rep, name, nominees):
    raw, q, mask = policy.encode(state, context, menu)
    if not queues(name):
        q = np.zeros_like(q)
    with torch.inference_mode():
        logits = MODELS[rep, name](*(torch.from_numpy(x[None]) for x in (raw, q, mask)))[0][0].double()
        probability = logits.softmax(0)
        legal = sorted(menu)
        out = dict(menu=legal, p=probability[legal].tolist(), logits=logits[legal].tolist(),
                   best=int(logits.argmax()))
        if all(a in menu for a in nominees):
            out['retry_pair'] = float(logits[nominees].softmax(0)[1])
        return out


class Intervention:
    collect = False

    def __init__(self, rep, case, prefix, grants, name, earlier, choice):
        self.rep, self.case, self.prefix, self.grants = rep, case, prefix, grants
        self.name, self.earlier, self.choice = name, earlier, choice
        self.target = case['batch'], case['micro']
        self.start = (max(0, self.target[0]-1), 0) if earlier else self.target
        self.focus, self.entry_hash = None, None
        self.picks, self.early_actions, self.stats = [], [], Counter()
        names = {name, 'bc', earlier} - {None}
        self.controllers = {n: policy.Controller(MODELS[rep, n], vq=queues(n)) for n in names}

    def choose(self, state):
        key = (state.tick//old.CYCLE, len(state.issued))
        if key < self.start:
            row = self.prefix[key]
            grant = self.grants.get(key)
            assert policy.action_id(grant) == row[2]
            self.picks.append(row)
            return grant
        if key == self.start:
            self.entry_hash = state.history_digest.hex()
        controller_name = self.earlier if key < self.target else self.name
        ctrl = self.controllers[controller_name]
        grant = ctrl.choose(state)
        _, _, a, physical, legal_size, _ = ctrl.picks[-1]
        if key < self.target:
            self.early_actions.append([*key, a])
        if key == self.target:
            c = self.case
            menu, _ = ctrl.context.menu(state)
            assert self.focus is None
            nominees = c['nominations']
            names = (self.name, 'bc') if self.earlier else (self.name,)
            distribution = {n: probabilities(state, ctrl.context, menu, self.rep, n, nominees)
                            for n in dict.fromkeys(names)}
            assert distribution[self.name]['best'] == a
            if not self.earlier:
                assert state.history_digest.hex() == c['history'] and sorted(menu) == c['menu']
                if self.name == 'old':
                    assert a == c['orig']
                    assert all(abs(distribution['old']['logits'][c['menu'].index(x)] -
                                   c['scores'][str(x)]) < 3e-5 for x in c['options'])
            a = distribution[self.choice]['best'] if isinstance(self.choice, str) else self.choice
            grant = menu[a]
            self.focus = dict(digest=state.history_digest.hex(), menu=sorted(menu), choice=a,
                              remaining=[51-x for x in state.prbs_used], issued=sorted(state.issued),
                              distributions=distribution)
        self.picks.append([*key, a, physical, legal_size, None])
        return grant


def encode_bits(bits):
    return base64.b64encode(np.packbits(np.frombuffer(bits, dtype=np.uint8)).tobytes()).decode()


def branch(src, identities, parent, index, grants, rep, case, name, earlier, choice):
    ctrl = Intervention(rep, case, index, grants, name, earlier, choice)
    ep, journal = base.rollout(src, ctrl)
    assert ctrl.entry_hash is not None and (earlier or ctrl.focus)
    block = base.capture(ep, journal, ctrl)
    cutoff = ctrl.start
    actual_prefix = [d for d in block['decisions'] if tuple(d[:2]) < cutoff]
    assert actual_prefix == parent['decisions'][:len(actual_prefix)]
    ng = sum(d[2] != policy.STOP for d in actual_prefix)
    assert block['grants'][:ng] == parent['grants'][:ng]
    metrics, per_flow, timely = old.audit.metrics(block, identities, src[2])
    selected = ('events', 'on', 'flex', 'fixed', 'locked', 'actual', 'grants', 'cce', 'empty', 'tb_retry')
    outcome = dict(metrics={k: metrics[k] for k in selected}, per_flow=per_flow,
                   event_bits=encode_bits(timely[1200:]), entry=ctrl.entry_hash,
                   focus=ctrl.focus, early=ctrl.early_actions)
    # Delta retains every individual message's endpoint, every grant and every radio attempt.
    delta = old.receipt_delta(parent, block)
    assert all(v == block[k] for k, v in old.expand_delta(parent, delta).items())
    return outcome, delta


def process(job):
    key, parent, cases, deadline = job
    seed, lag, rep = key
    tag = f'{seed}_{lag}_{rep}'
    archive = OUT / (tag + '.jsonl.gz')
    summary = OUT / (tag + '.json')
    src = base.inputs(seed, lag)
    identities = [[m.ue, m.seq, m.born, m.due] for m in sorted(src[0])]
    grants = old.original_grants(parent)
    index = {tuple(d[:2]): d for d in parent['decisions']}
    rows = []
    count = 0
    with gzip.open(archive, 'xt', encoding='utf8', compresslevel=1) as stream:
        for i, (case, expected) in enumerate(cases):
            f, r = case['nominations']
            assert [f, r] == [expected['fresh'], expected['retry']] and f % 2 == r % 2
            row = dict(b=case['batch'], m=case['micro'], orig=case['orig'], f=f, r=r,
                       history=case['history'], scope=case['scope'], local={}, earlier={})
            def run(label, name, early, choice):
                nonlocal count
                if time.time() > deadline:
                    raise TimeoutError('registered wall-clock limit')
                outcome, delta = branch(src, identities, parent, index, grants, rep, case, name, early, choice)
                old.write_line(stream, [[row['b'], row['m'], label], delta])
                count += 1
                outcome['receipt'] = label
                return outcome
            if i == 0:
                for act, side in ((f, 'f'), (r, 'r')):
                    outcome = run('old_'+side, 'old', None, act)
                    assert all(outcome['metrics'][k] == expected[side][k] for k in
                               ('on', 'flex', 'locked', 'actual', 'grants', 'cce', 'empty', 'tb_retry'))
                    row.setdefault('reference', {})[side] = outcome
            for name in NAMES:
                left = run(name+'_f', name, None, f)
                right = run(name+'_r', name, None, r)
                assert left['focus']['distributions'] == right['focus']['distributions']
                row['local'][name] = [left, right]
            if seed in old.FRESH_SOURCES:
                for name in ('no16', 'vq16'):
                    crossed = {}
                    for early, letter in ((name, 'P'), ('bc', 'B')):
                        natural = run(name+'_'+letter+'P', name, early, name)
                        crossed[letter+'P'] = natural
                        focus = natural['focus']
                        if focus is None or focus['distributions']['bc']['best'] == focus['choice']:
                            crossed[letter+'B'] = natural
                        else:
                            alternate = run(name+'_'+letter+'B', name, early, 'bc')
                            assert natural['early'] == alternate['early']
                            assert focus['digest'] == alternate['focus']['digest']
                            crossed[letter+'B'] = alternate
                    assert len({x['entry'] for x in crossed.values()}) == 1
                    row['earlier'][name] = crossed
            rows.append(row)
    base.save(summary, dict(key=key, rows=rows, runs=count))
    return [*key, len(rows), count, base.checksum(summary), base.checksum(archive)]


def main():
    start = time.time()
    receipt = OUT/'run.json'
    if receipt.exists():
        raise FileExistsError(receipt)
    parents = (old.OUT, old.OUT/'event_capacity')
    scaled = read(scales.OUT/'run.json')
    initial = read(base.OUT/'run.json')
    assert scaled['status'] == initial['status'] == 'complete' and scaled['scale'] == 128
    hashes = {}
    for rep in base.REPLICAS:
        for name in (*NAMES, 'old'):
            p = weights(rep, name)
            digest = base.checksum(p)
            assert digest == (initial['frozen_weights'] if p.parent == base.OUT else scaled['weights'])[p.name]
            hashes[str(p.relative_to(base.ROOT))] = digest
    for registry in (initial, scaled):
        assert all(base.checksum(base.ROOT / p) == digest for p, digest in registry['code'].items())
    cases = defaultdict(list)
    for folder in parents:
        census, audit = read(folder/'census.json'), read(folder/'analysis.json')
        for file, digest in [('public_cases.jsonl.gz', census['public']), ('positions.jsonl.gz', audit['outputs']['positions.jsonl.gz']),
                             ('mothers.jsonl.gz', census['mothers'])]:
            p = folder/file
            assert base.checksum(p) == digest
            hashes[str(p.relative_to(base.ROOT))] = digest
        lookup = {(r['seed'],r['lag'],r['rep'],r['b'],r['m']): r for r in old.items(folder/'positions.jsonl.gz')}
        for key, group in old.items(folder/'public_cases.jsonl.gz'):
            for c in group:
                pos = (*key, c['batch'], c['micro'])
                cases[tuple(key)].append((c, lookup.pop(pos)))
        assert not lookup
    assert sum(map(len, cases.values())) == 489
    for p in (OUT/'PROTOCOL.md', Path(__file__).resolve(), Path(old.__file__), Path(old.audit.__file__)):
        hashes[str(p.relative_to(base.ROOT))] = base.checksum(p)
    record = dict(status='running', pid=os.getpid(), code_inputs=hashes, chunks=[])
    base.save(receipt, record)
    def jobs():
        for key, parent in old.items(old.OUT/'mothers.jsonl.gz'):
            group = sorted(cases[tuple(key)], key=lambda x: (x[0]['batch'], x[0]['micro']))
            assert len(group) == len({x[0]['batch'] for x in group})
            yield key, parent, group, start + 42*60
    try:
        with ProcessPoolExecutor(max_workers=4, initializer=setup) as pool:
            # Bounded submissions keep large archived mother records out of the manager's queue.
            from itertools import islice
            pending = jobs()
            while batch := list(islice(pending, 12)):
                for chunk in pool.map(process, batch):
                    record['chunks'].append(chunk)
                    base.save(receipt, record)
                print('completed mothers',len(record['chunks']),flush=True)
        assert len(record['chunks']) == 144 and sum(x[3] for x in record['chunks']) == 489
        record['status'] = 'complete'
    except Exception as exc:
        record.update(status='failed', error=repr(exc))
        raise
    finally:
        record['seconds'] = time.time()-start
        base.save(receipt, record)


if __name__ == '__main__':
    main()
