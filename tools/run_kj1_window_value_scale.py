"""Fixed-scale critic intervention on the frozen industrial H10 PPO experiment."""
import gzip
import hashlib
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from tools import audit_kj1_window_contract_ppo as audit
from tools import run_kj1_window_contract_ppo as base

policy = base.policy
ppo = policy.ppo
OUT = base.OUT.with_name('industrial_window_value_scale_v1_20261116')
DEV = range(762700, 762708)
NEW = range(762800, 762824)
NODES = (4, 8, 16)


def setup():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)


def budget(deadline):
    if time.time() > deadline:
        raise TimeoutError('registered execution budget exhausted')


class GrantNet(ppo.GrantNet):
    """The controller sees value in original reward units at every decision."""
    def __init__(self, scale):
        super().__init__(policy.RAW, policy.VQ)
        self.scale = scale

    def forward(self, raw, queues, mask):
        scores, value = super().forward(raw, queues, mask)
        return scores, value if self.scale == 1 else value * self.scale


def start_net(rep, scale):
    model = GrantNet(scale)
    model.load_state_dict(torch.load(base.OUT / f'bc_{rep}.pt', weights_only=True))
    with torch.no_grad():
        model.critic[-1].weight.div_(scale)
        model.critic[-1].bias.div_(scale)
    return model


def update_scaled(model, optimizer, episodes, use_queues, generator):
    # Baseline credit includes full rewards and raw-unit bootstraps.
    rows = [row for records, _ in episodes for row in records]
    pairs = [ppo.credit(records, journal) for records, journal in episodes]
    adv, targets = (torch.from_numpy(np.concatenate(part).astype(np.float32)) for part in zip(*pairs))
    raw, queues, mask, chosen = ppo.packed(rows, use_queues)
    old = torch.tensor([row.logp for row in rows], dtype=torch.float32)
    control = mask.sum(1) > 1
    adv = (adv - adv[control].mean()) / (adv[control].std(unbiased=False) + 1e-8)
    with torch.no_grad():
        first, _ = model(raw, queues, mask)
        mismatch = float((first.log_softmax(1).gather(1, chosen[:, None]).squeeze(1) - old).abs().max())
        if mismatch > 3e-5:
            raise ValueError(f'rollout/replay log probability mismatch {mismatch}')
    for _ in range(4):
        for ix in torch.randperm(len(rows), generator=generator).tensor_split(8):
            logits, values = model(raw[ix], queues[ix], mask[ix])
            logs = logits.log_softmax(1)
            ratio = (logs.gather(1, chosen[ix, None]).squeeze(1) - old[ix]).exp()
            active = control[ix]
            loss = .5 * ((values - targets[ix]) / model.scale).square().mean()
            if active.any():
                clipped = torch.minimum(ratio * adv[ix], ratio.clamp(.8, 1.2) * adv[ix])
                entropy = -(logs.exp() * logs).sum(1)
                loss = loss - clipped[active].mean() - .005 * entropy[active].mean()
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), .5)
            optimizer.step()
    return dict(steps=len(rows), controllable=int(control.sum()), logp_replay_max_error=mismatch)


def actual_returns(journal):
    rewards = np.zeros(205, dtype=np.float64)
    for msg, (end, on) in journal.items():
        if not msg.periodic:
            tick = end if on else msg.due * base.AIR.US
            batch = min(204, max(0, (tick - base.AIR.CONTROL - 1) // base.AIR.CYCLE))
            rewards[batch] += 1 if on else -1
    returns = rewards.copy()
    for batch in reversed(range(204)):
        returns[batch] += .99 * returns[batch + 1]
    return rewards, returns


def name(rep, arm, scale, node):
    return OUT / f'{arm}_{rep}_s{scale}_u{node}.pt'


def train(job):
    rep, arm, scale, deadline = job
    model = start_net(rep, scale)
    opt = torch.optim.Adam(model.parameters(), lr=.0003)
    generator = torch.Generator().manual_seed(rep + 1)
    records = []
    for offset in range(0, len(base.TRAIN), 4):
        batch = []
        traces = []
        for i in range(offset, offset + 4):
            budget(deadline)
            seed, lag = base.TRAIN[i], base.CLOCKS[i % 2]
            ctrl = policy.Controller(model, vq=arm == 'vq', draw=f'{rep}/{seed}', collect=True)
            ep, journal = base.rollout(base.inputs(seed, lag), ctrl)
            base.verify_contract(base.capture(ep, journal, ctrl)['messages'])
            batch.append((ctrl.decisions, journal))
            traces.append([seed, lag, len(ep.grant_log), sum(ok for m, (_, ok) in journal.items() if not m.periodic)])
        if scale == 1:
            metrics = ppo.update(model, opt, batch, arm == 'vq', generator, minibatches=8)
        else:
            metrics = update_scaled(model, opt, batch, arm == 'vq', generator)
        node = offset // 4 + 1
        records.append(dict(update=node, episodes=traces, **metrics))
        if node in NODES:
            torch.save(model.state_dict(), name(rep, arm, scale, node))
    if scale == 1:
        old = torch.load(base.OUT / f'{arm}_{rep}.pt', weights_only=True)
        assert all(torch.equal(value, old[key]) for key, value in model.state_dict().items())
    assert bool(torch.count_nonzero(model.queues.weight)) == (arm == 'vq')
    base.save(OUT / f'train_{rep}_{arm}_s{scale}.json', records)
    return [rep, arm, scale]


def evaluate(job):
    split, seed, scale, deadline = job
    results = []
    nodes = NODES if split == 'dev' else (16,)
    modes = ('greedy', 'sample') if split == 'new' and seed < NEW.start + 8 else ('greedy',)
    configs = []
    for rep in base.REPLICAS:
        configs.append((rep, 'bc', 1, 0, start_net(rep, 1).eval()))
        for arm in ('no_vq', 'vq'):
            for units in (1, scale):
                for node in nodes:
                    model = GrantNet(units)
                    model.load_state_dict(torch.load(name(rep, arm, units, node), weights_only=True))
                    configs.append((rep, arm, units, node, model.eval()))
    if split == 'new':
        configs.append((0, 'window', 1, 0, None))
    output = OUT / f'{split}_{seed}.jsonl.gz'
    with gzip.open(output, 'xt', encoding='utf8', compresslevel=2) as archive:
        for lag in base.CLOCKS:
            src = base.inputs(seed, lag)
            identities = [[m.ue, m.seq, m.born, m.due] for m in sorted(src[0])]
            for rep, arm, units, node, model in configs:
                for mode in modes:
                    if arm == 'window' and mode == 'sample':
                        continue
                    budget(deadline)
                    draw = f'val/{rep}/{seed}' if mode == 'sample' else None
                    ctrl = policy.Controller(model, vq=arm == 'vq', draw=draw, collect=model is not None)
                    ep, journal = base.rollout(src, ctrl)
                    block = base.capture(ep, journal, ctrl)
                    if model is not None:
                        block['decisions'] = [(d.batch, d.micro, d.action, None, int(d.mask.sum()), None)
                                              for d in ctrl.decisions]
                    metrics, per_flow, timely = audit.metrics(block, identities, src[2])
                    key = [split, seed, lag, rep, arm, units, node, mode]
                    rewards, returns = actual_returns(journal)
                    assert int(rewards.sum()) == 2 * metrics['on'] - metrics['events']
                    block['batch_rewards'] = rewards.astype(int).tolist()
                    if model is not None:
                        first = [d for d in ctrl.decisions if d.micro == 0]
                        assert [d.batch for d in first] == list(range(205))
                        pred = np.array([d.value for d in first])
                        error = pred - returns
                        metrics.update(mae=float(abs(error).mean()), mse=float((error**2).mean()),
                                       bias=float(error.mean()), prediction0=pred[0], return0=returns[0])
                        block['batch_values'] = pred.tolist()
                    archive.write(json.dumps([key, block], separators=(',', ':')) + '\n')
                    results.append([key, metrics, per_flow])
    base.save(OUT / f'metrics_{split}_{seed}.json', results)
    return [split, seed, len(results), base.checksum(output)]


def main():
    setup()
    start = time.time()
    deadline = start + 40 * 60
    receipt = OUT / 'run.json'
    if receipt.exists():
        raise FileExistsError(receipt)
    original = json.loads((base.OUT / 'run.json').read_text('utf8'))
    assert original['status'] == 'complete'
    assert all(base.checksum(base.ROOT / p) == h for p, h in original['code'].items())
    assert all(base.checksum(base.OUT / p) == h for p, h in original['frozen_weights'].items())
    assert not ((set(base.DEMO) | set(base.TRAIN) | set(base.HELD)) & (set(NEW) | set(DEV)))
    assert not set(NEW) & set(DEV)
    code = {str(p.relative_to(base.ROOT)): base.checksum(p) for p in
            (Path(__file__).resolve(), OUT / 'PROTOCOL.md', Path(audit.__file__), base.OUT / 'run.json')}
    record = dict(status='running', pid=os.getpid(), python=sys.version, code=code, trained=[], evaluated=[])
    base.save(receipt, record)
    try:
        starts = []
        for i, seed in enumerate(base.DEMO):
            _, journal = base.rollout(base.inputs(seed, base.CLOCKS[i % 2]), policy.Controller())
            starts.append(float(actual_returns(journal)[1][0]))
        scale = 2 ** round(math.log2(np.mean(starts)))
        assert scale > 1
        record.update(scale=scale, demo_initial_returns=starts)
        # Exact policy and physical value parity after the power-of-two reparameterization.
        probe = policy.Controller(collect=True)
        base.rollout(base.inputs(base.DEMO[0], 0), probe)
        for rep in base.REPLICAS:
            raw = start_net(rep, 1)
            adj = start_net(rep, scale)
            for use_queues in (False, True):
                x, q, m, _ = ppo.packed(probe.decisions, use_queues)
                with torch.no_grad():
                    a, b = raw(x, q, m)
                    c, d = adj(x, q, m)
                assert torch.equal(a, c) and torch.equal(b, d)
        base.save(receipt, record)
        with ProcessPoolExecutor(max_workers=2, initializer=setup) as pool:
            jobs = [(rep, arm, s, deadline) for s in (1, scale) for rep in base.REPLICAS for arm in ('no_vq', 'vq')]
            for key in pool.map(train, jobs):
                record['trained'].append(key)
                base.save(receipt, record)
                print('frozen', key, flush=True)
            record['weights'] = {p.name: base.checksum(p) for p in sorted(OUT.glob('*.pt'))}
            assert len(record['weights']) == 24
            record['frozen_seconds'] = time.time() - start
            base.save(receipt, record)
            jobs = [(split, seed, scale, deadline) for split, seeds in (('dev', DEV), ('new', NEW)) for seed in seeds]
            for result in pool.map(evaluate, jobs):
                record['evaluated'].append(result)
                base.save(receipt, record)
        assert all(base.checksum(OUT / p) == h for p, h in record['weights'].items())
        record.update(status='complete', summaries={p.name: base.checksum(p) for p in
                     sorted([*OUT.glob('metrics_*.json'), *OUT.glob('train_*.json')])})
    except Exception as exc:
        record.update(status='failed', error=repr(exc))
        raise
    finally:
        record['seconds'] = time.time() - start
        base.save(receipt, record)


if __name__ == '__main__':
    main()
