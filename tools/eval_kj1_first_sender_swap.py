"""Factorial replay of frozen K-J1 policies, changing only the first-send UE."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
from pathlib import Path

import numpy as np
import torch

from tools import eval_kj1_paired_grant as paired

base, policy, old = paired.base, paired.policy, paired.old
OUT = paired.OUT.with_name("kj1_first_sender_swap_v1")
ARMS = ("noPair", "vqPair")
FIELDS = ("on", "actual", "locked", "grants", "cce", "empty", "tb_retry", "flex", "fixed")


def setup():
    paired.scales.setup()
    training = paired.trial.read(paired.OUT / "training.json")
    for rep in base.REPLICAS:
        for name in ARMS:
            path = paired.OUT / f"{name}_{rep}.pt"
            assert base.checksum(path) == training["files"][path.name]
            model = paired.scales.GrantNet(128)
            model.load_state_dict(torch.load(path, weights_only=True))
            paired.prefix.MODELS[rep, name] = model.eval()


class Swap(policy.Controller):
    def __init__(self, rep, host, sender):
        super().__init__(paired.prefix.MODELS[rep, host], vq=paired.prefix.queues(host))
        self.sender = paired.prefix.MODELS[rep, sender]
        self.sender_vq = paired.prefix.queues(sender)
        self.first_picks = []

    def choose(self, state):
        grant = super().choose(state)
        batch, micro, original, physical, count, probe = self.picks[-1]
        if old.mode(original) != "fresh":
            return grant
        menu, _ = self.context.menu(state)
        choices = sorted(a for a, g in menu.items() if old.mode(a) == "fresh"
                         and (g.slot, g.rb, g.width) == (grant.slot, grant.rb, grant.width))
        assert original in choices
        chosen = original
        if len(choices) > 1:
            raw, queues, mask = policy.encode(state, self.context, menu)
            if not self.sender_vq:
                queues.fill(0)
            with torch.inference_mode():
                logits, _ = self.sender(*(torch.from_numpy(x[None]) for x in (raw, queues, mask)))
            chosen = choices[int(logits[0, choices].argmax())]
        self.first_picks.append([batch, micro, original, chosen, choices])
        self.picks[-1] = (batch, micro, chosen, physical, count, probe)
        return menu[chosen]


def business(seed):
    archive = paired.OUT / f"new_{seed}.jsonl.gz"
    receipt = paired.trial.read(paired.OUT / "run.json")
    assert base.checksum(archive) == next(r[3] for r in receipt["business"] if r[0] == seed)
    originals = {tuple(k[1:]): b for k, b in old.items(archive) if k[-1] in ARMS}
    rows = []
    with gzip.open(OUT / f"trace_{seed}.jsonl.gz", "wt", encoding="utf8", compresslevel=2) as stream:
        for lag in base.CLOCKS:
            src = base.inputs(seed, lag)
            ids = [[m.ue, m.seq, m.born, m.due] for m in src[0]]
            for rep in base.REPLICAS:
                for host in ARMS:
                    outcomes = {}
                    for sender in ARMS:
                        ctrl = Swap(rep, host, sender)
                        ep, j = base.rollout(src, ctrl)
                        block = base.capture(ep, j, ctrl)
                        if host == sender:
                            assert old.normalize(block) == originals[lag, rep, host]
                        metrics, flows, _ = old.audit.metrics(block, ids, src[2])
                        outcomes[sender] = block["messages"][1200:]
                        changed = sum(a != b for _, _, a, b, _ in ctrl.first_picks)
                        key = [seed, lag, rep, host, sender]
                        rows.append(dict(key=key, metrics={k:metrics[k] for k in (*FIELDS,"events")},
                                         flows=flows, changed=changed, first=len(ctrl.first_picks)))
                        old.write_line(stream, dict(key=key, block=block, first_picks=ctrl.first_picks))
                    diff = []
                    for no, vq in zip(outcomes["noPair"], outcomes["vqPair"], strict=True):
                        assert no[:4] == vq[:4]
                        if no[5] != vq[5]:
                            diff.append(dict(ue=no[0], seq=no[1], born_us=no[2], due_us=no[3],
                                             no_end_ns=no[4], vq_end_ns=vq[4], rescued=bool(vq[5])))
                    old.write_line(stream, dict(contrast=[seed, lag, rep, host], changes=diff))
                    rescued = sum(x["rescued"] for x in diff)
                    lost = len(diff) - rescued
                    assert rescued-lost == rows[-1]["metrics"]["on"]-rows[-2]["metrics"]["on"]
                    rows[-1].update(rescued=rescued, lost=lost)
    base.save(OUT / f"metrics_{seed}.json", rows)
    return seed


def summarize():
    seeds = list(paired.trial.NEW)
    records = {tuple(r["key"]): r for s in seeds
               for r in paired.trial.read(OUT / f"metrics_{s}.json")}
    assert len(records) == 384
    samples = np.random.default_rng(20261119).integers(0, len(seeds), size=(10000,len(seeds)))
    results = {}
    for host in ARMS:
        diffs = []
        sums = Counter()
        flow_diff = np.zeros(12, int)
        minima = {sender: np.full(12,100) for sender in ARMS}
        flow_totals = {sender: np.zeros(12,int) for sender in ARMS}
        for seed in seeds:
            for lag in base.CLOCKS:
                for rep in base.REPLICAS:
                    no, vq = [records[seed,lag,rep,host,arm] for arm in ARMS]
                    delta = {k: vq["metrics"][k]-no["metrics"][k] for k in FIELDS}
                    diffs.append([seed,lag,rep,delta["on"]])
                    sums.update(delta)
                    for k in ("rescued","lost"):
                        sums[k] += vq[k]
                    sums["swaps"] += vq["changed"]+no["changed"]
                    flow_diff += np.subtract(vq["flows"],no["flows"])
                    for sender, record in zip(ARMS,(no,vq)):
                        minima[sender] = np.minimum(minima[sender],record["flows"])
                        flow_totals[sender] += record["flows"]
        d = np.array(diffs)
        means = np.array([d[d[:,0]==s,3].mean() for s in seeds])
        results[host] = dict(sums=dict(sums), n=len(d), mean=float(means.mean()),
            ci=np.quantile(means[samples].mean(1), [.025,.975]).tolist(),
            by_lag={str(g):float(d[d[:,1]==g,3].mean()) for g in base.CLOCKS},
            by_rep={str(g):float(d[d[:,2]==g,3].mean()) for g in base.REPLICAS},
            by_seed=means.tolist(), flow_diff=flow_diff.tolist(),
            flow_min={k:v.tolist() for k,v in minima.items()},
            flow_totals={k:v.tolist() for k,v in flow_totals.items()})
    base.save(OUT / "summary.json", results)


def main():
    from time import monotonic
    start = monotonic()
    with ProcessPoolExecutor(max_workers=4, initializer=setup) as pool:
        for seed in pool.map(business, paired.trial.NEW):
            print(f"verified {seed} elapsed {monotonic()-start:.1f}s", flush=True)
    summarize()
    files = [OUT / "PROTOCOL.md", Path(__file__).resolve(), OUT / "summary.json",
             paired.OUT / "training.json", paired.OUT / "run.json",
             *sorted(OUT.glob("metrics_*.json")), *sorted(OUT.glob("trace_*.jsonl.gz"))]
    base.save(OUT / "run.json", dict(seconds=monotonic()-start, episodes=384,
              hashes={str(p.relative_to(base.ROOT)):base.checksum(p) for p in files}))


if __name__ == "__main__":
    main()
