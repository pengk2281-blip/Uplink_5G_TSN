"""Matched complete K-J1 deployments at training and held-out first failure rates."""
from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import replace
from fractions import Fraction
import gzip
from pathlib import Path
import time

import torch

from tools import eval_kj1_paired_grant as paired

base, policy, old = paired.base, paired.policy, paired.old
OUT = paired.OUT.with_name("kj1_frozen_link_transfer_v1")
SEEDS = range(8914100, 8914124)
ARMS = ("bc", "noPair", "vqPair", "deadline")
RATES = {"original": base.EVENT_RATE, "low": Fraction(1, 100)}
FLOWS = [f"ue{u}" for u in range(12)]


def weights():
    manifests = {p: paired.trial.read(p) for p in
                 (base.OUT / "run.json", paired.OUT / "training.json")}
    paths = {}
    for rep in base.REPLICAS:
        for name in ARMS[:-1]:
            if name == "bc":
                path = paired.prefix.weights(rep, name)
                digest = manifests[base.OUT / "run.json"]["frozen_weights"][path.name]
            else:
                path = paired.OUT / f"{name}_{rep}.pt"
                digest = manifests[paired.OUT / "training.json"]["files"][path.name]
            assert base.checksum(path) == digest
            paths[rep, name] = path
    return paths


def setup():
    paired.scales.setup()
    for (rep, name), path in weights().items():
        model = paired.scales.GrantNet(1 if name == "bc" else 128)
        model.load_state_dict(torch.load(path, weights_only=True))
        paired.prefix.MODELS[rep, name] = model.eval()


def business(seed):
    rows = []
    archive = OUT / f"trace_{seed}.jsonl.gz"
    actors = [(r, n) for r in base.REPLICAS for n in ARMS[:-1]] + [(0, "deadline")]
    with gzip.open(archive, "xt", encoding="utf8", compresslevel=1) as stream:
        for lag in base.CLOCKS:
            messages, clock, reference = base.inputs(seed, lag)
            ids = [[m.ue, m.seq, m.born, m.due] for m in messages]
            assert reference.seed == seed + 100000 and reference.first_failure == RATES["original"]
            for label, rate in RATES.items():
                radio = replace(reference, first_failure=rate)
                for rep, name in actors:
                    if name == "deadline":
                        ctrl = paired.DeadlineRule()
                    else:
                        ctrl = policy.Controller(paired.prefix.MODELS[rep, name], vq=name == "vqPair")
                    ep, journal = base.rollout((messages, clock, radio), ctrl)
                    block = base.capture(ep, journal, ctrl)
                    metrics, flows, _ = old.audit.metrics(block, ids, radio)
                    key = dict(seed=seed, wireless=radio.seed, lag=lag, rate=label, rep=rep, arm=name)
                    old.write_line(stream, [key, block])
                    fields = ("events","on","grants","cce","locked","actual","empty","tb_retry",
                              "cg_locked","sr_locked","missed_unsent","missed_no_decode","missed_late")
                    rows.append({**key, **{k:metrics[k] for k in fields},
                                 "cg_actual":block["cost"]["cg_actual_prb_symbols"], **dict(zip(FLOWS, flows))})
    return rows, base.checksum(archive)


def main():
    start = time.monotonic()
    paths = [OUT / "PROTOCOL.md", Path(__file__).resolve(), Path(paired.__file__),
             Path(old.audit.__file__), Path(base.__file__), Path(policy.__file__),
             *weights().values()]
    receipt = {"inputs": {str(p.relative_to(base.ROOT)):base.checksum(p) for p in paths}, "traces": {}}
    table = OUT / "episodes.csv"
    with table.open("x", newline="", encoding="utf-8-sig") as f, ProcessPoolExecutor(
            max_workers=4, initializer=setup) as pool:
        for i, (rows, digest) in enumerate(pool.map(business, SEEDS)):
            seed = SEEDS[i]
            assert len(rows) == 28 and all(r["seed"] == seed for r in rows)
            if i == 0:
                writer = csv.DictWriter(f, fieldnames=rows[0].keys())
                writer.writeheader()
            writer.writerows(rows)
            receipt["traces"][str(seed)] = digest
            print(f"Verified {i+1}/{len(SEEDS)} sources", flush=True)
    assert all(base.checksum(base.ROOT / k) == v for k,v in receipt["inputs"].items())
    base.save(OUT / "run.json", dict(**receipt, episodes=28*len(SEEDS),
              table_hash=base.checksum(table), seconds=time.monotonic()-start))


if __name__ == "__main__":
    main()
