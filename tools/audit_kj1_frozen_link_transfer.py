"""Audit the paired unit, source-level uncertainty and pre-registered decision."""
from collections import Counter
import csv
from pathlib import Path

import numpy as np

from tools import eval_kj1_frozen_link_transfer as run


def main():
    out, base = run.OUT, run.base
    receipt = run.paired.trial.read(out / "run.json")
    assert base.checksum(out / "episodes.csv") == receipt["table_hash"]
    cells = {}
    source_n = {}
    with (out / "episodes.csv").open(encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            r = {k: v if k in ("arm","rate") else int(v) for k,v in row.items()}
            key = (r["seed"],r["rate"],r["lag"],r["rep"],r["arm"])
            assert key not in cells and r["wireless"] == r["seed"]+100000
            cells[key] = r
            assert source_n.setdefault(r["seed"],r["events"]) == r["events"]
    n = np.array([source_n[s] for s in run.SEEDS])
    assert len(cells) == receipt["episodes"] == 672
    air_counts = Counter()
    changed = Counter()
    for s in run.SEEDS:
        archive = out / f"trace_{s}.jsonl.gz"
        assert base.checksum(archive) == receipt["traces"][str(s)]
        markers, ids = {}, None
        for key, block in run.old.items(archive):
            r, l, rep, a = (key[k] for k in ("rate","lag","rep","arm"))
            measured = cells[s,r,l,rep,a]
            msgs = block["messages"]
            identities = [m[:4] for m in msgs]
            if ids is None:
                ids = identities
            assert ids == identities
            assert base.verify_contract(msgs) == [measured[k] for k in run.FLOWS]
            flags = np.array([bool(m[5]) for m in msgs[1200:]])
            assert int(flags.sum()) == measured["on"] and len(flags) == source_n[s]
            markers[r,l,rep,a] = flags
            for attempt in block["attempts"]:
                if attempt[5] == 1:
                    air_counts[r,a,"attempt"] += 1
                    air_counts[r,a,"fail"] += int(not attempt[7])
        assert len(markers) == 28
        for r in run.RATES:
            for l in base.CLOCKS:
                for rep in base.REPLICAS:
                    vq = markers[r,l,rep,"vqPair"]
                    for a in ("bc","deadline","noPair"):
                        other = markers[r,l,0 if a=="deadline" else rep,a]
                        changed[r,a,"saved"] += int((vq & ~other).sum())
                        changed[r,a,"lost"] += int((other & ~vq).sum())
    boots = np.random.default_rng(20261119).integers(0,len(n),size=(10000,len(n)))

    def values(rate, arm, rep=None, lag=None, field="on"):
        replicas = (0,) if arm == "deadline" else (base.REPLICAS if rep is None else (rep,))
        clocks = base.CLOCKS if lag is None else (lag,)
        return np.array([np.mean([cells[s,rate,l,r,arm][field] for r in replicas for l in clocks])
                         for s in run.SEEDS])

    def estimate(d):
        boot = d[boots]
        return dict(count=float(d.mean()), count_ci=np.quantile(boot.mean(1),[.025,.975]).tolist(),
                    pp=float(100*d.sum()/n.sum()),
                    pp_ci=np.quantile(100*boot.sum(1)/n[boots].sum(1),[.025,.975]).tolist())

    costs = ("actual","locked","cce")
    ref_names = ("noPair","deadline","bc")
    conditions, comparisons = {}, {}
    for rate in run.RATES:
        conditions[rate] = {}
        for arm in run.ARMS:
            aggregate = estimate(values(rate,arm))
            metrics = ("on","cg_actual","cg_locked","sr_locked","grants","empty","tb_retry",*costs)
            rows = [v for (_,g,_,_,a),v in cells.items() if g==rate and a==arm]
            conditions[rate][arm] = dict(percent=aggregate["pp"],
                first_attempts=air_counts[rate,arm,"attempt"], first_failures=air_counts[rate,arm,"fail"],
                means={k:float(values(rate,arm,field=k).mean()) for k in metrics},
                per_flow_min=[min(r[k] for r in rows) for k in run.FLOWS],
                per_flow_percent=[float(values(rate,arm,field=k).mean()) for k in run.FLOWS])
        comparisons[rate] = {}
        for ref in ref_names:
            gap = values(rate,"vqPair")-values(rate,ref)
            comparisons[rate][ref] = dict(**estimate(gap),
                saved=changed[rate,ref,"saved"], lost=changed[rate,ref,"lost"],
                per_rep={str(r):estimate(values(rate,"vqPair",rep=r)-values(rate,ref,rep=r))
                         for r in base.REPLICAS},
                per_lag={str(l):estimate(values(rate,"vqPair",lag=l)-values(rate,ref,lag=l))
                         for l in base.CLOCKS},
                cost_change_pct={str(r):{k:100*(values(rate,"vqPair",rep=r,field=k).sum()/
                    values(rate,ref,rep=r,field=k).sum()-1) for k in costs} for r in base.REPLICAS},
                sources_win_tie_loss=[int(np.sum(gap>0)),int(np.sum(gap==0)),int(np.sum(gap<0))])
            assert int(gap.sum()*4) == changed[rate,ref,"saved"]-changed[rate,ref,"lost"]
    gains = {arm:values("low",arm)-values("original",arm) for arm in run.ARMS}
    interactions = {ref:estimate(gains["vqPair"]-gains[ref]) for ref in ref_names}
    lo = comparisons["low"]
    main_gap = lo["noPair"]
    tests = dict(vq_interval=main_gap["pp_ci"][0]>0, magnitude=main_gap["count"]>=.5,
                 consistent=all(x["count"]>0 for axis in ("per_rep","per_lag")
                                for x in main_gap[axis].values()),
                 reference_intervals=all(lo[a]["count_ci"][0]>=-1 for a in ("deadline","bc")),
                 rule_by_rep=all(x["count"]>=-1 for x in lo["deadline"]["per_rep"].values()),
                 low_costs=all(v<=1 for a in ("noPair","deadline")
                               for r in lo[a]["cost_change_pct"].values() for v in r.values()),
                 contracts=True)  # Each original trace passed verify_contract inside audit.metrics.
    base.save(out / "summary.json", dict(unique_events=int(n.sum()), sources=len(n), conditions=conditions,
              comparisons=comparisons, link_change={a:estimate(v) for a,v in gains.items()},
              interactions=interactions, tests=tests, proceed=all(tests.values()),
              code_hash=base.checksum(Path(__file__).resolve())))


if __name__ == "__main__":
    main()
