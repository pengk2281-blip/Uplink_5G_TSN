"""Export message-level paired outcomes and verify sender interventions against receipts."""
import csv
import gzip
import json
from collections import Counter
from pathlib import Path

from tools import eval_kj1_first_sender_swap as run


def failure(row):
    if row[5]:
        return "timely"
    return "late" if row[4] is not None else "undelivered"


def main():
    out = run.OUT
    receipt = run.paired.trial.read(out / "run.json")
    assert all(run.base.checksum(run.base.ROOT / p) == h for p,h in receipt["hashes"].items())
    exports = [out / "event_changes.csv", out / "episode_results.csv"]
    counts = Counter()
    totals = run.paired.trial.read(out / "summary.json")
    with exports[0].open("w", newline="", encoding="utf-8-sig") as events, \
            exports[1].open("w", newline="", encoding="utf-8-sig") as episodes:
        ew, pw = csv.writer(events), csv.writer(episodes)
        ew.writerow(["business","wireless","feedback_us","init","host","ue","seq","born_us",
                     "due_us","no_sender_end_ns","vq_sender_end_ns","no_outcome","vq_outcome"])
        pw.writerow(["business","wireless","feedback_us","init","host","sender",
                     "generated_events",*run.FIELDS,"first_grants","sender_changes",
                     *(f"timely_UE{u}" for u in range(12))])
        for seed in run.paired.trial.NEW:
            metrics = {tuple(r["key"]):r for r in run.paired.trial.read(out / f"metrics_{seed}.json")}
            pair = {}
            with gzip.open(out / f"trace_{seed}.jsonl.gz", "rt", encoding="utf8") as f:
                for line in f:
                    row = json.loads(line)
                    if "key" in row:
                        key = tuple(row["key"])
                        s,lag,rep,host,sender = key
                        b = row["block"]
                        m = metrics[key]
                        first = [(batch,micro,act) for batch,micro,act,*_ in b["decisions"]
                                 if run.old.mode(act)=="fresh"]
                        assert first == [(batch,micro,new) for batch,micro,_,new,_ in row["first_picks"]]
                        for _,_,orig,new,choices in row["first_picks"]:
                            assert orig in choices and new in choices
                            assert all(run.old.mode(a)=="fresh" and a%2==orig%2 for a in choices)
                        assert m["flows"] == run.base.verify_contract(b["messages"])
                        pair[sender] = b["messages"][1200:]
                        pw.writerow([s,s+100000,lag,rep,host,sender,m["metrics"]["events"],
                                     *(m["metrics"][k] for k in run.FIELDS),m["first"],m["changed"],*m["flows"]])
                        continue
                    s,lag,rep,host = row["contrast"]
                    changes = {(r["ue"],r["seq"]):r for r in row["changes"]}
                    for no,vq in zip(pair["noPair"],pair["vqPair"],strict=True):
                        assert no[:4]==vq[:4]
                        if no[5]==vq[5]:
                            continue
                        c = changes.pop(tuple(no[:2]))
                        assert (no[4],vq[4],bool(vq[5])) == (c["no_end_ns"],c["vq_end_ns"],c["rescued"])
                        counts[host,"rescued" if vq[5] else "lost"] += 1
                        ew.writerow([s,s+100000,lag,rep,host,*no[:4],no[4],vq[4],failure(no),failure(vq)])
                    assert not changes
                    pair.clear()
    for (host,label),value in counts.items():
        assert value == totals[host]["sums"][label]
    run.base.save(out / "audit.json", dict(episodes=receipt["episodes"], changed_events=sum(counts.values()),
                  hashes={p.name:run.base.checksum(p) for p in [*exports,Path(__file__)]}))


if __name__ == "__main__":
    main()
