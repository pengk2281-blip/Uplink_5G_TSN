"""Reconcile census and counterfactual receipts, export the message-level index."""
from collections import Counter
import csv
import gzip
import json

import numpy as np

from tools.review_kj1_first_tx_opportunity import OUT, age, archive, base, trial


def load(name):
    with gzip.open(OUT/name, "rt", encoding="utf8") as stream:
        return [json.loads(line) for line in stream]


def totals(rows):
    return dict(n=len(rows),sources=len({r["key"][0] for r in rows}),
        target=sum(r["target_after"][5] for r in rows),
        changes={k:sum(len(r["changes"][k]) for r in rows)
                 for k in ("event_saved","event_lost","state_saved","state_lost")},
        delta={k:sum(r["delta"][k] for r in rows)
               for k in ("on","actual","locked","grants","flex","fixed")},
        sign=dict(Counter(str(np.sign(r["delta"]["on"])) for r in rows)))


def by_source(rows):
    groups = [[r for r in rows if r["key"][0]==s] for s in age.NEW]
    ix = np.random.default_rng(4096).integers(len(groups),size=(10000,len(groups)))
    n = np.array([len(g) for g in groups])[ix].sum(1)
    result = {}
    for field in ("on","actual","locked","grants","flex"):
        grouped = np.array([sum(r["delta"][field] for r in g) for g in groups])
        bs = grouped[ix].sum(1)[n>0]/n[n>0]
        result[field] = [float(grouped.sum()/len(rows)), *np.quantile(bs,[.025,.975]).tolist()]
    return result


def summarize(census,branches):
    last = [r for r in census if "last" in r]
    quota = [r for r in census if r["class"]=="blocked_by_quota"]
    reasons = Counter()
    for r in quota:
        _,_,_,g,d,f = r["first_quota_block"]
        limits = (g-f<1, d-108*f<180)
        assert any(limits)
        reasons[str(limits)] += 1
    urgencies = Counter()
    for r in last:
        l = r["last"]
        if l["kind"]=="fresh_event":
            risk = tuple(l["next_earliest_ns"]>(x[2]+20000)*1000
                         for x in (l["request"],l["recipient_request"]))
            urgencies[str(risk)] += 1
    reads = [r["sr"][0][2]-r["born"] for r in census]
    # Under the open FIFO, the two configured states consume 2720 ns.
    # With a 15-PRB target, the remaining 18 PRB fit at most two more
    # states (2720 ns) or one event (2160 ns). Include target serialization.
    worst_open_late = sum((r["last"]["pos"][0]+1)*5000000+v[0]*500000+7600 > r["due"]*1000
                          for r in last for v in r["last"]["options"])
    return dict(n=len(census),unique=len({(r["key"][0],*r["key"][-2:]) for r in census}),
        classes=dict(Counter(r["class"] for r in census)),
        sr_read_delay_us=np.percentile(reads,[0,50,100]).tolist(),
        open_changes=sum((r["open_last"][:2] if "open_last" in r else None)!=
                         (r["last"]["pos"] if "last" in r else None) for r in census),
        open_slot_set_changes=sum({v[0] for v in r["last"]["options"]}!=set(r["open_last"][2])
                                  for r in last if r.get("open_last",[])[:2]==r["last"]["pos"]),
        robust=sum(r["last"]["robust"] for r in last),worst_open_late_slots=worst_open_late,
        ppo_ever_pending=sum("first_pending" in r for r in census),
        first_quota_block_batches=np.percentile([r["first_quota_block"][0] for r in quota],[0,50,100]).tolist(),
        quota_limit_counts=dict(reasons),public_next_late_target_vs_selected=dict(urgencies),
        all=totals(branches), near=totals([r for r in branches if abs(r["delta"]["actual"])<=180]),
        exact=totals([r for r in branches if r["delta"]["actual"]==0]),
        source_cluster=by_source(branches))


def main():
    receipt = age.read(OUT/"receipt.json")
    assert all(base.checksum(OUT/k)==v for k,v in receipt["files"].items())
    cs = load("census.jsonl.gz")
    branches = load("changes.jsonl.gz")
    outcomes = {tuple(r["key"]):r for r in branches}
    summary = {str(clock):summarize([r for r in cs if r["key"][1]==clock],
                                    [r for r in branches if r["key"][1]==clock]) for clock in base.CLOCKS}
    summary["all"] = summarize(cs,branches)
    competitors = {}
    open_flips = Counter()
    for seed in age.NEW:
        data = archive(seed)
        path = OUT/f"branches_{seed}.jsonl.gz"
        for key, side in load(path.name) if path.exists() else ():
            s,lag,rep,u,seq = key
            report = outcomes[tuple(key)]
            assert trial.trace_hash(side)==report["branch_trace"]
            left = data[lag,rep][0]
            assert trial.trace_hash(left)==report["policy_trace"]
            assert base.verify_contract(side["messages"]) and len(side["messages"])==len(left["messages"])
            open_flips["counterfactual_event_gate_open_flips"] += sum(bool(r[5])!=(r[6] is not None and r[6]<=r[3]*1000)
                for r in side["messages"] if r[0]>=12)
        for r in (x for x in cs if x["key"][0]==seed and x["class"]=="fresh_event"):
            _,lag,rep,u,seq = r["key"]
            other,slot = r["last"]["recipient"]
            block = data[lag,rep][0]
            attempt, = (x for x in block["attempts"] if x[0]==slot and x[1]==other)
            if attempt[6] is None:
                result = "empty"
            else:
                packet, = (x for x in block["messages"] if x[:2]==[other,attempt[6]])
                result = "delivered" if packet[5] else "missed"
            competitors[tuple(r["key"])] = result
        for (lag,rep),(block,metrics) in data.items():
            if rep:
                open_flips["factual_event_gate_open_flips"] += metrics["gate_saved"]+metrics["gate_lost"]
    summary["competitor_factual_delivery"] = dict(Counter(competitors.values()))
    summary["open_delivery_flips"] = dict(open_flips)
    base.save(OUT/"summary.json",summary)
    with (OUT/"events.csv").open("w", newline="",encoding="utf-8-sig") as stream:
        w = csv.writer(stream)
        w.writerow(["业务种子","额外反馈延迟us","初始化","事件UE","序号","生成us","期限us","规则出口ns",
            "首次本消息SR采样us","收到SR通知us","首次决策读到该通知us","目标在候选发送时仍存活且UE请求待处理的首次决策us",
            "类别","最后合格批","批内序号从0起","决策us","原接收UE","原物理槽","候选物理槽",
            "公开生成下界us","公开生成上界us","原先被选新事件结局","目标改授后按期","事件救","事件挤",
            "周期救","周期挤","实发差PRB符号","锁定差PRB符号","笔数差"])
        for r in cs:
            l=r.get("last",{})
            d=outcomes.get(tuple(r["key"]))
            p=r.get("first_pending")
            w.writerow([*r["key"],r["born"],r["due"],r["rule_end_ns"],*r["sr"][0],p[2] if p else None,
                r["class"],*l.get("pos",[None,None]),l.get("tick_us"),*(l.get("recipient") or [None,None]),
                l.get("slot"),*l.get("request",[None,None,None])[1:],competitors.get(tuple(r["key"])),
                d["target_after"][5] if d else None,
                *[len(d["changes"][k]) if d else None for k in ("event_saved","event_lost","state_saved","state_lost")],
                *[d["delta"][k] if d else None for k in ("actual","locked","grants")]])


if __name__=="__main__":
    main()
