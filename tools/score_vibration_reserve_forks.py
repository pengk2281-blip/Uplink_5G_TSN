"""Align each independent full-source branch to the frozen grants and TSN receipts."""
import argparse
import csv
import gzip
import json
from pathlib import Path

import numpy as np
from tools import audit_vibration_service_interval as score
from tools.replay_vibration_reserve_forks import frozen, OUT, load_cases
from tools.verify_vibration_grant_area import WIRE


def verify_prefix(old,new,case):
    batch=case["cut_ns"]//5_000_000
    order,gw=case["order"],case["gw"]
    ends=[int(np.searchsorted(r["batch"],batch)) for r in (old,new)]
    assert ends[0]==ends[1] and np.array_equal(old[:ends[0]],new[:ends[1]])
    before,after=[r[start:int(np.searchsorted(r["batch"],batch,side="right"))] for r,start in zip((old,new),ends)]
    assert np.array_equal(before[before["order"]<order],after[after["order"]<order])
    original,=before[before["order"]==order]
    assert int(original["gateway"])==gw and int(original["width"])==case["width2056"]
    changed=after[(after["order"]==order) & (after["gateway"]==gw)]
    if case["width1028"]>0:
        assert len(changed)==1 and int(changed[0]["width"])==case["width1028"]
    else:
        assert len(changed)==0
    def serialize(rows):
        return [{name:int(row[name]) for name in WIRE.names} for row in rows]
    return dict(matching_grants_before=ends[0]+len(before[before["order"]<order]),
                baseline_batch=serialize(before),branch_batch=serialize(after))


def branch_receipts(dest,src,due):
    data=np.memmap(dest,dtype=score.RECEIPT,mode="r")
    assert len(data)==len(src)
    ends=np.full(len(data),-1,dtype=np.int64)
    for start in range(0,len(src),131072):
        piece=data[start:start+131072]
        idx=np.searchsorted(src["id"],piece["id"])
        assert np.array_equal(src["id"][idx],piece["id"])
        assert np.array_equal(src["flow"][idx],piece["flow"])
        assert np.array_equal(src["born"][idx],piece["born"]) and np.array_equal(due[idx],piece["due"])
        assert np.all(piece["end"]>piece["born"]) and np.all(piece["open"]>piece["born"])
        ends[idx]=piece["end"]
    assert np.all(ends>0)
    return ends


def main(path,box):
    cases=load_cases(path)
    catalog,src,due,groups=score.source()
    pairs=score.press_pairs(catalog,src,groups)
    output=[]
    for seed in sorted({c["seed"] for c in cases}):
        ref=frozen.ROOT/str(seed)/"public_fit"
        old=score.read_receipts(ref,src,due)
        timely=(old<=due)&((src["flow"]<48)|(old<due))
        baseline_cost=json.loads((ref/"costs.json").read_text())
        with gzip.open(ref/"widths.bin.gz","rb") as stream:
            frozen_grants=np.frombuffer(stream.read(),dtype=WIRE)
        for case in (c for c in cases if c["seed"]==seed):
            cut,order,gw=case["cut_ns"],case["order"],case["gw"]
            dst=box/f"{seed}_{cut}_{order}_{gw}"/"out"
            grants=np.memmap(dst/"widths.bin",dtype=WIRE,mode="r")
            prefix=verify_prefix(frozen_grants,grants,case)
            ends=branch_receipts(dst/"receipts.bin",src,due)
            changed=np.flatnonzero(old!=ends)
            assert np.all(np.minimum(old[changed],ends[changed])>cut)
            on_time=(ends<=due)&((src["flow"]<48)|(ends<due))
            def identity(i):
                flow=int(src["flow"][i]); info=catalog[flow]
                return dict(id=int(src["id"][i]),born_ns=int(src["born"][i]),due_ns=int(due[i]),
                            flow=flow,gateway=info["gateway"],kind=info["kind"],receiver=info["dst"],
                            original_end_ns=int(old[i]),fork_end_ns=int(ends[i]),
                            original_timely=bool(timely[i]),fork_timely=bool(on_time[i]))
            gained,lost=[],[]
            for g,i,j,births in pairs:
                a=timely[i]&timely[j]
                b=on_time[i]&on_time[j]
                for k in np.flatnonzero(a!=b):
                    (gained if b[k] else lost).append([identity(i[k]),identity(j[k])])
            cost=json.loads((dst/"costs.json").read_text())
            assert baseline_cost.keys()==cost.keys()
            delta={k:v-baseline_cost[k] for k,v in cost.items()}
            assert all(delta[k]==0 for k in ("used_IP_B","CCE_available","PUSCH_PRB_symbols_available",
                                             "PUCCH_SR_PRB_symbols_reserved","srs_PRB_symbols"))
            changed_ends=OUT/"fork_differences"
            changed_ends.mkdir(exist_ok=True)
            name=changed_ends/f"{seed}_{cut}_{order}_{gw}.csv.gz"
            with gzip.open(name,"wt",encoding="utf-8",newline="") as f:
                w=csv.DictWriter(f,fieldnames=list(identity(0)))
                w.writeheader()
                for i in changed:w.writerow(identity(i))
            by_flow=[]
            for flow,idx in enumerate(groups):
                by_flow.append(dict(flow=flow,count=len(idx),baseline_timely=int(np.count_nonzero(timely[idx])),
                                    fork_timely=int(np.count_nonzero(on_time[idx])),
                                    gained=int(np.count_nonzero(~timely[idx]&on_time[idx])),
                                    lost=int(np.count_nonzero(timely[idx]&~on_time[idx]))))
            flips=[identity(i) for i in np.flatnonzero(on_time!=timely)]
            output.append(dict(case=case,**prefix,changed_receipts=len(changed),changed_file=str(name.relative_to(OUT)),
                            all_ids_matched=len(ends),timeliness_flips=flips,gained_pairs=gained,lost_pairs=lost,
                            flow_scores=by_flow,whole_cost_delta=delta))
    (OUT/"forks.json").write_text(json.dumps(dict(**json.loads((box/"run_hashes.json").read_text()),
                branches=output),ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    for x in output:
        print(x["case"]["seed"],x["case"]["cut_ns"],x["changed_receipts"],len(x["gained_pairs"]),
              len(x["lost_pairs"]),x["whole_cost_delta"]["PUSCH_PRB_symbols_granted"])


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases",type=Path)
    parser.add_argument("box",type=Path)
    args=parser.parse_args()
    main(args.cases,args.box)
