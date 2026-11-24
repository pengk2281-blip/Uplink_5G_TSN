"""Replay isolated double-wave witnesses and retain end-to-end paired evidence."""
import argparse
import gzip
import hashlib
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import tempfile

from tools import compare_vibration_service as old
from tools import compare_vibration_global as global_replay
from tools.audit_wave_pair_forks import prepare_reference, audit_fork
from tools.vibration_pair_executor import compile_fork, run_fork


OUT = old.OUT.parent / "vibration_pair_feasibility_v1"
SECONDS = range(60,1200,60)


def save(path, obj):
    tmp = path.with_suffix(".part")
    with gzip.open(tmp, "wt", encoding="utf-8") as f:
        json.dump(obj,f,separators=(",",":"))
    os.replace(tmp,path)


def load(path):
    with gzip.open(path,"rt",encoding="utf-8") as f:
        return json.load(f)


def run_seed(job):
    seed, stage = job
    path = OUT/str(seed)
    path.mkdir(parents=True,exist_ok=True)
    archived = json.loads((global_replay.OUT/"results.json").read_text(encoding="utf-8"))
    ref_arm = archived["results"][str(seed)]["arms"]["global_feedback"]
    assert old.base.prior.incoming.frozen.sha256(old.RADIO/f"{seed}.bin")==archived["results"][str(seed)]["radio_sha256"]
    with tempfile.TemporaryDirectory(dir=old.HERE/"tmp") as tmp:
        box=Path(tmp)
        exe=compile_fork(box)
        flows, original, waves=old.prepare(box)
        records,costs,counters,trace=run_fork(box,exe,flows,seed,0,"reference")
        assert len(records)==original+waves
        stat=old.summarize(records,costs,counters,flows)[0]
        for field in ("late_ids","costs","per_flow_and_period","gate_identity_flips"):
            assert stat[field]==ref_arm[field],field
        ref=prepare_reference((records,costs,counters),flows)
        prefixes={r["release_ns"]//old.SECOND:r["prefix_sha256"] for r in trace["prefix"]}
        save(path/"reference.json.gz",trace)
        for second in SECONDS:
            if stage=="primary":
                modes=[("protected","protected",{}),("wave","wave",{})]
            else:
                bound=json.loads((OUT/"bounds.json").read_text(encoding="utf-8"))
                b=next(r for r in bound if r["seed"]==seed and r["second"]==second)
                from tools.classify_wave_pairs import extra_candidates
                existing={p.name.split(".")[0].split("_",1)[1]:load(p)["audit"] for p in path.glob(f"{second}_*.json.gz")}
                modes=extra_candidates(b,existing,seed,second,stage)
            for name,mode,options in modes:
                result=run_fork(box,exe,flows,seed,second,mode,**options)
                rows,cost,counters,branch=result
                assert len(branch["prefix"])==1 and branch["prefix"][0]["prefix_sha256"]==prefixes[second]
                summary=audit_fork(ref,(rows,cost,counters),second)
                assert summary["target_timely_before"]==1
                summary["prefix"]["grant_prefix_sha256"]=prefixes[second]
                summary["prefix"]["grant_prefix_matches_reference"]=True
                save(path/f"{second}_{name}.json.gz",
                     {"mode":name,"seed":seed,"second":second,
                      "script":[[a,b,gw] for (a,b),gw in options.get("script",{}).items()],
                      "audit":summary,"choices":branch["choices"],"public":branch["public"]})
        print(f"{seed} {stage} complete",flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage",choices=["primary","handshake","finish"],default="primary")
    stage=parser.parse_args().stage
    assert hashlib.sha256((OUT/"PROTOCOL.md").read_bytes()).hexdigest()=="328a825a935e0657b523c4c1404391f9ace5dc844b53f955df19589ed46363cf"
    with ProcessPoolExecutor(max_workers=2) as workers:
        list(workers.map(run_seed,[(s,stage) for s in (1811,1812)]))


if __name__=="__main__":
    main()
