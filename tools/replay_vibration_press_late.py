"""Replay registered late press reports and single causal grant substitutions to the same end."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import gzip
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

from tools import replay_vibration_five_windows as previous
from tools import vibration_five_observer as observer
from tools.compare_vibration_service import change


ROOT = previous.OUT.parent / "vibration_press_late_v1"
SECOND = previous.SECOND
STEP = 5_000_000
ARCHIVE = previous.OUT
EXTRA = Path(__file__).with_name("VibrationLateGrantPrefix.cs")


def rows(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f)


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def targets():
    return [r for r in rows(ARCHIVE/"all_misses.csv")
            if r["kind"] == "PressState" and int(r["born_ns"]) >= SECOND//2]


def compile_replay(box, minutes):
    previous.compile_diagnostic(box)
    main = box/"Executor.cs"
    src = main.read_text(encoding="utf-8")
    old, = [line for line in src.splitlines() if "static bool KeepFiveLog" in line]
    filters = [f"(t>={s*SECOND-SECOND//2}L && t<{(s+1)*SECOND}L)" for s in minutes]
    src = change(src, old, "static bool KeepFiveLog(long t) { return " + " || ".join(filters) + "; }")
    src = change(src, "OpenFiveObserver(box);", "OpenFiveObserver(box); OpenLatePrefix(config,box);")
    src = change(src, "CloseFiveObserver();", "CloseFiveObserver(); lateCheckpoint.Dispose(); lateHash.Dispose();")
    src = change(src, "AccountBooking(g,cut);", "HashIssuedGrant(cut,g); AccountBooking(g,cut);")
    main.write_text(src, encoding="utf-8")
    pc = box/"Packing.cs"
    pc.write_text(change(pc.read_text(encoding="utf-8"), "g.PackingForced=overrideHere;",
                         "g.PackingForced=overrideHere || (cut==forcedCut && g.Order==forcedOrder);"),encoding="utf-8")
    obs = box/"Observer.cs"
    codes = " ".join(f"case {s//60}:" for s in minutes)
    obs.write_text(change(observer.EXTRA_CS.read_text(encoding="utf-8"),
                          "case 285: case 404: case 414: case 613: case 739:", codes),encoding="utf-8")
    csc=Path(os.environ["SystemRoot"])/"Microsoft.NET/Framework64/v4.0.30319/csc.exe"
    sources=[main, box/"Radio.cs", previous.local.radio.HERE/"VibrationService.cs",
             previous.local.radio.HERE/"VibrationGlobal.cs", pc, obs, EXTRA]
    exe=box/"LateReplay.exe"
    subprocess.run([str(csc),"/nologo","/optimize+","/platform:x64","/out:"+str(exe),*map(str,sources)],
                   check=True,env={**os.environ,"TMP":str(box),"TEMP":str(box)})
    return exe,{p.name:previous.digest(p) for p in sources}


def miss_dict(folder):
    result={}
    for r in rows(folder/"receipts.csv.gz"):
        end,due=int(r["end_ns"]),int(r["deadline_ns"])
        if end>due or (int(r["flow"])>=48 and end==due):
            result[int(r["id"])]=r
    return result


def validate(branch, folder, seed):
    base = ROOT/str(seed) if branch else ARCHIVE/str(seed)
    before,after=miss_dict(base),miss_dict(folder)
    costs=load(folder/"costs.json")
    old_costs=load(base/"costs.json")
    if not branch:
        assert before == after and costs == old_costs
        assert list(rows(folder/"flows.csv.gz"))==list(rows(base/"flows.csv.gz"))
        return dict(identical_to_original=True,misses=len(after),flow_counters_match=50)
    t,order,gw=branch
    def prefix_up_to(where):
        return [r for r in rows(where/"prefix.csv.gz") if (int(r["cut_ns"]),int(r["order"])) <= (t,order)]
    prefix=prefix_up_to(base)
    assert prefix and (int(prefix[-1]["cut_ns"]),int(prefix[-1]["order"]))==(t,order)
    assert prefix == prefix_up_to(folder)
    def get(where,name):
        return [r for r in rows(where/(name+".csv.gz")) if int(r["cut_ns"])==t]
    for name in ("five_queue","five_public"):
        assert get(base,name)==get(folder,name)
    baseline=get(base,"grants")
    actual=get(folder,"grants")
    a,= [g for g in actual if int(g["order"])==order]
    b,= [g for g in baseline if int(g["order"])==order]
    assert b["chosen"]!=a["chosen"]==str(gw) and a["forced"]=="1" and int(a["mask"]) & (1<<gw)
    def status(where,ids):
        return {int(r["id"]):r for r in rows(where/"receipts.csv.gz") if int(r["id"]) in ids}
    changed=before.keys() ^ after.keys()
    # Every changing deadline identity must be available on both sides. All misses
    # are retained, plus all messages in target windows (cross-window changes
    # would require one more deterministic receipt export).
    changed_base=status(base,changed)
    changed_branch=status(folder,changed)
    return dict(prefix=prefix[-1], before=b, after=a, snapshot_matched=True,
                rescued=sorted(before.keys()-after.keys()), displaced=sorted(after.keys()-before.keys()),
                endpoint_rows_before=changed_base,endpoint_rows_after=changed_branch,
                delta_cost={k:costs[k]-old_costs[k] for k in costs if isinstance(costs[k],int)},
                all_endpoints_of_changes_archived=changed==changed_base.keys()==changed_branch.keys())


def run(box,exe,inputs,seed,branch):
    tag=str(seed) if not branch else str(seed)+"_"+ "_".join(map(str,branch))
    final=ROOT/str(seed) if not branch else ROOT/"forks"/tag
    if final.exists():
        hashes=load(final/"manifest.json")
        assert hashes["inputs_sha256"]==previous.digest(ROOT/"inputs.json")
        assert all(previous.digest(final/n)==v for n,v in hashes["artifact_sha256"].items())
        return
    cfg=box/tag
    cfg.mkdir()
    out=cfg/"output"
    out.mkdir()
    base=previous.local.base
    inputs_dir=box/"shared"
    for p in inputs_dir.iterdir():
        shutil.copyfile(p,cfg/p.name)
    (cfg/"radio").write_text(str(previous.local.RADIO/f"{seed}.bin")+"\n17\n",encoding="utf-8")
    (cfg/"packing.cfg").write_text("new_calendar\n",encoding="utf-8")
    cap=base.prior.previous.width
    settings=[str(box/"mixed.bin"),f"{inputs['source_end_ns']},{inputs['drain_end_ns']},0,0","0","0",
              ",".join(map(str,cap.minimum_widths(28))),",".join(map(str,previous.local.radio.SHORT_LIMITS)),
              "global_calendar",",".join(map(str,branch)) if branch else ""]
    (cfg/"settings").write_text("\n".join(settings)+"\n",encoding="utf-8")
    p=subprocess.Popen([str(exe),str(cfg),str(out)])
    print(f"{tag} pid={p.pid}",flush=True)
    if p.wait()!=0:
        raise RuntimeError(f"Replay failed for {tag}")
    cost,=base.rows(out/"costs.csv")
    cost.update(next(base.rows(out/"radio_costs.csv")))
    wave,=base.rows(out/"wave_stats.csv")
    cost["extra_feedback_bytes"]=wave["positive_extra_reports"]*5
    assert [r["generated"] for r in base.rows(out/"flows.csv")]==inputs["flow_counts"]
    assert wave["reported_wave_IP_0"]==wave["reported_wave_IP_1"]==44341*25476
    stage=cfg/"archive"
    stage.mkdir()
    previous.json_file(stage/"costs.json",cost)
    for f in out.glob("*.csv"):
        if f.stem in {"contested_batches","global_choices","choices"}: continue
        name={"packing_grants":"grants","packing_choices":"decisions","grants":"raw_grants"}.get(f.stem,f.stem)
        with f.open("rb") as src,gzip.open(stage/(name+".csv.gz"),"wb",compresslevel=5) as dst:
            shutil.copyfileobj(src,dst)
    previous.json_file(stage/"comparison.json",validate(branch,stage,seed))
    previous.json_file(stage/"manifest.json",dict(inputs_sha256=previous.digest(ROOT/"inputs.json"),
                       artifact_sha256={p.name:previous.digest(p) for p in stage.iterdir()}))
    final.parent.mkdir(parents=True,exist_ok=True)
    stage.rename(final)
    print(f"{tag} verified",flush=True)


def summarize_forks(spec, output_name="fork_outcomes.json"):
    summary=[]
    for case in spec:
        seed=case["seed"]
        tag="_".join(map(str,(seed,case["cut_ns"],case["order"],case["alternative_gateway"])))
        folder=ROOT/"forks"/tag
        baseline=ROOT/str(seed)
        comparison=load(folder/"comparison.json")
        ids=set(case["target_ids"])
        original_gateway=case["baseline_gateway"]
        cut=case["cut_ns"]
        release=cut//(60*SECOND)*60*SECOND
        def pair(where):
            pair=[r for r in rows(where/"receipts.csv.gz") if int(r["id"]) in ids]
            assert len(pair)==len(ids)==2
            return max(int(r["end_ns"])-int(r["born_ns"]) for r in pair)
        def replaced_station(where):
            first=next(r for r in rows(where/"grants.csv.gz")
                       if int(r["cut_ns"])>=cut and int(r["chosen"])==original_gateway)
            stats=[r for r in rows(where/"receipts.csv.gz")
                   if int(r["born_ns"])==release and int(r["flow"])<48 and int(r["gateway"])==original_gateway]
            assert len(stats)==1
            return int(first["cut_ns"]),int(stats[0]["id"]),int(stats[0]["end_ns"])
        old_service,stat_id,old_end=replaced_station(baseline)
        new_service,new_id,new_end=replaced_station(folder)
        assert stat_id==new_id and old_service==cut
        assert comparison["all_endpoints_of_changes_archived"]
        total=comparison["delta_cost"]
        output=dict(**case, target_old_delay_ns=pair(baseline),target_new_delay_ns=pair(folder),
                    target_pair_rescued=ids.issubset(comparison["rescued"]),
                    rescued_ids=comparison["rescued"],displaced_ids=comparison["displaced"],
                    displaced_station_next_grant_wait_ns=new_service-cut,displaced_station_statistic_id=stat_id,
                    displaced_station_statistic_endpoint_delta_ns=new_end-old_end,
                    prefix_hash=comparison["prefix"]["prefix_sha256"])
        for key in ("grants","empty_grants","CCE_charged","PUSCH_PRB_symbols_granted","positive_SR",
                    "BSR_B_in_TB","extra_feedback_bytes","used_IP_B"):
            output["delta_"+key]=total[key]
        summary.append(output)
    previous.json_file(ROOT/output_name,summary)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--forks",type=Path)
    parser.add_argument("--summary", choices=("fork_outcomes.json","supplement_outcomes.json"), default="fork_outcomes.json")
    parser.add_argument("--workers",type=int,default=3)
    args=parser.parse_args()
    ROOT.mkdir(exist_ok=True)
    archived=load(ARCHIVE/"inputs.json")
    misses=targets()
    minutes=sorted({int(r["born_ns"])//(60*SECOND)*60 for r in misses})
    cuts=sorted({int(r["first_cut_ns"])-STEP for r in misses})
    jobs=[(s,None) for s in (1811,1812)]
    if args.forks:
        spec=load(args.forks)
        spec=spec["cases"] if isinstance(spec,dict) else spec
        jobs=[(int(r["seed"]),(int(r["cut_ns"]),int(r["order"]),int(r["alternative_gateway"])))
              for r in spec]
        assert len(set(jobs))==len(jobs) and all(cut in cuts for _,(cut,_,_) in jobs)
    with tempfile.TemporaryDirectory(prefix="press_late_",dir=previous.local.HERE/"tmp") as tmp:
        box=Path(tmp)
        meta,_,_=previous.local.base.certified_inputs(previous.local.base.ROOT)
        inputs=previous.mixed_input(box,meta["flows"])
        assert all(inputs[k]==archived[k] for k in inputs)
        radios={str(s):previous.digest(previous.local.RADIO/f"{s}.bin") for s in (1811,1812)}
        assert radios==archived["radio_sha256"]
        exe,hashes=compile_replay(box,minutes)
        inputs.update(radio_sha256=radios,implementation_hashes=hashes,observation_seconds=minutes,
                      observed_fork_cuts=cuts,full_source_sha256=meta["binary_sha256"])
        if (ROOT/"inputs.json").exists(): assert inputs==load(ROOT/"inputs.json")
        else: previous.json_file(ROOT/"inputs.json",inputs)
        shared=box/"shared"
        shared.mkdir()
        for name in ("targets","calendar"): (shared/name).write_text("",encoding="utf-8")
        (shared/"first_wave_flow").write_text("48",encoding="utf-8")
        (shared/"late_cuts").write_text("".join(str(c)+"\n" for c in cuts),encoding="utf-8")
        base=previous.local.base
        base.write_numbers(shared/"windows",((s*SECOND-SECOND//2,(s+1)*SECOND) for s in minutes))
        cap=base.prior.previous.width.net_capacity
        base.write_numbers(shared/"tbs",((m,0,*(max(0,cap(w,m)) for w in range(1,107))) for m in range(29)))
        flows=[(f["gateway"],f["size"],f["ip_B"],f["deadline_ns"],int(f["kind"] in base.PERIODIC)) for f in meta["flows"]]
        base.write_numbers(shared/"flows",flows+[(gw,25000,25476,100_000_000,1) for gw in range(2)])
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            list(pool.map(lambda job:run(box,exe,inputs,*job),jobs))
    if args.forks:
        summarize_forks(spec,args.summary)


if __name__=="__main__":
    main()
