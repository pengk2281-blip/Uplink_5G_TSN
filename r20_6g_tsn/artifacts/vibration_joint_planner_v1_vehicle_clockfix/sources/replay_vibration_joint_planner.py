"""Preregister, check, and run one frozen two-batch planner on both full sources."""
import argparse
import csv
import gzip
import hashlib
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np

from tools import replay_vibration_pending_feedback as prior

# The existing NumPy environment is Python 3.10; frozen helpers use the 3.11
# streaming hash API. Supply the same digest without changing any frozen file.
if not hasattr(hashlib,"file_digest"):
    def _file_digest(stream,name):
        value=hashlib.new(name)
        while block:=stream.read(1<<20):value.update(block)
        return value
    hashlib.file_digest=_file_digest

ROOT=prior.ROOT.with_name("vibration_joint_planner_v1_vehicle_clockfix")
BOX=Path(__file__).resolve().parents[1]/"tmp/vibration_joint_planner_v1_vehicle_clockfix"
EXTRA=Path(__file__).with_name("VibrationJointPlanner.cs")
JSON=prior.old.json_file
HASH=prior.old.digest
LOAD=prior.baseline.previous.load
PROTOCOL=ROOT/"PROTOCOL.md"


def build(box):
    reference,original=prior.build(box)
    original_exe=box/"Reference.exe"
    shutil.copyfile(reference,original_exe)
    main=box/"Executor.cs"
    text=main.read_text(encoding="utf-8")
    for before,after in (
        ("void Plan(long b,long cut,int[] bg)","void PlanReference(long b,long cut,int[] bg)"),
        ("OpenPendingFeedback(config,box);","OpenPendingFeedback(config,box); OpenJoint(config,box);"),
        ("ClosePendingFeedback();","ClosePendingFeedback(); CloseJoint(box);"),
        ("new InfeedOverlapReplay().Run(args[0],args[1]);",
         'if(args.Length==1 && args[0]=="--selftest"){JointSelfTest();return;} new InfeedOverlapReplay().Run(args[0],args[1]);'),
    ):
        text=prior.cost.change(text,before,after)
    main.write_text(text,encoding="utf-8")
    files=[main,box/"Radio.cs",prior.old.local.radio.HERE/"VibrationService.cs",
           prior.old.local.radio.HERE/"VibrationGlobal.cs",box/"Packing.cs",box/"VibrationServiceInterval.cs",
           prior.cost.AREA_CS,EXTRA.with_name("VibrationGrantCostPolicy.cs"),EXTRA.with_name("VibrationPendingFeedback.cs"),EXTRA]
    compiler=Path(os.environ["SystemRoot"])/"Microsoft.NET/Framework64/v4.0.30319/csc.exe"
    exe=box/"JointPlanner.exe"
    subprocess.run([str(compiler),"/nologo","/optimize+","/platform:x64","/out:"+str(exe),*map(str,files)],check=True)
    return exe,original_exe,{p.name:HASH(p) for p in files},files,original


def configure(parent,common,seed,mixed,inputs,on):
    parent.mkdir(exist_ok=True)
    cfg,out=prior.reserve.setup(parent,common,seed,mixed,inputs)
    (cfg/"interval.cfg").write_text("stat_window",encoding="utf-8")
    (cfg/"pending.cfg").write_text("continuous",encoding="utf-8")
    (cfg/"joint.cfg").write_text("on" if on else "off",encoding="utf-8")
    return cfg,out


def invoke(exe,cfg,out,limit=7200):
    began=time.monotonic()
    with (out/"execution.log").open("w",encoding="utf-8") as log:
        p=subprocess.Popen([str(exe),str(cfg),str(out)],stdout=log,stderr=subprocess.STDOUT)
        print(f"started {cfg.parent.name}/{cfg.name}, pid={p.pid}",flush=True)
        while p.poll() is None:
            try:p.wait(timeout=25)
            except subprocess.TimeoutExpired:
                elapsed=time.monotonic()-began
                size=(out/"receipts.bin").stat().st_size if (out/"receipts.bin").exists() else 0
                print(f"{cfg.parent.name}/{cfg.name}: {elapsed:.1f}s, settled_records~{size//44}",flush=True)
                if elapsed>limit:
                    p.terminate();p.wait();raise TimeoutError("registered wall-time limit")
        elapsed=time.monotonic()-began
        if p.returncode:
            raise RuntimeError((out/"execution.log").read_text(encoding="utf-8",errors="replace"))
    print(f"completed {cfg.parent.name}/{cfg.name}: {elapsed:.3f}s",flush=True)
    return elapsed


def register(box,files,sources,original,inputs):
    document=dict(protocol_sha256=HASH(PROTOCOL),inputs_sha256=HASH(prior.cost.ROOT/"inputs.json"),
        sources=sources,original_sources=original,runner_sha256=HASH(Path(__file__)),
        executable_sha256=HASH(box/"JointPlanner.exe"),
        seeds=list(prior.cost.SEEDS),reference_manifests={str(s):HASH(prior.ROOT/str(s)/"continuous/manifest.json") for s in prior.cost.SEEDS},
        budget=dict(full_candidate_runs=2,training=0,probe_seconds=10,wall_seconds=7200),
        main="PUSCH_PRB_symbols_granted, whole source including drain",
        guards="zero displaced previously timely normal messages and two-receiver reports; all original per-flow contracts")
    dest=ROOT/"registration.json"
    if dest.exists():assert LOAD(dest)==document,"registration mismatch; do not overwrite a run"
    else:
        snapshot=ROOT/"sources";snapshot.mkdir()
        for p in files:shutil.copyfile(p,snapshot/p.name)
        shutil.copyfile(Path(__file__),snapshot/Path(__file__).name)
        JSON(dest,document)
    return document


def probe(exe,reference,common,inputs):
    root=BOX/"probe";root.mkdir(exist_ok=True)
    src=np.fromfile(BOX/"mixed.bin",dtype=[("id","<i8"),("born","<i8"),("flow","<u4")])
    partial=src[src["born"]<10_000_000_000]
    mixed=root/"mixed.bin";partial.tofile(mixed)
    config={**inputs,"source_end_exclusive_ns":10_000_000_000,"drain_end_ns":15_000_000_000}
    results={}
    for seed in prior.cost.SEEDS:
        locations={}
        for label,program,on in (("reference",reference,False),("off",exe,False),("on",exe,True)):
            cfg,out=configure(root/f"{seed}_{label}",common,seed,mixed,config,on)
            elapsed=invoke(program,cfg,out,180)
            locations[label]=out
            results[f"{seed}_{label}"]=dict(seconds=elapsed,receipts=(out/"receipts.bin").stat().st_size//44)
            assert (out/"receipts.bin").stat().st_size==len(partial)*44
        for name in ("widths.bin","receipts.bin","costs.csv","radio_costs.csv","flows.csv"):
            assert HASH(locations["reference"]/name)==HASH(locations["off"]/name),(seed,name,"off-mode drift")
        results[f"{seed}_off_equivalence"]=True
    JSON(ROOT/"probe.json",results)
    return results


def archive(seed,out,inputs,sources,elapsed):
    dest=ROOT/str(seed);stage=ROOT/(str(seed)+".staging");stage.mkdir()
    base=prior.old.local.base
    assert [r["generated"] for r in base.rows(out/"flows.csv")]==inputs["flow_counts"]
    assert (out/"receipts.bin").stat().st_size==sum(inputs["flow_counts"])*44
    metrics,=base.rows(out/"costs.csv");metrics.update(next(base.rows(out/"radio_costs.csv")))
    wave,=base.rows(out/"wave_stats.csv")
    assert wave["reported_wave_IP_0"]==wave["reported_wave_IP_1"]==inputs["flow_counts"][-1]*25476
    metrics["extra_feedback_bytes"]=5*wave["positive_extra_reports"]
    assert (out/"widths.bin").stat().st_size==metrics["grants"]*15
    assert (out/"joint_plans.bin").stat().st_size%92==0
    JSON(stage/"costs.json",metrics)
    for name in ("flows.csv","wave_stats.csv","interval_phases.csv","grant_area.csv","joint_counts.csv","joint_timing.csv","execution.log"):
        shutil.copyfile(out/name,stage/name)
    for name in ("widths.bin","receipts.bin","joint_plans.bin","joint_views.bin"):
        prior.cost.zipfile(out/name,stage/(name+".gz"))
    JSON(stage/"manifest.json",dict(seed=seed,arm="joint",elapsed_seconds=elapsed,sources=sources,
        protocol_sha256=HASH(PROTOCOL),registration_sha256=HASH(ROOT/"registration.json"),
        inputs_sha256=HASH(prior.cost.ROOT/"inputs.json"),baseline_manifest_sha256=HASH(prior.ROOT/str(seed)/"continuous/manifest.json"),
        artifacts={p.name:HASH(p) for p in stage.iterdir()}))
    stage.rename(dest)


def main():
    parser=argparse.ArgumentParser();parser.add_argument("--prepare",action="store_true");parser.add_argument("--run",action="store_true")
    args=parser.parse_args();ROOT.mkdir(exist_ok=True);BOX.mkdir(exist_ok=True)
    inputs=LOAD(prior.cost.ROOT/"inputs.json")
    if args.prepare:
        exe,reference,sources,files,original=build(BOX)
        for seed in prior.cost.SEEDS:
            frozen=LOAD(prior.ROOT/str(seed)/"continuous/manifest.json")
            assert frozen["sources"]==original
            assert all(HASH(prior.ROOT/str(seed)/"continuous"/k)==v for k,v in frozen["artifacts"].items())
            assert HASH(prior.old.local.RADIO/f"{seed}.bin")==inputs["radio_sha256"][str(seed)]
        meta,_,_=prior.old.local.base.certified_inputs(prior.old.local.base.ROOT)
        generated=prior.baseline.previous.make_source(BOX,meta)
        assert all(inputs[k]==v for k,v in generated.items())
        common=prior.baseline.previous.physical_config(BOX,meta["flows"])
        register(BOX,files,sources,original,inputs)
        subprocess.run([str(exe),"--selftest"],check=True)
        probe(exe,reference,common,inputs)
    if args.run:
        registered=LOAD(ROOT/"registration.json")
        assert registered["protocol_sha256"]==HASH(PROTOCOL)
        assert registered["runner_sha256"]==HASH(Path(__file__))
        assert registered["executable_sha256"]==HASH(BOX/"JointPlanner.exe")
        assert all(HASH(ROOT/"sources"/k)==v for k,v in registered["sources"].items())
        assert all(LOAD(ROOT/"probe.json")[f"{s}_off_equivalence"] for s in prior.cost.SEEDS)
        for seed in prior.cost.SEEDS:
            if (ROOT/str(seed)/"manifest.json").exists():continue
            cfg,out=configure(BOX/f"full_{seed}",BOX/"common",seed,BOX/"mixed.bin",inputs,True)
            elapsed=invoke(BOX/"JointPlanner.exe",cfg,out)
            archive(seed,out,inputs,registered["sources"],elapsed)


if __name__=="__main__":main()
