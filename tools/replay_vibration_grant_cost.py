"""Replay the frozen full source for grant-area decomposition and public sizing."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import gzip
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

from tools import replay_vibration_service_interval as previous
from tools.compare_vibration_service import change


old = previous.old
ROOT = previous.ROOT.parent / "vibration_grant_cost_v1"
PROTOCOL = "ecaee4f6d5d32352f022d23370b1966eb2d19a3cd62ce060aab6fe94fbd0affc"
POLICY = "aeef2d30d5db7ce9eee0cd8f984368cfef4ea83a3096a5bc4cf09b099d5473b3"
SEEDS = (1811, 1812)
AREA_CS = Path(__file__).with_name("VibrationGrantCost.cs")


def build(box, candidate, interval_source=None):
    _, original_hashes = previous.build(box)
    assert original_hashes == previous.load(previous.ROOT/"inputs.json")["implementation_sha256"]
    executor = box/"Executor.cs"
    source = executor.read_text(encoding="utf-8")
    sources = [executor, box/"Radio.cs", old.local.radio.HERE/"VibrationService.cs",
               old.local.radio.HERE/"VibrationGlobal.cs", box/"Packing.cs",
               interval_source or Path(__file__).with_name("VibrationServiceInterval.cs"), AREA_CS]
    for before, after in (
        ("OpenInterval(config,box);", "OpenInterval(config,box); OpenArea(box);"),
        ("public int ServiceCapacity;", "public int WidthFacts; public int ServiceCapacity;"),
        ("new Grant{Order=order,", "new Grant{WidthFacts=PublicWidthFacts(best,est,floor,cut),Order=order,"),
        ("RecordIntervalGrant(cut,g);","RecordIntervalGrant(cut,g); RecordArea(cut,g);"),
        ("CloseInterval(box);","CloseInterval(box); CloseArea(box);"),
    ):
        source = change(source,before,after)
    if candidate:
        from tools import vibration_grant_cost_policy as policy
        source = policy.instrument(source)
        sources.append(Path(__file__).with_name("VibrationGrantCostPolicy.cs"))
    executor.write_text(source,encoding="utf-8")
    exe = box/"GrantCost.exe"
    compiler = Path(os.environ["SystemRoot"])/"Microsoft.NET/Framework64/v4.0.30319/csc.exe"
    subprocess.run([str(compiler),"/nologo","/optimize+","/platform:x64","/out:"+str(exe),
                    *map(str,sources)],check=True,env={**os.environ,"TEMP":str(box),"TMP":str(box)})
    return exe, {p.name:old.digest(p) for p in sources}


def zipfile(path, output):
    with path.open("rb") as src, gzip.open(output,"wb",compresslevel=1) as dst:
        shutil.copyfileobj(src,dst,1<<20)


def equal_frozen(path, frozen):
    with gzip.open(frozen,"rb") as expected, path.open("rb") as current:
        while chunk := current.read(1<<20):
            if chunk != expected.read(len(chunk)):
                raise AssertionError(f"Replay no longer reproduces {frozen}")
        assert not expected.read(1), frozen


def run(box, common, exe, seed, arm, inputs, hashes):
    tag=f"{seed}_{arm}"
    final=ROOT/str(seed)/arm
    assert not final.exists(), final
    cfg=box/tag
    shutil.copytree(common,cfg)
    dest=cfg/"out"
    dest.mkdir()
    (cfg/"radio").write_text(str(old.local.RADIO/f"{seed}.bin")+"\n17\n",encoding="utf-8")
    (cfg/"interval.cfg").write_text("calendar" if arm=="calendar" else "oldest",encoding="utf-8")
    (cfg/"cost.cfg").write_text("public_fit" if arm=="public_fit" else "observe",encoding="utf-8")
    base=old.local.base
    settings=[str(box/"mixed.bin"),f"{inputs['source_end_exclusive_ns']},{inputs['drain_end_ns']},0,0",
              "0","0",",".join(map(str,base.prior.previous.width.minimum_widths(28))),
              ",".join(map(str,old.local.radio.SHORT_LIMITS)),"global_calendar",""]
    (cfg/"settings").write_text("\n".join(settings)+"\n",encoding="utf-8")
    proc=subprocess.Popen([str(exe),str(cfg),str(dest)])
    print(f"{tag}: PID {proc.pid}",flush=True)
    if proc.wait():
        raise RuntimeError(f"{tag} exited {proc.returncode}")
    assert [r["generated"] for r in base.rows(dest/"flows.csv")] == inputs["flow_counts"]
    assert (dest/"receipts.bin").stat().st_size == sum(inputs["flow_counts"])*previous.RECORD_BYTES
    costs,=base.rows(dest/"costs.csv")
    costs.update(next(base.rows(dest/"radio_costs.csv")))
    wave,=base.rows(dest/"wave_stats.csv")
    assert wave["reported_wave_IP_0"]==wave["reported_wave_IP_1"]==inputs["flow_counts"][-1]*25476
    costs["extra_feedback_bytes"]=5*wave["positive_extra_reports"]
    assert (dest/"widths.bin").stat().st_size==15*costs["grants"]
    stage=cfg/"archive"
    stage.mkdir()
    old.json_file(stage/"costs.json",costs)
    for name in ("flows.csv","interval_phases.csv","wave_stats.csv","grant_area.csv"):
        shutil.copy2(dest/name,stage/name)
    candidate=arm=="public_fit"
    if not candidate:
        ref=previous.ROOT/str(seed)/arm
        assert costs==previous.load(ref/"costs.json")
        for name in ("flows.csv","interval_phases.csv","wave_stats.csv"):
            assert old.digest(ref/name)==old.digest(stage/name),name
        equal_frozen(dest/"receipts.bin",ref/"receipts.bin.gz")
        equal_frozen(dest/"interval_menus.bin",ref/"interval_menus.bin.gz")
        shutil.copyfile(ref/"receipts.bin.gz",stage/"receipts.bin.gz")
    else:
        zipfile(dest/"receipts.bin",stage/"receipts.bin.gz")
        for name in dest.glob("grant_policy*"):
            shutil.copy2(name,stage/name.name)
    zipfile(dest/"widths.bin",stage/"widths.bin.gz")
    old.json_file(stage/"manifest.json",dict(seed=seed,arm=arm,protocol_sha256=PROTOCOL,
                  policy_sha256=old.digest(ROOT/"POLICY.md") if candidate else None,
                  sources=hashes,inputs_sha256=old.digest(ROOT/"inputs.json"),
                  compared_to_frozen=not candidate,artifacts={p.name:old.digest(p) for p in stage.iterdir()}))
    final.parent.mkdir(exist_ok=True)
    stage.rename(final)
    print(f"{tag}: archived",flush=True)


def main(mode):
    assert old.digest(ROOT/"PROTOCOL.md")==PROTOCOL
    candidate=mode=="candidate"
    if candidate:
        assert old.digest(ROOT/"POLICY.md")==POLICY
        assert all((ROOT/str(seed)/a/"manifest.json").is_file()
                   for seed in SEEDS for a in ("calendar","last_issue"))
    meta,_,_=old.local.base.certified_inputs(old.local.base.ROOT)
    ref=previous.load(previous.ROOT/"inputs.json")
    with tempfile.TemporaryDirectory(prefix="grant_cost_",dir=old.local.HERE/"tmp") as tmp:
        box=Path(tmp)
        exe,hashes=build(box,candidate)
        inputs=previous.make_source(box,meta)
        assert all(ref[k]==v for k,v in inputs.items())
        radios={str(s):old.digest(old.local.RADIO/f"{s}.bin") for s in SEEDS}
        assert radios==ref["radio_sha256"]
        inputs.update(radio_sha256=radios,protocol_sha256=PROTOCOL,
                      widths_layout="<i7BHH: batch,order,gateway,position,evidence_flags,MCS,width,min_width,used_IP_B,capacity_IP_B",
                      flags="1 bare SR; 2 pending; 4 recognized short; 8 positive periodic floor; 16 same batch grant; 32 BSR lower bound exceeds intervening issued capacity")
        if (ROOT/"inputs.json").exists():
            assert inputs==previous.load(ROOT/"inputs.json")
        else:
            old.json_file(ROOT/"inputs.json",inputs)
        common=previous.physical_config(box,meta["flows"])
        arms=("public_fit",) if candidate else ("calendar","last_issue")
        jobs=[(s,a) for s in SEEDS for a in arms]
        with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
            list(pool.map(lambda job:run(box,common,exe,*job,inputs,hashes),jobs))


if __name__=="__main__":
    arg=argparse.ArgumentParser(description=__doc__)
    arg.add_argument("mode",choices=("baselines","candidate"))
    main(arg.parse_args().mode)
