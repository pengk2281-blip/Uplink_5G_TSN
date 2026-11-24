"""Recover issued-grant public views and local packing from the frozen public-fit trajectories."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

from tools import replay_vibration_grant_cost as cost
from tools.compare_vibration_service import change

ROOT = cost.ROOT.parent / "vibration_pair_reserve_v1"
EXTRA = Path(__file__).with_name("VibrationPairReserve.cs")
old = cost.old


def build(box):
    _, hashes = cost.build(box, True)
    assert hashes == cost.previous.load(cost.ROOT / "1811/public_fit/manifest.json")["sources"]
    main = box / "Executor.cs"
    text = main.read_text(encoding="utf-8")
    for origin, hook in (
        ("public int WidthFacts;", "public long[] ReserveRow; public int WidthFacts;"),
        ("OpenArea(box);", "OpenArea(box); OpenPairReserve(box);"),
        ("state.Issue(start,link[n],best<14);", "ObservePairReserve(cut,g,est,link); state.Issue(start,link[n],best<14);"),
        ("if(cls==0)g.ShortIp+=n;", "if(cls==0){ RecordReservePart(cut,g,m,budget-remaining,n); g.ShortIp+=n; }"),
        ("RecordArea(cut,g);", "RecordArea(cut,g); FinishReserveGrant(g);"),
        ("CloseArea(box);", "CloseArea(box); ClosePairReserve();"),
    ):
        text = change(text, origin, hook)
    main.write_text(text,encoding="utf-8")
    here = Path(__file__).parent
    sources = [main,box/"Radio.cs",old.local.radio.HERE/"VibrationService.cs",old.local.radio.HERE/"VibrationGlobal.cs",
               box/"Packing.cs",here/"VibrationServiceInterval.cs",cost.AREA_CS,here/"VibrationGrantCostPolicy.cs",EXTRA]
    compiler = Path(os.environ["SystemRoot"]) / "Microsoft.NET/Framework64/v4.0.30319/csc.exe"
    exe = box/"ReserveObserver.exe"
    subprocess.run([str(compiler),"/nologo","/optimize+","/platform:x64","/out:"+str(exe),*map(str,sources)],
                   check=True,env={**os.environ,"TEMP":str(box),"TMP":str(box)})
    return exe,{s.name:old.digest(s) for s in sources}


def setup(box,common,seed,mixed,inputs):
    cfg=box/str(seed)
    shutil.copytree(common,cfg)
    dest=cfg/"output"
    dest.mkdir()
    base=old.local.base
    (cfg/"radio").write_text(str(old.local.RADIO/f"{seed}.bin")+"\n17\n",encoding="utf-8")
    (cfg/"interval.cfg").write_text("oldest",encoding="utf-8")
    (cfg/"cost.cfg").write_text("public_fit",encoding="utf-8")
    settings=[str(mixed),f"{inputs['source_end_exclusive_ns']},{inputs['drain_end_ns']},0,0","0","0",
              ",".join(map(str,base.prior.previous.width.minimum_widths(28))),
              ",".join(map(str,old.local.radio.SHORT_LIMITS)),"global_calendar",""]
    (cfg/"settings").write_text("\n".join(settings)+"\n",encoding="utf-8")
    return cfg,dest


def run(box,common,seed,exe,hashes,inputs):
    frozen=cost.ROOT/str(seed)/"public_fit"
    reference=cost.previous.load(frozen/"manifest.json")
    assert reference["protocol_sha256"]==cost.PROTOCOL and reference["policy_sha256"]==cost.POLICY
    assert old.digest(old.local.RADIO/f"{seed}.bin")==inputs["radio_sha256"][str(seed)]
    cfg,dest=setup(box,common,seed,box/"mixed.bin",inputs)
    proc=subprocess.Popen([str(exe),str(cfg),str(dest)])
    print(f"{seed} observer PID {proc.pid}",flush=True)
    if proc.wait():
        raise RuntimeError(f"{seed} observer exited {proc.returncode}")
    archive=cfg/"archive"
    archive.mkdir()
    for name in ("receipts.bin","widths.bin"):
        original=frozen/(name+".gz")
        assert old.digest(original)==reference["artifacts"][original.name]
        cost.equal_frozen(dest/name,original)
    for name in ("interval_phases.csv","grant_policy_phases.csv","wave_stats.csv","flows.csv","grant_area.csv"):
        assert old.digest(dest/name)==reference["artifacts"][name]
    for origin,saved in (("reserve_grants.csv","grants.csv.gz"),("reserve_short_parts.csv","short_parts.csv.gz")):
        cost.zipfile(dest/origin,archive/saved)
    manifest=dict(seed=seed,source_hashes=hashes,inputs_sha256=old.digest(cost.ROOT/"inputs.json"),
                  protocol_sha256=old.digest(ROOT/"PROTOCOL.md"),reference_manifest=old.digest(frozen/"manifest.json"),
                  verified_receipts=(dest/"receipts.bin").stat().st_size//cost.previous.RECORD_BYTES,
                  verified_grants=(dest/"widths.bin").stat().st_size//15,
                  artifacts={p.name:old.digest(p) for p in archive.iterdir()})
    old.json_file(archive/"observer_manifest.json",manifest)
    result=ROOT/str(seed)
    result.mkdir(exist_ok=True)
    for file in archive.iterdir():
        target=result/file.name
        if target.exists():
            raise FileExistsError(target)
        file.rename(target)
    print(f"{seed} reserve audit ready",flush=True)


def main():
    if not (ROOT/"PROTOCOL.md").is_file():
        raise ValueError("Register scope first")
    with tempfile.TemporaryDirectory(prefix="pair_reserve_audit_",dir=old.local.HERE/"tmp") as temp:
        box=Path(temp)
        exe,hashes=build(box)
        meta,_,_=old.local.base.certified_inputs(old.local.base.ROOT)
        prior=json.loads((cost.ROOT/"inputs.json").read_text(encoding="utf-8"))
        inputs=cost.previous.make_source(box,meta)
        assert all(prior[k]==v for k,v in inputs.items())
        common=cost.previous.physical_config(box,meta["flows"])
        with ThreadPoolExecutor(max_workers=2) as pool:
            list(pool.map(lambda s: run(box,common,s,exe,hashes,prior),cost.SEEDS))


if __name__=="__main__":
    main()
