"""Replay a paired full-source calendar and last-issued-first press rule."""

import csv
import gzip
import hashlib
import heapq
import json
import os
import shutil
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from tools import replay_vibration_five_windows as old
from tools.compare_vibration_service import change


ROOT = old.OUT.parent / "vibration_service_interval_v1"
PROTOCOL = "f881a1b96a593f3b4d46c11d3989e683191dca02933ef774a7259ca10a3f1e87"
SECOND = 1_000_000_000
PREFIX = 1200 * SECOND
RECORD_BYTES = 44  # <qqqqqi: id, born, deadline, gated end, open end, flow


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check_calendar_prefix(seed, folder):
    """Cross-check all grant fields and sparse calendar choices before the first cutoff."""
    reference = old.REFERENCE / str(seed) / "new_calendar"
    counts = {}
    for actual, frozen in (("packing_grants","grants"),("packing_choices","decisions")):
        target = reference/(frozen+".csv.gz")
        assert old.digest(target) == load(reference/"manifest.json")["artifact_sha256"][target.name]
        with gzip.open(folder/(actual+".csv.gz"), "rt", encoding="utf-8-sig", newline="") as a:
            with gzip.open(target, "rt", encoding="utf-8-sig", newline="") as b:
                current = csv.DictReader(a)
                original = (r for r in csv.DictReader(b) if int(r["cut_ns"]) < PREFIX)
                n = 0
                for now, before in zip(current, original, strict=True):
                    if now != before:
                        raise ValueError(f"Seed {seed}, {actual} prefix row {n} differs")
                    n += 1
                counts[frozen] = n
    return counts


def make_source(box, meta):
    source = old.local.base.ROOT / "inputs/source.bin"
    end = meta["final_original_time_ns"] + 1
    waves_per_site = (end-1) // SECOND + 1
    counts = [0] * (len(meta["flows"]) + 2)
    def ordinary():
        with source.open("rb") as f:
            while block := f.read(old.local.WIRE.size * 65536):
                for identity, born, flow in old.local.WIRE.iter_unpack(block):
                    yield born, identity, flow
    waves = ((t*SECOND,100_000_000+2*t+gw,len(meta["flows"])+gw)
             for t in range(waves_per_site) for gw in range(2))
    prefix = hashlib.sha256()
    previous_prefix = hashlib.sha256()
    with (box / "mixed.bin").open("wb") as output:
        for born, identity, flow in heapq.merge(ordinary(), waves):
            row = old.local.WIRE.pack(identity, born, flow)
            output.write(row)
            if born < PREFIX:
                prefix.update(row)
            if born < old.SOURCE_END:
                previous_prefix.update(row)
            counts[flow] += 1
    assert counts[:-2] == [f["source_count"] for f in meta["flows"]]
    assert counts[-2:] == [waves_per_site] * 2
    prior = load(old.OUT / "inputs.json")
    assert previous_prefix.hexdigest() == prior["mixed_sha256"]
    assert prefix.hexdigest() == prior["mixed_prefix_sha256"]
    return dict(source_sha256=meta["binary_sha256"], mixed_sha256=old.digest(box/"mixed.bin"),
                mixed_prefix_sha256=prefix.hexdigest(), previous_segment_sha256=previous_prefix.hexdigest(),
                source_end_exclusive_ns=end, drain_end_ns=end+5*SECOND, flow_counts=counts,
                receipt_layout="<qqqqqi", receipt_fields=["id","born_ns","deadline_ns","end_ns","open_end_ns","flow"])


def build(box):
    from tools import vibration_service_interval_policy as interval
    old.packing.compile_policy(box)
    main = box / "Executor.cs"
    src = interval.instrument(main.read_text(encoding="utf-8"))
    src = change(src, "void Finish(Msg m) {", "BinaryWriter allEnds;\n    void Finish(Msg m) {")
    src = change(src, "if(allReceipts || !timely || targets.Contains(m.Id)) {", """allEnds.Write(m.Id);
        allEnds.Write(m.Born); allEnds.Write(due); allEnds.Write(m.End); allEnds.Write(m.OpenEnd);
        allEnds.Write(m.Code);
        if(allReceipts || !timely || targets.Contains(m.Id)) {""")
    src = change(src, 'using(input=new BinaryReader', '''using(allEnds=new BinaryWriter(
            new BufferedStream(File.Create(Path.Combine(box,"receipts.bin")),1<<20)))
        using(input=new BinaryReader''')
    main.write_text(src, encoding="utf-8")
    pack = box / "Packing.cs"
    src = (old.local.radio.HERE / "VibrationPacking.cs").read_text(encoding="utf-8")
    for name in ("packingGrants", "packingDecisions"):
        code = name + '.WriteLine(String.Join(",",new long[]{cut,'
        src = change(src, code, "if(cut<1200000000000L) " + code)
    pack.write_text(src, encoding="utf-8")
    sources = [main, box/"Radio.cs", old.local.radio.HERE/"VibrationService.cs",
               old.local.radio.HERE/"VibrationGlobal.cs", pack, interval.EXTRA_CS]
    compiler = Path(os.environ["SystemRoot"]) / "Microsoft.NET/Framework64/v4.0.30319/csc.exe"
    exe = box / "ServiceInterval.exe"
    subprocess.run([str(compiler),"/nologo","/optimize+","/platform:x64","/out:"+str(exe),
                    *map(str,sources)], check=True, env={**os.environ,"TMP":str(box),"TEMP":str(box)})
    return exe, {p.name:old.digest(p) for p in sources}


def physical_config(box, flows):
    common = box / "common"
    common.mkdir()
    for name in ("windows","calendar","targets"):
        (common/name).write_text("",encoding="utf-8")
    (common/"first_wave_flow").write_text(str(len(flows)),encoding="utf-8")
    (common/"packing.cfg").write_text("new_calendar\n",encoding="utf-8")
    base = old.local.base
    width = base.prior.previous.width
    base.write_numbers(common/"tbs", ((m,0,*(max(0,width.net_capacity(w,m)) for w in range(1,107))) for m in range(29)))
    table = [(f["gateway"],f["size"],f["ip_B"],f["deadline_ns"],int(f["kind"] in base.PERIODIC)) for f in flows]
    table.extend((gw,25000,25476,100_000_000,1) for gw in range(2))
    base.write_numbers(common/"flows",table)
    return common


def run(box, common, exe, tag, seed, arm, inp):
    base = old.local.base
    final = ROOT / str(seed) / arm
    inputs_digest = old.digest(ROOT/"inputs.json")
    if final.exists():
        record = load(final/"manifest.json")
        assert record["inputs_sha256"] == inputs_digest
        assert all(old.digest(final/f)==h for f,h in record["artifacts"].items())
        return
    cfg = box / tag
    shutil.copytree(common,cfg)
    dest = cfg/"output"
    dest.mkdir()
    (cfg/"radio").write_text(str(old.local.RADIO/f"{seed}.bin")+"\n17\n",encoding="utf-8")
    (cfg/"interval.cfg").write_text("calendar" if arm=="calendar" else "oldest",encoding="utf-8")
    settings = [str(box/"mixed.bin"),f"{inp['source_end_exclusive_ns']},{inp['drain_end_ns']},0,0","0","0",
                ",".join(map(str,base.prior.previous.width.minimum_widths(28))),
                ",".join(map(str,old.local.radio.SHORT_LIMITS)),"global_calendar",""]
    (cfg/"settings").write_text("\n".join(settings)+"\n",encoding="utf-8")
    process = subprocess.Popen([str(exe),str(cfg),str(dest)])
    print(f"{tag} pid {process.pid}",flush=True)
    if process.wait():
        raise RuntimeError(f"Replay failed for {tag}")
    assert [r["generated"] for r in base.rows(dest/"flows.csv")] == inp["flow_counts"]
    assert (dest/"receipts.bin").stat().st_size == sum(inp["flow_counts"]) * RECORD_BYTES
    costs, = base.rows(dest/"costs.csv")
    costs.update(next(base.rows(dest/"radio_costs.csv")))
    wave, = base.rows(dest/"wave_stats.csv")
    assert wave["reported_wave_IP_0"] == wave["reported_wave_IP_1"] == inp["flow_counts"][-1]*25476
    costs["extra_feedback_bytes"] = 5*wave["positive_extra_reports"]
    stage = cfg/"archive"
    stage.mkdir()
    old.json_file(stage/"costs.json",costs)
    keep = ("flows.csv","wave_stats.csv","interval_phases.csv","first_interval_choice.csv")
    for file in keep:
        shutil.copy2(dest/file,stage/file)
    for name in ("receipts.bin","interval_menus.bin","packing_grants.csv","packing_choices.csv"):
        path = dest/name
        with path.open("rb") as src, gzip.open(stage/(name+".gz"),"wb",compresslevel=1) as out:
            shutil.copyfileobj(src,out,1<<20)
    old.json_file(stage/"manifest.json",dict(seed=seed,arm=arm,inputs_sha256=inputs_digest,
                  artifacts={f.name:old.digest(f) for f in stage.iterdir()}))
    final.parent.mkdir(exist_ok=True)
    stage.rename(final)
    print(f"{tag} archived",flush=True)


def main():
    assert old.digest(ROOT/"PROTOCOL.md") == PROTOCOL
    meta,_,_ = old.local.base.certified_inputs(old.local.base.ROOT)
    assert meta["binary_sha256"] == load(old.OUT/"inputs.json")["source_sha256"]
    with tempfile.TemporaryDirectory(prefix="service_interval_",dir=old.local.HERE/"tmp") as tmp:
        box = Path(tmp)
        inp = make_source(box,meta)
        radios = {str(s):old.digest(old.local.RADIO/f"{s}.bin") for s in (1811,1812)}
        assert radios == load(old.OUT/"inputs.json")["radio_sha256"]
        exe, hashes = build(box)
        inp.update(protocol_sha256=PROTOCOL,implementation_sha256=hashes,radio_sha256=radios)
        if (ROOT/"inputs.json").exists():
            assert load(ROOT/"inputs.json") == inp
        else:
            old.json_file(ROOT/"inputs.json",inp)
        cfg = physical_config(box,meta["flows"])
        jobs = [(s,a) for s in (1811,1812) for a in ("calendar","last_issue")]
        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(lambda job:run(box,cfg,exe,f"{job[0]}_{job[1]}",*job,inp),jobs))
        check = {seed:check_calendar_prefix(seed, ROOT/str(seed)/"calendar") for seed in (1811,1812)}
        old.json_file(ROOT/"calendar_prefix.json", check)


if __name__ == "__main__":
    main()
