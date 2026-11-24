"""Continuous wave-first calendar on the five source-selected encounters."""

import gzip
import hashlib
import heapq
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor

from tools import compare_vibration_service as local
from tools import vibration_packing_policy as packing


OUT = local.OUT.parent / "vibration_five_windows_v1"
REFERENCE = local.OUT.parent / "vibration_packing_v1"
CASES = (17100, 24240, 24840, 36780, 44340)
SECOND = local.SECOND
SOURCE_END = (CASES[-1] + 1) * SECOND
PREFIX = 1200 * SECOND


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def json_file(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def ordinary_rows(src):
    with src.open("rb") as stream:
        while block := stream.read(local.WIRE.size * 65536):
            for msg, born, flow in local.WIRE.iter_unpack(block):
                if born >= SOURCE_END:
                    return
                yield born, msg, flow


def mixed_input(box, flows):
    source = local.base.ROOT / "inputs/source.bin"
    waves = ((s * SECOND, 100_000_000 + 2 * s + gw, len(flows) + gw)
             for s in range(SOURCE_END // SECOND) for gw in range(2))
    prefix = hashlib.sha256()
    counts = [0] * (len(flows) + 2)
    path = box / "mixed.bin"
    with path.open("wb") as out:
        for born, msg, flow in heapq.merge(ordinary_rows(source), waves):
            data = local.WIRE.pack(msg, born, flow)
            out.write(data)
            counts[flow] += 1
            if born < PREFIX:
                prefix.update(data)
    return dict(mixed_sha256=digest(path), mixed_prefix_sha256=prefix.hexdigest(),
                flow_counts=counts, source_end_ns=SOURCE_END, drain_end_ns=SOURCE_END + 5 * SECOND)


def compile_diagnostic(box):
    from tools import vibration_five_observer as observer

    packing.compile_policy(box)
    main = box / "Executor.cs"
    source = observer.instrument(main.read_text(encoding="utf-8"))
    # Keep all actual misses (including equality for strict waveform deadlines),
    # archive regression and encounter receipts, and avoid gigabytes of unused logs.
    source = local.change(source, "if(allReceipts || !timely || targets.Contains(m.Id))",
                          "if(KeepFiveLog(m.Born) || !timely || "
                          "(m.Code>=firstWaveFlow && m.End==due) || targets.Contains(m.Id))")
    periods = [f"(t>={s*SECOND-SECOND//2}L && t<{s*SECOND+SECOND}L)" for s in CASES]
    predicate = "static bool KeepFiveLog(long t) { return t<1200000000000L || " + " || ".join(periods) + "; }"
    source = local.change(source, "static void Main(string[] args)", predicate + "\n    static void Main(string[] args)")
    main.write_text(source, encoding="utf-8")
    pc = box / "Packing.cs"
    original = (local.radio.HERE / "VibrationPacking.cs").read_text(encoding="utf-8")
    for writer in ("packingGrants", "packingDecisions"):
        original = local.change(original, writer + '.WriteLine(String.Join(",",new long[]{cut,',
                                'if(KeepFiveLog(cut)) ' + writer + '.WriteLine(String.Join(",",new long[]{cut,')
    pc.write_text(original, encoding="utf-8")
    sources = [main, box/"Radio.cs", local.radio.HERE/"VibrationService.cs",
               local.radio.HERE/"VibrationGlobal.cs", pc, observer.EXTRA_CS]
    exe = box / "FiveReplay.exe"
    compiler = Path(os.environ["SystemRoot"]) / "Microsoft.NET/Framework64/v4.0.30319/csc.exe"
    subprocess.run([str(compiler), "/nologo", "/optimize+", "/platform:x64", "/out:" + str(exe),
                    *map(str, sources)], check=True, env={**os.environ, "TMP":str(box), "TEMP":str(box)})
    return exe, {p.name:digest(p) for p in sources}


def run(box, exe, flows, seed, inputs):
    cfg = box / str(seed)
    cfg.mkdir()
    dest = cfg / "output"
    dest.mkdir()
    radio = local.RADIO / f"{seed}.bin"
    assert digest(radio) == inputs["radio_sha256"][str(seed)]
    (cfg/"radio").write_text(str(radio) + "\n17\n", encoding="utf-8")
    for name in ("targets", "calendar"):
        (cfg/name).write_text("", encoding="utf-8")
    local.base.write_numbers(cfg/"windows", ((s*SECOND - SECOND//2, (s+1)*SECOND) for s in CASES))
    (cfg/"first_wave_flow").write_text(str(len(flows)), encoding="utf-8")
    (cfg/"packing.cfg").write_text("new_calendar\n\n", encoding="utf-8")
    caps = local.base.prior.previous.width
    table = [(f["gateway"], f["size"], f["ip_B"], f["deadline_ns"], int(f["kind"] in local.base.PERIODIC))
             for f in flows]
    table.extend((gw,25000,25476,100000000,1) for gw in range(2))
    local.base.write_numbers(cfg/"flows",table)
    local.base.write_numbers(cfg/"tbs", ((mcs,0,*(max(0,caps.net_capacity(w,mcs)) for w in range(1,107)))
                                          for mcs in range(29)))
    settings = [str(box/"mixed.bin"), f"{SOURCE_END},{inputs['drain_end_ns']},0,0", "0", "0",
                ",".join(map(str,caps.minimum_widths(28))), ",".join(map(str,local.radio.SHORT_LIMITS)),
                "global_calendar", ""]
    (cfg/"settings").write_text("\n".join(settings) + "\n", encoding="utf-8")
    proc = subprocess.Popen([str(exe), str(cfg), str(dest)])
    print(f"seed {seed}: pid {proc.pid}", flush=True)
    if proc.wait() != 0:
        raise RuntimeError(f"Replay failed for seed {seed}")
    counts = [r["generated"] for r in local.base.rows(dest/"flows.csv")]
    assert counts == inputs["flow_counts"]
    costs, = local.base.rows(dest/"costs.csv")
    costs.update(next(local.base.rows(dest/"radio_costs.csv")))
    wave, = local.base.rows(dest/"wave_stats.csv")
    assert wave["reported_wave_IP_0"] == wave["reported_wave_IP_1"] == (SOURCE_END//SECOND)*25476
    costs["extra_feedback_bytes"] = wave["positive_extra_reports"] * 5
    json_file(dest/"costs.json", costs)
    stage = cfg / "archive"
    stage.mkdir()
    for path in sorted(dest.iterdir()):
        if path.suffix != ".csv":
            shutil.copy2(path,stage/path.name)
            continue
        name = {"packing_grants":"grants","packing_choices":"decisions","grants":"raw_grants"}.get(path.stem,path.stem)
        with path.open("rb") as reader, gzip.open(stage/(name+".csv.gz"),"wb",compresslevel=5) as writer:
            shutil.copyfileobj(reader,writer)
    json_file(stage/"manifest.json",dict(seed=seed,inputs_sha256=digest(OUT/"inputs.json"),
                                         artifact_sha256={p.name:digest(p) for p in sorted(stage.iterdir())}))
    stage.rename(OUT/str(seed))
    print(f"seed {seed}: archived", flush=True)


def main():
    reference = json.loads((REFERENCE/"inputs.json").read_text(encoding="utf-8"))
    meta, _, _ = local.base.certified_inputs(local.base.ROOT)
    assert meta["binary_sha256"] == reference["source_sha256"]
    OUT.mkdir(exist_ok=True)
    protocol_hash = digest(OUT/"PROTOCOL.md")
    with tempfile.TemporaryDirectory(prefix="vib_five_",dir=local.HERE/"tmp") as temp:
        box = Path(temp)
        inputs = mixed_input(box, meta["flows"])
        assert inputs["mixed_prefix_sha256"] == reference["mixed_input_sha256"]
        exe, hashes = compile_diagnostic(box)
        inputs.update(source_sha256=meta["binary_sha256"], radio_sha256=reference["radio_sha256"],
                      casetimes_seconds=list(CASES), protocol_sha256=protocol_hash,
                      implementation_sha256=hashes, policy="new_calendar")
        if (OUT/"inputs.json").exists() and inputs != json.loads((OUT/"inputs.json").read_text(encoding="utf-8")):
            raise RuntimeError("Existing replay inputs differ")
        json_file(OUT/"inputs.json",inputs)
        jobs = []
        for seed in (1811,1812):
            target=OUT/str(seed)
            if target.exists():
                audit=json.loads((target/"manifest.json").read_text(encoding="utf-8"))
                assert audit["inputs_sha256"]==digest(OUT/"inputs.json")
                assert all(digest(target/p)==sha for p,sha in audit["artifact_sha256"].items())
            else:
                jobs.append(seed)
        with ThreadPoolExecutor(max_workers=2) as pool:
            list(pool.map(lambda seed: run(box,exe,meta["flows"],seed,inputs),jobs))


if __name__ == "__main__":
    main()
