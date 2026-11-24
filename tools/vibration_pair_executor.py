"""Isolated same-prefix forks of the archived full-horizon vibration feedback executor."""
import csv
import os
import shutil
from pathlib import Path
import subprocess
import tempfile

from tools import compare_vibration_global as global_replay
from tools import compare_vibration_service as local


def compile_fork(box):
    """Compile once after creating the empty working directory."""
    box = Path(box).resolve()
    global_replay.compile_global(box)
    path = box / "Executor.cs"
    source = path.read_text(encoding="utf-8")
    source = local.change(source, "SetGlobalPolicy(lines[6],box);",
                          "SetGlobalPolicy(lines[6],box); OpenPair(config,box);")
    source = local.change(source, "Plan(b,cut,bg);", "BeforePairPlan(cut); Plan(b,cut,bg);")
    source = local.change(source, "grants.Add(g);", "grants.Add(g); PairIssued(g,cut);")
    source = local.change(source, "CloseGlobal();", "CloseGlobal(); ClosePair();")
    path.write_text(source, encoding="utf-8")
    global_source = (local.radio.HERE / "VibrationGlobal.cs").read_text(encoding="utf-8")
    choose = 'best=globalPolicy=="global_calendar"?calendar:feedback;'
    global_source = local.change(global_source, choose, choose +
                                 " ApplyPairChoice(mask,anchor,cut,order,w0,w1,ref best);")
    (box / "Global.cs").write_text(global_source, encoding="utf-8")
    exe = box / "PairReplay.exe"
    compiler = Path(os.environ["SystemRoot"]) / "Microsoft.NET/Framework64/v4.0.30319/csc.exe"
    subprocess.run([str(compiler), "/nologo", "/optimize+", "/platform:x64", "/out:" + str(exe),
                    str(path), str(box/"Radio.cs"), str(local.radio.HERE/"VibrationService.cs"),
                    str(box/"Global.cs"), str(local.radio.HERE/"VibrationPairFork.cs")],
                   check=True, env={**os.environ, "TEMP": str(box), "TMP": str(box)})
    return exe


def run_fork(box, exe, flows, seed, second, mode, *, protect_mask=0, script=None, concentrate=False):
    """Return (original local.execute triple, then audit dictionary); release in seconds.

    Modes: reference (second=None or 0, logs all collision waves), wave, protected, offline.
    protect_mask serves named mixed gateways once in the first 50ms in protected/offline.
    script maps (offset_ms, grant_order) -> gateway for legal-action witnesses.
    Unlisted decisions follow the protected or wave fallback as specified by mode.
    """
    if mode not in {"reference", "wave", "protected", "offline"}:
        raise ValueError(mode)
    if mode != "reference" and second not in range(60, 1200, 60):
        raise ValueError(f"Unknown collision release {second}")
    if protect_mask & ~508 or (mode not in {"protected", "offline"} and protect_mask):
        raise ValueError(f"Invalid protection mask: {protect_mask}")
    if script and mode == "reference":
        raise ValueError("Reference path cannot prescribe actions")
    lines = [mode, str((second or 0)*local.SECOND), str(protect_mask), str(int(concentrate))]
    for (offset, order), gateway in sorted((script or {}).items()):
        if offset not in range(0, 95, 5) or order not in (0, 1) or gateway not in range(17):
            raise ValueError(f"Invalid offline witness token: {(offset,order,gateway)}")
        lines.append(f"{offset},{order},{gateway}")
    box = Path(box).resolve()
    with tempfile.TemporaryDirectory(dir=box) as name:
        work = Path(name)
        for fname in ("mixed.bin", "original.bin", "tbs", "targets", "first_wave_flow", "calendar", "windows"):
            shutil.copyfile(box/fname, work/fname)
        (work/"pair.cfg").write_text("\n".join(lines)+"\n", encoding="utf-8")
        rows, costs, counters = local.execute(work, exe, flows, seed, "global_feedback")
        dest = work / f"{seed}_global_feedback"
        trace = {}
        for key, filename in (("choices","pair_grants.csv"), ("public","pair_public.csv"),
                              ("prefix","pair_prefix.csv")):
            with (dest/filename).open(encoding="utf-8-sig",newline="") as f:
                trace[key] = [{k: (v if k=="prefix_sha256" else int(v)) for k,v in r.items()}
                              for r in csv.DictReader(f)]
        expected = set(range(60,1200,60)) if mode=="reference" else {second}
        assert {r["release_ns"]//local.SECOND for r in trace["prefix"]}==expected
        assert all(r["published_ns"]<r["cut_ns"] and r["mask"]&(1<<r["gateway"])
                   for r in trace["choices"])
        if mode=="reference":
            assert all(r["gateway"]==r["original_choice"] for r in trace["choices"])
        return rows, costs, counters, trace
