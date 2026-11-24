"""Run the registered pending-feedback rule and its single-decision interventions."""
import csv
import gzip
import os
import shutil
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from tools import replay_vibration_calendar_fit as baseline
from tools import replay_vibration_pair_reserve as reserve


cost = baseline.prior
old = baseline.old
ROOT = baseline.WINDOW_ROOT.with_name("vibration_pending_feedback_v1")
PROTOCOL = "42345bcdfe2c7850c3974fceedadcd2f036fa459d2e7d7ecd54f17f96e47cfdc"
SPLIT = 44_341_000_000_000
PERIOD = 5_000_000


def build(box):
    _, frozen = cost.build(box, True, baseline.window_interval_source(box))
    for seed in cost.SEEDS:
        ref = baseline.previous.load(baseline.WINDOW_ROOT/str(seed)/"manifest.json")
        assert frozen == ref["sources"] and ref["protocol_sha256"] == baseline.WINDOW_PROTOCOL
    main = box/"Executor.cs"
    source = main.read_text(encoding="utf-8")
    hooks = (
        ("OpenArea(box);", "OpenArea(box); OpenPendingFeedback(config,box);"),
        ("grants.Clear();", "grants.Clear(); deferredMask=0;"),
        ("if(estimate==0)continue;", "if(estimate==0 || (deferredMask&(1<<gw))!=0)continue;"),
        ("if(cut==forcedCut && order==forcedOrder)", """if(ConsiderPending(best,cut,order,mask)) {--order;continue;}
            if(cut==forcedCut && order==forcedOrder)"""),
        ("FitPublicWave(best,cut,order,est,link,ref target,ref n);",
         "FitPublicWave(best,cut,order,est,link,ref target,ref n); ScoreBalance(best,cut,order,link,ref target,ref n);"),
        ("EndContinuationBatch(cut);", "EndContinuationBatch(cut); FinishWaitBatch(cut);"),
        ("CloseArea(box);", "CloseArea(box); ClosePendingFeedback();"),
    )
    for before, after in hooks:
        source = cost.change(source, before, after)
    main.write_text(source, encoding="utf-8")
    tools = Path(__file__).parent
    files = [main, box/"Radio.cs", old.local.radio.HERE/"VibrationService.cs", old.local.radio.HERE/"VibrationGlobal.cs",
             box/"Packing.cs", box/"VibrationServiceInterval.cs", cost.AREA_CS, tools/"VibrationGrantCostPolicy.cs",
             tools/"VibrationPendingFeedback.cs"]
    compiler = Path(os.environ["SystemRoot"])/"Microsoft.NET/Framework64/v4.0.30319/csc.exe"
    exe = box/"PendingFeedback.exe"
    subprocess.run([str(compiler), "/nologo", "/optimize+", "/platform:x64", "/out:"+str(exe), *map(str,files)],
                   check=True, env={**os.environ,"TEMP":str(box),"TMP":str(box)})
    return exe, {p.name:old.digest(p) for p in files}


def rows(file):
    with gzip.open(file, "rt", encoding="utf-8-sig", newline="") as stream:
        yield from csv.DictReader(stream)


def first_forks(location):
    cases = {}
    for row in rows(location/"wait_choices.csv.gz"):
        cut = int(row["cut"])
        if cut < SPLIT or row["reason"] == "same_width":
            continue
        name = "send" if row["reason"] == "room" else "wait"
        cases.setdefault(name, [name, cut, int(row["order"]), int(row["gw"])])
        if len(cases) == 2:
            break
    for row in rows(location/"next_balances.csv.gz"):
        if int(row["origin"]) < SPLIT or row["outcome"] != "matched":
            continue
        old_width, fresh_width = int(row["old_width"]), int(row["new_width"])
        if old_width != fresh_width:
            name = "old_narrow" if fresh_width < old_width else "old_wide"
            cases.setdefault(name, [name, int(row["cut"]), int(row["order"]), int(row["gw"])])
    return cases


def replay(box, common, exe, sources, inputs, seed, intervention):
    label = intervention[0]
    dest = ROOT/str(seed)/label
    if dest.exists():
        meta = baseline.previous.load(dest/"manifest.json")
        assert meta["sources"] == sources and meta["protocol_sha256"] == PROTOCOL and meta["intervention"] == intervention
        assert all(old.digest(dest/k)==v for k,v in meta["artifacts"].items())
        return
    with tempfile.TemporaryDirectory(dir=box, prefix=f"{seed}_{label}_") as work:
        parent = Path(work)
        cfg, out = reserve.setup(parent, common, seed, box/"mixed.bin", inputs)
        (cfg/"interval.cfg").write_text("stat_window", encoding="utf-8")
        (cfg/"pending.cfg").write_text(",".join(map(str,intervention)), encoding="utf-8")
        proc = subprocess.Popen([str(exe), str(cfg), str(out)])
        print(f"{seed} {intervention} PID {proc.pid}", flush=True)
        if proc.wait():
            raise RuntimeError(f"{seed} {label} exited {proc.returncode}")
        base = old.local.base
        assert [r["generated"] for r in base.rows(out/"flows.csv")] == inputs["flow_counts"]
        assert (out/"receipts.bin").stat().st_size == sum(inputs["flow_counts"])*baseline.previous.RECORD_BYTES
        metrics, = base.rows(out/"costs.csv")
        metrics.update(next(base.rows(out/"radio_costs.csv")))
        wave, = base.rows(out/"wave_stats.csv")
        assert wave["reported_wave_IP_0"] == wave["reported_wave_IP_1"] == inputs["flow_counts"][-1]*25476
        metrics["extra_feedback_bytes"] = 5*wave["positive_extra_reports"]
        assert (out/"widths.bin").stat().st_size == metrics["grants"]*15
        stage = parent/"archive"
        stage.mkdir()
        old.json_file(stage/"costs.json", metrics)
        for name in ("flows.csv","wave_stats.csv","interval_phases.csv","grant_area.csv"):
            shutil.copyfile(out/name, stage/name)
        files = ["receipts.bin","widths.bin"]
        if label == "continuous":
            files += ["wait_choices.csv","next_balances.csv"]
        for name in files:
            cost.zipfile(out/name, stage/(name+".gz"))
        old.json_file(stage/"manifest.json",dict(seed=seed, intervention=intervention, protocol_sha256=PROTOCOL,
            sources=sources, inputs_sha256=old.digest(cost.ROOT/"inputs.json"),
            baseline_manifest_sha256=old.digest(baseline.WINDOW_ROOT/str(seed)/"manifest.json"),
            artifacts={p.name:old.digest(p) for p in stage.iterdir()}))
        dest.parent.mkdir(exist_ok=True)
        stage.rename(dest)
        print(f"{seed} {label} archived", flush=True)


def main():
    assert old.digest(ROOT/"PROTOCOL.md") == PROTOCOL
    assert old.digest(baseline.WINDOW_ROOT/"PROTOCOL.md") == baseline.WINDOW_PROTOCOL
    inputs = baseline.previous.load(cost.ROOT/"inputs.json")
    meta, _, _ = old.local.base.certified_inputs(old.local.base.ROOT)
    with tempfile.TemporaryDirectory(dir=old.local.HERE/"tmp", prefix="pending_feedback_") as temp:
        box = Path(temp)
        exe, sources = build(box)
        generated = baseline.previous.make_source(box, meta)
        assert all(inputs[k]==v for k,v in generated.items())
        assert {str(s):old.digest(old.local.RADIO/f"{s}.bin") for s in cost.SEEDS} == inputs["radio_sha256"]
        common = baseline.previous.physical_config(box, meta["flows"])
        args = box, common, exe, sources, inputs
        with ThreadPoolExecutor(max_workers=3) as pool:
            arms = [pool.submit(replay,*args,s,["continuous"]) for s in cost.SEEDS]
            for job in arms:
                job.result()
            registered = {s:first_forks(ROOT/str(s)/"continuous") for s in cost.SEEDS}
            old.json_file(ROOT/"prefixes.json", registered)
            branches = [pool.submit(replay,*args,s,case) for s,cases in registered.items() for case in cases.values()]
            for job in branches:
                job.result()


if __name__ == "__main__":
    main()
