"""Run the preregistered global calendar/feedback comparison from the repository root."""
import csv
import gzip
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
from collections import Counter
from pathlib import Path

from tools import compare_vibration_service as local
from tools.audit_vibration_global import ARMS, audit


OUT = local.OUT.parent / "vibration_global_v1"
PROTOCOL_HASH = "d8b7b21e59c7adb7bd8bf8f480641ca87b5c2938d80fd2378a2f30b001c276a1"


def compile_global(box):
    # Start with exactly the same temporary C# sources as the frozen link reference.
    local.compile_executor(box)
    path = box / "Executor.cs"
    source = path.read_text(encoding="utf-8")
    for old, new in (
        ("OpenWaves(config,lines[6]);", "OpenWaves(config,lines[6]); SetGlobalPolicy(lines[6],box);"),
        ("ChooseWave(mask,cut,ref best);", "ChooseGlobal(mask,anchor,cut,order,ref best);"),
        ("WriteWaveStats(box);", "WriteWaveStats(box); CloseGlobal();"),
    ):
        source = local.change(source, old, new)
    path.write_text(source, encoding="utf-8")
    csc = Path(os.environ["SystemRoot"]) / "Microsoft.NET/Framework64/v4.0.30319/csc.exe"
    exe = box / "GlobalReplay.exe"
    subprocess.run([str(csc), "/nologo", "/optimize+", "/platform:x64", "/out:" + str(exe),
                    str(path), str(box / "Radio.cs"), str(local.radio.HERE / "VibrationService.cs"),
                    str(local.radio.HERE / "VibrationGlobal.cs")], check=True,
                   env={**os.environ, "TEMP": str(box), "TMP": str(box)})
    return exe


def record_choices(source, target, arm):
    counts = Counter()
    collision_counts = {}
    with source.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            r = {key: int(value) for key, value in row.items()}
            chosen = r["chosen"]
            assert arm != "wave_link" and 0 <= chosen < 17
            assert r["mask"] & (1 << chosen)
            assert r["mask"] & (1 << r["calendar"]) and r["mask"] & (1 << r["feedback"])
            assert 0 <= r["cut_ns"] - r["release_ns"] < 100_000_000
            assert max(r["last_public_0"], r["last_public_1"]) < r["cut_ns"]
            assert chosen == r["calendar" if arm == "global_calendar" else "feedback"]
            if r["release_ns"] == 0:
                continue
            event = collision_counts.setdefault(r["release_ns"] // local.SECOND, Counter())
            metrics = {"decisions": 1,
                       "clock_vs_feedback_on_same_history": int(r["calendar"] != r["feedback"]),
                       "chosen_vs_inherited": int(chosen != r["inherited"]),
                       "external_to_monitor": int(chosen < 2 <= r["inherited"])}
            counts.update(metrics)
            event.update(metrics)
    if arm != "wave_link":
        assert set(collision_counts) == set(range(60, 1200, 60))
        with source.open("rb") as inf, gzip.open(target, "wb") as outf:
            shutil.copyfileobj(inf, outf)
    return {"normal_totals": counts, "by_collision_second": collision_counts}


def main():
    protocol_hash = hashlib.sha256((OUT / "PROTOCOL.md").read_bytes()).hexdigest()
    if protocol_hash != PROTOCOL_HASH:
        raise ValueError("Protocol differs from the preregistered version")
    archived = json.loads((local.OUT / "results.json").read_text(encoding="utf-8"))
    radios = json.loads((local.radio.ROOT / "radio/manifest.json").read_text(encoding="utf-8"))
    source_meta = json.loads((local.base.ROOT / "inputs/source_meta.json").read_text(encoding="utf-8"))
    output = {"protocol_sha256": protocol_hash, "source_sha256": source_meta["binary_sha256"],
              "duration_seconds": int(local.END / local.SECOND), "results": {}}
    ledgers = []
    with tempfile.TemporaryDirectory(dir=local.HERE / "tmp") as tmp:
        box = Path(tmp)
        exe = compile_global(box)
        flows, original_count, wave_count = local.prepare(box)
        assert (original_count, wave_count) == (archived["original_messages"], archived["waveforms"])
        output["flow_types"] = archived["flow_types"]
        for seed in (1811, 1812):
            old = archived["results"][str(seed)]
            digest = local.base.prior.incoming.frozen.sha256(local.RADIO / f"{seed}.bin")
            assert digest == old["radio_sha256"] == next(r["sha256"] for r in radios if r["seed"] == seed)
            per_arm, choices = {}, {}
            for arm in ARMS:
                per_arm[arm] = local.execute(box, exe, flows, seed, arm)
                assert len(per_arm[arm][0]) == original_count + wave_count
                choices[arm] = record_choices(box / f"{seed}_{arm}/global_choices.csv",
                                              box / f"choices_{seed}_{arm}.csv.gz", arm)
            summary, rows = audit(seed, per_arm, flows, old)
            output["results"][seed] = dict(summary, choices=choices, radio_sha256=digest)
            ledgers.extend(rows)
        with (box / "collision_receipts.csv").open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=ledgers[0].keys())
            writer.writeheader()
            writer.writerows(ledgers)
        (box / "results.json").write_text(json.dumps(output, indent=2)+"\n", encoding="utf-8")
        for path in [*sorted(box.glob("choices_*.csv.gz")), box/"collision_receipts.csv", box/"results.json"]:
            os.replace(path, OUT / path.name)


if __name__ == "__main__":
    main()
