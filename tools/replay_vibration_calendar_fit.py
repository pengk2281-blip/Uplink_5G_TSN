"""Replay progress-based sizing with calendar order or the registered contract-window order."""
import argparse
import csv
import shutil
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from tools import replay_vibration_grant_cost as prior


ROOT = prior.ROOT.with_name("vibration_calendar_fit_v1")
PROTOCOL = "c84b8e3abad53a10cc44adc9d016cfd4cc78240bf1cec44f602960463446510f"
WINDOW_ROOT = prior.ROOT.with_name("vibration_stat_window_v1")
WINDOW_PROTOCOL = "f31552806772de17f3556748abf7cd5c5a349c5a426ecbc858fb33b58eaabf4a"
old = prior.old
previous = prior.previous


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def window_interval_source(box):
    # The frozen sorter, candidate filtering and tie breaks remain byte-for-byte at the hooks.
    original = Path(__file__).with_name("VibrationServiceInterval.cs")
    source = original.read_text(encoding="utf-8")
    for before, after in (
        ('arm=="oldest" || arm=="calendar"', 'arm=="stat_window"'),
        ('    bool applyInterval;', '    const long PressPeriodNs = 60000000000L, PressDeadlineNs = 500000000L;'),
        ('        applyInterval = arm=="oldest";\n', ''),
        ('int stage=IntervalPeriod(cut);',
         'bool applyInterval = cut % PressPeriodNs < PressDeadlineNs;\n        int stage=IntervalPeriod(cut);'),
    ):
        source = prior.change(source, before, after)
    target = box/original.name
    target.write_text(source, encoding="utf-8")
    return target


def replay(seed, box, common, exe, inputs, sources, window=False):
    root, protocol, arm, interval = ((WINDOW_ROOT, WINDOW_PROTOCOL, "stat_window_fit", "stat_window")
                                   if window else (ROOT, PROTOCOL, "calendar_fit", "calendar"))
    reference = previous.load(prior.ROOT/str(seed)/"public_fit"/"manifest.json")
    expected = reference["sources"].copy()
    if window:
        name = "VibrationServiceInterval.cs"
        assert old.digest(Path(__file__).with_name(name)) == expected[name]
        expected[name] = old.digest(box/name)
    assert expected == sources
    assert reference["inputs_sha256"] == old.digest(prior.ROOT/"inputs.json")
    assert reference["policy_sha256"] == prior.POLICY
    final = root/str(seed)
    if final.exists():
        manifest = previous.load(final/"manifest.json")
        assert manifest["sources"] == sources and manifest["protocol_sha256"] == protocol
        assert manifest["arm"] == arm and manifest["interval"] == interval
        assert manifest["inputs_sha256"] == reference["inputs_sha256"] and manifest["seed"] == seed
        assert all(old.digest(final/k) == v for k, v in manifest["artifacts"].items())
        return
    cfg = box/str(seed)
    shutil.copytree(common, cfg)
    dest = cfg/"out"
    dest.mkdir()
    (cfg/"radio").write_text(str(old.local.RADIO/f"{seed}.bin")+"\n17\n", encoding="utf-8")
    (cfg/"interval.cfg").write_text(interval, encoding="utf-8")
    (cfg/"cost.cfg").write_text("public_fit", encoding="utf-8")
    base = old.local.base
    settings = [str(box/"mixed.bin"), f"{inputs['source_end_exclusive_ns']},{inputs['drain_end_ns']},0,0",
                "0", "0", ",".join(map(str, base.prior.previous.width.minimum_widths(28))),
                ",".join(map(str, old.local.radio.SHORT_LIMITS)), "global_calendar", ""]
    (cfg/"settings").write_text("\n".join(settings)+"\n", encoding="utf-8")
    proc = subprocess.Popen([str(exe), str(cfg), str(dest)])
    print(f"{arm} {seed} running, PID {proc.pid}", flush=True)
    if proc.wait():
        raise RuntimeError(f"{seed}: executor exited {proc.returncode}")
    assert [r["generated"] for r in base.rows(dest/"flows.csv")] == inputs["flow_counts"]
    assert (dest/"receipts.bin").stat().st_size == sum(inputs["flow_counts"])*previous.RECORD_BYTES
    costs, = base.rows(dest/"costs.csv")
    costs.update(next(base.rows(dest/"radio_costs.csv")))
    wave, = base.rows(dest/"wave_stats.csv")
    assert wave["reported_wave_IP_0"] == wave["reported_wave_IP_1"] == inputs["flow_counts"][-1]*25476
    costs["extra_feedback_bytes"] = 5*wave["positive_extra_reports"]
    assert (dest/"widths.bin").stat().st_size == 15*costs["grants"]
    phases = read_rows(dest/"interval_phases.csv")
    policy = read_rows(dest/"grant_policy_phases.csv")
    proposed = sum(int(r["proposals"]) for r in phases)
    applied = sum(int(r["applied"]) for r in phases)
    assert proposed > 0 and ((0 < applied < proposed) if window else applied == 0)
    assert sum(int(r["shrunk_grants"]) for r in policy) > 0
    stage = cfg/"archive"
    stage.mkdir()
    old.json_file(stage/"costs.json", costs)
    for name in ("flows.csv", "interval_phases.csv", "wave_stats.csv", "grant_area.csv",
                 "grant_policy_phases.csv", "grant_policy_witness.csv", "first_interval_choice.csv"):
        if (dest/name).is_file():
            shutil.copy2(dest/name, stage/name)
    for raw in ("receipts", "widths", "interval_menus"):
        prior.zipfile(dest/f"{raw}.bin", stage/f"{raw}.bin.gz")
    old.json_file(stage/"manifest.json", dict(seed=seed, arm=arm, interval=interval,
                 cost="public_fit", protocol_sha256=protocol, policy_sha256=prior.POLICY, sources=sources,
                 inputs_sha256=reference["inputs_sha256"], artifacts={p.name:old.digest(p) for p in stage.iterdir()}))
    stage.rename(final)
    print(f"{arm} {seed} archived", flush=True)


def main(window=False):
    root, protocol = (WINDOW_ROOT, WINDOW_PROTOCOL) if window else (ROOT, PROTOCOL)
    assert old.digest(root/"PROTOCOL.md") == protocol
    assert old.digest(prior.ROOT/"PROTOCOL.md") == prior.PROTOCOL and old.digest(prior.ROOT/"POLICY.md") == prior.POLICY
    inputs = previous.load(prior.ROOT/"inputs.json")
    meta, _, _ = old.local.base.certified_inputs(old.local.base.ROOT)
    tmp_root = (old.local.HERE/"tmp").resolve()
    assert tmp_root.parent == Path(__file__).resolve().parents[1]
    with tempfile.TemporaryDirectory(dir=tmp_root, prefix="calendar_fit_") as tmp:
        box = Path(tmp)
        exe, sources = prior.build(box, True, window_interval_source(box) if window else None)
        regenerated = previous.make_source(box, meta)
        assert all(inputs[k] == v for k, v in regenerated.items())
        assert {str(s):old.digest(old.local.RADIO/f"{s}.bin") for s in prior.SEEDS} == inputs["radio_sha256"]
        common = previous.physical_config(box, meta["flows"])
        with ThreadPoolExecutor(max_workers=len(prior.SEEDS)) as pool:
            jobs = [pool.submit(replay, s, box, common, exe, inputs, sources, window) for s in prior.SEEDS]
            for job in jobs:
                job.result()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stat-window", action="store_true", help="enable the registered first 500 ms ordering")
    main(parser.parse_args().stat_window)
