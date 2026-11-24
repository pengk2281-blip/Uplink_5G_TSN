"""Recompute the fixed 17-UE wide/fit baseline continuously from the source clock."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import csv
import gzip
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
from uuid import uuid4

from r20_6g_tsn.research.standard_nr_kj1_bearer_v1 import SHORT_LIMITS
from tools import replay_infeed_workcell as prior


ROOT = prior.ROOT.parent / "vehicle_workcell_infeed_overlap_v1"
PERIOD = prior.radio.PERIOD
PERIODIC = {"AGVStatusReport", "PressStatistics"}


@contextmanager
def scratch(parent):
    parent = parent.resolve()
    folder = parent / (".stream-" + uuid4().hex)
    folder.mkdir()
    try:
        yield folder
    finally:
        assert folder.resolve().parent == parent and folder.name.startswith(".stream-")
        shutil.rmtree(folder)


def certified_inputs(root):
    base = root / "inputs"
    meta = json.loads((base / "source_meta.json").read_text(encoding="utf-8"))
    for path,field in (("source.bin","binary_sha256"),("overlap_pairs.json","overlap_pairs_sha256")):
        if prior.incoming.frozen.sha256(base/path) != meta[field]:
            raise ValueError(f"Unexpected content in {path}")
    pairs = json.loads((base / "overlap_pairs.json").read_text(encoding="utf-8"))
    ids = {i for pair in pairs for i in pair["ids"] + pair["press_ids"]}
    windows = [(max(0, w - 55_000_000), w + 555_000_000) for w in sorted({p["wave_ns"] for p in pairs})]
    assert len(pairs) == 149 and len(windows) == 143
    return meta, ids, windows


def rows(path):
    with path.open(newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            yield {key: int(value) for key, value in row.items()}


def write_numbers(path, records):
    path.write_text("".join(",".join(str(v) for v in r) + "\n" for r in records), encoding="utf-8")


def run_case(input_bin, flows, source_end_ns, horizon_ns, phase_ns, press_phase_ns, targets, windows,
             calendar, outdir, all_receipts=False, all_grants=False, policy="fit", forced=None,
             continuation_audit=False):
    assert 0 < source_end_ns <= horizon_ns and horizon_ns % PERIOD == 0
    valid_policies = ("fit", "vehicle_first", "press_first") if continuation_audit else ("fit", "progress")
    assert policy in valid_policies and (forced is None or policy == "fit")
    assert all(0 <= a < z and (i == 0 or windows[i-1][1] <= a) for i, (a, z) in enumerate(windows))
    outdir.mkdir(parents=True, exist_ok=True)
    with scratch(outdir) as cfg:
        compiler = Path(os.environ["SystemRoot"]) / "Microsoft.NET/Framework64/v4.0.30319/csc.exe"
        program = cfg / "Replay.exe"
        sources = [str(Path(__file__).with_name("InfeedOverlapReplay.cs"))]
        if continuation_audit:
            sources.append(str(Path(__file__).with_name("VehicleContinuationAudit.cs")))
        subprocess.run([str(compiler), "/nologo", "/optimize+", "/platform:x64", "/out:" + str(program),
                        *sources], check=True,
                       env={**os.environ, "TEMP": str(cfg), "TMP": str(cfg)})
        caps = prior.previous.width.minimum_widths(28)
        assert caps[-1] == 9721
        (cfg / "settings").write_text("\n".join((str(input_bin.resolve()), ",".join(map(str, (
            source_end_ns, horizon_ns, phase_ns, press_phase_ns))), str(int(all_receipts)), str(int(all_grants)),
            ",".join(map(str, caps)), ",".join(map(str, SHORT_LIMITS)), policy,
            ",".join(map(str, forced or ())))) + "\n", encoding="utf-8")
        write_numbers(cfg / "calendar", ((b, w0, w1) for b, (w0, w1) in calendar.items()))
        write_numbers(cfg / "flows", ((f["gateway"], f["size"], f["ip_B"], f["deadline_ns"],
                                      int(f["kind"] in PERIODIC)) for f in flows))
        write_numbers(cfg / "targets", ((i,) for i in sorted(targets)))
        write_numbers(cfg / "windows", windows)
        subprocess.run([str(program), str(cfg), str(outdir.resolve())], check=True)
    costs, = rows(outdir / "costs.csv")
    per_flow = list(rows(outdir / "flows.csv"))
    summary = dict(policy="wide/"+policy, forced_grant=forced, source_end_exclusive_ns=source_end_ns, drain_end_ns=horizon_ns,
                   public_vehicle_phase_ns=phase_ns, public_press_phase_ns=press_phase_ns,
                   background_batches_with_any_grant=len(calendar), foreground_costs=costs,
                   scored_source_messages=sum(f["generated"] for f in per_flow),
                   scored_source_timely=sum(f["timely"] for f in per_flow),
                   delivered_carry=sum(f["carry_timely"] for f in per_flow),
                   late_by_endpoint={str(f["flow"]): f["generated"] - f["timely"] for f in per_flow
                                     if f["generated"] != f["timely"]},
                   target_count=len(targets))
    (outdir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def calibrate(root, segment, full_flows):
    prior_dir = prior.ROOT / segment / "fit"
    calendar = prior.previous.background.load_calendar(prior.previous.ROOT, "wide")
    items = sorted(prior.source.load_source(segment) + list(prior.incoming.load_extra(prior.ROOT, segment)),
                   key=lambda m: (m.born, m.key))
    code = {(f["src"], f["dst"], f["kind"]): i for i, f in enumerate(full_flows)}
    with scratch(root) as box:
        with (box / "input.bin").open("wb") as out:
            for m in items:
                out.write(struct.pack("<qqI", m.key, m.born, code[m.origin, m.destination, m.kind]))
        summary = run_case(box / "input.bin", full_flows, prior.radio.SOURCE_END, prior.radio.DRAIN_END,
                           prior.source.load_phase(segment), prior.radio.SECOND, set(), [], calendar,
                           box, all_receipts=True, all_grants=True)
        result = {r["id"]: r for r in rows(box / "receipts.csv")}
        nr = 0
        with gzip.open(prior_dir / "messages.jsonl.gz", "rt", encoding="utf-8") as src:
            for line in src:
                old = json.loads(line)
                new = result.pop(old["id"])
                for key in ("gateway", "born_ns", "deadline_ns", "radio_end_ns", "end_ns", "open_end_ns"):
                    assert old[key] == new[key], (segment, key, old, new)
                assert old["radio_grant_start_ns"] == new["radio_start_ns"]
                assert old["last_packet_port_ns"] == new["port_ready_ns"]
                assert new["final_cut_ns"] == new["radio_start_ns"] // PERIOD * PERIOD
                nr += 1
        assert not result and nr == len(items)
        ng = 0
        with gzip.open(prior_dir / "grants.jsonl.gz", "rt", encoding="utf-8") as src:
            for line, new in zip(src, rows(box / "grants.csv"), strict=True):
                old = json.loads(line)
                for key in ("batch", "cut_ns", "order", "pos", "gateway", "width", "first_prb", "used_IP_B",
                            "report_public_ns", "target_IP_B", "periodic_floor_IP_B"):
                    assert old[key] == new[key], (segment, key, old, new)
                assert old["positive_candidates_mask"] == new["candidates_mask"]
                assert list(old["external_widths"]) == [new["external_0"], new["external_1"]]
                ng += 1
        archived = json.loads((prior_dir / "summary.json").read_text(encoding="utf-8"))["costs"]
        assert all(summary["foreground_costs"][k] == v for k, v in archived.items())
        return dict(segment=segment, all_receipts_matched=nr, all_grants_matched=ng, all_costs_matched=archived)


def calibrate_progress(root, full_flows):
    """Compare the streaming progress arm against the original Python ranking, including new UEs."""
    segment = "q1"
    items = sorted(prior.source.load_source(segment) + list(prior.incoming.load_extra(prior.ROOT, segment)),
                   key=lambda m: (m.born, m.key))
    calendar = prior.previous.background.load_calendar(prior.previous.ROOT, "wide")
    phase = prior.source.load_phase(segment)
    code = {(f["src"], f["dst"], f["kind"]): i for i, f in enumerate(full_flows)}
    with scratch(root) as box:
        with (box / "input.bin").open("wb") as out:
            for m in items:
                out.write(struct.pack("<qqI", m.key, m.born, code[m.origin, m.destination, m.kind]))
        controller = prior.previous.Controller(calendar, prior.candidates, prior.EVENT_PROBES)
        with (box/"python_grants.jsonl").open("w", encoding="utf-8") as journal:
            reference, costs = prior.previous.width.simulate(items, prior.previous.width.minimum_widths(28),
                phase, "progress", journal, scheduler=controller, demand_class=prior.previous.Demand, gateways=17)
        summary = run_case(box/"input.bin", full_flows, prior.radio.SOURCE_END, prior.radio.DRAIN_END, phase,
                           prior.radio.SECOND, set(), [], calendar, box, True, True, policy="progress")
        assert all(summary["foreground_costs"][k] == n for k,n in costs.items())
        for r in rows(box/"receipts.csv"):
            old = reference.pop(r["id"])
            assert old["end_ns"] == r["end_ns"] and old["open_end_ns"] == r["open_end_ns"]
            assert old["last_packet_port_ns"] == r["port_ready_ns"]
        assert not reference
        with (box/"python_grants.jsonl").open(encoding="utf-8") as stream:
            for line, g in zip(stream, rows(box/"grants.csv"), strict=True):
                h = json.loads(line)
                assert all(g[k] == h[k] for k in ("cut_ns","order","pos","gateway","width","first_prb",
                    "target_IP_B","periodic_floor_IP_B","used_IP_B","report_public_ns"))
                assert g["candidates_mask"] == h["positive_candidates_mask"]
    result = dict(segment=segment, original_policy="progress", matched_grants=costs["grants"],
                  matched_receipts=len(items), original_rule_actions=dict(controller.counts))
    (root / "progress_regression.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--regression", action="store_true")
    parser.add_argument("--validate-progress", action="store_true")
    parser.add_argument("--arm", choices=("fit","progress","startup_fork"), default="fit")
    args = parser.parse_args()
    meta, targets, windows = certified_inputs(args.root)
    if args.validate_progress:
        print(calibrate_progress(args.root, meta["flows"]))
    elif args.regression:
        answers = [calibrate(args.root, seg, meta["flows"]) for seg in ("q1", "q3")]
        (args.root / "stream_regression.json").write_text(json.dumps(answers, indent=2) + "\n", encoding="utf-8")
        print([(a["segment"], a["all_receipts_matched"], a["all_grants_matched"]) for a in answers])
    else:
        # Include every input event through the last production clock reading, then drain five seconds.
        end = meta["final_original_time_ns"] + 1
        horizon = (end + PERIOD - 1) // PERIOD * PERIOD + 5 * prior.radio.SECOND
        baseline = args.root / "full"
        if args.arm != "fit":
            targets.update(r["id"] for r in rows(baseline / "receipts.csv") if r["end_ns"] > r["deadline_ns"])
        forced = (110_000_000, 0, 16) if args.arm == "startup_fork" else None
        summary = run_case(args.root / "inputs/source.bin", meta["flows"], end, horizon, 0, 0, targets,
                           windows, {}, baseline if args.arm == "fit" else args.root / args.arm,
                           policy="progress" if args.arm == "progress" else "fit", forced=forced)
        assert summary["scored_source_messages"] == meta["selected_rows"]
        print(summary)


if __name__ == "__main__":
    main()
