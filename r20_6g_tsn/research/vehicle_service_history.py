"""Replay one causal service-realization policy on a frozen 17-terminal MCS trace."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess

from r20_6g_tsn.research.standard_nr_kj1_bearer_v1 import SHORT_LIMITS
from tools import replay_infeed_overlap as base


ROOT = base.ROOT.parent / "vehicle_workcell_service_history_v1"
HERE = Path(__file__).resolve().parent
LAYOUT = struct.Struct("<qqI")


def instrument_source():
    """Compile against the frozen executor without changing its earlier experiments."""
    source = Path(base.__file__).with_name("InfeedOverlapReplay.cs").read_text(encoding="utf-8")
    hooks = {
        "public bool VehicleProbe;": "public bool VehicleProbe; public int ServiceCapacity; public Transmission PublicRecord;",
        "OpenContinuationAudit(lines[6],box);": "OpenRadio(config,box,lines[6]);",
        "CloseContinuationAudit();\n        using": "CloseRadio(box);\n        using",
        "++actualBatch;long cut=b*Period;": "++actualBatch;long cut=b*Period;RadioAt(b);ObserveDelivered(cut);",
        "CompareContinuation(mask,anchor,cut,order,ref best);": "CompareService(mask,anchor,cut,order,ref best);",
        "int n=1;while(n<cap.Length-1 && cap[n]<target)++n;":
            "var link=RadioCaps(best);int n=1;while(n<link.Length-1 && link[n]<target)++n;",
        "state.Issue(start,cap[n],best<14);": "state.Issue(start,link[n],best<14);OnIssued(g,start,link[n]);",
        "int budget=cap[g.Width], remaining=budget;": "int budget=g.ServiceCapacity, remaining=budget;",
        "m.SentInPacket+=n;m.Sent+=n;":
            "if(cls==1 && m.F.Gw<9 && m.Born==CurrentRelease(m.F.Gw,start))g.PublicRecord.PeriodicUseful+=n;"
            "\n                m.SentInPacket+=n;m.Sent+=n;",
        "g.Used=used;": "g.Used=used;g.PublicRecord.Used=used;",
        "feedback.Add(new Notice{Gw=g.Gw,Bin=bin,": "g.PublicRecord.Bin=bin;feedback.Add(new Notice{Gw=g.Gw,Bin=bin,",
    }
    for before, after in hooks.items():
        if source.count(before) != 1:
            raise RuntimeError(f"Executor hook changed: {before}")
        source = source.replace(before, after)
    return source


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def run(trace, arm, out, forced=None, limit=None):
    meta, _, _ = base.certified_inputs(base.ROOT)
    data = base.ROOT / "inputs/source.bin"
    end = limit or meta["final_original_time_ns"] + 1
    horizon = (end + base.PERIOD - 1) // base.PERIOD * base.PERIOD + 5_000_000_000
    flows = meta["flows"]
    targets = {i for i, f in enumerate(flows) if f["kind"] in {"FeedRequest", "TransportCompleted"}}
    assert targets and set(f["kind"] for f in flows if f["kind"].startswith("Feed")) == {"FeedRequest"}
    out.mkdir(parents=True, exist_ok=True)
    with base.scratch(out) as cfg:
        with data.open("rb") as src, (cfg/"targets").open("w",encoding="utf-8") as f:
            done = False
            while not done and (chunk := src.read(65536 * LAYOUT.size)):
                for msg, born, flow in LAYOUT.iter_unpack(chunk):
                    if born >= end:
                        done = True
                        break
                    if flow in targets:
                        f.write(f"{msg}\n")
        base.write_numbers(cfg/"flows", ((f["gateway"], f["size"], f["ip_B"], f["deadline_ns"],
                                           int(f["kind"] in base.PERIODIC)) for f in flows))
        for name in ("windows", "calendar"):
            (cfg/name).write_text("", encoding="utf-8")
        full_width = base.prior.previous.width.minimum_widths(28)
        cap = base.prior.previous.width.net_capacity
        base.write_numbers(cfg/"tbs", ((mcs, 0, *(max(0, cap(w,mcs)) for w in range(1,107)))
                                        for mcs in range(29)))
        (cfg/"settings").write_text("\n".join((str(data.resolve()), f"{end},{horizon},0,0", "0", "0",
                  ",".join(map(str, full_width)), ",".join(map(str, SHORT_LIMITS)), arm,
                  ",".join(map(str, forced or ()))))+"\n", encoding="utf-8")
        (cfg/"radio").write_text(str(trace.resolve())+"\n17\n",encoding="utf-8")
        src = cfg/"Executor.cs"
        src.write_text(instrument_source(), encoding="utf-8")
        compiler = Path(os.environ["SystemRoot"]) / "Microsoft.NET/Framework64/v4.0.30319/csc.exe"
        program = cfg/"Replay.exe"
        subprocess.run([str(compiler), "/nologo", "/optimize+", "/platform:x64", "/out:"+str(program),
                        str(src), str(HERE/"VehicleServiceHistory.cs")],check=True,
                       env={**os.environ,"TEMP":str(cfg),"TMP":str(cfg)})
        subprocess.run([str(program),str(cfg.resolve()),str(out.resolve())],check=True)
    costs, = base.rows(out/"costs.csv")
    costs.update(next(base.rows(out/"radio_costs.csv")))
    per_flow = list(base.rows(out/"flows.csv"))
    summary = dict(policy=arm, forced=forced, source_end_exclusive_ns=end, drain_end_ns=horizon,
                   source_sha256=meta["binary_sha256"], public_mcs_sha256=digest(trace), costs=costs,
                   messages=sum(f["generated"] for f in per_flow), timely=sum(f["timely"] for f in per_flow))
    if limit is None:
        assert summary["messages"] == meta["selected_rows"]
    assert costs["checked_press_bounds"] == costs["public_contests"]
    (out/"summary.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf-8")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace",type=Path,required=True,help="Cut-indexed 17-column uint8 public MCS, no header.")
    parser.add_argument("--arm",choices=("vehicle_first","history"),required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--force",help="Replace just one legal grant: cut_ns,order,gateway")
    parser.add_argument("--end-ns",type=int,help="Optional accounting/regression prefix")
    args=parser.parse_args()
    forced=tuple(map(int,args.force.split(","))) if args.force else None
    if forced and (len(forced)!=3 or args.arm!="vehicle_first"):
        parser.error("--force expects cut_ns,order,gateway with vehicle_first continuation")
    print(json.dumps(run(args.trace,args.arm,args.out,forced,args.end_ns)))
