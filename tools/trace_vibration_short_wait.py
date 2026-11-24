"""Read-only instrumentation of the frozen waveform forks and their late short-status pairs."""
import csv
import json
import os
import subprocess
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

from tools import compare_vibration_global as global_replay
from tools import compare_vibration_service as local
from tools.audit_wave_pair_forks import audit_fork, prepare_reference
from tools.compare_wave_pair_forks import OUT as ARCHIVE, load
from tools.vibration_pair_executor import compile_fork, run_fork


OUT = ARCHIVE.parent / "vibration_late_review_v1"
MS = 1_000_000
KINDS = {
    "feedback": "cut_ns is_bsr sample_ns published_ns bin serial resulting_estimate last_empty_sample_ns",
    "batch": "cut_ns estimate since_ns last_issue_ns last_empty_sample_ns sr_sample_ns sr_public_ns bsr_sample_ns bsr_public_ns upper_ip in_flight_capacity_ip",
    "grant": "cut_ns order pos gateway start_ns width target_ip capacity_ip menu_mask published_ns focus_estimate focus_wait_rank oldest after_progress after_service choice_wait_origin_ns focus_wait_origin_ns choice_estimate",
    "service": "cut_ns order start_ns gateway id flow queue_class ip_bytes",
    "receipt": "id flow gateway born_ns due_ns first_cut_ns final_cut_ns radio_start_ns radio_end_ns port_ready_ns end_ns open_end_ns",
}


def compile_observer(box):
    compile_fork(box)
    path = box / "Executor.cs"
    source = path.read_text(encoding="utf-8")
    hooks = {
        "OpenPair(config,box);": "OpenPair(config,box); OpenShortTrace();",
        "ClosePair();": "ClosePair(); shortLog.Close();",
        "states[n.Gw].Observe(n,limits);": "states[n.Gw].Observe(n,limits); ShortPublic(n,cut);",
        "BeforePairPlan(cut);": "ShortBatch(cut); BeforePairPlan(cut);",
        "if(progress)best=ProgressChoice": "oldestUnderClock=best; if(progress)best=ProgressChoice",
        "CompareService(mask,anchor,cut,order,ref best);": "afterProgress=best; CompareService(mask,anchor,cut,order,ref best); afterService=best;",
        "state.Issue(start,link[n],best<14);": "ShortGrant(g,anchor,cut,start,link[n]); state.Issue(start,link[n],best<14);",
        "m.SentInPacket+=n;": "ShortFragment(g,m,cls,n,cut,start); m.SentInPacket+=n;",
        "++finishCount;": "ShortReceipt(m); ++finishCount;",
    }
    for before, after in hooks.items():
        source = local.change(source, before, after)
    path.write_text(source, encoding="utf-8")
    exe = box / "ShortTrace.exe"
    csc = Path(os.environ["SystemRoot"]) / "Microsoft.NET/Framework64/v4.0.30319/csc.exe"
    subprocess.run([str(csc), "/nologo", "/optimize+", "/platform:x64", "/out:" + str(exe), str(path),
                    str(box/"Radio.cs"), str(box/"Global.cs"), str(local.radio.HERE/"VibrationService.cs"),
                    str(local.radio.HERE/"VibrationPairFork.cs"), str(local.HERE/"tools/VibrationShortWaitTrace.cs")],
                   check=True, env={**os.environ, "TEMP": str(box), "TMP": str(box)})
    return exe


def find_pairs(box, flows):
    """All monitored-press short messages arriving during the first 500 ms after each collision."""
    groups = defaultdict(list)
    with (box/"original.bin").open("rb") as f:
        for rec in iter(lambda: f.read(local.WIRE.size), b""):
            msg, born, flow = local.WIRE.unpack(rec)
            release = born // (60*local.SECOND) * (60*local.SECOND)
            item = flows[flow]
            if release and born-release < 500*MS and item["kind"]=="PressState" and item["gateway"]<2:
                groups[release].append((born, item["gateway"], msg))
    watches = []
    for release, items in sorted(groups.items()):
        (born, gw, first), (same_born, same_gw, last) = sorted(items)
        assert 0 <= same_born-born <= 1 and same_gw==gw
        watches.append((release,born,gw,first,last))
    assert [r//local.SECOND for r,*_ in watches] == [420,660,960,1020]
    local.base.write_numbers(box/"watches.csv",watches)
    return watches


def read_trace(box, watches, flows):
    times = {r: (b,g) for r,b,g,_,_ in watches}
    events = {r: defaultdict(list) for r in times}
    with (box/"wait_trace.csv").open(encoding="utf-8-sig", newline="") as f:
        for release, kind, *raw in csv.reader(f):
            cells = dict(zip(KINDS[kind].split(),map(int,raw),strict=True))
            events[int(release)][kind].append(cells)
    result = {}
    for release, rows in events.items():
        born, gw = times[release]
        # Fragments are internal pieces of a single transmitted IP datagram. Fold them
        # back into the message-level payload for each physical grant.
        transmissions = defaultdict(Counter)
        for s in rows.pop("service"):
            flows_here = transmissions[s["cut_ns"],s["order"]]
            flows_here[s["id"],s["flow"],s["queue_class"]] += s["ip_bytes"]
        for g in rows["grant"]:
            if g["cut_ns"] >= born-40*MS:
                served = transmissions.pop((g["cut_ns"],g["order"]),{})
                g["payload"] = [dict(id=mid,kind=flows[code]["kind"] if code<len(flows) else "Vibration",
                                     queue_class=cls,ip_bytes=n)
                                for (mid,code,cls),n in served.items()]
                assert sum(p["ip_bytes"] for p in g["payload"]) <= g["capacity_ip"]
            assert g["menu_mask"] & (1<<g["gateway"]) and g["published_ns"] < g["cut_ns"]
        assert not transmissions
        first, second = sorted(rows["receipt"],key=lambda r:r["id"])
        for r in (first,second):
            assert 0 <= r["born_ns"]-born <= 1 and r["gateway"]==gw
            parts = [p["ip_bytes"] for g in rows["grant"] for p in g.get("payload",[]) if p["id"]==r["id"]]
            assert sum(parts)==1028
        result[release//local.SECOND] = rows
    return result


def main():
    old_globals = json.loads((global_replay.OUT/"results.json").read_text(encoding="utf-8"))
    output = {"units":"absolute ns, IP bytes, width in PRB; wait rank 1 means oldest public candidate; 0 means ineligible",
              "focus":"Every PressState pair (released within 1 ns) on monitored gateways in the first 500ms after a normal collision. 1811/960 was a 31-grant condition, excluded from protected comparison.",
              "by_seed":{}}
    with tempfile.TemporaryDirectory(dir=local.HERE/"tmp") as tmp:
        box = Path(tmp)
        exe = compile_observer(box)
        flows, original, waves = local.prepare(box)
        watches = find_pairs(box,flows)
        for seed in (1811,1812):
            records, costs, counters, trace = run_fork(box,exe,flows,seed,0,"reference")
            assert len(records)==original+waves
            archived = old_globals["results"][str(seed)]["arms"]["global_feedback"]
            rolled = local.summarize(records,costs,counters,flows)[0]
            for key in ("late_ids","costs","per_flow_and_period","gate_identity_flips"):
                assert rolled[key]==archived[key],key
            assert trace==load(ARCHIVE/str(seed)/"reference.json.gz")
            ref = prepare_reference((records,costs,counters),flows)
            times = read_trace(box,watches,flows)
            per_seed = output["by_seed"][seed] = {}
            for release, born, gateway, first, last in watches:
                second = release//local.SECOND
                if seed==1811 and second==960:
                    continue
                path = ARCHIVE/str(seed)/f"{second}_protected.json.gz"
                expected = load(path)
                records, cost, stats, t = run_fork(box,exe,flows,seed,second,"protected")
                check = audit_fork(ref,(records,cost,stats),second)
                check["prefix"].update(grant_prefix_sha256=t["prefix"][0]["prefix_sha256"],
                                       grant_prefix_matches_reference=True)
                assert check["prefix"]["grant_prefix_sha256"]==next(x["prefix_sha256"] for x in trace["prefix"] if x["release_ns"]==release)
                assert json.loads(json.dumps(check)) == expected["audit"]
                assert t["choices"]==expected["choices"] and t["public"]==expected["public"]
                per_seed[second] = {"gateway":gateway,"ids":[first,last],"born_ns":born,
                                    "reference":times[second],"protected":read_trace(box,watches,flows)[second],
                                    "reproduced_prefix":check["prefix"],"full_segment_cost_delta":check["cost_delta"],
                                    "full_segment_gained":[r["id"] for r in check["gained"]],
                                    "full_segment_lost":[r["id"] for r in check["lost"]]}
                print(f"verified {seed}/{second}",flush=True)
    OUT.mkdir(exist_ok=True)
    target = OUT/"waits.json"
    partial = target.with_suffix(".part")
    partial.write_text(json.dumps(output,separators=(",",":"))+"\n",encoding="utf-8")
    partial.replace(target)


if __name__=="__main__":
    main()
