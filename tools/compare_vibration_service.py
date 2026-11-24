"""Paired vibration waveform diagnostic using the archived mixed-uplink executor.

Run from the repository root: python -m tools.compare_vibration_service
"""
import csv
import json
import os
from pathlib import Path
import struct
import subprocess
import tempfile

from r20_6g_tsn.research import vehicle_service_history as radio
from tools import replay_infeed_overlap as base


END = 1_200_000_000_000
SECOND = 1_000_000_000
WIRE = struct.Struct("<qqI")
HERE = Path(__file__).resolve().parents[1]
OUT = HERE / "r20_6g_tsn/artifacts/vibration_service_v1"
RADIO = HERE / "tmp/vehicle_workcell_service_history_v1"


def change(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"Frozen executor hook changed: {old}")
    return source.replace(old, new)


def compile_executor(box):
    main = radio.instrument_source()
    for old, new in [
        ("new Queue<Msg>[17,2]", "new Queue<Msg>[17,3]"),
        ("for(int c=0;c<2;c++)queues", "for(int c=0;c<3;c++)queues"),
        ("queues[m.F.Gw,m.F.Periodic?1:0]", "queues[m.F.Gw,m.Code>=firstWaveFlow?2:(m.F.Periodic?1:0)]"),
        ("for(int cls=0;cls<2;cls++)", "for(int cls=0;cls<3;cls++)"),
        ("OpenRadio(config,box,lines[6]);", "OpenRadio(config,box,lines[6]); OpenWaves(config,lines[6]);"),
        ("CompareService(mask,anchor,cut,order,ref best);",
         "CompareService(mask,anchor,cut,order,ref best); ChooseWave(mask,cut,ref best);"),
        ("m.SentInPacket+=n;", "if(cls==2)g.PublicRecord.WaveIp+=n; m.SentInPacket+=n;"),
        ("CloseRadio(box);", "CloseRadio(box); WriteWaveStats(box);"),
    ]:
        main = change(main, old, new)
    extra = (radio.HERE/"VehicleServiceHistory.cs").read_text(encoding="utf-8")
    for old, new in [
        ("public int Gw, Cap, Used, PeriodicUseful", "public int WaveIp; public int Gw, Cap, Used, PeriodicUseful"),
        ("if(x.Gw<14) {", "if(addWaves && x.Gw<2 && x.Used>0) { confirmedWaveIp[x.Gw]+=x.WaveIp;reportCount++; }\n            if(x.Gw<14) {"),
        ("return capacities[mcsTrace[rowOffset+gw]];", "return (addWaves && gw<2 ? instrumentedCaps : capacities)[mcsTrace[rowOffset+gw]];"),
        ("burstCaps[gw]=capacities[mcs][106];", "burstCaps[gw]=RadioCaps(gw)[106];"),
    ]:
        extra = change(extra, old, new)
    (box/"Executor.cs").write_text(main, encoding="utf-8")
    (box/"Radio.cs").write_text(extra, encoding="utf-8")
    exe = box/"Replay.exe"
    csc = Path(os.environ["SystemRoot"])/"Microsoft.NET/Framework64/v4.0.30319/csc.exe"
    subprocess.run([str(csc), "/nologo", "/optimize+", "/platform:x64", "/out:"+str(exe),
                    str(box/"Executor.cs"), str(box/"Radio.cs"), str(radio.HERE/"VibrationService.cs")],
                   check=True, env={**os.environ, "TEMP": str(box), "TMP": str(box)})
    return exe


def prepare(box):
    meta, _, _ = base.certified_inputs(base.ROOT)
    flows = meta["flows"]
    ordinary = []
    with (base.ROOT/"inputs/source.bin").open("rb") as stream:
        while data := stream.read(WIRE.size):
            msg, born, flow = WIRE.unpack(data)
            if born >= END:
                break
            ordinary.append((born, msg, flow))
    waves = [(s*SECOND, 100_000_000+2*s+gw, len(flows)+gw)
             for s in range(END//SECOND) for gw in range(2)]
    for filename, records in [("original.bin", ordinary), ("mixed.bin", sorted(ordinary+waves))]:
        with (box/filename).open("wb") as f:
            for born, msg, flow in records:
                f.write(WIRE.pack(msg, born, flow))
    (box/"first_wave_flow").write_text(str(len(flows)), encoding="utf-8")
    for filename in ("windows", "calendar", "targets"):
        (box/filename).write_text("", encoding="utf-8")
    cap = base.prior.previous.width.net_capacity
    base.write_numbers(box/"tbs", ((mcs,0,*(max(0,cap(w,mcs)) for w in range(1,107))) for mcs in range(29)))
    return flows, len(ordinary), len(waves)


def execute(box, exe, flows, seed, arm):
    instrumented = arm!="vehicle_first"
    table = [(f["gateway"], f["size"], f["ip_B"], f["deadline_ns"], int(f["kind"] in base.PERIODIC)) for f in flows]
    if instrumented:
        table += [(gw,25000,25476,100_000_000,1) for gw in range(2)]
    base.write_numbers(box/"flows",table)
    (box/"radio").write_text(str(RADIO/f"{seed}.bin")+"\n17\n",encoding="utf-8")
    source = box/("mixed.bin" if instrumented else "original.bin")
    settings = [str(source),f"{END},{END+5*SECOND},0,0","1","0",
                ",".join(map(str,base.prior.previous.width.minimum_widths(28))),
                ",".join(map(str,radio.SHORT_LIMITS)),arm,""]
    (box/"settings").write_text("\n".join(settings)+"\n",encoding="utf-8")
    dest=box/f"{seed}_{arm}"
    dest.mkdir()
    subprocess.run([str(exe),str(box),str(dest)],check=True)
    cols=("id","flow","born_ns","end_ns","open_end_ns","deadline_ns")
    with (dest/"receipts.csv").open(encoding="utf-8-sig",newline="") as f:
        records=[tuple(int(row[k]) for k in cols) for row in csv.DictReader(f)]
    costs=next(base.rows(dest/"costs.csv"))
    costs.update(next(base.rows(dest/"radio_costs.csv")))
    counters=next(base.rows(dest/"wave_stats.csv"))
    if instrumented:
        assert counters["reported_wave_IP_0"]==counters["reported_wave_IP_1"]==(END//SECOND)*25476
    costs["extra_feedback_bytes"]=5*counters["positive_extra_reports"]
    return records, costs, counters


def summarize(records, costs, counters, flows):
    stats, late, gate_flips = {}, {}, 0
    old_outcomes={}
    wave_outcomes={}
    for msg, flow, born, end, opened, due in sorted(records,key=lambda r:(r[2],r[0])):
        monitor=flow>=len(flows)
        phase="startup" if born<SECOND//2 else ("first" if born<600*SECOND else "second")
        timely=end<due if monitor else end<=due
        gate_flips+=int(timely!=(opened<due if monitor else opened<=due))
        out=wave_outcomes if monitor else old_outcomes
        if msg in out:
            raise ValueError(f"Duplicate receipt {msg}")
        out[msg]=(flow,phase,timely)
        key=f"{flow}:{phase}"
        row=stats.setdefault(key,{"received":0,"timely":0,"max_delay_ns":0,"longest_miss_run":0,"streak":0})
        row["received"]+=1
        row["timely"]+=int(timely)
        row["max_delay_ns"]=max(row["max_delay_ns"],end-born)
        row["streak"]=0 if timely else row["streak"]+1
        row["longest_miss_run"]=max(row["longest_miss_run"],row["streak"])
        if not timely:
            late[str(msg)]={"flow":flow,"born_ns":born,"end_ns":end,"due_ns":due}
    for row in stats.values():
        del row["streak"]
    return ({"per_flow_and_period":stats,"late_ids":late,"gate_identity_flips":gate_flips,
             "costs":costs,"pair_rankings":counters},old_outcomes,wave_outcomes)


def paired(a,b):
    assert a.keys()==b.keys()
    changes={"gained":[],"lost":[]}
    for msg,(flow,phase,ok) in a.items():
        of,op,new=b[msg]
        assert (of,op)==(flow,phase)
        if new!=ok:
            changes["gained" if new else "lost"].append({"id":msg,"flow":flow,"period":phase})
    return changes


def verify_original_clock(seed, records):
    # The original long run archived selected production receipts and every miss.
    # Avoid the truncation boundary where trailing work can legitimately differ.
    endpoints={row[0]:(row[3],row[4]) for row in records}
    path=radio.ROOT/str(seed)/"vehicle_first"/"receipts.csv"
    checked=0
    for row in base.rows(path):
        if row["born_ns"]<END-SECOND:
            assert endpoints[row["id"]]==(row["end_ns"],row["open_end_ns"])
            checked+=1
    assert checked>0
    return checked


def main():
    # Large working files are temporary; retain per-flow counts and all changed/late IDs.
    profile=json.loads((OUT/"protocol.json").read_text(encoding="utf-8"))
    assert profile["budget"].startswith("Two 1200")
    with tempfile.TemporaryDirectory(dir=HERE/"tmp") as tmp:
        box=Path(tmp)
        exe=compile_executor(box)
        flows, nbase, nwaves=prepare(box)
        seeds={}
        manifest=json.loads((radio.ROOT/"radio/manifest.json").read_text(encoding="utf-8"))
        for seed in (1811,1812):
            digest=base.prior.incoming.frozen.sha256(RADIO/f"{seed}.bin")
            assert digest in json.dumps(manifest)
            runs,original,wave={},{},{}
            wave_ends={}
            for arm in ("vehicle_first","wave_link","wave_debt"):
                rows,cost,counts=execute(box,exe,flows,seed,arm)
                runs[arm],original[arm],wave[arm]=summarize(rows,cost,counts,flows)
                assert len(original[arm])==nbase and len(wave[arm])==(0 if arm=="vehicle_first" else nwaves)
                if arm=="vehicle_first":
                    runs[arm]["archived_endpoints_verified"]=verify_original_clock(seed,rows)
                else:
                    ends={msg:end-born for msg,flow,born,end,_,_ in rows if flow>=len(flows)}
                    wave_ends[arm]=ends
                    gap={}
                    for gw in range(2):
                        timely_ends=sorted(end for _,flow,born,end,_,due in rows
                                           if flow==len(flows)+gw and end<due)
                        gap[gw]=max(b-a for a,b in zip(timely_ends,timely_ends[1:]))
                    runs[arm]["maximum_gap_between_timely_receipts_ns"]=gap
            diffs={arm:paired(original["vehicle_first"],original[arm]) for arm in ("wave_link","wave_debt")}
            wave_changes=paired(wave["wave_link"],wave["wave_debt"])
            for group in wave_changes.values():
                for change in group:
                    change["delay_ns"]={k:ends[change["id"]] for k,ends in wave_ends.items()}
            seeds[seed]={"radio_sha256":digest,"arms":runs,"original_changes_vs_no_monitor":diffs,
                         "wave_debt_vs_link":wave_changes}
            print(seed,[(k,len(v["late_ids"])) for k,v in runs.items()],flush=True)
        result={"original_messages":nbase,"waveforms":nwaves,"original_flow_count":len(flows),
                "flow_types":[f["kind"] for f in flows]+["Vibration0","Vibration1"],"results":seeds}
        (OUT/"results.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()
