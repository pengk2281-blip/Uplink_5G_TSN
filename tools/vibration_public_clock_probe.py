"""Estimate press-state cadence from the reference scheduler's paid, public feedback."""
import bisect
import csv
import json
import math
import os
from collections import Counter
from pathlib import Path
from statistics import median
import subprocess
import tempfile

from tools import compare_vibration_global as replay
from tools import compare_vibration_service as local


MS = 1_000_000
S = local.SECOND
OUT = local.OUT.parent / "vibration_late_review_v1"


def compile_observer(box):
    replay.compile_global(box)
    radio = box / "Radio.cs"
    source = radio.read_text(encoding="utf-8")
    for old, new in [
        ("StreamWriter choices, contested;", "StreamWriter choices, contested, readback;"),
        ('choices=new StreamWriter', 'readback=new StreamWriter(Path.Combine(output,"observed.csv")); choices=new StreamWriter'),
        ("if(x.Gw<14) {", """if(x.Gw<2 && x.Used>0)
                readback.WriteLine(String.Join(",",new long[]{cut,x.Gw,x.Start,x.Public,x.Used-x.WaveIp,x.Bin}));
            if(x.Gw<14) {"""),
        ("void CloseRadio(string outdir) {", "void CloseRadio(string outdir) { readback.Close();"),
    ]:
        source = local.change(source, old, new)
    radio.write_text(source, encoding="utf-8")
    compiler = Path(os.environ["SystemRoot"]) / "Microsoft.NET/Framework64/v4.0.30319/csc.exe"
    exe = box / "PublicClock.exe"
    subprocess.run([str(compiler), "/nologo", "/optimize+", "/platform:x64", "/out:"+str(exe),
                    str(box/"Executor.cs"), str(radio), str(local.radio.HERE/"VibrationService.cs"),
                    str(local.radio.HERE/"VibrationGlobal.cs")], check=True,
                   env={**os.environ, "TEMP":str(box), "TMP":str(box)})
    return exe


def observe_pairs(path):
    episodes = [[], []]
    last_epoch, cleared, counts = [-1, -1], [False, False], [0, 0]
    with path.open(encoding="utf-8-sig", newline="") as f:
        for cut, gw, start, public, ordinary, buffer_bin in (map(int, r) for r in csv.reader(f)):
            assert start < public < cut and ordinary >= 0
            epoch = start // (60*S)
            if epoch != last_epoch[gw]:
                last_epoch[gw], cleared[gw], counts[gw] = epoch, False, 0
            if cleared[gw]:
                counts[gw] += ordinary
                while counts[gw] >= 2056:
                    episodes[gw].append(cut)
                    counts[gw] -= 2056
            if buffer_bin == 0:
                cleared[gw] = True
    return episodes


def fit_clock(ticks):
    # Infer the period from successive pairs of intervals, then unwrap both
    # phases across multiple minutes. The offsets include the radio reporting delay.
    origin = ticks[0]
    period0 = median(c-a for a,b,c in zip(ticks,ticks[1:],ticks[2:])
                     if a//(60*S) == c//(60*S))
    groups = [[], []]
    for tick in ticks:
        cycle = round((tick-origin)/period0)
        offset = tick-origin-cycle*period0
        groups[int(abs(offset)>period0/6)].append((cycle, tick))
    assert min(map(len, groups)) >= 8
    covariance = variance = 0
    for group in groups:
        mean_x = sum(k for k,t in group)/len(group)
        mean_y = sum(t for k,t in group)/len(group)
        covariance += sum((k-mean_x)*(t-mean_y) for k,t in group)
        variance += sum((k-mean_x)**2 for k,t in group)
    period = covariance / variance
    offsets = [median(t-k*period for k,t in group) for group in groups]
    return period, offsets


def next_tick(period, offsets, cut):
    return min(phase+(math.floor((cut-phase)/period)+1)*period for phase in offsets)


def run():
    archived = json.loads((replay.OUT/"results.json").read_text(encoding="utf-8"))
    with (OUT.parent/"vibration_pair_feasibility_v1"/"collision_ledger.csv").open(encoding="utf-8",newline="") as f:
        eligible = {(int(r["seed"]),int(r["collision_s"])):bool(r["lost_ids"]) for r in csv.DictReader(f)
                    if int(r["monitor_grants_at_least"])==28 and int(r["collision_s"])>=600}
    results = {}
    outcomes = {key:Counter() for key in ("frozen_forecast_ms","recent_forecast_ms")}
    demand = {key:Counter() for key in outcomes}
    with tempfile.TemporaryDirectory(dir=local.HERE/"tmp") as temp:
        box = Path(temp)
        flows, _, _ = local.prepare(box)
        exe = compile_observer(box)
        for seed in (1811, 1812):
            rec, cost, ctr = local.execute(box, exe, flows, seed, "global_feedback")
            original = archived["results"][str(seed)]["arms"]["global_feedback"]
            observed = local.summarize(rec, cost, ctr, flows)[0]
            for key in ("per_flow_and_period","late_ids","gate_identity_flips","costs"):
                assert original[key] == observed[key], key
            ticks = observe_pairs(box/f"{seed}_global_feedback"/"observed.csv")
            gateways = {}
            for gw in (0,1):
                state_flows = [i for i,f in enumerate(flows)
                               if f["gateway"] == gw and f["kind"] == "PressState"]
                assert len(state_flows)==2 and all(flows[i]["ip_B"]==1028 for i in state_flows)
                # Paired receiver streams differ by at most 10 ns in the source.
                births = sorted(row[2] for row in rec if row[1]==state_flows[0])
                sibling = sorted(row[2] for row in rec if row[1]==state_flows[1])
                assert len(births)==len(sibling) and max(abs(a-b) for a,b in zip(births,sibling))<=10
                train = [t for t in ticks[gw] if t < 600*S]
                period, phases = fit_clock(train)
                checks = []
                for sec in range(600,1200,60):
                    release = sec*S
                    cut = release + 20*MS
                    truth = births[bisect.bisect_right(births, cut)]
                    idx = bisect.bisect_right(ticks[gw],cut)
                    a,b,c = ticks[gw][idx-3:idx]
                    assert c <= cut
                    # Last two production intervals can be reused only across one clear epoch.
                    rolling = c+b-a if a//(60*S) == c//(60*S) and c+b-a>cut else None
                    checks.append({"second":sec,"next_birth_ms":(truth-release)/MS,
                                   "last_three_public_ms":[(x-release)/MS for x in (a,b,c)],
                                   "frozen_forecast_ms":round((next_tick(period,phases,cut)-release)/MS,4),
                                   "recent_forecast_ms":None if rolling is None else (rolling-release)/MS})
                gateways[gw] = {"fit_public_pairs":len(train),"frozen_period_ms":round(period/MS,6),
                                "validation":checks}
            results[seed] = gateways
            for idx, second in enumerate(range(600,1200,60)):
                presses = [gateways[gw]["validation"][idx] for gw in (0,1)]
                for kind in outcomes:
                    for row in presses:
                        in_window = 100 <= row["next_birth_ms"] < 500
                        prediction = row[kind]
                        if prediction is None:
                            demand[kind]["missing"] += 1
                        else:
                            predicted = 100 <= prediction < 500
                            demand[kind][f"forecast_{int(predicted)}_observed_{int(in_window)}"] += 1
                    if (seed,second) in eligible:
                        assert all(row[kind] is not None for row in presses)
                        alarm = any(100 <= row[kind] < 500 for row in presses)
                        lost = eligible[seed,second]
                        outcomes[kind][f"alarm_{int(alarm)}_loss_{int(lost)}"] += 1
    assert len(eligible)==17 and sum(eligible.values())==3
    report = {"by_seed": results, "predicted_arrivals_by_press_and_radio":demand,
              "warnings_vs_actual_losses_eligible_second_half":outcomes,
              "scope":"A chronological diagnostic on one shared production source. Each radio uses only its own public feedback. The clock predicts feedback times, scored against births without subtracting a fitted delivery delay."}
    (OUT/"public_clock.json").write_text(json.dumps(report, indent=2)+"\n",encoding="utf-8")


if __name__ == "__main__":
    run()
