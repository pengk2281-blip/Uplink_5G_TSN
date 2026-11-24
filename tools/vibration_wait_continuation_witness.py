"""One predeclared local continuation after a positive BSR; no other action is forced."""
import hashlib
import json
import os
import subprocess
import tempfile
from collections import defaultdict
from pathlib import Path

from tools import trace_vibration_short_wait as observer
from tools.audit_wave_pair_forks import audit_fork, prepare_reference
from tools.compare_wave_pair_forks import OUT as ARCHIVE, load
from tools.vibration_pair_executor import run_fork


local, OUT = observer.local, observer.OUT


def compile_witness(box):
    observer.compile_observer(box)
    path = box/"Executor.cs"
    source = path.read_text(encoding="utf-8")
    source = local.change(source, "OpenShortTrace();", """OpenShortTrace();
        string witnessDir=AppDomain.CurrentDomain.BaseDirectory;
        long[] witness=Array.ConvertAll(File.ReadAllText(Path.Combine(witnessDir,"witness.cfg")).Trim().Split(','),long.Parse);
        if(witness[1]==1){forcedCut=witness[0];forcedOrder=0;forcedGateway=witness[2];}""")
    source = local.change(source,"BeforePairPlan(cut);", """BeforePairPlan(cut);
                if(cut==witness[0]){
                    var s=states[(int)witness[2]];
                    Require(s.Estimate()>0 && s.BSRSample==witness[3] && s.BSRPublished==witness[4] &&
                            s.BSRPublished<cut && s.BSRPublished>=cut-Period,"invalid first positive BSR batch");
                    pairWriter.Flush();
                    using(var sha=System.Security.Cryptography.SHA256.Create()){
                        string digest=BitConverter.ToString(sha.ComputeHash(pairStream.ToArray())).Replace("-","").ToLowerInvariant();
                        File.WriteAllText(Path.Combine(witnessDir,"decision_prefix.txt"),digest);
                    }
                }""")
    path.write_text(source, encoding="utf-8")
    exe = box/"Witness.exe"
    csc = Path(os.environ["SystemRoot"])/"Microsoft.NET/Framework64/v4.0.30319/csc.exe"
    subprocess.run([str(csc), "/nologo", "/optimize+", "/platform:x64", "/out:"+str(exe), str(path),
                    str(box/"Radio.cs"),str(box/"Global.cs"),str(local.radio.HERE/"VibrationService.cs"),
                    str(local.radio.HERE/"VibrationPairFork.cs"),str(local.HERE/"tools/VibrationShortWaitTrace.cs")],
                   check=True, env={**os.environ, "TEMP":str(box), "TMP":str(box)})
    return exe


def target_decision(case):
    gw, path = case["gateway"], case["protected"]
    # The named local event window selects the first bare-SR small grant. Its actual
    # payload is never consulted to pick the ensuing cut or to test eligibility.
    first = next(g for g in path["grant"]
                 if g["gateway"]==gw and g["cut_ns"]>=case["born_ns"] and
                 g["target_ip"]==1028 and g["choice_estimate"]==-1)
    report = next(n for n in path["feedback"] if n["is_bsr"] and n["sample_ns"]==first["start_ns"])
    assert report["bin"]>0 and report["resulting_estimate"]>0
    cut = report["cut_ns"]
    slots = [g for g in path["grant"] if g["cut_ns"]==cut]
    assert cut-5*observer.MS <= report["published_ns"] < cut and 1 <= len(slots) <= 2
    assert slots[0]["order"]==0 and slots[0]["menu_mask"]&(1<<gw)
    return first,report,slots,all(g["gateway"]!=gw for g in slots)


def configure(box,cut=-1,active=False,gw=0,sample=-1,published=-1):
    (box/"witness.cfg").write_text(f"{cut},{int(active)},{gw},{sample},{published}",encoding="utf-8")
    (box/"decision_prefix.txt").unlink(missing_ok=True)


def totals(rows,flows):
    counts = defaultdict(lambda: [0,0,0,0])
    for msg, flow, born, end, opened, due in rows:
        wave = flow>=len(flows)
        name = f"{flow}:{'Vibration' if wave else flows[flow]['kind']}"
        period = "normal" if born>=local.SECOND//2 else "startup"
        x = counts[period+"/"+name]
        x[0] += 1
        ontime, open_ontime = (end<due,opened<due) if wave else (end<=due,opened<=due)
        x[1] += ontime
        x[2] += open_ontime
        x[3] += ontime!=open_ontime
    return counts


def due_changes(a,b,second):
    v = audit_fork(a,b[:3],second)
    return {k:v[k] for k in ("gained","lost","cost_delta","target_waves","totals_by_period","gated_arrival_times")}


def touched_receipts(before, after, original, prior, final):
    ids={p["id"] for g in before+after for p in g["payload"]}
    final_rows={r[0]:r for r in final[0] if r[0] in ids}
    rows=[]
    for msg in sorted(ids):
        initial, baseline, result=original.rows[msg],prior.rows[msg],final_rows[msg]
        assert (initial[1:3],initial[5])==(baseline[1:3],baseline[5])==(result[1:3],result[5])
        rows.append(dict(id=msg,flow=initial[1],born_ns=initial[2],due_ns=initial[5],
                         original_end_ns=initial[3],protected_end_ns=baseline[3],continued_end_ns=result[3]))
    return rows


def main():
    evidence=json.loads((OUT/"waits.json").read_text(encoding="utf-8"))["by_seed"]
    output={"local_witness_only":True,
            "scope":"The seven named post-wave arrivals select the initial windows retrospectively. Within each window there is at most one forced grant. No payload contents, deadline, future link or second search enter the decision.",
            "flow_count_columns":["generated","gated_timely","open_timely","gated_vs_open_identity_flips"],
            "method_sha256":hashlib.sha256((OUT/"METHOD.md").read_bytes()).hexdigest(),
            "by_seed":{}}
    with tempfile.TemporaryDirectory(dir=local.HERE/"tmp") as raw:
        box=Path(raw)
        exe=compile_witness(box)
        flows,_,_=local.prepare(box)
        watches=observer.find_pairs(box,flows)
        for seed,cases in evidence.items():
            by_time = output["by_seed"][seed] = {}
            configure(box)
            base = run_fork(box,exe,flows,int(seed),0,"reference")
            original = prepare_reference(base[:3],flows)
            assert base[3]==load(ARCHIVE/seed/"reference.json.gz")
            for name,c in cases.items():
                second=int(name)
                gw=c["gateway"]
                first,report,slots,active=target_decision(c)
                cut, sample, pub=(report[k] for k in ("cut_ns","sample_ns","published_ns"))
                configure(box,cut,False,gw,sample,pub)
                protected=run_fork(box,exe,flows,int(seed),second,"protected")
                before_digest=(box/"decision_prefix.txt").read_text()
                old_windows=observer.read_trace(box,watches,flows)[second]
                assert old_windows==c["protected"]
                prior=prepare_reference(protected[:3],flows)
                archive=load(ARCHIVE/seed/f"{second}_protected.json.gz")["audit"]
                before_effects=due_changes(original,protected,second)
                assert all(json.loads(json.dumps(v))==archive[k] for k,v in before_effects.items())
                if active:
                    configure(box,cut,True,gw,sample,pub)
                    final=run_fork(box,exe,flows,int(seed),second,"protected")
                    after_digest=(box/"decision_prefix.txt").read_text()
                    windows=observer.read_trace(box,watches,flows)[second]
                else:
                    final,after_digest,windows=protected,before_digest,old_windows
                assert before_digest==after_digest and final[3]==protected[3]
                grants=[g for g in windows["grant"] if g["cut_ns"]==cut]
                assert (grants[0]["gateway"]==gw) if active else grants==slots
                assert any(g["gateway"]==gw for g in grants)
                prefix=0
                changed_receipts=[]
                for msg,flow,born,end,opened,due in final[0]:
                    old=prior.rows[msg]
                    if min(end,old[3])<=cut:
                        assert old[3]==end
                        prefix+=1
                    if min(opened,old[4])<=cut:
                        assert old[4]==opened
                    if old[3]!=end or old[4]!=opened:
                        changed_receipts.append(dict(id=msg,flow=flow,born_ns=born,due_ns=due,
                            protected_end_ns=old[3],continued_end_ns=end,
                            protected_open_end_ns=old[4],continued_open_end_ns=opened))
                by_time[second]={
                    "forced":active,"gateway":gw,"first_small_grant":first,"positive_bsr":report,
                    "cut_ns":cut,"scope_prefix_sha256":before_digest,"matched_pre_cut_endpoint_receipts":prefix,
                    "unchanged_collision_prefix_sha256":protected[3]["prefix"][0]["prefix_sha256"],
                    "original_grants_at_cut":slots,"continuation_grants_at_cut":grants,
                    "touched_payload_receipts":touched_receipts(slots,grants,original,prior,final),
                    "all_changed_receipt_times_after_continuation":changed_receipts,
                    "local_status_receipts":{n:c[n]["receipt"] for n in ("reference","protected")}
                    | {"continuation":windows["receipt"]},
                    "original_to_protected":before_effects,"protected_to_continuation":due_changes(prior,final,second),
                    "original_to_continuation":due_changes(original,final,second),
                    "segment_costs":{"reference":base[1],"protected":protected[1],"continuation":final[1]},
                    "counts_by_flow":{"reference":totals(base[0],flows),"protected":totals(protected[0],flows),
                                      "continuation":totals(final[0],flows)},
                }
                print(seed,second,active,[(k,[r["id"] for r in by_time[second]["protected_to_continuation"][k]])
                                          for k in ("gained","lost")],flush=True)
    target=OUT/"continuation.json"
    tmp=target.with_suffix(".part")
    tmp.write_text(json.dumps(output,separators=(",",":"))+"\n",encoding="utf-8")
    tmp.replace(target)


if __name__=="__main__":
    main()
