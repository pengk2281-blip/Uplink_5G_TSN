"""Audit the registered full-horizon resource test; no policy changes or tuning."""
import csv
import gzip
from collections import defaultdict
from pathlib import Path

import numpy as np

from tools import replay_vibration_joint_planner as run
from tools import audit_vibration_pending_feedback as shared

area=shared.area
delivery=shared.delivery
ROOT=run.ROOT
VIEWS=np.dtype([(k,t) for k,t in (
    ("cut","<i8"),("gw","<i4"),("estimate","<i4"),("floor","<i4"),("need","<i4"),
    ("wave","<i4"),("short","<i4"),("first_batch","<i4"),("public","<i8"),("sample","<i8"),
    ("wave_due","<i8"),("other_due","<i8"),("last_issue","<i8"),("full","<i4"))])
PLANS=np.dtype([("cut","<i8"),("mask","<i4"),("holds","<i4"),("expanded","<i4"),
                ("risk","<f8"),("remaining","<f8"),("area","<i4"),("count","<i4"),
                ("actions","<i4",(4,3))])
assert VIEWS.itemsize==80 and PLANS.itemsize==92


def save(name,rows,fields=None):
    with (ROOT/name).open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields or list(rows[0]));w.writeheader();w.writerows(rows)


def check_causality(folder):
    seen=0;searches=0;holds=0;two_now=0;two_future=0;partial_width=0;planned_idle_now=0
    with gzip.open(folder/"joint_views.bin.gz","rb") as f:
        while data:=f.read(VIEWS.itemsize*131072):
            v=np.frombuffer(data,dtype=VIEWS)
            assert ((v["public"]>=0)&(v["public"]<v["cut"])&(v["sample"]<=v["public"])).all()
            assert ((v["gw"]>=0)&(v["gw"]<17)&(v["estimate"]!=0)&(v["floor"]>=0)&(v["need"]>0)).all()
            assert ((v["first_batch"]>=0)&(v["first_batch"]<=1)&(v["last_issue"]<v["cut"])).all()
            seen+=len(v)
    records=0
    with gzip.open(folder/"joint_plans.bin.gz","rb") as f:
        while data:=f.read(PLANS.itemsize*131072):
            p=np.frombuffer(data,dtype=PLANS);a=p["actions"]
            active=a[:,:,0]>=0
            assert ((active.sum(axis=1)==p["count"])&(p["count"]<=4)).all()
            assert (12*(a[:,:,2]*active).sum(axis=1)==p["area"]).all()
            for j in range(4):
                used=active[:,j];gw=a[used,j,0];pos=a[used,j,1];width=a[used,j,2]
                assert ((gw<17)&(pos>=0)&(pos<2)&(width>0)&(width<=106)).all()
                assert ((p["mask"][used]&(1<<gw))!=0).all()
                if j<2:assert ((p["holds"][used]&(1<<gw))==0).all()
            for start in (0,2):
                both=active[:,start]&active[:,start+1]
                assert (a[both,start,1]<=a[both,start+1,1]).all()
                same_pos=both&(a[:,start,1]==a[:,start+1,1])
                assert (a[same_pos,start,0]!=a[same_pos,start+1,0]).all()
                assert (a[same_pos,start,2]+a[same_pos,start+1,2]<=106).all()
            searches+=int((p["expanded"]>0).sum());holds+=int((p["holds"]>0).sum())
            two_now+=int((active[:,:2].sum(axis=1)==2).sum())
            two_future+=int((active[:,2:].sum(axis=1)==2).sum())
            partial_width+=int((active&(a[:,:,2]<106)).sum())
            planned_idle_now+=int((~active[:,:2].any(axis=1)&active[:,2:].any(axis=1)).sum())
            records+=len(p)
    return dict(public_views_checked=seen,plans_checked=records,searches=searches,plans_holding_feedback=holds,
        plans_with_two_current=two_now,plans_with_two_future=two_future,planned_narrow_grants=partial_width,
        plans_waiting_whole_current_batch=planned_idle_now)


def timing(folder):
    histogram=run.prior.baseline.read_rows(folder/"joint_timing.csv")
    counts=run.prior.baseline.read_rows(folder/"joint_counts.csv")[0]
    n=sum(int(r["count"]) for r in histogram);assert n==int(counts["calls"])
    def percentile(fraction):
        at=0
        for row in histogram:
            at+=int(row["count"])
            if at>=fraction*n:return int(row["microseconds"])
    return dict(calls=n,searches=int(counts["searches"]),expanded=int(counts["expanded"]),
        p50_us=percentile(.5),p99_us=percentile(.99),p999_us=percentile(.999),
        mean_us=int(counts["elapsed_ticks"])*1e6/int(counts["frequency"])/n,
        max_ms=int(counts["max_ticks"])*1e3/int(counts["frequency"]),
        caveat="instrumented offline run including snapshot/planning/log writes, no matched baseline timing claim")


def main():
    registered=run.LOAD(ROOT/"registration.json")
    assert registered["protocol_sha256"]==run.HASH(run.PROTOCOL)
    inputs=run.LOAD(run.prior.cost.ROOT/"inputs.json")
    catalog,source,due,groups=delivery.source()
    assert list(map(len,groups))==inputs["flow_counts"]
    pairs=delivery.press_pairs(catalog,source,groups)
    nminutes=(inputs["source_end_exclusive_ns"]+area.MINUTE-1)//area.MINUTE
    model=run.prior.old.local.base.prior.previous.width
    caps=np.array([[[0]+[max(0,model.net_capacity(w,m)-fee) for w in range(1,107)] for m in range(29)] for fee in (0,5)])
    output=defaultdict(list);summary=dict(protocol_sha256=run.HASH(run.PROTOCOL),messages_per_arm=len(source),seeds={})
    for seed in run.prior.cost.SEEDS:
        reference=run.prior.ROOT/str(seed)/"continuous";candidate=ROOT/str(seed)
        for location in (reference,candidate):
            meta=run.LOAD(location/"manifest.json")
            assert meta["seed"]==seed and meta["inputs_sha256"]==registered["inputs_sha256"]
            assert all(run.HASH(location/k)==v for k,v in meta["artifacts"].items())
        meta=run.LOAD(candidate/"manifest.json")
        assert meta["registration_sha256"]==run.HASH(ROOT/"registration.json")
        assert meta["baseline_manifest_sha256"]==registered["reference_manifests"][str(seed)]
        assert meta["sources"]==registered["sources"]
        old=delivery.read_receipts(reference,source,due);new=delivery.read_receipts(candidate,source,due)
        outcomes=shared.compare_ends(seed,"joint",old,new,source,due,catalog,groups,pairs,output)
        resources={}
        for name,loc in (("reference",reference),("joint",candidate)):
            resources[name]=area.read_resources(seed,name,caps,inputs["source_end_exclusive_ns"],nminutes,output,location=loc)
        rows={(r["arm"],r["phase"]):r for r in output["resources"] if r["seed"]==seed}
        for phase in (*delivery.PHASES,"whole_including_drain","drain"):
            a,b=rows["reference",phase],rows["joint",phase]
            delta={k:b[k]-a[k] for k in (*area.FIELDS,*area.SIGNALS)}
            assert all(delta[k]==0 for k in ("CCE_available","PUSCH_PRB_symbols_available","srs_PRB_symbols","PUCCH_SR_PRB_symbols_reserved"))
            if phase=="whole_including_drain":assert delta["used_IP_B"]==0
            outcomes.setdefault(phase,{}).update(resource_delta=delta,
                saved_area=-delta[shared.COST],saved_pct=-100*delta[shared.COST]/a[shared.COST] if a[shared.COST] else 0,
                saved_available_pct=-100*delta[shared.COST]/a["PUSCH_PRB_symbols_available"] if a["PUSCH_PRB_symbols_available"] else 0)
        blocks=resources["reference"][:,:,0].sum(axis=1)-resources["joint"][:,:,0].sum(axis=1)
        complete=np.arange(1,inputs["source_end_exclusive_ns"]//area.MINUTE)
        for minute in complete:
            output["complete_minutes"].append(dict(seed=seed,minute=int(minute),area_saved=int(blocks[minute])))
        guards=all(outcomes[p]["displaced"]==outcomes[p]["pair_displaced"]==0 for p in ("normal","validation"))
        reduced=all(outcomes[p]["saved_area"]>0 for p in ("normal","validation","whole_including_drain"))
        meaningful=bool(blocks[complete].mean()>=1272)
        summary["seeds"][str(seed)]=dict(outcomes=outcomes,protections_met=guards,area_reduced=reduced,
            material_by_protocol=meaningful,mean_area_saved_per_minute=float(blocks[complete].mean()),
            complete_minutes=len(complete),minutes_more_cost=int((blocks[complete]<0).sum()),
            public_information_audit=check_causality(candidate),planning_timing=timing(candidate),
            wall_seconds=meta["elapsed_seconds"])
        print(f"{seed}: protected={guards}, reduced={reduced}, material={meaningful}, "
              f"area={outcomes['whole_including_drain']['saved_pct']:.4f}%",flush=True)
    schemas={"changed_messages":"seed arm phase flow gw receiver id born due reference_end arm_end outcome",
             "changed_pairs":"seed arm gw born first_id second_id first_due second_due ref_first ref_second arm_first arm_second outcome"}
    for name in ("resources","flows","press_pairs","changed_messages","changed_pairs","complete_minutes"):
        save(name+".csv",output[name],schemas[name].split() if name in schemas else None)
    summary["resource_screen_pass"]=all(s["protections_met"] and s["area_reduced"] and s["material_by_protocol"] for s in summary["seeds"].values())
    summary["audit_script_sha256"]=run.HASH(Path(__file__))
    run.JSON(ROOT/"summary.json",summary)


if __name__=="__main__":main()
