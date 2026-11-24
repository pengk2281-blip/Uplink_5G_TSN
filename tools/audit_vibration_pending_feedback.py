"""Check individual deliveries, issued resources, waiting evidence and identical fork prefixes."""
import csv
import gzip
import hashlib
from collections import Counter, defaultdict

import numpy as np

from tools import audit_vibration_calendar_fit as area
from tools import audit_vibration_service_interval as delivery
from tools import replay_vibration_pending_feedback as run
from tools.verify_vibration_grant_area import WIRE


ROOT = run.ROOT
COST = "PUSCH_PRB_symbols_granted"
STAGES = delivery.PHASES


def save_rows(name, rows, fields=None):
    with (ROOT/name).open("w", newline="", encoding="utf-8-sig") as f:
        out = csv.DictWriter(f, fieldnames=fields or list(rows[0]))
        out.writeheader()
        out.writerows(rows)


def compare_ends(seed, arm, reference, ends, source, due, catalog, groups, pairs, output):
    flags = [(x<=due) & ((source["flow"]<48)|(x<due)) for x in (reference,ends)]
    gain, loss = ~flags[0] & flags[1], flags[0] & ~flags[1]
    all_phases = delivery.phase_code(source["born"])
    for index in np.flatnonzero(gain | loss):
        flow = int(source["flow"][index])
        output["changed_messages"].append(dict(seed=seed,arm=arm,phase=STAGES[all_phases[index]],flow=flow,
            gw=catalog[flow]["gateway"],receiver=catalog[flow]["dst"],id=int(source["id"][index]),
            born=int(source["born"][index]), due=int(due[index]), reference_end=int(reference[index]),
            arm_end=int(ends[index]), outcome="rescued" if gain[index] else "displaced"))
    counts = {p:Counter() for p in STAGES}
    for flow,group in enumerate(groups):
        for phase in STAGES:
            idx = group[delivery.subset(all_phases[group],phase)]
            delta = (ends[idx]-source["born"][idx])
            moved = ends[idx]-reference[idx]
            row = dict(seed=seed,arm=arm,phase=phase,flow=flow,gw=catalog[flow]["gateway"],kind=catalog[flow]["kind"],
                generated=len(idx), ref_timely=int(flags[0][idx].sum()), timely=int(flags[1][idx].sum()),
                rescued=int(gain[idx].sum()),displaced=int(loss[idx].sum()), max_delay_ns=int(delta.max()) if len(idx) else 0,
                received_later=int((moved>0).sum()), received_earlier=int((moved<0).sum()),
                largest_increase_ns=max(0,int(moved.max())) if len(idx) else 0)
            assert row["timely"]-row["ref_timely"] == row["rescued"]-row["displaced"]
            output["flows"].append(row)
            counts[phase].update({k:row[k] for k in ("generated","timely","rescued","displaced")})
    for gw,i,j,born in pairs:
        left,right = (f[i] & f[j] for f in flags)
        finish_change=np.maximum(ends[i],ends[j])-np.maximum(reference[i],reference[j])
        for phase in STAGES:
            idx = delivery.subset(delivery.phase_code(born),phase)
            a,b = left[idx],right[idx]
            row=dict(seed=seed,arm=arm,phase=phase,gw=gw,pairs=len(a),ref_both=int(a.sum()),both=int(b.sum()),
                     pair_rescued=int((~a & b).sum()),pair_displaced=int((a & ~b).sum()),
                     both_received_later=int((finish_change[idx]>0).sum()),both_received_earlier=int((finish_change[idx]<0).sum()))
            output["press_pairs"].append(row)
            counts[phase].update({k:row[k] for k in ("pairs","ref_both","both","pair_rescued","pair_displaced")})
        for n in np.flatnonzero(left!=right):
            output["changed_pairs"].append(dict(seed=seed,arm=arm,gw=gw,born=int(born[n]),
                first_id=int(source["id"][i[n]]),second_id=int(source["id"][j[n]]),
                first_due=int(due[i[n]]),second_due=int(due[j[n]]),
                ref_first=int(reference[i[n]]),ref_second=int(reference[j[n]]),
                arm_first=int(ends[i[n]]),arm_second=int(ends[j[n]]),outcome="rescued" if right[n] else "displaced"))
    return {phase:dict(totals) for phase,totals in counts.items()}


def issued_prefix(folder, cut, order):
    prefix = hashlib.sha256()
    count = 0
    batch_grants = []
    b = cut//run.PERIOD
    with gzip.open(folder/"widths.bin.gz","rb") as f:
        while block := f.read(262144*WIRE.itemsize):
            rows=np.frombuffer(block,dtype=WIRE)
            earlier=(rows["batch"]<b)|((rows["batch"]==b)&(rows["order"]<order))
            prefix.update(rows[earlier].tobytes())
            count+=int(earlier.sum())
            for g in rows[rows["batch"]==b]:
                batch_grants.append({k:int(g[k]) for k in ("order","gateway","pos","width","used","cap")})
            if rows["batch"][-1]>b:
                break
    return prefix.hexdigest(), count, batch_grants


def fork_check(seed,arm,case,original,alternative):
    name,cut,order,gw=case
    before,n0,g0=issued_prefix(original,cut,order)
    after,n1,g1=issued_prefix(alternative,cut,order)
    assert before==after and n0==n1
    def selected(grants):
        return next((g for g in grants if g["order"]==order),None)
    a,b=selected(g0),selected(g1)
    if name=="send":
        assert all(g["gateway"]!=gw for g in g0) and b and b["gateway"]==gw
    elif name=="wait":
        assert a and a["gateway"]==gw and all(g["gateway"]!=gw for g in g1)
    else:
        assert a and b and a["gateway"]==b["gateway"]==gw
        assert (a["width"]<b["width"] if name=="old_narrow" else a["width"]>b["width"])
    return dict(seed=seed,arm=arm,cut=cut,order=order,gw=gw,same_prior_grants=n0,prefix_sha256=before,
                reference_batch=g0,intervention_batch=g1)


def observations(seed, folder):
    eligible=Counter()
    outcome=Counter()
    width_direction=Counter()
    direct=Counter()
    waits={}
    first=None
    for r in run.rows(folder/"wait_choices.csv.gz"):
        cut,order,gw,prior,pub,bsr,lower=(int(r[k]) for k in ("cut","order","gw","prior_start","prior_public","bsr_public","lower_B"))
        assert prior<cut<=pub<cut+run.PERIOD and bsr<cut and lower>0
        assert int(r["mask"])&(1<<gw) and int(r["lower_width"])<=int(r["target_width"])
        wait=int(r["waited"])
        assert bool(wait)==(r["reason"]=="room")
        phase=STAGES[int(delivery.phase_code(cut))]
        eligible[phase,r["reason"]]+=1
        if wait:
            assert (cut,gw) not in waits
            waits[cut,gw]=order
            if first is None:
                first=["wait",cut,order,gw]
    keys=set()
    for r in run.rows(folder/"next_balances.csv.gz"):
        origin,gw,cut=(int(r[k]) for k in ("origin","gw","cut"))
        assert cut-origin==run.PERIOD and (origin,gw) in waits and (origin,gw) not in keys
        keys.add((origin,gw))
        phase=STAGES[int(delivery.phase_code(origin))]
        outcome[phase,r["outcome"]]+=1
        if r["outcome"]=="matched":
            assert int(r["old_bsr"])<origin<=int(r["new_bsr"])<cut
            old,new=int(r["old_width"]),int(r["new_width"])
            assert int(r["issued_width"])==new
            width_direction[phase,"narrower" if old>new else "wider" if old<new else "same"]+=1
            direct[phase]+=12*(old-new)
    assert keys==set(waits)
    # Count different sites filling the vacated position, distinct positions and whole idle positions separately.
    waiting_pos={(cut//run.PERIOD,order) for (cut,_),order in waits.items()}
    filled=Counter()
    replacements=Counter()
    with gzip.open(folder/"widths.bin.gz","rb") as f:
        while block:=f.read(262144*WIRE.itemsize):
            g=np.frombuffer(block,dtype=WIRE)
            for t,o,gw in zip(g["batch"].tolist(),g["order"].tolist(),g["gateway"].tolist()):
                if (t,o) in waiting_pos:
                    assert (t*run.PERIOD,gw) not in waits
                    p=STAGES[int(delivery.phase_code(t*run.PERIOD))]
                    filled[p]+=1
                    replacements[p,"press" if gw<9 else "vehicle" if gw<14 else "feeder"]+=1
    pos=Counter(STAGES[int(delivery.phase_code(t*run.PERIOD))] for t,_ in waiting_pos)
    phases={}
    for phase in STAGES:
        include=("discovery","validation") if phase=="normal" else (phase,)
        def group(counter):
            return {k:sum(counter[p,k] for p in include) for k in sorted({k for p,k in counter})}
        ident,seen=group(eligible),group(outcome)
        assert ident.get("room",0)==sum(seen.values())
        phases[phase]=dict(reasons=ident,after_wait=seen,matched_width=group(width_direction),
            same_state_old_minus_fresh_area=sum(direct[p] for p in include),
            vacated_distinct_positions=sum(pos[p] for p in include),replacement_issued=sum(filled[p] for p in include),
            replacement_roles=group(replacements))
    return phases,first


def decision_context(seed,folder):
    counts=Counter()
    for record in run.rows(folder/"wait_choices.csv.gz"):
        cut=int(record["cut"])
        stage=STAGES[int(delivery.phase_code(cut))]
        key=(int(record["gw"]),record["reason"],int(cut % area.MINUTE < delivery.SECOND//2),
             int(cut % delivery.SECOND < 100_000_000))
        counts[(stage, *key)]+=1
        if stage in ("discovery","validation"):
            counts[("normal", *key)]+=1
    return [dict(seed=seed,phase=p,gw=gw,reason=reason,in_stat_window=stat,in_wave_window=wave,
                 choices=count) for (p,gw,reason,stat,wave),count in sorted(counts.items())]


def main():
    assert run.old.digest(ROOT/"PROTOCOL.md")==run.PROTOCOL
    data=run.baseline.previous.load(run.cost.ROOT/"inputs.json")
    catalog,src,due,groups=delivery.source()
    assert list(map(len,groups))==data["flow_counts"]
    pairs=delivery.press_pairs(catalog,src,groups)
    nminutes=(data["source_end_exclusive_ns"]+area.MINUTE-1)//area.MINUTE
    model=run.old.local.base.prior.previous.width
    caps=np.array([[[0]+[max(0,model.net_capacity(w,m)-fee) for w in range(1,107)] for m in range(29)] for fee in (0,5)])
    outputs=defaultdict(list)
    summary={"protocol":run.PROTOCOL,"messages_per_arm":len(src),"seeds":{}}
    for seed in run.cost.SEEDS:
        old=run.baseline.WINDOW_ROOT/str(seed)
        main_arm=ROOT/str(seed)/"continuous"
        cases=run.first_forks(main_arm)
        assert cases==run.baseline.previous.load(ROOT/"prefixes.json")[str(seed)]
        locations={"baseline":old,"continuous":main_arm,**{k:ROOT/str(seed)/k for k in cases}}
        for k,path in locations.items():
            m=run.baseline.previous.load(path/"manifest.json")
            assert m["seed"]==seed and m["inputs_sha256"]==run.old.digest(run.cost.ROOT/"inputs.json")
            assert all(run.old.digest(path/f)==h for f,h in m["artifacts"].items())
            if k!="baseline":
                assert m["protocol_sha256"]==run.PROTOCOL and m["baseline_manifest_sha256"]==run.old.digest(old/"manifest.json")
                assert m["intervention"]==cases.get(k,["continuous"])
        old_end=delivery.read_receipts(old,src,due)
        new_end=delivery.read_receipts(main_arm,src,due)
        behavior,first=observations(seed,main_arm)
        outputs["decision_context"].extend(decision_context(seed,main_arm))
        assert first
        checks={"first_wait":fork_check(seed,"first_wait",first,old,main_arm)}
        arms={}
        minutes={}
        for arm,loc in locations.items():
            minutes[arm]=area.read_resources(seed,arm,caps,data["source_end_exclusive_ns"],nminutes,outputs,location=loc)
            if arm=="baseline":
                continue
            if arm in cases:
                checks[arm]=fork_check(seed,arm,cases[arm],main_arm,loc)
            ref,obs=(old_end,new_end) if arm=="continuous" else (new_end,delivery.read_receipts(loc,src,due))
            arms[arm]=compare_ends(seed,arm,ref,obs,src,due,catalog,groups,pairs,outputs)
        resources={(r["arm"],r["phase"]):r for r in outputs["resources"] if r["seed"]==seed}
        base_rows=[r for r in run.baseline.read_rows(run.baseline.WINDOW_ROOT/"resources.csv")
                   if int(r["seed"])==seed and r["arm"]=="stat_window_fit"]
        for row in base_rows:
            assert all(int(row[k])==resources["baseline",row["phase"]][k] for k in (*area.FIELDS,*area.SIGNALS))
        for arm in arms:
            reference="baseline" if arm=="continuous" else "continuous"
            for phase in (*STAGES,"whole_including_drain","drain"):
                r0,r1=resources[reference,phase],resources[arm,phase]
                delta={k:r1[k]-r0[k] for k in (*area.FIELDS,*area.SIGNALS)}
                assert all(delta[k]==0 for k in ("CCE_available","PUSCH_PRB_symbols_available",
                    "srs_PRB_symbols","PUCCH_SR_PRB_symbols_reserved"))
                if phase=="whole_including_drain":
                    assert delta["used_IP_B"]==0
                arms[arm].setdefault(phase,{}).update(area_delta=delta[COST],resource_delta=delta,
                    saved_pct=-100*delta[COST]/r0[COST] if r0[COST] else 0)
        blocks=minutes["baseline"][:,:,0].sum(axis=1)-minutes["continuous"][:,:,0].sum(axis=1)
        complete=np.arange(1,data["source_end_exclusive_ns"]//area.MINUTE)
        net=blocks[complete]
        for t in complete:
            outputs["complete_minutes"].append(dict(seed=seed,minute=int(t),area_saved=int(blocks[t])))
        value=arms["continuous"]
        protect=all(value[p]["displaced"]==value[p]["pair_displaced"]==0 for p in ("normal","validation"))
        reduction=all(value[p]["area_delta"]<0 for p in ("normal","validation","whole_including_drain"))
        magnitude=bool(net.mean()>=1272)
        summary["seeds"][seed]=dict(arms=arms,behavior=behavior,causal_prefixes=checks,
            complete_minutes=len(complete),mean_area_saved=float(net.mean()),full_grant_equivalents_per_minute=float(net.mean()/1272),
            minutes_saving=int((net>0).sum()),minutes_more_cost=int((net<0).sum()),protections_met=protect,
            resource_reduced=reduction,material_by_protocol=magnitude)
        print(f"{seed} verified, protected={protect}, reduced={reduction}, material={magnitude}",flush=True)
    schemas={"changed_messages":"seed arm phase flow gw receiver id born due reference_end arm_end outcome",
             "changed_pairs":"seed arm gw born first_id second_id first_due second_due ref_first ref_second arm_first arm_second outcome"}
    for name in ("resources","flows","press_pairs","changed_messages","changed_pairs","complete_minutes","decision_context"):
        save_rows(name+".csv",outputs[name],schemas[name].split() if name in schemas else None)
    run.old.json_file(ROOT/"summary.json",summary)


if __name__=="__main__":
    main()
