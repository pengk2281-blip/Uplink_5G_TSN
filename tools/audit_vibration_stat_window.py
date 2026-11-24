"""Compare the continuous contract-window rule with both frozen progress-fit orders."""
import csv
import gzip
import json
from collections import defaultdict

import numpy as np

from tools import audit_vibration_calendar_fit as comparison
from tools import audit_vibration_service_interval as delivery
from tools import replay_vibration_calendar_fit as replay
from tools.verify_vibration_grant_area import WIRE, artifact_digest


ROOT = replay.WINDOW_ROOT
WAIT, CAL, SWITCH = "public_fit", "calendar_fit", "stat_window_fit"
ARMS = (WAIT, CAL, SWITCH)
SECOND = delivery.SECOND
WINDOW = SECOND // 2
MINUTE = comparison.MINUTE
BATCH = comparison.BATCH
MENU = np.dtype([("cut", "<i8")]+[(k,"<i2") for k in ("first","incumbent","pool","short","pending","ties","proposed")])
AREA = "PUSCH_PRB_symbols_granted"


def folder(seed, arm):
    return ROOT/str(seed) if arm == SWITCH else comparison.folder(seed, arm)


def verify_inputs(seed):
    source_hash = artifact_digest(replay.prior.ROOT/"inputs.json")
    manifests = {}
    for arm in ARMS:
        directory = folder(seed, arm)
        m = replay.previous.load(directory/"manifest.json")
        assert m["inputs_sha256"] == source_hash and m["seed"] == seed and m["arm"] == arm
        assert m["policy_sha256"] == replay.prior.POLICY
        assert all(artifact_digest(directory/k)==v for k,v in m["artifacts"].items())
        manifests[arm] = m
    assert manifests[WAIT]["sources"] == manifests[CAL]["sources"]
    assert manifests[SWITCH]["protocol_sha256"] == artifact_digest(ROOT/"PROTOCOL.md") == replay.WINDOW_PROTOCOL
    assert manifests[SWITCH]["interval"] == "stat_window"
    before, after = (manifests[arm]["sources"] for arm in (WAIT, SWITCH))
    assert before.keys() == after.keys() and [k for k in before if before[k]!=after[k]] == ["VibrationServiceInterval.cs"]


def blocks(directory):
    with gzip.open(directory/"widths.bin.gz", "rb") as f:
        while data := f.read(262144*WIRE.itemsize):
            yield np.frombuffer(data, dtype=WIRE)


def minute_ledgers(directory, nminutes):
    stream = iter(blocks(directory))
    empty = np.empty(0,dtype=WIRE)
    remaining = next(stream,empty)
    for m in range(nminutes):
        stop = (m+1)*(MINUTE//BATCH)
        parts = []
        while len(remaining) and remaining["batch"][0]<stop:
            end = np.searchsorted(remaining["batch"],stop)
            parts.append(remaining[:end])
            remaining = remaining[end:]
            if not len(remaining):
                remaining = next(stream,empty)
        yield np.concatenate(parts) if parts else empty
    assert not len(remaining)


def check_phase_carry(seed, nminutes):
    # Compare actual grant decisions by their batch and order even if the radio
    # slot order differs. Each comparison arm has its own uninterrupted history.
    journals = [minute_ledgers(folder(seed,a),nminutes) for a in ARMS]
    result = {}
    for m, (wait,calendar,switch) in enumerate(zip(*journals,strict=True)):
        for name, ref, inside in (("window_vs_always_wait",wait,True),("outside_vs_calendar",calendar,False)):
            def select(rows):
                return rows[((rows["batch"]%(MINUTE//BATCH))<(WINDOW//BATCH))==inside]
            s, r = select(switch), select(ref)
            ks, kr = (2*g["batch"]+g["order"] for g in (s,r))
            assert len(np.unique(ks))==len(ks) and len(np.unique(kr))==len(kr)
            _,si,ri = np.intersect1d(ks,kr,assume_unique=True,return_indices=True)
            both = len(si)
            diffs = np.zeros(both,dtype=bool)
            for field in ("gateway","pos","width"):
                diffs |= s[field][si]!=r[field][ri]
            mismatched = int(diffs.sum())
            delta = dict(common_grants=both, only_switch=len(s)-both, only_fixed=len(r)-both,
                         different_target_position_or_width=mismatched,
                         different_record_at_common_grant=int(np.count_nonzero(s[si]!=r[ri])))
            totals = result.setdefault(name,dict.fromkeys((*delta,"minutes_with_different_decisions"),0))
            for k,v in delta.items():
                totals[k] += v
            totals["minutes_with_different_decisions"] += int(mismatched>0 or both!=len(s) or both!=len(r))
    return result


def verify_switch(seed, end):
    loc = folder(seed, SWITCH)
    with gzip.open(loc/"interval_menus.bin.gz","rb") as f:
        menu = np.frombuffer(f.read(), dtype=MENU)
    cut = menu["cut"]
    inside = (cut % MINUTE) < WINDOW
    assert (np.diff(cut)>0).all() and (cut%BATCH==0).all()
    pool, short, pending, ties = (menu[k].astype(int) for k in ("pool","short","pending","ties"))
    assert ((pool>0)&(pool<512)).all()
    assert np.all((pool & (1<<menu["first"].astype(int)))==0)
    assert np.all((short & pool)==short) and np.all((pending & pool)==pending)
    candidates = np.where(short>0, short, pool)
    without_pending = candidates & ~pending
    candidates = np.where(without_pending>0, without_pending, candidates)
    assert np.all((ties>0)&((ties & candidates)==ties))
    incumbent_bit = 1<<menu["incumbent"].astype(int)
    expected_bit = np.where((incumbent_bit & ties)>0, incumbent_bit, ties & -ties)
    assert np.array_equal(expected_bit, 1<<menu["proposed"].astype(int))
    proposed = menu["incumbent"]!=menu["proposed"]
    expected = np.where(inside, menu["proposed"], menu["incumbent"])
    issued = np.zeros((2,len(cut)), dtype=bool)
    for rows in blocks(loc):
        for order, winner in ((0,menu["first"]), (1,expected)):
            gr = rows[rows["order"]==order]
            times = gr["batch"].astype("int64")*BATCH
            index = np.searchsorted(cut,times)
            hits = (index<len(cut)) & (cut[np.minimum(index,len(cut)-1)]==times)
            where = index[hits]
            assert not issued[order,where].any() and (np.diff(where)>0).all()
            assert np.array_equal(gr["gateway"][hits],winner[where])
            issued[order,where] = True
    assert issued.all()
    stage = np.searchsorted((WINDOW,delivery.SPLIT,end),cut,side="right")
    rows = replay.read_rows(loc/"interval_phases.csv")
    by_stage = {}
    for n, name in enumerate(comparison.STAGES):
        r = next(r for r in rows if r["phase"]==name)
        part = stage==n
        counts = dict(menus=int(part.sum()), applied_in_window=int((part & proposed & inside).sum()),
                      alternatives_kept_calendar_outside=int((part & proposed & ~inside).sum()))
        assert counts["menus"]==int(r["choice_positions"])
        assert counts["applied_in_window"]==int(r["applied"])
        assert int((part & proposed).sum())==int(r["proposals"])
        by_stage[name] = counts
    # Both policies share an identical first half-second of actual transmissions.
    def startup(arm):
        prefix = []
        for g in blocks(folder(seed,arm)):
            prefix.append(g[g["batch"]<WINDOW//BATCH])
            if g["batch"][-1]>=WINDOW//BATCH:
                break
        return np.concatenate(prefix)
    s = startup(SWITCH)
    assert np.array_equal(s,startup(WAIT))
    return dict(actual_grants_verified_at_menus=int(issued.sum()), initial_grants_identical=len(s),
                stages=by_stage, menus_at_phase_offset={str(t):int((cut%MINUTE==t).sum())
                for t in (0, WINDOW-BATCH, WINDOW, WINDOW+BATCH)})


def score(ok):
    w,c,s = (ok[a] for a in ARMS)
    return dict(total=len(w), **{a:int(v.sum()) for a,v in ok.items()},
                gained_vs_wait=int((s & ~w).sum()), lost_vs_wait=int((w & ~s).sum()),
                gained_vs_calendar=int((s & ~c).sum()), lost_vs_calendar=int((c & ~s).sum()),
                previous_rescues=int((w & ~c).sum()), retained=int((s & w & ~c).sum()))


def check_delivery(seed, catalog, src, due, groups, pairs, output, nminutes):
    ends = {a:delivery.read_receipts(folder(seed,a),src,due) for a in ARMS}
    before_switch = (ends[WAIT]<WINDOW)|(ends[SWITCH]<WINDOW)
    assert np.array_equal(ends[WAIT][before_switch],ends[SWITCH][before_switch])
    ok = {a:(v<=due)&((src["flow"]<48)|(v<due)) for a,v in ends.items()}
    old_flows = {(r["phase"],int(r["flow"])):r for r in replay.read_rows(replay.ROOT/"per_flow.csv")
                 if int(r["seed"])==seed}
    for f, group in enumerate(groups):
        desc = catalog[f]
        stages = delivery.phase_code(src["born"][group])
        for phase in delivery.PHASES:
            idx = group[delivery.subset(stages,phase)]
            row = dict(seed=seed,phase=phase,flow=f,gateway=desc["gateway"],kind=desc["kind"],receiver=desc["dst"],
                       **score({a:v[idx] for a,v in ok.items()}))
            assert all(row[k]==int(old_flows[phase,f][k]) for k in ("total",WAIT,CAL))
            for a in ARMS:
                row[a+"_longest_ns"] = int((ends[a][idx]-src["born"][idx]).max()) if len(idx) else None
            output["flows"].append(row)
    for i in np.flatnonzero((ok[SWITCH]!=ok[WAIT])|(ok[SWITCH]!=ok[CAL])):
        desc = catalog[src["flow"][i]]
        output["changed_messages"].append(dict(seed=seed,phase=delivery.PHASES[int(delivery.phase_code(src["born"][i]))],
            id=int(src["id"][i]), born_ns=int(src["born"][i]), due_ns=int(due[i]), kind=desc["kind"],
            gateway=desc["gateway"], receiver=desc["dst"], **{a+"_end_ns":int(v[i]) for a,v in ends.items()}))
    minutes = {k:np.zeros(nminutes,dtype="int64") for k in ("total",*ARMS,"gained_vs_wait","lost_vs_wait")}
    presses = []
    for gateway, i, j, born in pairs:
        stages = delivery.phase_code(born)
        both = {a:v[i]&v[j] for a,v in ok.items()}
        for phase in delivery.PHASES:
            part = delivery.subset(stages,phase)
            presses.append(dict(seed=seed,phase=phase,gateway=gateway,**score({a:v[part] for a,v in both.items()})))
        flags = dict(total=np.ones(len(born),dtype=bool),**both,gained_vs_wait=both[SWITCH]&~both[WAIT],
                     lost_vs_wait=both[WAIT]&~both[SWITCH])
        for k,v in flags.items():
            minutes[k] += np.bincount(born[(stages>0)&v]//MINUTE,minlength=nminutes)
        for n in np.flatnonzero(~np.logical_and.reduce(list(both.values()))):
            row = dict(seed=seed,phase=delivery.PHASES[int(stages[n])],gateway=gateway,
                       **{a:int(v[n]) for a,v in both.items()})
            for k, ix in enumerate((i[n],j[n]),1):
                row.update({f"id{k}":int(src["id"][ix]),f"born{k}_ns":int(src["born"][ix]),f"due{k}_ns":int(due[ix]),
                            f"receiver{k}":catalog[src["flow"][ix]]["dst"]})
                row.update({f"{a}_end{k}_ns":int(v[ix]) for a,v in ends.items()})
            output["late_pairs"].append(row)
    output["per_press"].extend(presses)
    for phase in delivery.PHASES:
        rows = [r for r in presses if r["phase"]==phase]
        sums = {k:sum(r[k] for r in rows) for k in rows[0] if k not in ("seed","phase","gateway")}
        if phase=="normal":
            assert all(sums[k]==int(v.sum()) for k,v in minutes.items())
        output["paired_summary"].append(dict(seed=seed,phase=phase,**sums))
    return minutes


def decision(seed, phase, output):
    def selected(table):
        return [r for r in output[table] if r["seed"]==seed and r["phase"]==phase]
    pair, = selected("paired_summary")
    other = [r for r in selected("flows") if r["kind"]!="PressState"]
    costs = {r["arm"]:r for r in selected("resources")}
    gap = costs[WAIT][AREA]-costs[CAL][AREA]
    saved = costs[WAIT][AREA]-costs[SWITCH][AREA]
    losses = sum(r["lost_vs_wait"] for r in other)
    misses = sum(r["total"]-r[SWITCH] for r in other)
    for k in ("used_IP_B","PUSCH_PRB_symbols_available","CCE_available","srs_PRB_symbols","PUCCH_SR_PRB_symbols_reserved"):
        assert len({c[k] for c in (costs[a] for a in ARMS)}) == 1
    presses = selected("per_press")
    lowest = min(r[SWITCH]/r["total"] for r in presses)
    return dict(pair=pair,other_protected_added_misses=losses,other_protected_total_misses=misses,
                weakest_press=[[r["gateway"],r[SWITCH],r["total"]] for r in presses if r[SWITCH]/r["total"]==lowest],
                area_saved_against_wait=saved,saving_pct=100*saved/costs[WAIT][AREA],
                old_gap=gap,share_of_gap_recovered=saved/gap if gap else None,
                protections_met=pair["lost_vs_wait"]==0 and misses==0,
                protection_and_resource_met=pair["lost_vs_wait"]==0 and misses==0 and saved>0,
                switch_minus_wait={k:costs[SWITCH][k]-costs[WAIT][k] for k in (*comparison.FIELDS,*comparison.SIGNALS)})


def main():
    inputs = replay.previous.load(replay.prior.ROOT/"inputs.json")
    end = inputs["source_end_exclusive_ns"]
    nminutes = (end+MINUTE-1)//MINUTE
    catalog, src, due, groups = delivery.source()
    assert list(map(len,groups))==inputs["flow_counts"]
    stats = [i for i,k in enumerate(catalog) if k["kind"]=="PressStatistics"]
    assert len(stats)==9
    for i in stats:
        assert catalog[i]["deadline_ns"]==WINDOW and np.array_equal(src["born"][groups[i]],np.arange(len(groups[i]))*MINUTE)
    pairs = delivery.press_pairs(catalog,src,groups)
    model = replay.old.local.base.prior.previous.width
    caps = np.array([[[0]+[max(0,model.net_capacity(w,m)-fee) for w in range(1,107)] for m in range(29)]
                    for fee in (0,5)])
    output = defaultdict(list)
    summary = dict(registered_sha256=replay.WINDOW_PROTOCOL,source_messages_each=len(src),by_radio={})
    for seed in replay.prior.SEEDS:
        verify_inputs(seed)
        switch = verify_switch(seed,end)
        counts = check_delivery(seed,catalog,src,due,groups,pairs,output,nminutes)
        usage = {a:comparison.read_resources(seed,a,caps,end,nminutes,output,location=folder(seed,a)) for a in ARMS}
        comparison.record_periods(seed,end,counts,usage,output)
        old = {(r["arm"],r["phase"]):r for r in replay.read_rows(replay.ROOT/"resources.csv") if int(r["seed"])==seed}
        for r in output["resources"]:
            if r["seed"]==seed and r["arm"] in (WAIT,CAL):
                assert all(r[k]==int(old[r["arm"],r["phase"]][k]) for k in (*comparison.FIELDS,*comparison.SIGNALS))
        summary["by_radio"][seed] = dict(policy_checks=switch, phase_ledger_comparison=check_phase_carry(seed,nminutes),
            outcomes={p:decision(seed,p,output) for p in ("normal","validation")})
        print(f"{seed} verified",flush=True)
    for name, rows in output.items():
        with (ROOT/(name+".csv")).open("w",encoding="utf-8-sig",newline="") as f:
            writer = csv.DictWriter(f,fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    (ROOT/"summary.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()
