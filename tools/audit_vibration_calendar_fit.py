"""Score the two-by-two comparison using full source IDs and issued-grant ledgers."""
import csv
import gzip
import json
from collections import defaultdict

import numpy as np

from tools import audit_vibration_service_interval as delivery
from tools import replay_vibration_calendar_fit as experiment
from tools.verify_vibration_grant_area import WIRE, artifact_digest


ROOT = experiment.ROOT
OLD = experiment.prior.ROOT
ARMS = ("calendar", "last_issue", "public_fit", "calendar_fit")
A, B, C, D = ARMS
STAGES = ("startup", "discovery", "validation", "drain")
FIELDS = ("grants", "empty_grants", "PUSCH_PRB_symbols_granted", "empty_area",
          "nonempty_excess_area", "nonempty_minimum_area", "used_IP_B")
SIGNALS = ("positive_SR", "CCE_charged", "BSR_B_in_TB", "extra_feedback_bytes", "srs_PRB_symbols",
           "PUCCH_SR_PRB_symbols_reserved", "PUSCH_PRB_symbols_available", "CCE_available")
MINUTE = 60 * delivery.SECOND
BATCH = 5_000_000


def write_csv(name, rows):
    with (ROOT/name).open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def folder(seed, arm):
    return ROOT/str(seed) if arm == D else OLD/str(seed)/arm


def check_archives(seed):
    input_hash = artifact_digest(OLD/"inputs.json")
    manifests = {}
    for arm in ARMS:
        location = folder(seed, arm)
        manifest = experiment.previous.load(location/"manifest.json")
        assert manifest["seed"] == seed and manifest["arm"] == arm
        assert manifest["inputs_sha256"] == input_hash
        assert all(artifact_digest(location/k) == v for k, v in manifest["artifacts"].items())
        manifests[arm] = manifest
    assert manifests[C]["sources"] == manifests[D]["sources"]
    assert manifests[C]["policy_sha256"] == manifests[D]["policy_sha256"] == experiment.prior.POLICY
    assert manifests[D]["protocol_sha256"] == artifact_digest(ROOT/"PROTOCOL.md") == experiment.PROTOCOL


def tally(flags):
    a, b, c, d = (flags[arm] for arm in ARMS)
    saved = c & ~a
    return dict(total=len(a), **{arm:int(flags[arm].sum()) for arm in ARMS},
                d_gained_c=int((d & ~c).sum()), d_lost_c=int((c & ~d).sum()),
                d_gained_a=int((d & ~a).sum()), d_lost_a=int((a & ~d).sum()),
                c_gained_a=int(saved.sum()), d_kept_c_rescues=int((saved & d).sum()))


def delivery_audit(seed, catalog, src, due, groups, pairs, nminutes, output):
    ends = {arm:delivery.read_receipts(folder(seed, arm), src, due) for arm in ARMS}
    timely = {arm:(end <= due) & ((src["flow"] < 48) | (end < due)) for arm, end in ends.items()}
    old_flow = {(r["phase"], int(r["flow"])):r for r in experiment.read_rows(OLD/"flows.csv") if int(r["seed"]) == seed}
    for flow, group in enumerate(groups):
        info = catalog[flow]
        codes = delivery.phase_code(src["born"][group])
        for phase in delivery.PHASES:
            idx = group[delivery.subset(codes, phase)]
            row = dict(seed=seed, phase=phase, flow=flow, gateway=info["gateway"], kind=info["kind"], receiver=info["dst"])
            row.update(tally({arm:v[idx] for arm, v in timely.items()}))
            for arm in ARMS:
                row[arm+"_longest_ns"] = int((ends[arm][idx]-src["born"][idx]).max()) if len(idx) else None
            assert all(row[k] == int(old_flow[phase,flow][k]) for k in ("total", A, B, C))
            output["per_flow"].append(row)
    # Archive individual receiver changes as well as whole report changes.
    differing = np.logical_or.reduce([timely[a] != timely[D] for a in (A, B, C)])
    for idx in np.flatnonzero(differing):
        flow = int(src["flow"][idx])
        row = dict(seed=seed, phase=delivery.PHASES[int(delivery.phase_code(src["born"][idx]))],
                   id=int(src["id"][idx]), gateway=catalog[flow]["gateway"], flow=flow, kind=catalog[flow]["kind"],
                   receiver=catalog[flow]["dst"], born_ns=int(src["born"][idx]), due_ns=int(due[idx]))
        for arm in ARMS:
            row[arm+"_end_ns"] = int(ends[arm][idx])
            row[arm+"_timely"] = int(timely[arm][idx])
        output["changed_messages"].append(row)

    minute_columns = ("total", *ARMS, "d_gained_c", "d_lost_c")
    minute_pairs = {k:np.zeros(nminutes, dtype="int64") for k in minute_columns}
    by_press = []
    for gw, i, j, born in pairs:
        codes = delivery.phase_code(born)
        both = {arm:f[i] & f[j] for arm, f in timely.items()}
        for phase in delivery.PHASES:
            pick = delivery.subset(codes, phase)
            by_press.append(dict(seed=seed, phase=phase, gateway=gw,
                                 **tally({arm:ok[pick] for arm, ok in both.items()})))
        mi = born // MINUTE
        norm = codes > 0
        per_min = dict(total=np.ones(len(mi), dtype=bool), **both,
                       d_gained_c=both[D] & ~both[C], d_lost_c=both[C] & ~both[D])
        for k, flag in per_min.items():
            minute_pairs[k] += np.bincount(mi[norm & flag], minlength=nminutes)
        for n in np.flatnonzero(~np.logical_and.reduce(list(both.values()))):
            row = dict(seed=seed, phase=delivery.PHASES[int(codes[n])], gateway=gw,
                       **{arm:int(both[arm][n]) for arm in ARMS})
            for receiver, idx in enumerate((i[n], j[n]), 1):
                row.update({f"id{receiver}":int(src["id"][idx]), f"receiver{receiver}":catalog[int(src["flow"][idx])]["dst"],
                            f"born{receiver}_ns":int(src["born"][idx]), f"due{receiver}_ns":int(due[idx])})
                for arm in ARMS:
                    row[f"{arm}_end{receiver}_ns"] = int(ends[arm][idx])
            output["late_pairs"].append(row)
    output["per_press"].extend(by_press)
    archive = {r["phase"]:r for r in experiment.read_rows(OLD/"paired_summary.csv") if int(r["seed"]) == seed}
    for phase in delivery.PHASES:
        group = [r for r in by_press if r["phase"] == phase]
        row = dict(seed=seed, phase=phase, **{k:sum(r[k] for r in group)
                   for k in group[0] if k not in ("phase", "gateway", "seed")})
        assert all(row[k] == int(archive[phase][k]) for k in ("total", A, B, C))
        if phase == "normal":
            assert all(row[k] == int(v.sum()) for k,v in minute_pairs.items())
        output["paired_summary"].append(row)
    return minute_pairs


def read_resources(seed, arm, caps, end, nminutes, output, *, location=None):
    loc = folder(seed, arm) if location is None else location
    stages = {r["phase"]:r for r in experiment.read_rows(loc/"interval_phases.csv")}
    totals = experiment.previous.load(loc/"costs.json")
    for field in (*FIELDS[:3], FIELDS[-1], *SIGNALS):
        assert sum(int(stages[p][field]) for p in STAGES) == totals[field]
    area = np.zeros((4, len(FIELDS)), dtype="int64")
    by_min = np.zeros((nminutes, 2, 2), dtype="int64")  # statistics window/rest by area/grants
    cuts = (100, delivery.SPLIT//BATCH, (end+BATCH-1)//BATCH)
    with gzip.open(loc/"widths.bin.gz", "rb") as f:
        while data := f.read(262144*WIRE.itemsize):
            g = np.frombuffer(data, dtype=WIRE)
            batch = g["batch"]
            w, minimum = g["width"].astype("i4"), g["minimum"].astype("i4")
            used = g["used"]
            radio = (g["gateway"]<2).astype(int)
            mcs = g["mcs"]
            assert ((w>0)&(w<=106)&(minimum<=w)&(g["gateway"]<17)&(mcs<=28)).all()
            assert ((g["order"]<2)&(g["pos"]<2)&(g["flags"]<64)).all()
            assert np.array_equal(caps[radio,mcs,w], g["cap"]) and np.all(caps[radio,mcs,minimum]>=used)
            assert np.all((minimum==0)==(used==0))
            assert np.all((minimum<=1)|(caps[radio,mcs,np.maximum(0,minimum-1)]<used))
            stage = np.searchsorted(cuts, batch, side="right")
            for p in np.unique(stage):
                selected = stage==p
                empty = selected & (used==0)
                nonempty = selected & (used>0)
                area[p] += (selected.sum(), empty.sum(), 12*w[selected].sum(), 12*w[empty].sum(),
                            12*(w[nonempty]-minimum[nonempty]).sum(), 12*minimum[selected].sum(), int(used[selected].sum()))
            normal = (stage==1)|(stage==2)
            bt = batch[normal]
            idx = (bt//12000)*2 + ((bt%12000)>=100)
            by_min[:,:,0] += np.bincount(idx, weights=12*w[normal], minlength=2*nminutes).astype("int64").reshape(-1,2)
            by_min[:,:,1] += np.bincount(idx, minlength=2*nminutes).reshape(-1,2)
    categories = experiment.read_rows(loc/"grant_area.csv")
    rows = {}
    for p, phase in enumerate(STAGES):
        row = dict(zip(FIELDS, map(int, area[p])))
        assert all(row[k] == sum(int(r[k]) for r in categories if r["phase"]==phase) for k in FIELDS)
        assert row[FIELDS[2]] == sum(row[k] for k in FIELDS[3:6])
        assert all(row[k] == int(stages[phase][k]) for k in (*FIELDS[:3], FIELDS[-1]))
        row.update({k:int(stages[phase][k]) for k in SIGNALS})
        rows[phase] = row
    for phase, terms in (("normal", ("discovery","validation")), ("whole_including_drain", STAGES)):
        rows[phase] = {k:sum(rows[p][k] for p in terms) for k in rows["startup"]}
    assert list(by_min.sum(axis=(0,1))) == [rows["normal"][k] for k in (FIELDS[2], "grants")]
    for phase, row in rows.items():
        output["resources"].append(dict(seed=seed, arm=arm, phase=phase, **row))
    return by_min


def record_periods(seed, end, counts, resource, output):
    for minute in range(len(counts["total"])):
        start, stop = minute*MINUTE, (minute+1)*MINUTE
        complete = start >= delivery.SECOND//2 and stop <= end
        segment = "discovery" if stop<=delivery.SPLIT else ("validation" if start>=delivery.SPLIT else "cross_boundary")
        row = dict(seed=seed, minute=minute, full_normal=int(complete), segment=segment,
                   **{k:int(v[minute]) for k,v in counts.items()})
        for arm, values in resource.items():
            for slot, name in enumerate(("stat_window", "remainder")):
                row[f"{arm}_{name}_area"], row[f"{arm}_{name}_grants"] = map(int, values[minute,slot])
        output["periods"].append(row)


def summarise(seed, output):
    def values(key):
        return [r for r in output[key] if r["seed"] == seed]
    stages = {r["phase"]:r for r in values("paired_summary")}
    by_cost = {(r["arm"], r["phase"]):r for r in values("resources")}
    pairs = [r for r in values("late_pairs") if r["phase"]!="startup" and r[C]!=r[D]]
    by_phase = {}
    for phase in ("normal","validation"):
        protected = [r for r in values("per_flow") if r["phase"]==phase and r["kind"]!="PressState"]
        weakest = {}
        presses = [r for r in values("per_press") if r["phase"]==phase]
        for arm in (C,D):
            low = min(r[arm]/r["total"] for r in presses)
            weakest[arm] = [[r["gateway"],r[arm],r["total"]] for r in presses if r[arm]/r["total"]==low]
        cost = {arm:by_cost[arm,phase] for arm in ARMS}
        for k in ("used_IP_B","PUSCH_PRB_symbols_available","CCE_available","srs_PRB_symbols","PUCCH_SR_PRB_symbols_reserved"):
            assert len({cost[a][k] for a in ARMS}) == 1
        area = {a:c[FIELDS[2]] for a,c in cost.items()}
        by_phase[phase] = dict(pair=stages[phase], weak_press=weakest,
            other_protected_added_misses=sum(r["d_lost_c"] for r in protected),
            protected_by_kind={kind:dict(source=sum(r["total"] for r in protected if r["kind"]==kind),
                timely_D=sum(r[D] for r in protected if r["kind"]==kind)) for kind in sorted({r["kind"] for r in protected})},
            d_minus_c={k:cost[D][k]-cost[C][k] for k in (*FIELDS,*SIGNALS)},
            area_saved_by_fit_calendar=area[A]-area[D], area_saved_by_fit_oldest=area[B]-area[C],
            fit_savings_interaction=(area[B]-area[C])-(area[A]-area[D]))
    complete = [r for r in values("periods") if r["full_normal"]]
    clock = {}
    for label in ("stat_window","remainder","whole"):
        parts = ("stat_window","remainder") if label=="whole" else (label,)
        differences = [sum(r[f"{C}_{p}_area"]-r[f"{D}_{p}_area"] for p in parts) for r in complete]
        clock[label] = dict(complete_periods=len(complete), c_costs_more=sum(d>0 for d in differences),
            c_costs_less=sum(d<0 for d in differences), equal=sum(d==0 for d in differences),
            c_minus_d_area=sum(differences))
    pair_phases = [dict(gateway=r["gateway"], id1=r["id1"], id2=r["id2"], c=r[C], d=r[D],
                        birth_offset_ns=max(r["born1_ns"],r["born2_ns"])%MINUTE) for r in pairs]
    return dict(stages=by_phase, normal_discordant_pairs=pair_phases, complete_minute_cost=clock)


def common_validation_witness(output):
    """Earliest report gained by C over D on both radios, only for illustration."""
    options = defaultdict(dict)
    for r in output["late_pairs"]:
        if r["phase"]=="validation" and r[C] and not r[D]:
            options[r["id1"],r["id2"]][r["seed"]] = r
    shared = [v for v in options.values() if set(v)==set(experiment.prior.SEEDS)]
    if not shared:
        return {}
    chosen = min(shared, key=lambda v:min(r["born1_ns"] for r in v.values()))
    results = {}
    menu = np.dtype([("cut","<i8")]+[(k,"<i2") for k in ("first","incumbent","pool","shorts","pending","ties","oldest")])
    for seed,r in chosen.items():
        start = min(r["born1_ns"],r["born2_ns"])
        finish = max(r["due1_ns"],r["due2_ns"])
        gw = r["gateway"]
        grants = {}
        for arm in (C,D):
            chosen_grants = []
            with gzip.open(folder(seed,arm)/"widths.bin.gz","rb") as f:
                while data := f.read(262144*WIRE.itemsize):
                    g = np.frombuffer(data,dtype=WIRE)
                    cuts = g["batch"].astype("int64")*BATCH
                    if cuts[0]>finish:
                        break
                    for entry in g[(cuts>=start)&(cuts<=finish)&(g["gateway"]==gw)]:
                        chosen_grants.append(dict(cut_ns=int(entry["batch"])*BATCH, order=int(entry["order"])+1,
                            position=int(entry["pos"]), granted_width=int(entry["width"]), payload_B=int(entry["used"])))
            grants[arm] = chosen_grants
        with gzip.open(folder(seed,D)/"interval_menus.bin.gz","rb") as f:
            all_menus = np.frombuffer(f.read(),dtype=menu)
            selected = all_menus[(all_menus["cut"]>=start)&(all_menus["cut"]<=finish)&((all_menus["pool"]&(1<<gw))!=0)]
            seen = [{k:int(x[k]) for k in menu.names} for x in selected]
        results[seed] = dict(report=r, grant_decisions=grants, eligible_second_choices_on_calendar_fit_path=seen)
    return results


def main():
    inputs = experiment.previous.load(OLD/"inputs.json")
    end = inputs["source_end_exclusive_ns"]
    nminutes = (end+MINUTE-1)//MINUTE
    catalog, src, due, groups = delivery.source()
    assert list(map(len,groups)) == inputs["flow_counts"]
    stats = [n for n,info in enumerate(catalog) if info["kind"]=="PressStatistics"]
    assert len(stats)==9
    for n in stats:
        assert np.array_equal(src["born"][groups[n]], np.arange(len(groups[n]))*MINUTE)
        assert catalog[n]["deadline_ns"] == MINUTE//120
    pairs = delivery.press_pairs(catalog, src, groups)
    model = experiment.old.local.base.prior.previous.width
    caps = np.array([[[0]+[max(0,model.net_capacity(w,m)-fee) for w in range(1,107)]
                      for m in range(29)] for fee in (0,5)])
    output = defaultdict(list)
    for seed in experiment.prior.SEEDS:
        check_archives(seed)
        counts = delivery_audit(seed, catalog, src, due, groups, pairs, nminutes, output)
        resource = {a:read_resources(seed, a, caps, end, nminutes, output) for a in ARMS}
        record_periods(seed, end, counts, resource, output)
        print(f"{seed}: all source IDs, endpoint pairs and all issued grants checked", flush=True)
    for name, rows in output.items():
        write_csv(name+".csv",rows)
    summary = dict(records_each=len(src), source_end_exclusive_ns=end, drain_end_ns=inputs["drain_end_ns"],
                   by_radio={s:summarise(s,output) for s in experiment.prior.SEEDS},
                   common_validation_example=common_validation_witness(output))
    (ROOT/"summary.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf-8")
    print(f"Verified {len(src):,} source messages per arm; outputs in {ROOT.name}")


if __name__ == "__main__":
    main()
