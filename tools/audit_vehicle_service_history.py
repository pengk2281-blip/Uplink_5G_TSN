"""Pair complete-operation event jobs and per-flow outcomes; audit public-only forks."""
import argparse
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import struct


ARTIFACTS = Path(__file__).resolve().parents[1] / "r20_6g_tsn" / "artifacts"
SOURCE = ARTIFACTS / "vehicle_workcell_infeed_overlap_v1" / "inputs"
ROOT = ARTIFACTS / "vehicle_workcell_service_history_v1"
STARTUP_END = 500_000_000
BATCH = 5_000_000
PERIODIC = {"AGVStatusReport", "PressStatistics"}
EVENTS = {"FeedRequest", "TransportCompleted"}
LAYOUT = struct.Struct("<qqI")


def json_read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def json_write(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def numeric_rows(path):
    return [{k: int(v) for k, v in row.items()} for row in csv_rows(path)]


def prepare_source():
    meta = json_read(SOURCE / "source_meta.json")
    flows = meta["flows"]
    counts, jobs, event_ids = Counter(), {}, {}
    feeds = defaultdict(lambda: defaultdict(list))
    with (SOURCE / "source.bin").open("rb") as stream:
        while chunk := stream.read(LAYOUT.size * 65536):
            for mid, born, code in LAYOUT.iter_unpack(chunk):
                f = flows[code]
                phase = "normal" if born >= STARTUP_END else "startup"
                counts[phase, code] += 1
                if f["kind"] not in EVENTS:
                    continue
                event_ids[mid] = (code, born)
                if f["kind"] == "TransportCompleted":
                    jobs[(mid,)] = (phase, "TransportCompleted")
                else:
                    feeds[f["gateway"]][f["dst"]].append((born, mid))
    for gw, by_dst in feeds.items():
        first, second = (values for _, values in sorted(by_dst.items()))
        t0, t1 = [t for t, _ in first], [t for t, _ in second]
        assert len(first) == len(second)
        for i, ((a, ida), (b, idb)) in enumerate(zip(first, second)):
            ttl = flows[event_ids[ida][0]]["deadline_ns"]
            assert ttl == flows[event_ids[idb][0]]["deadline_ns"]
            assert bisect_right(t1, a-ttl) == bisect_right(t0, b-ttl) == i
            assert bisect_left(t1, a+ttl) == bisect_left(t0, b+ttl) == i+1
            assert (a >= STARTUP_END) == (b >= STARTUP_END)
            jobs[(ida, idb)] = ("normal" if a >= STARTUP_END else "startup", "FeedRequestPair")
    assert len(jobs) == meta["total_pairs"] + sum(f["source_count"] for f in flows if f["kind"] == "TransportCompleted")
    assert sum(counts.values()) == meta["selected_rows"]
    return flows, counts, jobs, event_ids


def arm_state(box, source):
    flows, counts, jobs, event_ids = source
    raw_flows = numeric_rows(box / "flows.csv")
    rows = numeric_rows(box / "receipts.csv")
    receipts = {r["id"]: r for r in rows}
    assert len(receipts) == len(rows) and len(raw_flows) == len(flows)
    late = {i: r for i, r in receipts.items() if r["end_ns"] > r["deadline_ns"]}
    misses = Counter((r["flow"], "normal" if r["born_ns"] >= STARTUP_END else "startup") for r in late.values())
    annotated, total_by_phase = [], {}
    for r in raw_flows:
        code = r["flow"]
        f = flows[code]
        assert r["gateway"] == f["gateway"] and r["generated"] == f["source_count"]
        assert r["generated"] - r["timely"] == misses[code, "normal"] + misses[code, "startup"]
        recv = dict(r, src=f["src"], dst=f["dst"], kind=f["kind"])
        for phase in ("startup", "normal"):
            generated = counts[phase, code]
            late_count = misses[code, phase]
            recv[phase] = dict(generated=generated, timely=generated-late_count)
            group = total_by_phase.setdefault(phase, {}).setdefault(f["kind"], dict(generated=0,timely=0))
            group["generated"] += generated
            group["timely"] += generated - late_count
        annotated.append(recv)
    for i in event_ids.keys() & receipts.keys():
        assert event_ids[i] == (receipts[i]["flow"], receipts[i]["born_ns"])
    late_jobs = {ids for ids in jobs if any(i in late for i in ids)}
    job_totals = {}
    for ids, (phase, kind) in jobs.items():
        cell = job_totals.setdefault(phase, {}).setdefault(kind, dict(generated=0, timely=0))
        cell["generated"] += 1
        cell["timely"] += ids not in late_jobs
    [costs] = numeric_rows(box / "costs.csv")
    if (box / "radio_costs.csv").exists():
        [radio_costs] = numeric_rows(box / "radio_costs.csv")
        costs.update(radio_costs)
    # Flows.csv accounts for every source message even if the paired timely side was not sampled.
    assert sum(len(ids) for ids in jobs) == len(event_ids)
    gate_event_flips = None
    if event_ids.keys() <= receipts.keys():
        gate_event_flips = {}
        for ids, (phase, kind) in jobs.items():
            would_be_timely_open = all(receipts[i]["open_end_ns"] <= receipts[i]["deadline_ns"] for i in ids)
            timely_gated = ids not in late_jobs
            if would_be_timely_open != timely_gated:
                side = "only_gated" if timely_gated else "only_open"
                gate_event_flips.setdefault(phase, {}).setdefault(kind, {}).setdefault(side, []).append(list(ids))
    return dict(box=box, costs=costs, receipts=receipts, late=late, late_jobs=late_jobs,
                jobs=job_totals, per_kind=total_by_phase, flows=annotated, gate_event_flips=gate_event_flips)


def compare(base, other, source, detail=True):
    flows, _, jobs, _ = source
    def events(ids_set):
        return [dict(ids=list(ids),phase=jobs[ids][0],kind=jobs[ids][1]) for ids in sorted(ids_set)]
    def changed(difference, late_arm):
        result = []
        for i in sorted(difference):
            r = late_arm["late"][i]
            alternate = other if late_arm is base else base
            row = dict(id=i,kind=flows[r["flow"]]["kind"],flow=r["flow"],gateway=r["gateway"],
                       phase="normal" if r["born_ns"] >= STARTUP_END else "startup", deadline_ns=r["deadline_ns"],
                       late_end_ns=r["end_ns"])
            if i in alternate["receipts"]:
                row["timely_end_ns"] = alternate["receipts"][i]["end_ns"]
            result.append(row)
        return result
    result = dict(saved_jobs=events(base["late_jobs"] - other["late_jobs"]),
                  displaced_jobs=events(other["late_jobs"] - base["late_jobs"]),
                  saved_messages=changed(base["late"].keys() - other["late"].keys(), base),
                  displaced_messages=changed(other["late"].keys() - base["late"].keys(), other),
                  cost_delta={k:v-base["costs"][k] for k,v in other["costs"].items()})
    result["periodic_misses_by_gateway"] = {
        r["gateway"]:r["generated"]-r["timely"] for r in other["flows"] if r["kind"] in PERIODIC
    }
    assert len(result["periodic_misses_by_gateway"]) == 14
    if detail:
        result["arms"] = {arm["box"].name:{k:arm[k] for k in ("costs","jobs","per_kind","flows","gate_event_flips")}
                          for arm in (base, other)}
    return result


def public_design(base_dir):
    candidates = numeric_rows(base_dir / "choices.csv")
    batches = {r["cut_ns"]:r for r in numeric_rows(base_dir/"contested_batches.csv")}
    candidates.sort(key=lambda r: (r["cut_ns"], r["order"]))
    actions = ("event", "press")

    def role(r, field):
        gw = r[field]
        if gw == r["event_gateway"]:
            return "event"
        assert gw == r["press_gateway"]
        return "press"

    def key(r):
        return (r["event_class"], r["wait_batches"], r["event_mcs"], r["press_mcs"], r["order"])

    counts = Counter()
    strata = defaultdict(list)
    stricter = defaultdict(list)
    for r in candidates:
        assert 0 <= r["event_public_ns"] < r["cut_ns"] and r["press_last_feedback_ns"] < r["cut_ns"]
        assert r["payload_wait_origin_ns"] < r["cut_ns"]
        assert r["wait_batches"] == (r["cut_ns"]-r["payload_wait_origin_ns"])//BATCH
        assert r["chosen_before_force"] == r["baseline_gateway"]
        for gw in ("event_gateway", "press_gateway"):
            assert r["mask"] & (1 << r[gw])
        plan = role(r,"history_gateway")
        r["plan"] = plan
        r["base"] = role(r,"baseline_gateway")
        r["nominal"] = role(r,"booked_shadow_gateway")
        r["fork_gateway"] = r["press_gateway"] if r["base"] == "event" else r["event_gateway"]
        r["both_granted_actual_batch"] = (
            {batches[r["cut_ns"]]["first_gateway"],batches[r["cut_ns"]]["second_gateway"]}
            == {r["event_gateway"],r["press_gateway"]}
        )
        phase = "normal" if r["cut_ns"] >= STARTUP_END else "startup"
        counts[phase, r["event_class"], r["base"], plan, r["nominal"], r["ambiguous"]] += 1
        if phase == "normal":
            strata[key(r)].append(r)
            stricter[key(r) + ((r["due_ns"]-r["cut_ns"])//BATCH,(r["mask"]&511).bit_count())].append(r)
    def sided(mapping, event_class):
        return [rows for k,rows in mapping.items() if k[0]==event_class and {r["plan"] for r in rows}==set(actions)]
    design, classes = [], {}
    for event_class in (0,1):
        matches = sided(strata,event_class)
        all_class = [r for r in candidates if r["cut_ns"]>=STARTUP_END and r["event_class"]==event_class]
        if matches:
            # Earliest point at which a group has shown both recommendations; ties by first opportunity and key.
            def complete(rows):
                firsts = [next((r["cut_ns"],r["order"]) for r in rows if r["plan"]==a) for a in actions]
                return max(firsts), min(firsts), key(rows[0])
            eligible = min(matches, key=complete)
        else:
            eligible = all_class
        for a in actions:
            first = next((r for r in eligible if r["plan"]==a), None)
            if first is not None:
                public = {k:v for k,v in first.items() if not k.startswith("audit_")}
                # This field is a realized batch outcome; it is not available at the cut.
                public.pop("both_granted_actual_batch")
                design.append(dict(matched=bool(matches), event_class=event_class, recommended=a, public=public,
                                   key=key(first), label=f"fork_{event_class}_{a}"))
        classes[event_class] = dict(public_decisions=len(all_class),
                public_batches=len({r["cut_ns"] for r in all_class}),
                waves=len({r["cut_ns"]//60_000_000_000 for r in all_class}),
                both_nominated_got_service=sum(r["both_granted_actual_batch"] for r in all_class),
                groups_with_both_recommendations=len(matches),
                groups_also_matching_due_and_public_press_count=len(sided(stricter,event_class)),
                recommendations={a:sum(r["plan"]==a for r in all_class) for a in actions},
                recommended_different_from_vehicle_first=sum(r["plan"]!=r["base"] for r in all_class),
                recommended_different_from_nominal_shadow=sum(r["plan"]!=r["nominal"] for r in all_class),
                estimated_upper_grants_different_from_nominal=sum(r["upper_grants"]!=r["nominal_grants"] for r in all_class),
                minimum_projected_spare_grants=min((r["available_after_event"]-r["upper_grants"] for r in all_class),default=None),
                ambiguous_fallbacks=sum(r["ambiguous"] for r in all_class))
    return dict(classes=classes, decisions_by_origin=[dict(phase=k[0],event_class=k[1],base=k[2],plan=k[3],
             nominal_shadow=k[4],ambiguous=k[5],count=v) for k,v in sorted(counts.items())],
             forks=design)


def audit_candidate_events(choice, base, alternate, source):
    """Use actual queue/receipt identities only after choosing the counterfactual."""
    cut, gateway = choice["cut_ns"], choice["event_gateway"]
    event_ids = source[3]
    timely_ids = []
    for i, r in base["receipts"].items():
        if i not in event_ids or r["gateway"] != gateway or r["born_ns"] > cut or r["final_cut_ns"] < cut:
            continue
        other = alternate["receipts"][i]
        timely_ids.append(dict(id=i, flow=r["flow"], born_ns=r["born_ns"], age_ns=cut-r["born_ns"],
                            actual_remaining_to_deadline_ns=r["deadline_ns"]-cut,
                            service_started_in_earlier_batch=r["first_cut_ns"]<cut,
                            base_final_cut_ns=r["final_cut_ns"], forced_final_cut_ns=other["final_cut_ns"],
                            base_end_ns=r["end_ns"],forced_end_ns=other["end_ns"]))
    return sorted(timely_ids, key=lambda r:r["id"])


def run_suite(artifact, trace_dir, with_forks=True):
    from r20_6g_tsn.research.vehicle_service_history import run
    source = prepare_source()
    for seed in (1811,1812):
        seed_dir = artifact / str(seed)
        base = arm_state(seed_dir / "vehicle_first",source)
        history = arm_state(seed_dir / "history",source)
        json_write(seed_dir / "comparison.json",compare(base,history,source))
        design = public_design(base["box"])
        design["continuous_path_decisions"] = {}
        for arm in (base,history):
            rows = [r for r in numeric_rows(arm["box"]/"choices.csv") if r["cut_ns"] >= STARTUP_END]
            design["continuous_path_decisions"][arm["box"].name] = dict(count=len(rows),
                prefer_press=sum(r["history_gateway"]==r["press_gateway"] for r in rows),
                estimate_differs_from_nominal=sum(r["upper_grants"]!=r["nominal_grants"] for r in rows),
                suggestion_differs_from_nominal=sum(r["history_gateway"]!=r["booked_shadow_gateway"] for r in rows),
                minimum_projected_spare_grants=min((r["available_after_event"]-r["upper_grants"] for r in rows),default=None))
        json_write(seed_dir / "public_design.json",design)
        if not with_forks:
            continue
        forks = []
        for f in design["forks"]:
            x = f["public"]
            force = (x["cut_ns"],x["order"],x["fork_gateway"])
            dest = seed_dir / f["label"]
            trace = trace_dir / f"{seed}.bin"
            if not (dest / "summary.json").exists():
                run(trace,"vehicle_first",dest,force)
            summary = json_read(dest / "summary.json")
            baseline_summary = json_read(base["box"]/"summary.json")
            assert tuple(summary["forced"]) == force and summary["policy"] == "vehicle_first"
            assert summary["public_mcs_sha256"] == baseline_summary["public_mcs_sha256"]
            assert summary["source_sha256"] == baseline_summary["source_sha256"]
            actual_batch = next(r for r in numeric_rows(dest/"contested_batches.csv") if r["cut_ns"]==x["cut_ns"])
            assert actual_batch["first_gateway" if x["order"]==0 else "second_gateway"] == x["fork_gateway"]
            alt = arm_state(dest,source)
            original_batch = next(r for r in numeric_rows(base["box"]/"contested_batches.csv") if r["cut_ns"]==x["cut_ns"])
            forks.append(dict(design=f,actual_batch=actual_batch,original_batch=original_batch,
                         already_born_events_still_needing_a_grant=audit_candidate_events(x,base,alt,source),
                         differences=compare(base,alt,source,False)))
        json_write(seed_dir/"fork_results.json",forks)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path, nargs="?")
    parser.add_argument("other", type=Path, nargs="?")
    parser.add_argument("output", type=Path, nargs="?")
    parser.add_argument("--suite", action="store_true")
    parser.add_argument("--no-forks", action="store_true")
    parser.add_argument("--artifact", type=Path, default=ROOT)
    parser.add_argument("--trace-dir", type=Path, default=Path("tmp")/"vehicle_workcell_service_history_v1")
    args = parser.parse_args()
    if args.suite:
        run_suite(args.artifact,args.trace_dir,not args.no_forks)
        return
    if not all((args.baseline, args.other, args.output)):
        parser.error("pass three paths for a paired audit, or use --suite")
    source = prepare_source()
    json_write(args.output, compare(arm_state(args.baseline, source), arm_state(args.other, source), source))


if __name__ == "__main__":
    main()
