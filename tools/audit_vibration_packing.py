"""Score the registered packing ablations from saved whole-segment receipts."""

import csv
import gzip
import json
import argparse
from collections import Counter, defaultdict
from pathlib import Path

from tools.audit_vibration_global import _is_collision, _period, _received_in_time
from tools.audit_wave_pair_forks import prepare_reference
from tools.compare_vibration_service import END, SECOND
from tools.vibration_continuous_audit import PERIODS, _compare, _flow_catalog, _score_arm
from tools.vibration_continuous_forks import compare_receipts


OUT = Path(__file__).resolve().parents[1] / "r20_6g_tsn/artifacts/vibration_packing_v1"
ARMS = ("old_calendar", "newpack_oldcalendar", "new_calendar", "new_history")
CONTEXT = "archived_combined"
PAIRS = ((ARMS[0], ARMS[1]), (ARMS[1], ARMS[2]), (ARMS[2], ARMS[3]),
         (ARMS[0], ARMS[2]), (ARMS[0], ARMS[3]), (CONTEXT, ARMS[3]))
RECEIPT_FIELDS = ("id", "flow", "born_ns", "end_ns", "open_end_ns", "deadline_ns")
COST_FIELDS = ("grants", "empty_grants", "nonempty_grants", "CCE_charged",
               "PUSCH_PRB_symbols_granted", "positive_SR", "BSR_B_in_TB",
               "extra_feedback_bytes", "srs_PRB_symbols", "probes", "per_UE_probes",
               "PUCCH_SR_PRB_symbols_reserved", "PUSCH_PRB_symbols_available",
               "CCE_available", "used_IP_B")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path, value):
    staging = path.with_suffix(".partial")
    staging.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    staging.replace(path)


def write_csv(path, rows, fields):
    staging = path.with_suffix(".partial")
    with staging.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    staging.replace(path)


def gz_rows(path):
    with gzip.open(path, "rt", encoding="utf-8-sig", newline="") as stream:
        yield from csv.DictReader(stream)


def load_run(folder, flows, archived=False):
    if archived:
        costs = read_json(folder / "outcomes.json")["arms"]["combined"]["costs"]
        receipt_path = folder / "combined_receipts.csv.gz"
    else:
        costs = read_json(folder / "costs.json")
        receipt_path = folder / "receipts.csv.gz"
    receipts = [tuple(int(row[k]) for k in RECEIPT_FIELDS) for row in gz_rows(receipt_path)]
    if len(receipts) != 63_258 + 2_400 or len(flows) != 48:
        raise ValueError(f"Source denominator mismatch at {folder}")
    paired = prepare_reference((receipts, {k: costs[k] for k in COST_FIELDS}, {}), flows)
    return receipts, paired


def physical_phases(path, costs):
    """Phase by grant issue clock. Whole-run counters retain other signaling too."""
    phases = {k: Counter() for k in ("startup", "first", "second", "drain")}
    last = (-1, -1)
    for row in gz_rows(path):
        cut, order, gw, width = (int(row[k]) for k in ("cut_ns", "order", "chosen", "width"))
        if (cut, order) <= last or not 0 <= order < 2 or not 0 <= gw < 17 or not 0 < width <= 106:
            raise ValueError(f"Invalid grant at {cut}, {order}")
        last = cut, order
        counts = phases["drain" if cut >= END else _period(cut)]
        counts.update(grants=1, CCE_charged=4, PUSCH_PRB_symbols_granted=12*width,
                      monitor_feedback_reserved_B=5*int(gw < 2))
        if "used_ip" in row:
            used = int(row["used_ip"])
            if used != sum(int(row[k]) for k in ("short_ip", "wave_ip", "stat_ip")):
                raise ValueError(f"Unaccounted grant payload at {cut}, {order}")
            counts.update(used_IP_B=used, extra_feedback_bytes=5*int(gw < 2 and used>0),
                          empty_grants=int(used==0), nonempty_grants=int(used>0))
    total = sum(phases.values(), Counter())
    for field in set(costs).intersection(total.keys()):
        if costs[field] != total[field]:
            raise ValueError(f"Journal disagrees with segment costs {path}, {field}")
    phases["normal"] = phases["first"] + phases["second"]
    phases["all"] = total
    return phases


def flow_total(per_flow, catalog, kind):
    rows = [r for i, r in enumerate(per_flow) if catalog[i]["kind"] == kind]
    return {"generated": sum(r["generated"] for r in rows), "timely": sum(r["timely"] for r in rows),
            "max_delay_ns": max((r["max_delay_ns"] or 0 for r in rows), default=0)}


def score_paths(seed, flows):
    catalog = _flow_catalog(flows)
    folder = OUT / str(seed)
    archive = OUT.parent / "vibration_continuous_v1" / str(seed)
    refs, summary, flow_rows, deltas, changed = {}, {}, [], {}, []
    for arm in (*ARMS, CONTEXT):
        current = archive if arm == CONTEXT else folder / arm
        records, ref = load_run(current, flows, arm == CONTEXT)
        refs[arm] = ref
        scores = _score_arm(records, ref.costs, {}, flows, catalog)
        journal = current / ("combined_actions.csv.gz" if arm == CONTEXT else "grants.csv.gz")
        phases = physical_phases(journal, ref.costs)
        summary[arm] = {"phase_counts": scores["counts"], "costs": ref.costs,
                        "costs_by_grant_cut_phase": phases, "gate_flip_ids": scores["gate_flip_ids"],
                        "press_statistics": {}}
        for period in PERIODS:
            fg = scores["per_flow"][period]
            summary[arm]["press_statistics"][period] = flow_total(fg, catalog, "PressStatistics")
            for i, count in enumerate(fg):
                if catalog[i]["kind"] == "PressStatistics" and catalog[i]["deadline_ns"] != 500_000_000:
                    raise ValueError(f"Press statistic deadline changed for flow {i}")
                flow_rows.append(dict(seed=seed, arm=arm, period=period, flow=i, **catalog[i], **count))
        for half in ("first", "second", "normal"):
            assert scores["counts"][half]["wave_collision"]["generated"] == {"first":18,"second":20,"normal":38}[half]

    for before, after in PAIRS:
        key = f"{after}_vs_{before}"
        a, b = refs[before], refs[after]
        delta = _compare(a.rows, b.rows, flows, catalog, a.costs, b.costs)
        cuts = summary[after]["costs_by_grant_cut_phase"]
        base = summary[before]["costs_by_grant_cut_phase"]
        by_cut = {p: {k: cuts[p][k]-base[p][k] for k in cuts["all"].keys() & base["all"].keys()}
                  for p in cuts}
        gains = {p: Counter() for p in PERIODS}
        losses = {p: Counter() for p in PERIODS}
        for direction, counts in (("gained", gains), ("lost", losses)):
            for row in delta[direction]:
                changed.append(dict(seed=seed, comparison=key, outcome=direction, **row))
                phase = row["period"]
                for p in (("all", phase) if phase=="startup" else ("all", "normal", phase)):
                    counts[p][row["kind"]] += 1
        deltas[key] = {"gained": gains, "lost": losses, "whole_path_protection": delta["whole_path_protection"],
                       "cost_delta": delta["cost_delta"], "cost_delta_by_grant_cut_phase": by_cut}

    collision_rows = []
    for msg, flow, born, end, opened, due in refs[ARMS[0]].rows.values():
        if flow < len(flows) or not _is_collision(born):
            continue
        row = dict(seed=seed, second=born//SECOND, period=_period(born), id=msg,
                   gateway=flow-len(flows), deadline_ns=due)
        for arm, ref in refs.items():
            arrival = ref.rows[msg][3]
            row[arm+"_end_ns"] = arrival
            row[arm+"_timely"] = int(_received_in_time(arrival, due, True))
        collision_rows.append(row)
    if len(collision_rows)!=38 or len({(r["second"], r["gateway"]) for r in collision_rows})!=38:
        raise ValueError("Collision ledger is incomplete")
    return {"arms": summary, "comparisons": deltas}, flow_rows, changed, collision_rows, refs["new_history"]


def read_decisions(path):
    return ({k: int(v) for k, v in row.items()} for row in gz_rows(path))


def history_choices(seed):
    """Register forks using only choices and the actual batch gateway set."""
    root = OUT / str(seed) / "new_history"
    batches = defaultdict(list)
    for row in gz_rows(root / "grants.csv.gz"):
        batches[int(row["cut_ns"])].append({k:int(row[k]) for k in
            ("order","chosen","short_ip","stat_ip","wave_ip","used_ip","forced")})
    counts = {phase: Counter() for phase in ("startup", "first", "second", "drain")}
    unique = defaultdict(set)
    selected = {}
    ledger = []
    prior = (-1, -1)
    for row in read_decisions(root / "decisions.csv.gz"):
        cut, order = row["cut_ns"], row["order"]
        if (cut, order) <= prior:
            raise ValueError("Repeated or unordered observation")
        prior = cut, order
        phase = _period(cut) if cut < END else "drain"
        count = counts[phase]
        count["logged_observations"] += 1
        cal, hist = row["calendar"], row["history"]
        if row["chosen"] != hist or row["forced"]:
            raise ValueError("History path is not autonomous rule execution")
        batch = batches[cut]
        chosen = next((g for g in batch if g["order"] == order), None)
        if chosen is None or chosen["chosen"] != hist:
            raise ValueError("Shadow observation does not match issued grant")
        if any(not (row["mask"] & (1<<gw)) for gw in (hist,cal)):
            raise ValueError("Ineligible policy recommendation")
        if cal != hist:
            count["all_different_recommendations"] += 1
        short = row["short_gateway"]
        stats = {row["calendar_stat"], row["history_stat"]} - {-1,short}
        if short < 0 or not stats:
            continue
        if not (0 <= row["short_public_ns"] < cut) or not (row["mask"] & (1<<short)):
            raise ValueError("Short candidate not publicly visible at cutoff")
        count["short_stat_opportunities"] += 1
        unique[phase].add(cut)
        if hist == short:
            count["history_serves_short"]+=1
        if row["history_press_first"]:
            count["history_protects_stat"]+=1
        if cal == hist:
            count["same_choice"] += 1
        hist_stat = row["history_stat"]
        cal_stat = row["calendar_stat"]
        if hist != cal and hist == short and cal == cal_stat and row["calendar_press_first"]:
            orientation = "history_short"
        elif hist != cal and cal == short and hist == hist_stat and row["history_press_first"]:
            orientation = "history_stat"
        else:
            orientation = ""
        batch_gateways = {g["chosen"] for g in batch}
        peer_also = cal in batch_gateways
        if orientation:
            count[orientation+"_divergences"]+=1
            suffix = "_same_batch" if peer_also else "_excluded"
            count[orientation+suffix]+=1
            stratum = (phase, orientation)
            if phase in ("first","second") and not peer_also and stratum not in selected:
                selected[stratum] = dict(seed=seed, cut_ns=cut, order=order, alternative=cal,
                                         observed_choice=hist, short_gateway=short,
                                         phase=phase, orientation=orientation)
        # Payload fields come from the evaluator after the action; never used for sampling.
        ledger.append(dict(seed=seed, phase=phase, **row, orientation=orientation,
                           batch_gateways=" ".join(str(g["chosen"]) for g in batch),
                           short_served=int(short in batch_gateways), calendar_served=int(peer_also),
                           stat_gateways_served=" ".join(map(str,sorted(stats & batch_gateways))),
                           short_ip_on_short=sum(g["short_ip"] for g in batch if g["chosen"]==short),
                           stat_ip_on_history_stat=sum(g["stat_ip"] for g in batch if g["chosen"]==hist_stat),
                           stat_ip_on_calendar_stat=sum(g["stat_ip"] for g in batch if g["chosen"]==cal_stat)))
    for phase in counts:
        counts[phase]["distinct_short_stat_batches"] = len(unique[phase])
    counts["normal"] = counts["first"] + counts["second"]
    return counts, ledger, list(selected.values())


def score_fork(case, reference, flows):
    seed, cut, order, alt = (case[k] for k in ("seed","cut_ns","order","alternative"))
    folder = OUT / str(seed)
    fork = folder / "forks" / f"{cut}_{order}_{alt}"
    if not (fork / "manifest.json").is_file():
        return dict(case, status="pending")
    base = folder / "new_history"
    # The runner checks the full grant prefix including order 0 at the fork cut.
    # Also verify the candidates and all recorded public features at the exact decision.
    def target(path):
        return next(r for r in read_decisions(path / "decisions.csv.gz")
                    if (r["cut_ns"],r["order"]) == (cut,order))
    a, b = target(base), target(fork)
    if a["chosen"] != case["observed_choice"] or b["chosen"]!=alt or b["forced"]!=1:
        raise ValueError("Fork did not apply its single registered substitution")
    info_fields = a.keys()-{"forced","chosen"}
    if a.keys()!=b.keys() or any(a[k]!=b[k] for k in info_fields):
        raise ValueError("Fork decision observed different public information")
    run, fork_ref = load_run(fork,flows)
    scores = compare_receipts(reference, (run, fork_ref.costs, {}), cut)
    def grant_set(path):
        return [{k:int(r[k]) for k in ("chosen","order","pos","width","short_ip","stat_ip","used_ip")}
                for r in gz_rows(path / "grants.csv.gz") if int(r["cut_ns"])==cut]
    return dict(case, status="completed", public_at_decision=a, public_fields_equal=len(info_fields),
                history_batch=grant_set(base), alternative_batch=grant_set(fork),
                gains_by_history=scores["gained_by_continuation"],
                gains_by_calendar_alternative=scores["gained_by_alternative"],
                history_minus_alternative_cost=scores["cost_delta_continuation_minus_alternative"],
                matched_pre_cut_gated=scores["matched_pre_cut_gated_receipts"],
                matched_pre_cut_open=scores["matched_pre_cut_open_receipts"])


def main():
    all_flows = read_json(OUT / "inputs.json")["flows"]
    flows = all_flows[:48]
    if len(all_flows)!=50 or any(f["kind"]!="Vibration" for f in all_flows[48:]):
        raise ValueError("Flow catalog differs from registration")
    summary, per_flow, changed, collisions, decisions, plan, forks = {}, [], [], [], [], [], []
    for seed in (1811,1812):
        scored, flow_rows, changes, collision_rows, ref = score_paths(seed,flows)
        contests, choices, cases = history_choices(seed)
        scored["history_choices"] = contests
        plan.extend(cases)
        forks.extend(score_fork(case,ref,flows) for case in cases)
        decisions.extend(choices)
        collisions.extend(collision_rows)
        changed.extend(changes)
        per_flow.extend(flow_rows)
        summary[str(seed)] = scored
    if len(plan)>8 or len({(x["seed"],x["orientation"],x["phase"]) for x in plan})!=len(plan):
        raise ValueError("Fork selection departed from the registered budget and strata")
    changed_fields = ["seed","comparison","outcome","id","flow","kind","gateway","group","born_ns",
                      "deadline_ns","period","before_end_ns","after_end_ns","before_open_end_ns",
                      "after_open_end_ns","before_delay_ns","after_delay_ns"]
    write_csv(OUT/"changed_messages.csv", changed, changed_fields)
    write_csv(OUT/"per_flow.csv", per_flow, list(per_flow[0]))
    write_csv(OUT/"collision_receipts.csv", sorted(collisions, key=lambda r:(r["seed"],r["second"],r["gateway"])),
              list(collisions[0]))
    write_csv(OUT/"stat_short_contests.csv", decisions,
              list(decisions[0]) if decisions else ["seed","phase","cut_ns","order","orientation"])
    write_json(OUT/"fork_plan.json",plan)
    write_json(OUT/"fork_results.json",forks)
    write_json(OUT/"summary.json",summary)
    print(f"Scored 8 continuous paths, 2 archived references, {len(plan)} prescribed forks "
          f"({sum(x['status']=='completed' for x in forks)} complete).")


def retrospective_overlaps():
    """Evaluate physical backlog at order 0 from archived receipts, separately from decision evidence."""
    flows = read_json(OUT/"inputs.json")["flows"]
    batch_ns = 5_000_000
    rows = []
    for seed in (1811, 1812):
        folder = OUT/str(seed)/"new_history"
        pending = {"PressState": defaultdict(list), "PressStatistics": defaultdict(list)}
        for entry in gz_rows(folder/"receipts.csv.gz"):
            flow = flows[int(entry["flow"])]
            kind = flow["kind"]
            born, issued = int(entry["born_ns"]), int(entry["final_cut_ns"])
            if kind not in pending or born < SECOND//2:
                continue
            # A short report must already have arrived before the decision.
            # A statistic's periodic release is public on its release clock.
            first = ((born//batch_ns+1)*batch_ns if kind=="PressState"
                     else ((born+batch_ns-1)//batch_ns)*batch_ns)
            for cut in range(first, min(issued,END-1)+1, batch_ns):
                pending[kind][cut].append(entry)
        batches = defaultdict(list)
        coincident = pending["PressState"].keys() & pending["PressStatistics"].keys()
        for grant in gz_rows(folder/"grants.csv.gz"):
            cut = int(grant["cut_ns"])
            if cut in coincident:
                batches[cut].append({k:int(grant[k]) for k in ("order","chosen","mask","short_ip","stat_ip")})
        decisions = {(r["cut_ns"],r["order"]):r for r in read_decisions(folder/"decisions.csv.gz")}
        for cut, grants in sorted(batches.items()):
            initial = next((g for g in grants if g["order"]==0), None)
            if initial is None:
                continue
            mask = initial["mask"]
            stats = {int(r["gateway"]):r for r in pending["PressStatistics"][cut] if mask & (1<<int(r["gateway"]))}
            shorts = defaultdict(list)
            for r in pending["PressState"][cut]:
                gw = int(r["gateway"])
                if mask & (1<<gw):
                    shorts[gw].append(r)
            for gw, messages in sorted(shorts.items()):
                peers = {p:r for p,r in stats.items() if p != gw}
                if not peers:
                    continue
                own = stats.get(gw)
                latest_large = (cut//SECOND)*SECOND if gw<2 else (cut//(60*SECOND))*60*SECOND
                # This is a retrospective proof about one prerequisite of PublicShort.
                # An empty BSR sampled after this release cannot have occurred while its
                # own statistic still contains bytes that will receive a grant at/after cut.
                no_empty_possible = own is not None and int(own["born_ns"])==latest_large
                decision = decisions.get((cut,0))
                if decision is not None:
                    recognized = int(bool(decision["short_mask"] & (1<<gw)))
                    if recognized and no_empty_possible:
                        raise ValueError("Recorded short classification incompatible with continuous own queue")
                else:
                    recognized = 0 if no_empty_possible else None
                ordered = sorted(messages, key=lambda m:int(m["id"]))
                served_peers = [g for g in grants if g["chosen"] in peers and g["stat_ip"]>0]
                rows.append(dict(seed=seed,cut_ns=cut,order=0,short_gateway=gw,eligible_mask=mask,
                    short_ids=" ".join(r["id"] for r in ordered),short_born_ns=" ".join(r["born_ns"] for r in ordered),
                    short_final_grant_cut_ns=" ".join(r["final_cut_ns"] for r in ordered),
                    short_tsn_end_ns=" ".join(r["end_ns"] for r in ordered),
                    short_tsn_deadline_ns=" ".join(r["deadline_ns"] for r in ordered),
                    eligible_other_stat_gateway_ids=" ".join(f"{p}={r['id']}" for p,r in sorted(peers.items())),
                    own_unfinished_stat_id=own["id"] if own is not None else "",
                    own_stat_born_ns=own["born_ns"] if own is not None else "",
                    own_stat_final_grant_cut_ns=own["final_cut_ns"] if own is not None else "",
                    classified_as_short_at_cut=recognized,latest_large_release_ns=latest_large,
                    empty_report_since_large_impossible=int(no_empty_possible),
                    sparse_public_decision_recorded=int(decision is not None),
                    batch_gateways=" ".join(str(g["chosen"]) for g in grants),
                    sent_short_class_ip_on_short_gateway=sum(g["short_ip"] for g in grants if g["chosen"]==gw),
                    sent_stat_ip_to_other_gateways=" ".join(f"{g['chosen']}={g['stat_ip']}" for g in served_peers)))
    write_csv(OUT/"retrospective_overlap.csv",rows,list(rows[0]) if rows else
              ["seed","cut_ns","order","short_gateway","short_ids","classified_as_short_at_cut"])
    print(f"Reconstructed {len(rows)} seed/batch/short-gateway overlaps from saved new_history receipts and grants.")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--retrospective-overlap", action="store_true",
                        help="score physical press backlog at order 0 from completed public-progress paths")
    if parser.parse_args().retrospective_overlap:
        retrospective_overlaps()
    else:
        main()
