"""Pair complete continuous-policy receipts. Historical labels are used only for scoring."""
import csv
import json
from collections import defaultdict

from tools import compare_vibration_service as local
from tools.audit_vibration_global import GROUPS, _describe, _is_collision, _period, _received_in_time
from tools.audit_wave_pair_forks import prepare_reference


ARMS = ("reference", "wave", "combined")
PERIODS = ("all", "startup", "first", "second", "normal")
COMPARISONS = (("reference", "wave"), ("reference", "combined"), ("wave", "combined"))
ARCHIVE = local.OUT.parent / "vibration_global_v1" / "results.json"
LABELS = local.OUT.parent / "vibration_pair_feasibility_v1" / "collision_ledger.csv"


def _periods_at(born):
    phase = _period(born)
    return ("all", "startup") if phase == "startup" else ("all", "normal", phase)


def _flow_catalog(flows):
    catalog = [{k: flow[k] for k in ("src", "dst", "kind", "gateway", "deadline_ns")} for flow in flows]
    for gateway in (0, 1):
        catalog.append({"src": f"monitor {gateway}", "dst": "monitoring egress", "kind": "Vibration",
                        "gateway": gateway, "deadline_ns": 100_000_000})
    return catalog


def _new_flow_count():
    return {"generated": 0, "timely": 0, "max_delay_ns": None, "longest_miss_run": 0}


def _score_arm(records, costs, counters, flows, catalog):
    counts = {p: {group: {"generated": 0, "timely": 0} for group in GROUPS} for p in PERIODS}
    per_flow = {p: [_new_flow_count() for _ in catalog] for p in PERIODS}
    streak = {p: [0]*len(catalog) for p in PERIODS}
    gate_flip_ids = []
    for row in sorted(records, key=lambda r: (r[2], r[0])):
        msg, flow, born, end, opened, due = row
        wave = flow >= len(flows)
        ok = _received_in_time(end, due, wave)
        info = _describe(row, flows)
        if born >= local.END or end > local.END + 5*local.SECOND or due-born != catalog[flow]["deadline_ns"]:
            raise ValueError(f"Receipt outside frozen horizon or business deadline: {msg}")
        if ok != _received_in_time(opened, due, wave):
            gate_flip_ids.append(dict(info, gated_end_ns=end, open_end_ns=opened))
        for phase in _periods_at(born):
            for group in (info["group"], "wave_all" if wave else "original"):
                data = counts[phase][group]
                data["generated"] += 1
                data["timely"] += int(ok)
            data = per_flow[phase][flow]
            data["generated"] += 1
            data["timely"] += int(ok)
            data["max_delay_ns"] = max(data["max_delay_ns"] or 0, end-born)
            streak[phase][flow] = 0 if ok else streak[phase][flow]+1
            data["longest_miss_run"] = max(data["longest_miss_run"], streak[phase][flow])
    return {"counts": counts, "per_flow": per_flow, "costs": costs, "counters": counters,
            "gate_flip_ids": gate_flip_ids}


def _compare(before, after, flows, catalog, before_cost, after_cost):
    if before.keys() != after.keys() or before_cost.keys() != after_cost.keys():
        raise ValueError("Paired arms have different message IDs or cost fields")
    result = {"gained": [], "lost": [],
              "cost_delta": {k: after_cost[k]-before_cost[k] for k in before_cost},
              "per_flow": {p: [{"gained": 0, "lost": 0} for _ in catalog] for p in PERIODS}}
    for msg, prior in before.items():
        new = after[msg]
        _, flow, born, end, opened, due = prior
        if (flow, born, due) != (new[1], new[2], new[5]):
            raise ValueError(f"Business input changed for {msg}")
        wave = flow >= len(flows)
        was, now = _received_in_time(end, due, wave), _received_in_time(new[3], due, wave)
        if was == now:
            continue
        label = "gained" if now else "lost"
        data = _describe(prior, flows)
        data.update(before_end_ns=end, after_end_ns=new[3], before_open_end_ns=opened, after_open_end_ns=new[4],
                    before_delay_ns=end-born, after_delay_ns=new[3]-born)
        result[label].append(data)
        for phase in _periods_at(born):
            result["per_flow"][phase][flow][label] += 1
    for label in ("gained", "lost"):
        result[label].sort(key=lambda r: (r["born_ns"], r["id"]))
    result["whole_path_protection"] = {}
    for phase in PERIODS:
        losses = [r for r in result["lost"] if phase in _periods_at(r["born_ns"])]
        result["whole_path_protection"][phase] = {
            "original_no_new_miss": not any(r["flow"] < len(flows) for r in losses),
            "noncollision_wave_no_new_miss": not any(r["group"] == "wave_other" for r in losses),
            "no_previously_timely_message_lost": not losses,
        }
    return result


def _collision_cases(seed, flows, indexes, comparisons):
    with LABELS.open(encoding="utf-8-sig", newline="") as src:
        labels = [r for r in csv.DictReader(src) if int(r["seed"]) == seed]
    charges = {int(r["collision_s"]): r for r in labels}
    expected = set(range(60, local.END//local.SECOND, 60))
    assert set(charges) == expected and len(labels) == len(expected)
    latest_count = sum(int(r["monitor_grants_at_least"]) == 28 for r in labels)
    assert latest_count == {1811: 15, 1812: 16}[seed]

    target_ids = defaultdict(list)
    for msg, flow, born, *rest in indexes["reference"].values():
        if flow >= len(flows) and _is_collision(born):
            target_ids[born//local.SECOND].append(msg)
    assert set(target_ids) == expected
    rows = []
    for sec in sorted(expected):
        ids = sorted(target_ids[sec], key=lambda m: indexes["reference"][m][1])
        assert [indexes["reference"][m][1]-len(flows) for m in ids] == [0, 1]
        history = charges[sec]
        car_lower = history["minimum_car_losses_if_double"]
        row = {"second": sec, "phase": _period(sec*local.SECOND),
               "historical_minimum_monitor_grants": int(history["monitor_grants_at_least"]),
               "historical_minimum_car_losses_if_double": int(car_lower) if car_lower else None,
               "historical_28_grant_target": int(history["monitor_grants_at_least"]) == 28, "arms": {}}
        for arm in ARMS:
            pair = []
            for msg in ids:
                _, flow, born, end, opened, due = indexes[arm][msg]
                pair.append({"id": msg, "gateway": flow-len(flows), "born_ns": born, "deadline_ns": due,
                             "end_ns": end, "open_end_ns": opened, "timely": end < due})
            losses = [] if arm == "reference" else comparisons[arm+"_vs_reference"]["lost"]
            whole = [r for r in losses if r["id"] not in ids]
            nearby = [r for r in whole if sec*local.SECOND <= r["born_ns"] < (sec+60)*local.SECOND]
            timely = sum(r["timely"] for r in pair)
            row["arms"][arm] = {
                "waves": pair, "timely": timely,
                "other_ids_lost_in_birth_window": [r["id"] for r in nearby],
                "original_ids_lost_in_birth_window": [r["id"] for r in nearby if r["flow"]<len(flows)],
                "other_wave_ids_lost_in_birth_window": [r["id"] for r in nearby if r["flow"]>=len(flows)],
                "double_without_other_window_loss": timely == 2 and not nearby,
                "double_without_other_normal_segment_loss": timely == 2 and all(r["period"]=="startup" for r in whole),
                "double_without_other_full_segment_loss": timely == 2 and not whole,
            }
        rows.append(row)
    return rows


def _collision_summary(rows):
    summary = {}
    for arm in ARMS:
        phases = {}
        for phase in ("normal", "first", "second"):
            selected = [r for r in rows if phase == "normal" or r["phase"] == phase]
            buckets = {}
            for group in ("all", "target_28", "outside_target"):
                subset = [r["arms"][arm] for r in selected if group == "all" or
                          r["historical_28_grant_target"] == (group == "target_28")]
                buckets[group] = {
                    "cases": len(subset), "timely_waves": sum(r["timely"] for r in subset),
                    "double": sum(r["timely"]==2 for r in subset),
                    **{k: sum(r[k] for r in subset) for k in ("double_without_other_window_loss",
                          "double_without_other_normal_segment_loss", "double_without_other_full_segment_loss")},
                }
            phases[phase] = buckets
        summary[arm] = phases
    return summary


def summarize_seed(seed, flows, arms):
    """Compare reference, wave-only and combined from simulation start through drain."""
    if set(arms) != set(ARMS):
        raise ValueError(f"Expected complete arms {ARMS}")
    frozen = json.loads(ARCHIVE.read_text(encoding="utf-8"))["results"][str(seed)]["arms"]["global_feedback"]
    repeated = local.summarize(*arms["reference"], flows)[0]
    for k in ("per_flow_and_period", "costs", "late_ids", "gate_identity_flips"):
        if frozen[k] != repeated[k]:
            raise ValueError(f"Continuous baseline does not reproduce archived {k}")
    catalog = _flow_catalog(flows)
    indexes = {k: prepare_reference(arms[k], flows).rows for k in ARMS}
    arm_scores = {k: _score_arm(*arms[k], flows, catalog) for k in ARMS}
    comparisons = {}
    for first, last in COMPARISONS:
        key = f"{last}_vs_{first}"
        comparisons[key] = _compare(indexes[first], indexes[last], flows, catalog, arms[first][1], arms[last][1])
        for phase in PERIODS:
            for i, delta in enumerate(comparisons[key]["per_flow"][phase]):
                a, b = (arm_scores[k]["per_flow"][phase][i] for k in (first,last))
                assert a["generated"] == b["generated"]
                assert b["timely"]-a["timely"] == delta["gained"]-delta["lost"]
    cases = _collision_cases(seed, flows, indexes, comparisons)
    return {"seed": seed, "flow_catalog": catalog, "arms": arm_scores, "comparisons": comparisons,
            "collision_cases": cases, "collision_summary": _collision_summary(cases)}
