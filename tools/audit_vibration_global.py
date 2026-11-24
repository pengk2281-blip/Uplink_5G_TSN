"""Pair complete TSN receipts for the two global rules and the frozen link reference."""
from .compare_vibration_service import END, SECOND, summarize


ARMS = ("wave_link", "global_calendar", "global_feedback")
PERIODS = ("startup", "first", "second", "normal")
GROUPS = ("original", "original_periodic", "original_other", "wave_all",
          "wave_collision", "wave_other")


def _period(born):
    if born < SECOND // 2:
        return "startup"
    return "first" if born < END // 2 else "second"


def _is_collision(born):
    return 0 < born < END and born % (60 * SECOND) == 0


def _describe(row, flows):
    msg, flow, born, _, _, due = row
    if flow < len(flows):
        spec = flows[flow]
        kind, gateway = spec["kind"], spec["gateway"]
        group = "original_periodic" if kind in {"AGVStatusReport", "PressStatistics"} else "original_other"
    else:
        kind, gateway = "Vibration", flow - len(flows)
        group = "wave_collision" if _is_collision(born) else "wave_other"
    return {"id": msg, "flow": flow, "kind": kind, "gateway": gateway, "group": group,
            "born_ns": born, "deadline_ns": due, "period": _period(born)}


def _received_in_time(end, due, monitor):
    return end < due if monitor else end <= due


def _gains_and_losses(before, after, flows):
    changes = {"gained": [], "lost": []}
    for msg, first in before.items():
        second = after[msg]
        monitor = first[1] >= len(flows)
        ok = _received_in_time(first[3], first[5], monitor)
        now_ok = _received_in_time(second[3], second[5], monitor)
        if ok != now_ok:
            entry = _describe(first, flows)
            entry.update(before_delay_ns=first[3] - first[2], after_delay_ns=second[3] - second[2])
            changes["gained" if now_ok else "lost"].append(entry)
    return changes


def audit(seed, per_arm, flows, archived_seed):
    """Return (JSON summary, flat list of 38 paired waveform observations)."""
    references = archived_seed["arms"]
    nflows = len(flows)
    index = {}
    arms = {}
    controls = {}
    for arm in ARMS:
        records, costs, counters = per_arm[arm]
        index[arm] = {r[0]: r for r in records}
        if len(index[arm]) != len(records):
            raise ValueError(f"Duplicate receipts in {arm}")
        if index[arm].keys() != index["wave_link"].keys():
            raise ValueError(f"Input IDs differ in {arm}")
        summary, _, _ = summarize(records, costs, counters, flows)
        if arm == "wave_link":
            for field in ("per_flow_and_period", "late_ids", "gate_identity_flips"):
                if summary[field] != references[arm][field]:
                    raise ValueError(f"Frozen link reference diverged in {field}")
            for field, value in references[arm]["costs"].items():
                if costs[field] != value:
                    raise ValueError(f"Frozen link cost changed in {field}")
        counts = {period: {group: {"timely": 0, "received": 0} for group in GROUPS}
                  for period in PERIODS}
        gate_flips = []
        old_changes = {"gained": [], "lost": []}
        timely_waves = {0: [], 1: []}
        original_counts = {}
        old_late = references["vehicle_first"]["late_ids"]
        for msg, row in index[arm].items():
            base = index["wave_link"][msg]
            _, flow, born, end, opened, due = row
            if (flow, born, due) != (base[1], base[2], base[5]):
                raise ValueError(f"Changed business source for {msg}")
            if not (0 <= born < END and born <= min(end, opened) and due > born):
                raise ValueError(f"Invalid receipt clock for {msg}")
            monitor = flow >= nflows
            info = _describe(row, flows)
            period = info["period"]
            ok = _received_in_time(end, due, monitor)
            open_ok = _received_in_time(opened, due, monitor)
            if ok != open_ok:
                gate_flips.append(dict(info, gated_ns=end, open_ns=opened))
            for label in ([period] if period == "startup" else [period, "normal"]):
                for group in (info["group"], "wave_all" if monitor else "original"):
                    bucket = counts[label][group]
                    bucket["received"] += 1
                    bucket["timely"] += int(ok)
            if monitor:
                if ok:
                    timely_waves[info["gateway"]].append(end)
            else:
                key = f"{flow}:{period}"
                original_counts[key] = original_counts.get(key, 0) + 1
                ref_miss = old_late.get(str(msg))
                if ref_miss and (ref_miss["flow"], ref_miss["born_ns"], ref_miss["due_ns"]) != (flow, born, due):
                    raise ValueError(f"No-monitor source mismatch at {msg}")
                if ok != (ref_miss is None):
                    entry = dict(info, after_delay_ns=end-born)
                    if ref_miss:
                        entry["before_delay_ns"] = ref_miss["end_ns"]-born
                    old_changes["gained" if ok else "lost"].append(entry)
        if original_counts != {k: v["received"] for k, v in references["vehicle_first"]["per_flow_and_period"].items()}:
            raise ValueError("Original per-flow denominators changed versus the archived no-monitor reference")
        if not all(int(msg) in index[arm] for msg in old_late):
            raise ValueError("A no-monitor missed message is absent")
        controls[arm] = old_changes
        arms[arm] = {
            "counts": counts, "costs": costs, "decision_counters": counters,
            "per_flow_and_period": summary["per_flow_and_period"],
            "late_ids": summary["late_ids"], "gate_identity_flips": len(gate_flips),
            "gate_flip_ids": gate_flips, "maximum_gap_between_timely_wave_receipts_ns": {}
        }
        for gw, arrival in timely_waves.items():
            arrival.sort()
            arms[arm]["maximum_gap_between_timely_wave_receipts_ns"][gw] = max(
                (later-earlier for earlier, later in zip(arrival, arrival[1:])), default=None)
    comparisons = {}
    for first, second in ((ARMS[0], ARMS[1]), (ARMS[0], ARMS[2]), (ARMS[1], ARMS[2])):
        comparisons[f"{second}_vs_{first}"] = _gains_and_losses(index[first], index[second], flows)
    ledger = []
    collision_keys = set()
    for msg, row in index["wave_link"].items():
        _, flow, born, _, _, due = row
        if flow < nflows or not _is_collision(born):
            continue
        gateway = flow - nflows
        collision_keys.add((born, gateway))
        entry = {"seed": seed, "id": msg, "born_ns": born, "gateway": gateway, "deadline_ns": due}
        for arm in ARMS:
            end = index[arm][msg][3]
            entry.update({f"{arm}_end_ns": end, f"{arm}_delay_ns": end-born,
                          f"{arm}_timely": end < due})
        ledger.append(entry)
    expected = {(t, gw) for t in range(60*SECOND, END, 60*SECOND) for gw in (0, 1)}
    if collision_keys != expected or len(ledger) != len(expected):
        raise ValueError("Collision ledger does not contain one waveform per station at all 19 times")
    ledger.sort(key=lambda row: (row["born_ns"], row["gateway"]))
    return {"arms": arms, "comparisons": comparisons,
            "original_changes_vs_no_monitor": controls}, ledger
