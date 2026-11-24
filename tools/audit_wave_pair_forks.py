"""Compare a single collision fork with a complete global-feedback reference replay."""
from collections import Counter
from dataclasses import dataclass
from itertools import takewhile, zip_longest

from .compare_vibration_service import END, SECOND


@dataclass
class Reference:
    rows: dict
    flows: list
    costs: dict
    counts: Counter
    timely: Counter


def _period(born):
    return "startup" if born < SECOND // 2 else "normal"


def _timely(end, deadline, wave):
    return end < deadline if wave else end <= deadline


def _flow_fields(flow, flows):
    if flow >= len(flows):
        return "wave", "Vibration", flow - len(flows)
    item = flows[flow]
    kind = item["kind"]
    group = "original_periodic" if kind in {"PressStatistics", "AGVStatusReport"} else "original_other"
    return group, kind, item["gateway"]


def prepare_reference(reference_run, flows):
    records, costs, _ = reference_run
    rows = {}
    counts, timely = Counter(), Counter()
    for row in records:
        msg, flow, born, end, opened, due = row
        if msg in rows or not 0 <= flow < len(flows)+2 or not 0 <= born < END:
            raise ValueError(f"Invalid reference receipt {msg}")
        if due <= born or min(end, opened) < born:
            raise ValueError(f"Invalid reference clocks at {msg}")
        key = _period(born), _flow_fields(flow, flows)[0]
        counts[key] += 1
        timely[key] += int(_timely(end, due, flow >= len(flows)))
        rows[msg] = row
    return Reference(rows, flows, dict(costs), counts, timely)


def _compare_prior_grants(before, after, cut):
    if before is None and after is None:
        return None
    if before is None or after is None:
        raise ValueError("Need both grant journals to verify the prefix")
    # Journals are in issue order, with cut_ns as the first field.
    count = 0
    predicate = lambda row: row[0] < cut
    for a,b in zip_longest(takewhile(predicate,before), takewhile(predicate,after)):
        if a != b:
            raise ValueError(f"Pre-fork grant mismatch at cut {cut}: {a} vs {b}")
        count += 1
    return count


def audit_fork(reference, fork_run, collision_s, *, baseline_grants=None, fork_grants=None):
    """Audit all returned receipts through drain; optional journals are ordered (cut_ns, ...) tuples."""
    if collision_s not in range(60, END//SECOND, 60):
        raise ValueError(f"Unexpected collision second {collision_s}")
    cut = collision_s*SECOND
    records, costs, _ = fork_run
    if costs.keys() != reference.costs.keys():
        raise ValueError("Cost schema changed across the paired arms")
    if len(records) != len(reference.rows):
        raise ValueError("Receipt denominators differ")
    flows = reference.flows
    seen = set()
    gained, lost, target = [], [], []
    timing = Counter()
    outcome_deltas = Counter()
    gate_flip_counts = Counter()
    changed_flows = {}
    gated_prefix = open_prefix = 0
    last_difference = None
    for row in records:
        msg, flow, born, end, opened, due = row
        if msg in seen or msg not in reference.rows:
            raise ValueError(f"Unpaired or duplicate ID {msg}")
        seen.add(msg)
        old = reference.rows[msg]
        prior_end, prior_open = old[3:5]
        if old[1] != flow or old[2] != born or old[5] != due or min(end,opened) < born:
            raise ValueError(f"Original source or clocks changed for ID {msg}")
        if min(prior_end,end) <= cut:
            if prior_end != end:
                raise ValueError(f"Gated receipt changed before fork for ID {msg}")
            gated_prefix += 1
        if min(prior_open,opened) <= cut:
            if prior_open != opened:
                raise ValueError(f"Open receipt changed before fork for ID {msg}")
            open_prefix += 1
        wave = flow >= len(flows)
        was, now = _timely(prior_end,due,wave), _timely(end,due,wave)
        gate_flip_counts["before"] += was != _timely(prior_open,due,wave)
        gate_flip_counts["after"] += now != _timely(opened,due,wave)
        is_target = born == cut and wave
        if was != now or is_target:
            group, kind, gateway = _flow_fields(flow,flows)
            entry = {
                "id":msg, "flow":flow, "gateway":gateway, "kind":kind, "group":group,
                "period":_period(born), "born_ns":born, "deadline_ns":due,
                "before_end_ns":prior_end, "after_end_ns":end, "before_delay_ns":prior_end-born,
                "after_delay_ns":end-born, "before_timely":was, "after_timely":now, "target":is_target,
            }
            if is_target:
                target.append(entry)
            if was != now:
                (gained if now else lost).append(entry)
                key = _period(born), group
                outcome_deltas[key] += int(now) - int(was)
                flow_delta = changed_flows.setdefault(flow, {"kind":kind, "gateway":gateway,"gained":0,"lost":0})
                flow_delta["gained" if now else "lost"] += 1
        if end != prior_end:
            timing["earlier" if end < prior_end else "later"] += 1
            if max(prior_end,end) > (last_difference or -1):
                last_difference = max(prior_end,end)
    if len(target)!=2 or {r["gateway"] for r in target}!={0,1}:
        raise ValueError(f"Expected both target waveforms at {collision_s} s")
    totals = {}
    for (period,group),num in reference.counts.items():
        before = reference.timely[period,group]
        totals.setdefault(period,{})[group] = {
            "generated":num,"timely_before":before,"timely_after": before+outcome_deltas[period,group]
        }
    return {
        "collision_s":collision_s, "target_waves":sorted(target,key=lambda e:e["gateway"]),
        "target_timely_before":sum(e["before_timely"] for e in target),
        "target_timely_after":sum(e["after_timely"] for e in target),
        "gained":gained, "lost":lost, "original_lost":[e for e in lost if e["group"]!="wave"],
        "other_wave_lost":[e for e in lost if e["group"]=="wave" and not e["target"]],
        "totals_by_period":totals, "changed_flows":changed_flows,
        "cost_delta":{k:costs[k]-v for k,v in reference.costs.items()},
        "gate_open_identity_flips":dict(gate_flip_counts),
        "gated_arrival_times":{
            "earlier":timing["earlier"],"later":timing["later"],
            "unchanged":len(seen)-sum(timing.values()),"last_different_arrival_ns":last_difference
        },
        "prefix":{"matched_gated_receipts":gated_prefix,"matched_open_receipts":open_prefix,
                  "matched_grants":_compare_prior_grants(baseline_grants,fork_grants,cut)},
    }
