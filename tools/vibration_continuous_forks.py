"""Paired, one-choice replay of a public balance vs another requested workcell.

The scheduler is supplied by the continuous-run driver. Cases are sampled from
its action journal before consulting the scored outcomes.
"""
import csv
import gzip
from collections import Counter, defaultdict
from pathlib import Path

from tools.audit_wave_pair_forks import prepare_reference
from tools.compare_vibration_service import END, SECOND


GRANT_FIELDS = ("cut_ns", "order", "chosen", "pos", "first_prb", "width", "capacity_ip")
OBSERVATION_FIELDS = (
    "mask", "alternative", "alternative_public_ns", "short_gateway", "short_mask",
    "short_public_ns", "short_sample_ns", "short_estimate", "alternative_stat_due_ns",
    "alternative_stat_lower", "alternative_stat_upper", "alternative_stat_pending",
    "wave_window", "dual_admitted", "short_serial", "short_first_cut_ns",
    "short_last_empty_ns", "short_large_release_ns",
)


def read_actions(source):
    if isinstance(source, (str, Path)):
        path = Path(source)
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rt", encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                yield {key:int(value) for key,value in row.items()}
    else:
        for row in source:
            yield row if isinstance(row["cut_ns"], int) else {key:int(value) for key,value in row.items()}


def grant(row):
    return tuple(row[key] for key in GRANT_FIELDS)


def select_cases(rows):
    physical = []
    batches = defaultdict(list)
    pools = defaultdict(list)
    count_normal = Counter()
    for row in read_actions(rows):
        cut = row["cut_ns"]
        g = grant(row)
        if physical and g[:2] <= physical[-1][:2]:
            raise ValueError("Physical grant journal is not chronological")
        if row["forced"]:
            raise ValueError("Unexpected forced grant on the continuous reference")
        physical.append(g)
        batches[cut].append(g)
        if cut < SECOND//2 or cut >= END or row["short_gateway"] < 0:
            continue
        if row["chosen"] != row["short_gateway"]:
            count_normal["balance_visible_but_other_chosen"] += 1
            continue
        if row["chosen"] == row["alternative"]:
            count_normal["same_gateway_wins_without_continuation"] += 1
            continue
        if not 0 <= row["alternative"] < 9:
            count_normal["different_nonpress_alternative"] += 1
            continue
        assert row["mask"] & (1 << row["chosen"]) and row["mask"] & (1 << row["alternative"])
        assert 0 <= row["short_public_ns"] < cut and 0 <= row["alternative_public_ns"] < cut
        assert row["short_estimate"] > 0
        half = 1 if cut < 600*SECOND else 2
        positive = (0 <= cut < row["alternative_stat_due_ns"]
                    and row["alternative_stat_lower"] > row["alternative_stat_pending"])
        pools[(half,positive)].append((len(physical)-1,row))
        count_normal["different_press_alternative"] += 1
    summary, selected = {}, []
    for half in (1,2):
        for positive in (False,True):
            pool = pools[(half,positive)]
            size = min(3,len(pool))
            indices = ([i*(len(pool)-1)//(size-1) for i in range(size)]
                       if size > 1 else list(range(size)))
            name = f"half_{half}_confirmed_unbooked_statistics_{int(positive)}"
            selected.extend((name,*pool[i]) for i in indices)
            summary[name] = {
                "opportunities":len(pool), "distinct_batches":len({r["cut_ns"] for _,r in pool}),
                "unexamined_opportunities":len(pool)-size,
                "order_0_another_grant_can_follow":sum(r["order"]==0 for _,r in pool),
                "order_1_last_grant":sum(r["order"]==1 for _,r in pool),
                "distinct_balance_reports":len({(r["short_gateway"],r["short_sample_ns"]) for _,r in pool}),
                "peer_served_in_same_batch_on_continuation_path":sum(
                    any(g[2] == row["alternative"] for g in batches[row["cut_ns"]]) for _,row in pool),
                "peer_served_later_in_same_batch":sum(
                    any(g[1]>row["order"] and g[2]==row["alternative"] for g in batches[row["cut_ns"]])
                    for _,row in pool),
                "selected_indices_zero_based":indices,
            }
    return physical, batches, sorted(selected,key=lambda item:item[1]), summary, count_normal


def fork_grants(source, base_physical, batch, index, action):
    cut, order, chosen = action["cut_ns"], action["order"], action["chosen"]
    alternative = action["alternative"]
    fork_batch = []
    next_issued = {}
    override = None
    forced_count = 0
    for j,row in enumerate(read_actions(source)):
        physical = grant(row)
        if j < index and physical != base_physical[j]:
            raise ValueError(f"Grant mismatch at/before the paired prefix, row {j}")
        if j == index:
            if physical[:3] != (cut,order,alternative) or not row["forced"]:
                raise ValueError("The counterfactual did not change exactly the registered gateway")
            for key in OBSERVATION_FIELDS:
                if row[key] != action[key]:
                    raise ValueError(f"Public observation differs at fork: {key}")
            override = physical
        forced_count += int(bool(row["forced"]))
        if physical[0] == cut:
            fork_batch.append(physical)
        if physical[0] >= cut and physical[2] in (chosen,alternative):
            next_issued.setdefault(physical[2], physical[0])
    assert forced_count == 1 and override is not None
    return {
        "matched_pre_action_grants":index, "grant_fields":GRANT_FIELDS,
        "continuation_batch":batch, "alternative_batch":fork_batch,
        "same_gateway_multiset":Counter(g[2] for g in batch)==Counter(g[2] for g in fork_batch),
        "next_grant_to_short_after_alternative_ns":next_issued.get(chosen),
    }


def compare_receipts(reference, run, cut):
    records,costs,_ = run
    flows = reference.flows
    if len(records)!=len(reference.rows) or costs.keys()!=reference.costs.keys():
        raise ValueError("Denominator or costing schema changed at fork")
    seen = set()
    gained,lost = [],[]
    status_counts = defaultdict(Counter)
    prefix_gated = prefix_open = 0
    for row in records:
        mid,flow,born,end,opened,due = row
        if mid in seen or mid not in reference.rows:
            raise ValueError(f"Unpaired receipt {mid}")
        seen.add(mid)
        prior = reference.rows[mid]
        old_end,old_open = prior[3:5]
        if row[1:3] != prior[1:3] or due!=prior[5] or min(end,opened)<born:
            raise ValueError(f"Changed source or invalid clocks for {mid}")
        if min(old_end,end)<=cut:
            assert old_end==end
            prefix_gated+=1
        if min(old_open,opened)<=cut:
            assert old_open==opened
            prefix_open+=1
        monitor = flow>=len(flows)
        group = "wave" if monitor else "original"
        old_ok = old_end<due if monitor else old_end<=due
        new_ok = end<due if monitor else end<=due
        counts=status_counts[group]
        counts["generated"]+=1
        counts["continuation_timely"]+=int(old_ok)
        counts["alternative_timely"]+=int(new_ok)
        if old_ok!=new_ok:
            entry={"id":mid,"flow":flow,"kind":"Vibration" if monitor else flows[flow]["kind"],
                   "gateway":flow-len(flows) if monitor else flows[flow]["gateway"],
                   "born_ns":born,"deadline_ns":due,"continuation_end_ns":old_end,
                   "alternative_end_ns":end,"continuation_open_end_ns":old_open,"alternative_open_end_ns":opened}
            (gained if old_ok else lost).append(entry)
    if gained and lost:
        direction="mixed_timely_identities"
    elif gained:
        direction="only_continuation_rescues"
    elif lost:
        direction="only_alternative_rescues"
    else:
        direction="same_timely_identities"
    return {
        "direction_on_timely_identity":direction, "gained_by_continuation":gained,
        "gained_by_alternative":lost, "totals":dict(status_counts),
        "matched_pre_cut_gated_receipts":prefix_gated, "matched_pre_cut_open_receipts":prefix_open,
        "cost_delta_continuation_minus_alternative":{k:reference.costs[k]-costs[k] for k in costs},
    }


def audit_seed(seed, flows, base_run, actions, run_fork):
    """run_fork(cut_ns, order, alternative_gateway) returns (local run triple, grant journal)."""
    reference = prepare_reference(base_run,flows)
    physical,batches,selected,strata,normal_counts = select_cases(actions)
    cases = []
    by_direction=defaultdict(list)
    for stratum,index,row in selected:
        cut,order,alt = row["cut_ns"],row["order"],row["alternative"]
        branch,journal = run_fork(cut,order,alt)
        paired = fork_grants(journal,physical,batches[cut],index,row)
        result = compare_receipts(reference,branch,cut)
        by_direction[result["direction_on_timely_identity"]].append([cut,order])
        cases.append({"cut_ns":cut, "order":order, "stratum":stratum, "public_at_choice":row,
                      "physical":paired, "receipts":result})
    return {"seed":seed,"source_seconds":END//SECOND,"normal_action_counts":dict(normal_counts),
            "sampling_strata":strata,"direction_by_choice":dict(by_direction),"cases":cases}
