"""Compare the three paid-resource replay arms against the full, shared message source."""

import csv
import json
from pathlib import Path

import numpy as np

from audit_vibration_service_interval import (
    ART, PHASES, phase_code, press_pairs, read_receipts, source, subset,
)


OUT = ART / "vibration_grant_cost_v1"
FROZEN = ART / "vibration_service_interval_v1"
ARMS = ("calendar", "last_issue", "public_fit")
METRICS = (
    "grants", "empty_grants", "positive_SR", "PUSCH_PRB_symbols_granted", "used_IP_B",
    "CCE_charged", "BSR_B_in_TB", "extra_feedback_bytes", "srs_PRB_symbols",
    "PUCCH_SR_PRB_symbols_reserved", "PUSCH_PRB_symbols_available", "CCE_available",
)


def write_rows(filename, rows, fields=None):
    with (OUT / filename).open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def count(mask):
    return int(np.count_nonzero(mask))


def score(columns):
    c, h, f = columns
    rescued = ~c & h
    return dict(
        total=len(c), calendar=count(c), last_issue=count(h), public_fit=count(f),
        gained_vs_last=count(f & ~h), lost_vs_last=count(h & ~f),
        gained_vs_calendar=count(f & ~c), lost_vs_calendar=count(c & ~f),
        previous_rescues=count(rescued), previous_rescues_retained=count(rescued & f),
        previous_losses=count(c & ~h), previous_losses_recovered=count(c & ~h & f),
    )


def aggregate(rows, keys):
    return {k:sum(r[k] for r in rows) for k in keys}


def read_costs(seed):
    by_arm = {}
    for arm in ARMS:
        folder = OUT / str(seed) / arm
        with (folder / "interval_phases.csv").open(encoding="utf-8-sig") as f:
            raw = {r["phase"]:{k:int(r[k]) for k in METRICS} for r in csv.DictReader(f)}
        assert set(raw) == {"startup", "discovery", "validation", "drain"}
        total = json.loads((folder / "costs.json").read_text(encoding="utf-8-sig"))
        assert aggregate(raw.values(), METRICS) == {k:total[k] for k in METRICS}
        if arm != "public_fit":
            with (FROZEN / str(seed) / arm / "interval_phases.csv").open(encoding="utf-8-sig") as f:
                assert raw == {r["phase"]:{k:int(r[k]) for k in METRICS} for r in csv.DictReader(f)}
        raw["normal"] = aggregate([raw["discovery"],raw["validation"]], METRICS)
        raw["whole_including_drain"] = {k:total[k] for k in METRICS}
        by_arm[arm] = raw
    rows = []
    for phase in by_arm["calendar"]:
        for metric in METRICS:
            c,h,f = [by_arm[a][phase][metric] for a in ARMS]
            if metric in ("srs_PRB_symbols","PUCCH_SR_PRB_symbols_reserved","PUSCH_PRB_symbols_available","CCE_available"):
                assert c == h == f
            rows.append(dict(seed=seed, phase=phase, metric=metric, calendar=c, last_issue=h,
                             public_fit=f, public_fit_minus_last=f-h, public_fit_minus_calendar=f-c))
    return rows


def check_protocol(short, kinds, costs):
    summaries = []
    for p in short:
        if p["phase"] not in ("normal","validation"):
            continue
        key = (p["seed"],p["phase"])
        business = [r for r in kinds if (r["seed"],r["phase"])==key]
        wave_and_stats = [r for r in business if r["kind"] in ("Vibration","PressStatistics")]
        assert len(wave_and_stats) == 2
        protected = [r for r in business if r["kind"] not in ("Vibration","PressStatistics","PressState")]
        area, = [r for r in costs if (r["seed"],r["phase"])==key and r["metric"]=="PUSCH_PRB_symbols_granted"]
        gap = area["last_issue"] - area["calendar"]
        assert gap > 0
        checks = dict(
            no_previously_timely_press_pair_lost=(p["lost_vs_last"] == 0),
            all_waves_and_statistics_timely=all(r["public_fit"]==r["total"] for r in wave_and_stats),
            no_new_other_control_misses=all(r["lost_vs_last"]==0 for r in protected),
            granted_area_strictly_reduced=(area["public_fit"] < area["last_issue"]),
        )
        summaries.append(dict(seed=p["seed"], phase=p["phase"], **checks, all_pass=all(checks.values()),
                              prior_rescues_total=p["previous_rescues"],
                              prior_rescues_kept=p["previous_rescues_retained"],
                              area_original_penalty=gap, area_saved_vs_last=area["last_issue"]-area["public_fit"],
                              fraction_of_penalty_saved=(area["last_issue"]-area["public_fit"])/gap))
    return summaries


def score_seed(seed, src, due, catalog, groups, pairs):
    ends = [read_receipts(OUT / str(seed) / a, src, due) for a in ARMS]
    for arm, end in zip(ARMS[:2], ends[:2]):
        original = read_receipts(FROZEN / str(seed) / arm, src, due)
        assert np.array_equal(original, end), (seed, arm, "frozen TSN delivery time mismatch")
        del original
    timely = [(end <= due) & ((src["flow"] < 48) | (end < due)) for end in ends]
    flows, messages, pair_scores, late_pairs = [], [], [], []
    for flow, idx in enumerate(groups):
        phases = phase_code(src["born"][idx])
        info = catalog[flow]
        for phase in PHASES:
            g = idx[subset(phases,phase)]
            durations = {f"{arm}_longest_ns":int((end[g]-src["born"][g]).max()) if len(g) else None
                         for arm,end in zip(ARMS,ends)}
            flows.append(dict(seed=seed, phase=phase, flow=flow, gateway=info["gateway"],
                              kind=info["kind"], receiver=info["dst"], **score([t[g] for t in timely]), **durations))
    changed = (timely[0] != timely[1]) | (timely[1] != timely[2])
    for i in np.flatnonzero(changed):
        flow = int(src["flow"][i])
        info = catalog[flow]
        r = dict(seed=seed, phase=PHASES[int(phase_code(src["born"][i]))], flow=flow, kind=info["kind"],
                 gateway=info["gateway"], receiver=info["dst"], id=int(src["id"][i]),
                 born_ns=int(src["born"][i]), due_ns=int(due[i]))
        for arm,t,end in zip(ARMS,timely,ends):
            r.update({arm+"_timely":int(t[i]), arm+"_end_ns":int(end[i])})
        messages.append(r)
    for gateway, ix,jx,born in pairs:
        phases = phase_code(born)
        both = [t[ix] & t[jx] for t in timely]
        for phase in PHASES:
            mask = subset(phases,phase)
            pair_scores.append(dict(seed=seed, phase=phase, gateway=gateway, **score([t[mask] for t in both])))
        for n in np.flatnonzero(~both[0] | ~both[1] | ~both[2]):
            r = dict(seed=seed, phase=PHASES[phases[n]], gateway=gateway)
            for arm,t in zip(ARMS,both):
                r[arm+"_pair_timely"] = int(t[n])
            for k, i in enumerate((ix[n],jx[n]),1):
                r.update({f"id{k}":int(src["id"][i]), f"receiver{k}":catalog[int(src["flow"][i])]["dst"],
                          f"born{k}_ns":int(src["born"][i]), f"due{k}_ns":int(due[i])})
                for arm,end in zip(ARMS,ends):
                    r[f"{arm}_end{k}_ns"] = int(end[i])
            late_pairs.append(r)
    return flows,messages,pair_scores,late_pairs


def main():
    catalog, src, due, groups = source()
    pairs = press_pairs(catalog, src, groups)
    flows, messages, pair_scores, late_pairs, costs = [],[],[],[],[]
    for seed in (1811,1812):
        batch = score_seed(seed,src,due,catalog,groups,pairs)
        for rows, extra in zip((flows,messages,pair_scores,late_pairs),batch):
            rows.extend(extra)
        costs.extend(read_costs(seed))
    write_rows("flows.csv",flows)
    write_rows("changed_messages.csv",messages)
    write_rows("press_pair_scores.csv",pair_scores)
    write_rows("late_pairs.csv",late_pairs)
    write_rows("resource_deltas.csv",costs)
    keys = [k for k in pair_scores[0] if k not in ("seed","phase","gateway")]
    short, kinds = [], []
    for seed in (1811,1812):
        for phase in PHASES:
            selected = [r for r in pair_scores if (r["seed"],r["phase"]) == (seed,phase)]
            short.append(dict(seed=seed, phase=phase, **aggregate(selected,keys)))
            for kind in sorted({f["kind"] for f in catalog}):
                selected = [r for r in flows if (r["seed"],r["phase"],r["kind"]) == (seed,phase,kind)]
                kinds.append(dict(seed=seed, phase=phase, kind=kind, **aggregate(selected,keys)))
    archived = json.loads((FROZEN/"outcomes.json").read_text(encoding="utf-8"))["paired"]
    for r, ref in zip(short,archived,strict=True):
        assert all(r[k]==ref[k] for k in ("seed","phase","total"))
        assert (r["calendar"],r["last_issue"],r["previous_rescues"],r["previous_losses"]) == (
            ref["calendar_timely"],ref["last_issue_timely"],ref["gained"],ref["lost"])
    write_rows("paired_summary.csv",short)
    write_rows("kind_scores.csv",kinds)
    checks = check_protocol(short,kinds,costs)
    (OUT/"delivery_validation.json").write_text(json.dumps(dict(
        source_ids_per_arm=len(src), press_pairs_per_arm=sum(len(i) for _,i,_,_ in pairs),
        frozen_receipt_end_times_matched=4 * len(src), frozen_cost_phases_matched=16,
        protocol_checks=checks, all_pass=all(r["all_pass"] for r in checks)),indent=2)+"\n",encoding="utf-8")
    print(json.dumps(checks,ensure_ascii=False))


if __name__ == "__main__":
    main()
