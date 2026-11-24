"""Score the five registered joint windows using endpoint receipts and pre-grant observations."""

import csv
import gzip
import json
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1] / "r20_6g_tsn" / "artifacts"
OUT = ROOT / "vibration_five_windows_v1"
SECOND = 1_000_000_000
MS = 1_000_000
STEP = 5 * MS
WINDOWS = (17100, 24240, 24840, 36780, 44340)


def records(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8-sig", newline="") as stream:
        yield from csv.DictReader(stream)


def numbers(path):
    for row in records(path):
        yield {k: int(v) for k, v in row.items()}


def csv_table(name, rows):
    with (OUT / name).open("w", encoding="utf-8-sig", newline="") as stream:
        out = csv.DictWriter(stream, fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)


def original_candidates():
    cases = defaultdict(dict)
    for row in records(ROOT / "vibration_time_coverage_v1" / "joint_multi_cuts.csv"):
        if row["segment"] != "rest":
            continue
        cycle = WINDOWS[int(row["episode"]) - 1]
        cut = round(float(row["cut_s"]) * SECOND)
        events = json.loads(row["short_events"])
        assert cycle * SECOND <= cut < cycle * SECOND + 100 * MS
        cases[cycle][cut] = events
    assert list(cases) == list(WINDOWS) and sum(map(len, cases.values())) == 23
    return cases


def category(row, flow_catalog):
    return flow_catalog[row["flow"]]["kind"]


def on_time(row, flow_catalog):
    if category(row, flow_catalog) == "Vibration":
        return row["end_ns"] < row["deadline_ns"]
    return row["end_ns"] <= row["deadline_ns"]


def read_observer(folder, name):
    path = folder / (name + ".csv.gz")
    if not path.exists():
        path = folder / (name + ".csv")
    return records(path)


def receipt_stage(row, cut, queued_ids):
    if row["born_ns"] > cut:
        stage = "not_born"
    elif row["end_ns"] <= cut:
        stage = "endpoint_done"
    elif row["radio_end_ns"] <= cut:
        stage = "radio_done_before_endpoint"
    elif row["final_cut_ns"] < cut:
        stage = "final_grant_already_booked"
    else:
        stage = "waiting_for_radio_service"
    assert (row["id"] in queued_ids) == (stage == "waiting_for_radio_service")
    return stage


def analyze(seed, cases, catalog):
    folder = OUT / str(seed)
    grants = defaultdict(list)
    for row in numbers(folder / "grants.csv.gz"):
        grants[row["cut_ns"]].append(row)
    checks = {c - STEP for cuts in cases.values() for c in cuts}
    checks.update(c for cuts in cases.values() for c in cuts)
    public = defaultdict(dict)
    for row in read_observer(folder, "five_public"):
        cut, gw = int(row["cut_ns"]), int(row["gateway"])
        if cut in checks:
            public[cut][gw] = row
    queues = defaultdict(dict)
    for row in read_observer(folder, "five_queue"):
        cut = int(row["cut_ns"])
        if cut in checks:
            queues[cut][int(row["id"])] = {k: int(v) for k, v in row.items()}
    receipts = list(numbers(folder / "receipts.csv.gz"))
    receipts_by_id = {r["id"]: r for r in receipts}
    assert len(receipts_by_id) == len(receipts)
    score_rows, short_rows, batch_rows, cases_summary = [], [], [], []
    for cycle, cuts in cases.items():
        release = cycle * SECOND
        first = min(cuts)
        events = cuts[first]
        short_ids = {i for e in events for i in e["ids"]}
        targets = [receipts_by_id[i] for i in sorted(short_ids)]
        periodics = [r for r in receipts if r["born_ns"] == release and category(r, catalog) in ("Vibration", "PressStatistics")]
        waves = [r for r in periodics if category(r, catalog) == "Vibration"]
        stats = [r for r in periodics if category(r, catalog) == "PressStatistics"]
        assert len(targets) == 4 and len(waves) == 2 and len(stats) == 9
        associated = [r for r in receipts if release - 500 * MS <= r["born_ns"] < release + SECOND]
        assert (short_ids | {r["id"] for r in periodics}).issubset(r["id"] for r in associated)
        for row in sorted(associated, key=lambda r: (r["born_ns"], r["id"])):
            score_rows.append(dict(seed=seed, cycle_s=cycle, id=row["id"], flow=row["flow"], gateway=row["gateway"],
                                   kind=category(row, catalog), target_short=int(row["id"] in short_ids),
                                   timely=int(on_time(row, catalog)), born_ns=row["born_ns"], deadline_ns=row["deadline_ns"],
                                   first_cut_ns=row["first_cut_ns"], final_cut_ns=row["final_cut_ns"],
                                   radio_end_ns=row["radio_end_ns"], end_ns=row["end_ns"], open_end_ns=row["open_end_ns"]))
        count = Counter()
        for cut in [first - STEP, *sorted(cuts)]:
            obs, queue = public[cut], queues[cut]
            assert len(obs) == 17
            planned = sorted(grants[cut], key=lambda r: r["order"])
            assert len(planned) <= 2
            if planned:
                assert int(planned[0]["mask"]) == sum(1 << gw for gw, v in obs.items() if int(v["eligible"]))
            air_waiting_short, distinct_short = [], []
            arrived = []
            for event in events:
                gw = event["gateway"]
                rows = [receipts_by_id[i] for i in event["ids"]]
                stages = [receipt_stage(r, cut, queue) for r in rows]
                if "waiting_for_radio_service" in stages:
                    air_waiting_short.append(gw)
                    if int(obs[gw]["eligible"]):
                        distinct_short.append(gw)
                if all(s == "endpoint_done" for s in stages):
                    arrived.append(gw)
                pending = [queue[i] for i in event["ids"] if i in queue]
                chosen = [p for p in planned if p["chosen"] == gw]
                short_rows.append(dict(seed=seed, cycle_s=cycle, cut_ns=cut, role="pre" if cut == first - STEP else "joint",
                    gateway=gw, kind=event["kind"], ids=" ".join(map(str,event["ids"])), stages=" ".join(stages),
                    unsent_ip=sum(v["unsent_ip"] for v in pending), eligible=obs[gw]["eligible"],
                    classified_press_short=obs[gw]["press_short_recognized"], estimate=obs[gw]["demand_estimate"],
                    sr_public_ns=obs[gw]["sr_public_ns"], bsr_public_ns=obs[gw]["bsr_public_ns"],
                    last_empty_ns=obs[gw]["last_empty_sample_ns"], pending_capacity_ip=obs[gw]["pending_capacity_ip"],
                    grants_this_batch=len(chosen),short_ip_this_batch=sum(p["short_ip"] for p in chosen),
                    endpoint_ns=" ".join(str(r["end_ns"]) for r in rows)))
            unfinished = {k: [r["gateway"] for r in rs if receipt_stage(r, cut, queue) == "waiting_for_radio_service"]
                          for k, rs in (("wave", waves), ("stat", stats))}
            if cut >= first:
                count["both_actually_need_grant"] += int(len(air_waiting_short) == 2)
                count["both_need_and_public_gateways"] += int(len(distinct_short) == 2)
            def ids(values):
                return " ".join(map(str, values))
            batch_rows.append(dict(seed=seed, cycle_s=cycle, cut_ns=cut, role="pre" if cut == first - STEP else "joint",
                arrived_short_gateways=ids(arrived), need_radio_short_gateways=ids(air_waiting_short),
                need_radio_and_public_short_gateways=ids(distinct_short), remaining_wave_gateways=ids(unfinished["wave"]),
                remaining_stat_gateways=ids(unfinished["stat"]), legal_gateways=ids(gw for gw,v in obs.items() if int(v["eligible"])),
                assigned_gateways=ids(r["chosen"] for r in planned), positions=ids(r["pos"] for r in planned),
                widths_prb=ids(r["width"] for r in planned), tx_short_ip=ids(r["short_ip"] for r in planned),
                tx_wave_ip=ids(r["wave_ip"] for r in planned), tx_other_periodic_ip=ids(r["stat_ip"] for r in planned)))
        finish = lambda rs: max(r["end_ns"] for r in rs)
        cases_summary.append(dict(seed=seed, cycle_s=cycle, first_cut_ns=first, joint_batches=len(cuts), **count,
            first_two_short_gateways=[e["gateway"] for e in events],
            pair_endpoint_from_cycle_ms=[(finish([receipts_by_id[i] for i in e["ids"]]) - release) / MS for e in events],
            target_short_timely=sum(on_time(r,catalog) for r in targets),
            wave_endpoint_from_cycle_ms=[(r["end_ns"]-release)/MS for r in sorted(waves,key=lambda r:r["gateway"])],
            stat_last_endpoint_from_cycle_ms=(finish(stats)-release)/MS,
            local_messages=len(associated), local_late_ids=[r["id"] for r in associated if not on_time(r,catalog)]))
    # The streaming executor retains startup, all local receipts, and every late
    # receipt anywhere on the path, including equality for the strict waveform TTL.
    startup = Counter(r["flow"] for r in receipts if r["born_ns"] < SECOND // 2)
    late = [r for r in receipts if not on_time(r, catalog)]
    normal_late = Counter(r["flow"] for r in late if r["born_ns"] >= SECOND // 2)
    full = []
    for r in numbers(folder / "flows.csv.gz"):
        flow = r["flow"]
        if category(r, catalog) != "Vibration":
            assert r["generated"] - r["timely"] == sum(1 for msg in late if msg["flow"] == flow)
        full.append(dict(seed=seed, flow=flow, gateway=r["gateway"], kind=category(r, catalog),
                         normal_generated=r["generated"]-startup[flow], normal_late=normal_late[flow],
                         startup_generated=startup[flow],
                         startup_late=sum(1 for msg in late if msg["flow"] == flow and msg["born_ns"] < SECOND//2)))
    miss_rows = [dict(seed=seed, cycle_targeted=any(c*SECOND - 500*MS <= r["born_ns"] < (c+1)*SECOND
                                                     for c in cases), kind=category(r,catalog), **r) for r in late]
    return score_rows, short_rows, batch_rows, cases_summary, full, miss_rows


def main():
    catalog = json.loads((ROOT / "vibration_packing_v1" / "inputs.json").read_text(encoding="utf-8"))["flows"]
    cases = original_candidates()
    runs = [analyze(seed, cases, catalog) for seed in (1811, 1812)]
    for i, name in enumerate(("local_receipts.csv", "short_state_by_cut.csv", "batch_ledger.csv")):
        csv_table(name, runs[0][i] + runs[1][i])
    results = runs[0][3] + runs[1][3]
    (OUT / "five_outcomes.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    csv_table("all_flow_counts.csv", runs[0][4] + runs[1][4])
    csv_table("all_misses.csv", runs[0][5] + runs[1][5])


if __name__ == "__main__":
    main()
