"""Check the production clock behind later short states, without scheduling traffic.

Historical source-generation stamps in this audit are an optimistic timing
reference. They are not observations from the base station.
"""
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np


ART = Path(__file__).resolve().parents[1] / "r20_6g_tsn/artifacts"
SOURCE = ART / "vehicle_workcell_infeed_overlap_v1/inputs"
PAIR = ART / "vibration_pair_feasibility_v1"
OUT = ART / "vibration_late_review_v1/cadence.json"
NS = 1_000_000_000
MS = 1_000_000


def periodic_forecast(stamps, cut):
    """Fit the two alternating production phases from only the supplied past."""
    if len(stamps) < 4:
        return None
    period = float(np.median(stamps[2:] - stamps[:-2]))
    predicted = [
        phase + period * np.ceil((cut - phase) / period) for phase in stamps[-2:]
    ]
    return int(round(min(predicted)))


def main():
    specs = json.loads((SOURCE / "source_meta.json").read_text(encoding="utf-8"))["flows"]
    rows = np.memmap(SOURCE / "source.bin", mode="r",
                     dtype=[("id", "<i8"), ("birth", "<i8"), ("flow", "<u4")])
    rows = rows[:np.searchsorted(rows["birth"], 1200 * NS)]
    series = {}
    streams = []
    for gw in range(9):
        channels = [i for i, spec in enumerate(specs)
                    if spec["gateway"] == gw and spec["kind"] == "PressState"]
        assert len(channels) == 2
        first, second = (rows[rows["flow"] == i] for i in channels)
        assert len(first) == len(second)
        max_gap = int(np.max(np.abs(first["birth"] - second["birth"])))
        assert max_gap <= 10
        stamps = first["birth"][first["birth"] > 0]
        series[gw] = stamps
        if gw in (0, 1):
            train = stamps[stamps < 600 * NS]
            streams.append({
                "gw": gw, "source": specs[channels[0]]["src"],
                "receivers": [specs[i]["dst"] for i in channels],
                "source_mode": specs[channels[0]]["mode"], "source_period_ms": specs[channels[0]]["period_ms"],
                "pairs_including_startup": len(first), "pair_birth_max_gap_ns": max_gap,
                "noninitial_events_before_600s": len(train),
                "median_two_transition_period_ms": float(np.median(train[2:] - train[:-2]) / MS),
                "first_600s_last_two_phase_stamps_ns": train[-2:].tolist(),
            })

    with (PAIR / "collision_ledger.csv").open(encoding="utf-8", newline="") as f:
        comparisons = [r for r in csv.DictReader(f) if int(r["monitor_grants_at_least"]) == 28]
    timings = {}
    score = Counter()
    cases = []
    heldout_errors = []
    for t in sorted({int(r["collision_s"]) for r in comparisons}):
        release = t * NS
        cut = release + 10 * MS
        risk_from, risk_to = release + 100 * MS, release + 500 * MS
        presses = {}
        for gw in (0, 1):
            stamps = series[gw]
            pos = np.searchsorted(stamps, cut)
            nxt = int(stamps[pos])
            past = stamps[:pos]
            forecast = None
            if len(past) >= 3:
                forecast = int(past[-1] + past[-2] - past[-3])
            fixed = None
            if t >= 600:
                fixed = periodic_forecast(stamps[stamps < 600 * NS], cut)
                heldout_errors.append(abs(fixed - nxt))
            presses[gw] = {
                "last_three_birth_ns": past[-3:].tolist(), "actual_next_birth_ms_from_release": (nxt-release)/MS,
                "prior_three_estimate_ms_from_release": None if forecast is None else (forecast-release)/MS,
                "frozen_clock_ms_from_release": None if fixed is None else (fixed-release)/MS,
                "next_in_window": risk_from <= nxt < risk_to,
                "prior_three_estimate_in_window": None if forecast is None else risk_from <= forecast < risk_to,
                "frozen_clock_in_window": None if fixed is None else risk_from <= fixed < risk_to,
            }
        others = [gw for gw in range(2, 9) if np.any((series[gw] >= risk_from) & (series[gw] < risk_to))]
        timings[t] = {"monitors": presses, "other_workcells_with_states_in_window": others}
    for row in comparisons:
        t = int(row["collision_s"])
        target = bool(row["lost_ids"])
        monitors = timings[t]["monitors"].values()
        alarm = any(p["next_in_window"] for p in monitors)
        key = "loss" if target else "clean"
        score[f"actual_monitor_state_after_wave_before_statistics_deadline_{alarm}_{key}"] += 1
        if t >= 600:
            fixed = any(p["frozen_clock_in_window"] for p in monitors)
            score[f"heldout_frozen_clock_alarm_{fixed}_{key}"] += 1
        cases.append({"seed": int(row["seed"]), "second": t, "new_loss_ids": row["lost_ids"].split(),
                      "monitor_state_in_window": alarm})
    assert len(cases) == 31 and len(timings) == 19 and len(heldout_errors) == 20
    result = {
        "scope": "Two monitored presses in the same 1200 s UWiCORE virtual workshop, same source for both radios.",
        "visibility": "Training and scoring timestamps below are original generation times, not supplied by the public MAC observer.",
        "calibration": "Fixed two-phase clock uses only noninitial stamps before 600 s, then receives no further updates.",
        "cut_ms": 10, "window_ms_from_collision": [100, 500],
        "window_reason": "Original waveform deadline to periodic statistics deadline; window membership is not sufficient to cause a scheduling loss.",
        "heldout_clock_unique_cuts": 10, "heldout_clock_press_predictions": len(heldout_errors),
        "heldout_clock_max_abs_next_birth_error_ms": max(heldout_errors) / MS,
        "monitor_source": streams, "counts": dict(score), "timings_by_second": timings, "cases": cases,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"counts": dict(score), "max_clock_error_ms": max(heldout_errors) / MS}))


if __name__ == "__main__":
    main()
