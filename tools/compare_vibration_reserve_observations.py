"""Match immediate short-byte cuts to grants with the same public sizing inputs."""

import csv
import gzip
import json
from collections import Counter, defaultdict

import numpy as np

from tools.audit_vibration_pair_reserve import OLD, OUT, SECOND, read_grants


def compare(seed):
    folder = OUT / str(seed)
    with (OLD / str(seed) / "public_fit/grant_policy_phases.csv").open(encoding="utf-8-sig") as stream:
        count = sum(int(row["selected_fit_applicable"]) for row in csv.DictReader(stream))
    x = read_grants(folder, count)
    cut = x["cut_ns"]
    clipped = x["short"] > x["cap1028"]
    assert not np.any(clipped & (x["width1028"] >= x["width2056"]))
    fields = ("gw", "order", "pos", "first_prb", "mask", "short_mask", "mcs", "wave", "pending",
              "pending_count", "bsr_floor", "fresh_sr", "bsr_upper", "bsr_lower", "booked_since_bsr",
              "original_target", "target2056", "width2056", "width1028")
    features = {k:x[k] for k in fields}
    features.update(wave_phase_ns=cut % SECOND, sr_sample_age=cut-x["sr_sample"],
                    bsr_sample_age=cut-x["bsr_sample"], sr_public_age=cut-x["sr_public"],
                    bsr_public_age=cut-x["bsr_public"], grants_since_sr=x["issued"]-x["sr_serial"],
                    last_issue_age=cut-x["last_issue"])
    extended = dict(features, stat_phase_ns=cut % (60*SECOND), last_empty_age=cut-x["last_empty"],
                    waiting_since_age=cut-x["since"])
    cut_grants = np.flatnonzero(clipped)
    parts = defaultdict(list)
    with gzip.open(folder/"short_parts.csv.gz", "rt", encoding="utf-8-sig") as stream:
        for r in csv.DictReader(stream):
            parts[(int(r["cut_ns"]),int(r["order"]))].append(r)
    timings = Counter()
    for i in np.flatnonzero(x["short"] > 0):
        items = parts[int(cut[i]), int(x["order"][i])]
        assert items
        earliest = min(int(r["born_ns"]) for r in items)
        latest_sample = max(x["sr_sample"][i],x["bsr_sample"][i])
        timings["short_bearing_grants"] += 1
        timings["all_parts_born_at_or_after_cut"] += int(earliest >= cut[i])
        timings["all_parts_born_after_latest_request_or_buffer_sample"] += int(earliest > latest_sample)
    rows = []
    for i in cut_grants:
        base = dict(seed=seed, cut_ns=int(cut[i]), gw=int(x["gw"][i]), order=int(x["order"][i]),
                    half_B_lost=int(x["short"][i]-x["cap1028"][i]))
        items = parts[int(cut[i]), int(x["order"][i])]
        in_tail = [r for r in items if int(r["offset"])+int(r["bytes"]) > x["cap1028"][i]]
        base.update(first_clipped_birth_minus_cut_ns=min(int(r["born_ns"])-int(cut[i]) for r in in_tail),
                    latest_sr_or_bsr_sample_minus_cut_ns=int(max(x["sr_sample"][i],x["bsr_sample"][i])-cut[i]))
        for key, values in (("sizing",features),("extended",extended)):
            equal = np.ones(len(cut), dtype=bool)
            for column in values.values():
                equal &= column == column[i]
            blank = equal & (x["short"] == 0) & (x["used"] <= x["cap1028"])
            controls = np.flatnonzero(blank)
            if len(controls):
                nearest = controls[np.argmin(np.abs(cut[controls]-cut[i]))]
                base[key+"_nearest_blank_cut_ns"] = int(cut[nearest])
            base[key+"_matching_grants"] = int(equal.sum())
            base[key+"_short_clip"] = int(np.count_nonzero(equal & clipped))
            base[key+"_all_load_fits_no_short"] = len(controls)
        rows.append(base)
    return dict(seed=seed, sizing_features=list(features), extended_features=list(extended),
                short_birth_timing=dict(timings), individual_grants=rows)


if __name__ == "__main__":
    result = [compare(seed) for seed in (1811,1812)]
    (OUT/"public_matches.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
