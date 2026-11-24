"""Score whole, paired pressure updates and every protected flow from the full receipt streams."""

import csv
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np


ART = Path(__file__).resolve().parents[1] / "r20_6g_tsn" / "artifacts"
OUT = ART / "vibration_service_interval_v1"
SOURCE = ART / "vehicle_workcell_infeed_overlap_v1" / "inputs"
OLD = ART / "vibration_five_windows_v1"
SOURCE_DTYPE = np.dtype([("id", "<i8"), ("born", "<i8"), ("flow", "<u4")])
RECEIPT = np.dtype([(n, "<i8") for n in ("id", "born", "due", "end", "open")] + [("flow", "<i4")])
SECOND = 1_000_000_000
SPLIT = 44_341 * SECOND
PHASES = ["startup", "discovery", "validation", "normal"]
ARMS = ("calendar", "last_issue")


def csv_out(name, rows, fields=None):
    with (OUT / name).open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def source():
    meta = json.loads((SOURCE / "source_meta.json").read_text(encoding="utf-8"))
    binary = SOURCE / "source.bin"
    with binary.open("rb") as f:
        digest = hashlib.sha256()
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
        assert digest.hexdigest() == meta["binary_sha256"]
    original = np.fromfile(binary, dtype=SOURCE_DTYPE)
    wave_count = 2 * (meta["final_original_time_ns"] // SECOND + 1)
    records = np.empty(len(original) + wave_count, dtype=SOURCE_DTYPE)
    records[:len(original)] = original
    waves = records[len(original):]
    offsets = np.arange(wave_count, dtype=np.int64)
    waves["id"] = offsets + 100_000_000
    waves["born"] = offsets // 2 * SECOND
    waves["flow"] = 48 + offsets % 2
    assert (np.diff(records["id"]) > 0).all()
    catalog = list(meta["flows"])
    catalog.extend(dict(gateway=g, kind="Vibration", dst="TSN monitoring endpoint", deadline_ns=100_000_000)
                   for g in (0, 1))
    flows = records["flow"]
    due = records["born"] + np.array([f["deadline_ns"] for f in catalog], dtype=np.int64)[flows]
    groups = [np.flatnonzero(flows == k) for k in range(len(catalog))]
    return catalog, records, due, groups


def read_receipts(folder, src, due):
    # Align to source ID independently on each arm. Exit order can legitimately change.
    ends = np.full(len(src), -1, dtype=np.int64)
    recorded = 0
    with gzip.open(folder / "receipts.bin.gz", "rb") as f:
        while data := f.read(65_536 * RECEIPT.itemsize):
            chunk = np.frombuffer(data, dtype=RECEIPT)
            idx = np.searchsorted(src["id"], chunk["id"])
            assert (idx < len(src)).all() and (src["id"][idx] == chunk["id"]).all()
            assert (src["born"][idx] == chunk["born"]).all() and (due[idx] == chunk["due"]).all()
            assert (src["flow"][idx] == chunk["flow"]).all()
            assert (chunk["end"] > chunk["born"]).all() and (chunk["open"] > chunk["born"]).all()
            ends[idx] = chunk["end"]
            recorded += len(chunk)
    # With exactly N receipts and all N source IDs filled, duplicates are impossible.
    assert recorded == len(src) and (ends > 0).all()
    return ends


def phase_code(t):
    return np.where(t < SECOND // 2, 0, np.where(t < SPLIT, 1, 2))


def subset(codes, phase):
    return codes > 0 if phase == "normal" else codes == PHASES.index(phase)


def compare(old, new):
    gained = int(np.count_nonzero(~old & new))
    lost = int(np.count_nonzero(old & ~new))
    orig = int(old.sum())
    revised = int(new.sum())
    assert revised - orig == gained - lost
    return dict(total=len(old), calendar_timely=orig, last_issue_timely=revised, gained=gained, lost=lost, net=gained-lost)


def press_pairs(catalog, src, groups):
    all_pairs = []
    for gateway in range(9):
        f1, f2 = [i for i,f in enumerate(catalog) if f["kind"] == "PressState" and f["gateway"] == gateway]
        assert catalog[f1]["dst"] != catalog[f2]["dst"]
        i, j = groups[f1], groups[f2]
        assert len(i) == len(j)
        births = np.maximum(src["born"][i], src["born"][j])
        assert (np.abs(src["born"][i] - src["born"][j]) <= 100).all()
        assert (np.minimum(src["born"][i][1:], src["born"][j][1:]) > births[:-1] + 50_000_000).all()
        assert (phase_code(src["born"][i]) == phase_code(src["born"][j])).all()
        all_pairs.append((gateway, i, j, births))
    return all_pairs


def regression(src, due, end, seed):
    # Previously archived reference ends its arrivals at SPLIT; only compare outcomes
    # already decided by that boundary or with a deadline before it.
    old_dir = OLD / str(seed)
    with gzip.open(old_dir / "receipts.csv.gz", "rt", encoding="utf-8-sig") as fh:
        ref = list(csv.DictReader(fh))
    ids = [int(r["id"]) for r in ref if int(r["end_ns"]) < SPLIT]
    expected = [int(r["end_ns"]) for r in ref if int(r["end_ns"]) < SPLIT]
    idx = np.searchsorted(src["id"], ids)
    assert (src["id"][idx] == ids).all() and (end[idx] == expected).all()
    old_late = {int(r["id"]) for r in ref if int(r["deadline_ns"]) < SPLIT
                and (int(r["end_ns"]) > int(r["deadline_ns"])
                     or (int(r["flow"]) >= 48 and int(r["end_ns"]) == int(r["deadline_ns"])))}
    late = (end > due) | ((src["flow"] >= 48) & (end == due))
    assert set(src["id"][(due < SPLIT) & late]) == old_late
    return dict(archived_receipts_matched=len(idx), all_misses_due_before_boundary=len(old_late))


def process(seed, catalog, src, due, groups, pairs):
    ends = [read_receipts(OUT / str(seed) / arm, src, due) for arm in ARMS]
    reg = regression(src, due, ends[0], seed)
    timely = [(end <= due) & ((src["flow"] < 48) | (end < due)) for end in ends]
    flows, flips, pair_counts, pair_flips, kinds = [], [], [], [], []
    for f, group in enumerate(groups):
        info = catalog[f]
        phases = phase_code(src["born"][group])
        for phase in PHASES:
            idx = group[subset(phases, phase)]
            durations = [int((end[idx]-src["born"][idx]).max()) if len(idx) else None for end in ends]
            flows.append(dict(seed=seed, phase=phase, flow=f, kind=info["kind"], gateway=info["gateway"],
                              **compare(timely[0][idx],timely[1][idx]),
                              calendar_longest_ns=durations[0], last_issue_longest_ns=durations[1]))
    for idx in np.flatnonzero(timely[0] != timely[1]):
        f = int(src["flow"][idx])
        info = catalog[f]
        flips.append(dict(seed=seed, phase=PHASES[int(phase_code(src["born"][idx]))], flow=f, kind=info["kind"],
                          gateway=info["gateway"], id=int(src["id"][idx]), receiver=info["dst"],
                          born_ns=int(src["born"][idx]), deadline_ns=int(due[idx]),
                          calendar_end_ns=int(ends[0][idx]), last_issue_end_ns=int(ends[1][idx]),
                          outcome="gained" if timely[1][idx] else "lost"))
    for phase in PHASES:
        for kind in sorted({info["kind"] for info in catalog}):
            rs = [r for r in flows if r["phase"] == phase and r["kind"] == kind]
            kinds.append(dict(seed=seed, phase=phase, kind=kind, **{
                col:sum(r[col] for r in rs) for col in ("total","calendar_timely","last_issue_timely","gained","lost","net")}))
    for gateway, i, j, born in pairs:
        phase_codes = phase_code(born)
        both = [t[i] & t[j] for t in timely]
        for phase in PHASES:
            pick = subset(phase_codes,phase)
            pair_counts.append(dict(seed=seed, phase=phase, gateway=gateway, **compare(both[0][pick],both[1][pick])))
        for n in np.flatnonzero(~both[0] | ~both[1]):
            if both[0][n] != both[1][n]:
                outcome = "gained" if both[1][n] else "lost"
            elif timely[0][i[n]] != timely[1][i[n]] or timely[0][j[n]] != timely[1][j[n]]:
                outcome = "receiver_only"
            else:
                outcome = "missed_on_both"
            change = dict(seed=seed, phase=PHASES[int(phase_codes[n])], gateway=gateway, outcome=outcome,
                          calendar_pair_timely=int(both[0][n]), last_issue_pair_timely=int(both[1][n]))
            for k, idx in enumerate((i[n], j[n]), 1):
                change.update({f"id{k}":int(src["id"][idx]), f"receiver{k}":catalog[int(src["flow"][idx])]["dst"],
                               f"born{k}_ns":int(src["born"][idx]), f"due{k}_ns":int(due[idx]),
                               f"calendar_end{k}_ns":int(ends[0][idx]), f"last_issue_end{k}_ns":int(ends[1][idx])})
            pair_flips.append(change)
    return flows, flips, pair_counts, pair_flips, kinds, reg


def compare_costs(seed):
    stages = {}
    fields = ("grants", "empty_grants", "positive_SR", "PUSCH_PRB_symbols_granted", "used_IP_B",
              "CCE_charged", "BSR_B_in_TB", "extra_feedback_bytes", "srs_PRB_symbols",
              "PUCCH_SR_PRB_symbols_reserved", "PUSCH_PRB_symbols_available", "CCE_available")
    for arm in ARMS:
        folder = OUT / str(seed) / arm
        with (folder / "interval_phases.csv").open(encoding="utf-8-sig") as f:
            stage = {r["phase"]:{k:int(r[k]) for k in fields} for r in csv.DictReader(f)}
        assert set(stage) == {"startup","discovery","validation","drain"}
        total = json.loads((folder / "costs.json").read_text(encoding="utf-8-sig"))
        for k in fields:
            assert sum(s[k] for s in stage.values()) == total[k], (seed, arm, k)
        stage["normal"] = {k:stage["discovery"][k] + stage["validation"][k] for k in fields}
        stage["whole_including_drain"] = {k:total[k] for k in fields}
        stages[arm] = stage
    result = []
    for phase in stages["calendar"]:
        for k in fields:
            calendar, last_issue = (stages[arm][phase][k] for arm in ARMS)
            result.append(dict(seed=seed, phase=phase, metric=k, calendar=calendar,
                               last_issue=last_issue, delta=last_issue-calendar))
    return result


def main():
    catalog, src, due, groups = source()
    pairs = press_pairs(catalog, src, groups)
    results = [process(s, catalog, src, due, groups, pairs) for s in (1811, 1812)]
    outputs = ("flow_scores.csv", "changed_messages.csv", "press_pair_scores.csv", "changed_pairs.csv", "kind_scores.csv")
    empty_schemas = {
        "changed_messages.csv": "seed phase flow kind gateway id receiver born_ns deadline_ns calendar_end_ns last_issue_end_ns outcome".split(),
        "changed_pairs.csv": "seed phase gateway outcome calendar_pair_timely last_issue_pair_timely".split() + [
            f"{t}{k}{suffix}" for k in (1,2)
            for t,suffix in (("id",""),("receiver",""),("born","_ns"),("due","_ns"),("calendar_end","_ns"),("last_issue_end","_ns"))],
    }
    for k, name in enumerate(outputs):
        data = results[0][k] + results[1][k]
        if name == "changed_pairs.csv":
            csv_out("late_pairs.csv", data, empty_schemas[name])
            data = [r for r in data if r["outcome"] != "missed_on_both"]
        csv_out(name, data, empty_schemas.get(name))
    csv_out("resource_deltas.csv", compare_costs(1811) + compare_costs(1812))
    counts = []
    for i, s in enumerate((1811, 1812)):
        for phase in PHASES:
            rs = [r for r in results[i][2] if r["phase"] == phase]
            counts.append(dict(seed=s, phase=phase, **{col:sum(r[col] for r in rs)
                               for col in ("total","calendar_timely","last_issue_timely","gained","lost","net")}))
    summary = dict(paired=counts, regression={s:r[5] for s,r in zip((1811,1812), results)})
    (OUT / "outcomes.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
