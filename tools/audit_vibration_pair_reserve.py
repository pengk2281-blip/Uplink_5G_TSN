"""Audit the paired-report allowance on the original public-fit grants, without acting."""

import csv
import gzip
import json
from pathlib import Path

import numpy as np


OUT = Path(__file__).resolve().parents[1] / "r20_6g_tsn/artifacts/vibration_pair_reserve_v1"
OLD = OUT.parent / "vibration_grant_cost_v1"
STAGES = ("startup", "discovery", "validation", "drain")
SECOND = 1_000_000_000
SPLIT = 44_341 * SECOND


def export(name, rows, fields=None):
    with (OUT / name).open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_grants(folder, count):
    with gzip.open(folder / "grants.csv.gz", "rt", encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)
        fields = next(reader)
        matrix = np.empty((count, len(fields)), dtype=np.int64)
        n = 0
        for row in reader:
            matrix[n] = row
            n += 1
        assert n == count
    return {key: matrix[:, n] for n, key in enumerate(fields)}


def stage_masks(cut, source_end):
    return {
        "startup": cut < SECOND // 2,
        "discovery": (cut >= SECOND // 2) & (cut < SPLIT),
        "validation": (cut >= SPLIT) & (cut < source_end),
        "normal": (cut >= SECOND // 2) & (cut < source_end),
        "drain": cut >= source_end,
    }


def transformed(x, allowance):
    capacity = x[f"cap{allowance}"]
    width = x[f"width{allowance}"]
    short_cut = np.maximum(x["short"]-capacity, 0)
    room_for_wave = np.maximum(capacity-x["short"], 0)
    wave_cut = np.maximum(x["wave_sent"]-room_for_wave, 0)
    room_for_stat = np.maximum(room_for_wave-x["wave_sent"], 0)
    stat_cut = np.maximum(x["stat"]-room_for_stat, 0)
    any_cut = np.maximum(x["used"]-capacity, 0)
    assert np.array_equal(short_cut + wave_cut + stat_cut, any_cut)
    assert np.all(capacity[width == 0] == 0)
    assert np.all((width != x["width2056"]) | (capacity == x["cap2056"]))
    return dict(
        applicable=np.ones(len(width), dtype=np.int64),
        carried_any_short=x["short"] > 0,
        carried_2056_short_B=x["short"] == 2056,
        carried_short_B=x["short"],
        narrower=width < x["width2056"],
        unchanged=width == x["width2056"],
        wider=width > x["width2056"],
        filtered=width == 0,
        narrower_carried_short=(width < x["width2056"]) & (x["short"] > 0),
        narrower_same_load=(width < x["width2056"]) & (any_cut == 0),
        narrower_less_load=any_cut > 0,
        short_cut=short_cut > 0, short_cut_B=short_cut,
        wave_cut=wave_cut > 0, wave_cut_B=wave_cut,
        stat_cut=stat_cut > 0, stat_cut_B=stat_cut,
        gross_narrower_area=12*np.maximum(x["width2056"]-width, 0),
        gross_wider_area=12*np.maximum(width-x["width2056"], 0),
        gross_narrower_capacity_B=np.maximum(x["cap2056"]-capacity, 0),
        narrower_idle_capacity_B=np.maximum(x["cap2056"]-capacity, 0)-any_cut,
    )


def public_groups(x):
    # The BSR lower bound may certify a demand even after all in-flight capacity
    # is credited. It does not tell the scheduler which queued message supplied it.
    return {
        "fresh_sr": x["fresh_sr"].astype(bool),
        "inflight": x["pending"] > 0,
        "positive_bsr_floor": x["bsr_floor"] > 0,
        "bsr_floor_above_wave_after_bookings": x["bsr_floor"] > np.maximum(x["wave"]-x["pending"], 0),
        "second_grant": x["order"] == 1,
        "station_1": x["gw"] == 1,
    }


def totals(y, mask):
    return {key: int(arr[mask].sum()) for key, arr in y.items()}


def trace_short_parts(folder, x, seed):
    # Reconstruct exactly the short class packed per actual grant. Distinct source
    # IDs are receiver-specific, so do not call this a count of double reports.
    keys = x["cut_ns"]//5_000_000*2 + x["order"]
    assert np.all(np.diff(keys) > 0)
    n = len(keys)
    packed = np.zeros(n, dtype=np.int64)
    clipped_per_size = {a:np.zeros(n, dtype=np.int64) for a in (0,1028)}
    clips = []
    parts = []
    with gzip.open(folder / "short_parts.csv.gz", "rt", newline="", encoding="utf-8-sig") as f:
        for raw in csv.DictReader(f):
            r = {k:int(v) for k,v in raw.items()}
            key = r["cut_ns"]//5_000_000*2+r["order"]
            i = int(np.searchsorted(keys,key))
            assert i < n and keys[i] == key and r["gw"] == x["gw"][i]
            offset = r["offset"]
            assert offset == packed[i] and r["bytes"] > 0
            packed[i] += r["bytes"]
            parts.append((i,r["id"],r["due_ns"]))
            for allowance, acc in clipped_per_size.items():
                clipped = max(0, min(r["bytes"], offset+r["bytes"]-x[f"cap{allowance}"][i]))
                acc[i] += clipped
                if clipped:
                    clips.append(dict(seed=seed,allowance=allowance,**r,clipped_B=int(clipped)))
    assert np.array_equal(packed, x["short"])
    for allowance,acc in clipped_per_size.items():
        assert np.array_equal(acc,np.maximum(0,x["short"]-x[f"cap{allowance}"]))
    return clips, parts


def least_receiver_slack(seed, n, parts):
    slack = np.full(n, np.iinfo(np.int64).max, dtype=np.int64)
    identity = np.full(n, -1, dtype=np.int64)
    if not parts:
        return slack, identity
    ids = np.array(sorted({rec[1] for rec in parts}), dtype=np.int64)
    expected = {msg:due for _,msg,due in parts}
    margins = {}
    layout=np.dtype([(k,"<i8") for k in ("id","born","due","end","open")] + [("flow","<i4")])
    with gzip.open(OLD/str(seed)/"public_fit/receipts.bin.gz","rb") as stream:
        while block := stream.read(65536*layout.itemsize):
            records = np.frombuffer(block,dtype=layout)
            idx = np.searchsorted(ids,records["id"])
            idx = np.minimum(idx,len(ids)-1)
            for row in records[ids[idx] == records["id"]]:
                msg = int(row["id"])
                assert msg not in margins and row["due"]==expected[msg]
                margins[msg]=int(row["due"]-row["end"])
    assert len(margins)==len(ids)
    for i,msg,_ in parts:
        if margins[msg] < slack[i] or (margins[msg] == slack[i] and msg < identity[i]):
            slack[i], identity[i] = margins[msg],msg
    return slack, identity


def select(seed, x, masks, parts):
    changed = x["width1028"] != x["width2056"]
    less = x["used"] > x["cap1028"]
    cuts_short = x["short"] > x["cap1028"]
    categories = {
        "short_clipped": cuts_short,
        "short_carried_intact": changed & (x["short"]>0) & ~cuts_short,
        "no_short_other_clipped": (x["short"]==0) & less,
        "no_short_same_load": (x["short"]==0) & changed & ~less,
    }
    assert np.all(sum(flag.astype(int) for flag in categories.values()) == changed)
    slack, identity = least_receiver_slack(seed,len(changed),parts)
    assert np.array_equal(identity>=0,x["short"]>0)
    selected = []
    for stage in ("discovery","validation"):
        for name, flag in categories.items():
            indices = np.flatnonzero(flag & masks[stage])
            if not len(indices):
                continue
            order = np.lexsort((x["gw"][indices],x["order"][indices],x["cut_ns"][indices],slack[indices]))
            i = indices[order[0]]
            selected.append(dict(seed=seed,phase=stage,category=name,population=len(indices),
                                 receiver_with_least_slack=int(identity[i]),
                                 receiver_slack_ns=int(slack[i]) if identity[i]>=0 else None,
                                 **{field:int(a[i]) for field,a in x.items()}))
    return selected


def main():
    source_end = json.loads((OLD/"inputs.json").read_text(encoding="utf-8"))["source_end_exclusive_ns"]
    summaries, strata, clips, selections = [], [], [], []
    for seed in (1811,1812):
        folder=OUT/str(seed)
        with (OLD/str(seed)/"public_fit/grant_policy_phases.csv").open(encoding="utf-8-sig") as f:
            expected = {r["phase"]:int(r["selected_fit_applicable"]) for r in csv.DictReader(f)}
        x = read_grants(folder,sum(expected.values()))
        masks = stage_masks(x["cut_ns"],source_end)
        for sk in STAGES:
            assert int(masks[sk].sum()) == expected[sk]
        assert np.all(x["short"]+x["wave_sent"]+x["stat"] == x["used"])
        assert np.all(x["used"] <= x["cap2056"])
        groups = public_groups(x)
        groups["keep_by_registered_rule"] = groups["fresh_sr"] | groups["bsr_floor_above_wave_after_bookings"]
        for bits in range(64):
            names=("fresh_sr","inflight","bsr_floor_above_wave_after_bookings","second_grant","station_1","positive_bsr_floor")
            joint=np.ones(len(x["cut_ns"]),dtype=bool)
            for k,name in enumerate(names):
                joint &= (groups[name] == ((bits>>k)&1))
            if joint.any():
                groups[f"joint_{bits}"]=joint
        for allowance in (0,1028):
            per_grant = transformed(x,allowance)
            for stage,mask in masks.items():
                base=dict(seed=seed,phase=stage,allowance_B=allowance)
                summary=totals(per_grant,mask)
                assert summary["narrower"]==summary["narrower_same_load"]+summary["narrower_less_load"]
                summaries.append(dict(**base,**summary))
                if stage in ("discovery","validation"):
                    for name,flag in groups.items():
                        for val in ((1,) if name.startswith("joint_") else (0,1)):
                            strata.append(dict(**base,indicator=name,value=val,**totals(per_grant,mask & (flag==val))))
        clipped, parts = trace_short_parts(folder,x,seed)
        clips.extend(clipped)
        selections.extend(select(seed,x,masks,parts))
    export("fork_selection.csv",selections)
    export("allowance_counts.csv",summaries)
    export("public_strata.csv",strata)
    export("short_bytes_clipped.csv",clips,fields=None if clips else (
        "seed","allowance","cut_ns","order","gw","id","flow","born_ns","due_ns","sent_before","offset","bytes","clipped_B"))


if __name__ == "__main__":
    main()
