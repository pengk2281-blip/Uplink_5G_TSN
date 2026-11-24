"""Account for wireless reservations and matched event identities on the frozen JF sources."""
from __future__ import annotations

import gzip
import hashlib
import json
import math
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

from r20_6g_tsn.research import jf_industrial_mixed_access_v1 as air
from r20_6g_tsn.research.jf_industrial_mixed_flow_v1 import build_workload
from r20_6g_tsn.research.jf_periodic_oracle_calendar_v1 import oracle_calendar
from r20_6g_tsn.research.jf_periodic_protection_cost_v1 import simulate_cost
from r20_6g_tsn.research.jf_periodic_public_packing_v1 import packed_calendar
from r20_6g_tsn.research.jf_periodic_public_phase_v1 import phase_calendars
from tools.replay_jf_industrial_mixed import DEST as ORIGINAL
from tools.replay_jf_industrial_mixed import ROOT, canonical, file_hash, write_row, zipped_rows


DEST = ORIGINAL.parent / "jf_periodic_protection_cost_v1"
DIAGONAL_METERS = math.sqrt(200)


def coverage_check(source, frames, seed):
    """Keep original per-opportunity fading and bound distances by the workcell diagonal."""
    ids = {m.mid: m.ue for m in source if m.kind == "periodic"}
    distance_power = air._PARAMS.transmit_power_mw * air._CHANNEL.calculate_path_loss(DIAGONAL_METERS / 1000)
    cutoff = air._PARAMS.sinr_threshold_linear * air._PARAMS.noise_power_mw
    total, failures = 0, 0
    min_ratio = math.inf
    for frame, grants in enumerate(frames):
        for tile, mid in grants.items():
            slot, rb = divmod(tile, air.RBS)
            ue = ids[mid]
            fading = air._received_power(seed, ue, frame, slot, rb) / air._mean_power(seed, ue)
            margin = distance_power * fading / cutoff
            total += 1
            failures += margin < 1.0
            min_ratio = min(min_ratio, margin)
    return {"examined": total, "wireless_failures": int(failures),
            "weakest_margin_dB": 10.0 * math.log10(min_ratio)}


def time_log(frames):
    return [{"frame": f, "directed": list(grants.items())} for f, grants in enumerate(frames)]


def read_original():
    manifest = json.loads((ORIGINAL / "comparison.json").read_text(encoding="utf-8"))
    for name, sha in manifest["compressed_sha256"].items():
        if file_hash(ORIGINAL / name) != sha:
            raise ValueError(f"Unverified archived trace: {name}")
    calendars = defaultdict(list)
    with gzip.open(ORIGINAL / "decisions.jsonl.gz", "rt", encoding="utf-8") as trace:
        for line in trace:
            row = json.loads(line)
            calendars[row["seed"]].append(row["fixed"])
    # Only validation uses old message truth. No policy accepts these private outcomes.
    receipts = defaultdict(dict)
    with gzip.open(ORIGINAL / "messages.jsonl.gz", "rt", encoding="utf-8") as trace:
        for line in trace:
            row = json.loads(line)
            a = row["fixed"]
            receipts[row["seed"]][row["source"]["mid"]] = (a["reason"], a["completion_ns"])
    return manifest, calendars, receipts


def shutdown_counts(result):
    return sum(len(f["muted_slots"]) for f in result.frames)


def run_pair(pair, fixed_log, expected, msg_trace, phase_trace):
    source_seed, radio_seed = pair["source_seed"], pair["radio_seed"]
    jobs = build_workload(pair["family"], source_seed)
    fingerprint = hashlib.sha256()
    for msg in jobs:
        fingerprint.update((canonical(asdict(msg)) + "\n").encode())
    if fingerprint.hexdigest() != pair["source_sha256"]:
        raise ValueError("Business source differs from original")
    horizon = len(fixed_log)
    base = [dict(r["directed"]) for r in fixed_log]
    packed = packed_calendar(jobs, horizon)
    all_events = simulate_cost(jobs, radio_seed, fixed_log, "event_only")
    history, optimal_phase, diag = phase_calendars(jobs, packed, all_events.outcomes)
    clairvoyant, unmatched = oracle_calendar(jobs, radio_seed, horizon=horizon)
    calendars = {"base": base, "packed": packed, "history": history, "phase_oracle": optimal_phase}
    designs = [
        ("fixed_old", "fixed_old", base),
        ("one_retry", "one_retry", base),
        ("isolated_old", "isolated_old", base),
        ("reliable_shared", "reliable_shared", base),
        ("reliable_isolated", "reliable_isolated", base),
        ("packed_shared", "reliable_shared", packed),
        ("packed_isolated", "reliable_isolated", packed),
        ("history_isolated", "reliable_isolated", history),
        ("phase_oracle_isolated", "reliable_isolated", optimal_phase),
    ]
    if not unmatched:
        designs.append(("old_radio_oracle", "isolated_old", clairvoyant))

    all_ids = set(all_events.outcomes)
    event_ref = {mid for mid, o in all_events.outcomes.items() if o["kind"] == "event" and o["timely"]}
    old_events = {mid for mid, (why, end) in expected.items() if why == "on_time" and mid.startswith("e:")}
    per_arm = {}
    arms = {}
    for name, mode, layout in [("event_only", "event_only", base), *designs]:
        result = all_events if name == "event_only" else simulate_cost(jobs, radio_seed, time_log(layout), mode)
        if set(result.outcomes) != all_ids:
            raise ValueError("Missing generated messages in arm")
        if name == "fixed_old" and any((o["reason"], o["completion_ns"]) != expected[mid]
                                        for mid, o in result.outcomes.items()):
            raise AssertionError("Reference execution changed archived receiver outcomes")
        good = {mid for mid, o in result.outcomes.items() if o["timely"] and o["kind"] == "event"}
        period = [o for o in result.outcomes.values() if o["kind"] == "periodic"]
        bad_reason = Counter(o["reason"] for o in period if not o["timely"])
        all_cost = result.costs
        if len(period) != 1757 or all_cost["data_rb_slots"] != 16 * horizon:
            raise AssertionError("Flow table or frame budget has changed")
        if name in ("packed_isolated", "history_isolated", "phase_oracle_isolated", "reliable_isolated",
                    "old_radio_oracle") and bad_reason:
            raise AssertionError("An alleged sufficient reservation failed at the PLC")
        arms[name] = good
        per_arm[name] = {
            "periodic_good": sum(o["timely"] for o in period), "periodic_total": len(period),
            "periodic_miss_reasons": dict(bad_reason), "periodic_good_per_flow": dict(Counter(
                o["ue"] for o in period if o["timely"])), "event_good": len(good),
            "lost_vs_event_only": len(event_ref - good), "gained_vs_event_only": len(good - event_ref),
            "lost_vs_old": len(old_events - good), "gained_vs_old": len(good - old_events),
            "closed_groups": shutdown_counts(result), "costs": all_cost,
        }
        if name == "one_retry":
            per_arm[name]["retry_first_fail"] = sum(o["first_radio"] == "sinr" for o in period)
            per_arm[name]["retry_decoded"] = sum(o["retry_radio"] == "decoded" for o in period)
            per_arm[name]["timely_after_retry"] = sum(o["retry_radio"] == "decoded" and o["timely"] for o in period)
        write_row(msg_trace, {"seed": source_seed, "arm": name,
                              "lost_vs_event_only": sorted(event_ref - good),
                              "gained_vs_event_only": sorted(good - event_ref),
                              "periodic_misses": sorted(mid for mid,o in result.outcomes.items()
                                                        if o["kind"] == "periodic" and not o["timely"])})
    for name, diag_name in (("packed_isolated", "static_loss"), ("history_isolated", "history_loss"),
                            ("phase_oracle_isolated", "oracle_loss")):
        if len(event_ref - arms[name]) != diag["counts"][diag_name] or arms[name] - event_ref:
            raise AssertionError("Isolated access group costs failed the full receiver replay")
    for ref, target in [("packed_isolated", "history_isolated"), ("packed_isolated", "phase_oracle_isolated"),
                        ("reliable_shared", "reliable_isolated"), ("packed_shared", "packed_isolated"),
                        ("reliable_isolated", "packed_isolated")]:
        per_arm[target].setdefault("paired", {})[ref] = {
            "rescued": len(arms[target] - arms[ref]), "displaced": len(arms[ref] - arms[target])}
    write_row(phase_trace, {"seed": source_seed, "frames": diag["frames"],
                            "packed": packed, "old_radio_oracle": clairvoyant})
    return {"family": pair["family"], "source_seed": source_seed, "radio_seed": radio_seed,
            "source_sha256": pair["source_sha256"], "event_total": pair["fixed"]["totals"]["event"],
            "frames": horizon, "arms": per_arm, "phase_counts": diag["counts"],
            "old_oracle_unmatched": list(unmatched),
            "coverage": {n: coverage_check(jobs, grid, radio_seed) for n, grid in calendars.items()}}


def main():
    previous, calendars, receipts = read_original()
    inputs = [Path(__file__).resolve(), DEST / "PROTOCOL.md", ORIGINAL / "comparison.json",
              *sorted((ROOT / "r20_6g_tsn/research").glob("jf_periodic*_*v1.py")),
              *[ROOT / p for p in previous["sources_sha256"]]]
    versions = {p.relative_to(ROOT).as_posix(): file_hash(p) for p in inputs}
    with TemporaryDirectory(dir=DEST) as folder:
        stage = Path(folder)
        samples = []
        mpath, ppath = stage / "changed_ids.jsonl.gz", stage / "calendars.jsonl.gz"
        with zipped_rows(mpath) as mt, zipped_rows(ppath) as pt:
            for pair in previous["pairs"]:
                seed = pair["source_seed"]
                samples.append(run_pair(pair, calendars.pop(seed), receipts.pop(seed), mt, pt))
                print(f"{pair['family']} {seed} verified", flush=True)
        if any(file_hash(ROOT / p) != v for p,v in versions.items()):
            raise RuntimeError("Inputs changed during budget accounting")
        result = {"pairs": samples, "sources_sha256": versions,
                  "trace_sha256": {p.name:file_hash(p) for p in (mpath, ppath)}}
        summary = stage / "comparison.json"
        summary.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                           encoding="utf-8")
        for p in (mpath, ppath, summary):
            p.replace(DEST / p.name)


if __name__ == "__main__":
    main()
