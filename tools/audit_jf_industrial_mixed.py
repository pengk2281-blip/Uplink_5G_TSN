"""Verify registered comparisons against the per-packet/per-decision traces, without replay."""
from __future__ import annotations

from collections import Counter, defaultdict
import gzip
import json
import math
from pathlib import Path
import platform

import numpy as np
from reproduction.core.system_model_v3 import SystemParameters
from r20_6g_tsn.research.jf_industrial_mixed_access_v1 import _mean_power
from tools.replay_jf_industrial_mixed import DEST, ROOT, file_hash


def records(name):
    with gzip.open(DEST / name, mode="rt", encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def audit():
    manifest = json.loads((DEST / "comparison.json").read_text(encoding="utf-8"))
    for path, digest in manifest["sources_sha256"].items():
        assert file_hash(ROOT / path) == digest, path
    for name, digest in manifest["compressed_sha256"].items():
        assert file_hash(DEST / name) == digest, name
    pairs = {p["source_seed"]: p for p in manifest["pairs"]}
    message_counts = defaultdict(Counter)
    frame_counts = defaultdict(Counter)
    protected = defaultdict(Counter)
    obligations = defaultdict(Counter)
    reasons = defaultdict(Counter)
    changes = defaultdict(Counter)
    examples = {}
    seen = set()
    for row in records("messages.jsonl.gz"):
        seed = row["seed"]
        msg = row["source"]
        mid, kind = msg["mid"], msg["kind"]
        assert (seed, mid) not in seen
        seen.add((seed, mid))
        group = pairs[seed]["family"]
        for name in ("fixed", "lookahead"):
            outcome = row[name]
            assert outcome["generated_ns"] == msg["generated_ns"] and outcome["ue"] == msg["ue"]
            assert outcome["timely"] == (outcome["completion_ns"] is not None
                                         and outcome["completion_ns"] <= msg["deadline_ns"])
            reasons[group, kind, name][outcome["reason"]] += 1
            message_counts[seed, name, kind]["generated"] += 1
            message_counts[seed, name, kind]["timely"] += outcome["timely"]
            if kind == "periodic":
                protected[seed, name, str(msg["ue"])]["timely"] += outcome["timely"]
        if kind == "periodic":
            obligations[seed][msg["ue"]] += 1
            if not row["offline_solo_bound"]["possible_in_isolation"]:
                message_counts[seed, "bound", kind]["impossible"] += 1
        for contrast, left in (("continuous", row["fixed"]),
                               ("first_fork", row.get("fixed_once", row["lookahead"]))):
            right = row["lookahead"]
            key = ("rescued" if right["timely"] else "displaced") if left["timely"] != right["timely"] else None
            if key:
                changes[seed, contrast, kind][key] += 1
                if contrast == "first_fork":
                    examples.setdefault((seed, kind, key), {
                        "mid": mid, "deadline_ns": msg["deadline_ns"],
                        "fixed_once": left, "lookahead": right,
                    })
    for row in records("decisions.jsonl.gz"):
        seed = row["seed"]
        for name in ("fixed", "lookahead"):
            d = row[name]
            assert all(g[0] < d["freeze_ns"] for g in d["public_groups"])
            assert not d["known_recoveries"]
            tiles = [t for t, _ in d["directed"]]
            assert len(set(tiles)) == len(tiles) and all(0 <= t < 16 for t in tiles)
            counts = frame_counts[seed, name]
            assert d["frame"] == counts["frames"]
            counts.update(frames=1, deferrable_frames=int(d["has_deferral"]),
                          changed_frames=int(d["observable_override"]),
                          future_deferrable_frames=int(d["has_next_frame_alternative"]),
                          grants=len(tiles))
    expected_decodes = {}
    parameters = SystemParameters()
    for seed, p in pairs.items():
        assert p["periodic_impossible_even_isolated"] == message_counts[seed, "bound", "periodic"]["impossible"]
        for name in ("fixed", "lookahead"):
            result = p[name]
            for kind in ("periodic", "event"):
                assert message_counts[seed, name, kind] == {
                    "generated": result["totals"][kind], "timely": result["timely"][kind]}
                for contrast in ("continuous", "first_fork"):
                    if contrast in p:
                        for key in ("rescued", "displaced"):
                            assert p[contrast][kind][key] == changes[seed, contrast, kind][key]
            for ue, v in result["per_flow"].items():
                assert v["timely"] == protected[seed, name, ue]["timely"]
                assert v["generated"] == obligations[seed][int(ue)]
            f = frame_counts[seed, name]
            for field in ("frames", "deferrable_frames", "changed_frames", "future_deferrable_frames"):
                assert f[field] == result[field]
            costs = result["costs"]
            assert counts_match(costs, f)
        # Retrospective explanation of the registered first-shot fading model.
        expected_decodes[seed] = sum(
            count * math.exp(-parameters.noise_power_mw * parameters.sinr_threshold_linear /
                             _mean_power(p["radio_seed"], ue)) for ue, count in obligations[seed].items())
    dependencies = [
        "r20_6g_tsn/model/cqf_service.py", "r20_6g_tsn/model/timebase.py",
        "r20_6g_tsn/research/jf_r20_vq_su_endpoint_timing_diagnostic_v1.py",
    ]
    return {
        "verified_pairs": len(pairs), "unique_messages": len(seen),
        "policy_frame_records": sum(c["frames"] for c in frame_counts.values()),
        "python": platform.python_version(), "numpy": np.__version__,
        "additional_dependency_hashes_at_audit": {p: file_hash(ROOT / p) for p in dependencies},
        "loss_stage_counts": {"/".join(k): dict(v) for k, v in sorted(reasons.items())},
        "first_fork_examples": [{"seed": s, "kind": k, "direction": d, **v}
                                for (s, k, d), v in examples.items()],
        "analytic_expected_periodic_radio_successes_by_seed": expected_decodes,
    }


def counts_match(costs, frames):
    return (frames["grants"] == costs["directed_grants"] == costs["periodic_grants"]
            and costs["recovery_grants"] == 0
            and costs["data_rb_slots"] == frames["frames"] * 16
            and costs["open_gf_rb_slots"] + costs["directed_grants"] == costs["data_rb_slots"]
            and costs["signaling_slots"] == 3 * frames["frames"]
            and costs["occupied_rb_slots"] == costs["directed_grants"] + costs["gf_occupied_rb_slots"])


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with Python assertions enabled")
    result = audit()
    dest = DEST / "audit.json"
    dest.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Verified {result['verified_pairs']} pairs, {result['unique_messages']} message identities.")
