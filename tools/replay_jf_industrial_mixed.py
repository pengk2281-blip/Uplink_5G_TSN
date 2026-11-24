"""Paired development replay for the registered JointFlow mixed industrial workload."""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import contextmanager
from dataclasses import asdict
import gzip
import hashlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from r20_6g_tsn.research.jf_industrial_mixed_access_v1 import (
    FRAME_NS, RBS, SLOT_NS, directed_would_decode, gateway_ingress_ns,
)
from r20_6g_tsn.research.jf_industrial_mixed_flow_v1 import build_workload, earliest_completion_ns
from r20_6g_tsn.research.jf_industrial_mixed_rollout_v1 import run_episode


ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "r20_6g_tsn/artifacts/jf_industrial_mixed_v1"
DESIGN = [("beta", 27111701 + i, 37111701 + i) for i in range(8)]
DESIGN += [("poisson", 27111801 + i, 37111801 + i) for i in range(4)]
FRAMES = 1000


def canonical(row):
    return json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def file_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


@contextmanager
def zipped_rows(path):
    with path.open("wb") as raw:
        with gzip.GzipFile(filename="", fileobj=raw, mode="wb", compresslevel=4, mtime=0) as stream:
            with io.TextIOWrapper(stream, encoding="utf-8", newline="\n") as output:
                yield output


def write_row(output, row):
    output.write(canonical(row) + "\n")


def outcomes_comparison(left, right):
    if left.keys() != right.keys():
        raise ValueError("Policies did not settle the same generated messages")
    totals = {}
    for kind in ("periodic", "event"):
        counts = Counter()
        transitions = Counter()
        for mid, a in left.items():
            if a["kind"] != kind:
                continue
            b = right[mid]
            if (a["ue"], a["generated_ns"], a["deadline_ns"], kind) != (
                    b["ue"], b["generated_ns"], b["deadline_ns"], b["kind"]):
                raise ValueError(f"Unpaired source at {mid}")
            counts["generated"] += 1
            for key, row in (("left", a), ("right", b)):
                counts[key + "_timely"] += int(row["timely"])
                counts[key + "_open_timely"] += int(row["open_timely"])
                counts[key + "_open_only"] += int(row["open_timely"] and not row["timely"])
                counts[key + "_cqf_only"] += int(row["timely"] and not row["open_timely"])
            if a["timely"] != b["timely"]:
                label = "rescued" if b["timely"] else "displaced"
                counts[label] += 1
                transitions[f"{label}:{a['reason']} -> {b['reason']}"] += 1
        for key in ("rescued", "displaced", "left_timely", "right_timely"):
            counts.setdefault(key, 0)
        counts["net"] = counts["rescued"] - counts["displaced"]
        if counts["net"] != counts["right_timely"] - counts["left_timely"]:
            raise AssertionError("Identity and rate comparisons disagree")
        totals[kind] = {**counts, "changed_reason_pairs": dict(transitions)}
    return totals


def solo_periodic_bound(message, radio_seed):
    """Search every dedicated, timely isolated placement, even one unknown to the scheduler."""
    timely_tiles = 0
    for frame in range(message.ready_ns // FRAME_NS, message.deadline_ns // FRAME_NS + 1):
        for tile in range(4 * RBS):
            start = frame * FRAME_NS + tile // RBS * SLOT_NS
            if start < message.ready_ns:
                continue
            ingress = gateway_ingress_ns(frame, tile)
            if earliest_completion_ns(message, ingress) > message.deadline_ns:
                continue
            timely_tiles += 1
            if directed_would_decode(message.ue, frame, tile, radio_seed):
                return {"possible_in_isolation": True, "witness": [frame, tile]}
    return {"possible_in_isolation": False, "eligible_tiles": timely_tiles}


def run_pair(family, source_seed, radio_seed, message_file, decision_file):
    args = {"frames": FRAMES}
    workload = build_workload(family, source_seed, **args)
    source_id = hashlib.sha256()
    for msg in workload:
        source_id.update((canonical(asdict(msg)) + "\n").encode())
    fixed = run_episode(workload, radio_seed, "fixed", **args)
    history = run_episode(workload, radio_seed, "lookahead", **args)
    if len(fixed.decisions) != len(history.decisions):
        raise ValueError("Policy comparison does not use a common time horizon")
    changed = [a["frame"] for a, b in zip(fixed.decisions, history.decisions)
               if a["directed"] != b["directed"]]
    first = changed[0] if changed else None
    fork = None
    if first is not None:
        fork = run_episode(workload, radio_seed, "lookahead", override_frame=first, **args)
        for b, c, a in zip(history.decisions, fork.decisions, fixed.decisions):
            if b["frame"] > first:
                break
            if b["frame"] < first and (b != c or b["directed"] != a["directed"]):
                raise AssertionError("Different prefix in causal replay")
            if b["frame"] == first and (a["directed"] != c["directed"] or
                                        b["public_groups"] != c["public_groups"]):
                raise AssertionError("First-divergence override or public history mismatch")
    receipt = {"family": family, "source_seed": source_seed, "radio_seed": radio_seed,
               "source_sha256": source_id.hexdigest(), "changed_action_frames": len(changed),
               "first_divergence": first, "continuous": outcomes_comparison(fixed.outcomes, history.outcomes),
               "fixed": fixed.summary, "lookahead": history.summary}
    if fork:
        receipt["first_fork"] = outcomes_comparison(fork.outcomes, history.outcomes)
        receipt["fixed_once_then_lookahead"] = fork.summary
    source_map = {m.mid: m for m in workload}
    if set(source_map) != set(fixed.outcomes):
        raise ValueError("Generated and settled message denominators differ")
    impossible = Counter()
    for mid in sorted(fixed.outcomes):
        msg = source_map[mid]
        row = {"seed": source_seed, "source": asdict(msg), "fixed": fixed.outcomes[mid],
               "lookahead": history.outcomes[mid]}
        if msg.kind == "periodic":
            bound = solo_periodic_bound(msg, radio_seed)
            row["offline_solo_bound"] = bound
            if not bound["possible_in_isolation"]:
                if row["fixed"]["timely"] or row["lookahead"]["timely"]:
                    raise AssertionError("Timely packet contradicted the isolated radio upper bound")
                impossible[msg.ue] += 1
        if fork and fork.outcomes[mid] != history.outcomes[mid]:
            row["fixed_once"] = fork.outcomes[mid]
        write_row(message_file, row)
    receipt["periodic_impossible_even_isolated"] = sum(impossible.values())
    receipt["impossible_per_flow"] = dict(sorted(impossible.items()))
    for i, (a, b) in enumerate(zip(fixed.decisions, history.decisions)):
        row = {"seed": source_seed, "fixed": a, "lookahead": b}
        if fork and fork.decisions[i] != b:
            row["fixed_once"] = fork.decisions[i]
        write_row(decision_file, row)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEST)
    destination = parser.parse_args().out
    destination.mkdir(parents=True, exist_ok=True)
    protocol = DEST / "PROTOCOL.md"
    sources = [protocol, Path(__file__).resolve()]
    sources.extend(sorted((ROOT / "r20_6g_tsn/research").glob("jf_industrial_mixed_*_v1.py")))
    sources.append(ROOT / "reproduction/core/system_model_v3.py")
    sources.append(ROOT / "reproduction/core/mcg_gf_noma_v3.py")
    versions = {p.relative_to(ROOT).as_posix(): file_hash(p) for p in sources}
    with TemporaryDirectory(dir=destination) as tmp:
        stage = Path(tmp)
        messages = stage / "messages.jsonl.gz"
        decisions = stage / "decisions.jsonl.gz"
        pairs = []
        with zipped_rows(messages) as m, zipped_rows(decisions) as d:
            for family, source, radio in DESIGN:
                pair = run_pair(family, source, radio, m, d)
                pairs.append(pair)
                print(f"{family} {source} paired", flush=True)
        if any(file_hash(ROOT / path) != digest for path, digest in versions.items()):
            raise RuntimeError("A source file changed during the campaign")
        receipt = {"frames": FRAMES, "pairs": pairs, "sources_sha256": versions,
                   "compressed_sha256": {p.name: file_hash(p) for p in (messages, decisions)}}
        summary = stage / "comparison.json"
        summary.write_text(json.dumps(receipt, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                           encoding="utf-8")
        for p in (messages, decisions, summary):
            p.replace(destination / p.name)


if __name__ == "__main__":
    main()
