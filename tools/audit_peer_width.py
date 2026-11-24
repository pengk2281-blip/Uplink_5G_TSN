"""Reconcile the peer-width grant journal, source identities and endpoint results."""

import argparse
from bisect import bisect_left
from collections import Counter, defaultdict
import gzip
from itertools import groupby, zip_longest
import json
from pathlib import Path

from tools import replay_peer_width as width
from tools.replay_workcell_service_debt import net_capacity


def records(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        yield from map(json.loads, stream)


def archived_grants(path):
    for batch in records(path):
        for pos, gw in enumerate(batch["assigned"]):
            if gw is not None:
                yield (batch["batch"], pos, gw, batch["committed_capacity_IP_B"][pos], batch["used_IP_B"][pos])


def check_legacy(folder, archive):
    grants = ((r["batch"], r["pos"], r["gateway"], r["capacity_IP_B"], r["used_IP_B"])
              for r in records(folder / "grants.jsonl.gz"))
    for new, old in zip_longest(grants, archived_grants(archive / "grants.jsonl.gz")):
        assert new == old, (folder, new, old)


def check_grants(folder, policy, capacities, costs):
    totals = Counter()
    reuse = defaultdict(Counter)
    for batch_id, rows in groupby(records(folder / "grants.jsonl.gz"), lambda r: r["batch"]):
        batch = list(rows)
        assert len(batch) <= 2 and len({r["order"] for r in batch}) == len(batch)
        for r in batch:
            gw, n = r["gateway"], r["width"]
            assert r["positive_candidates_mask"] & (1 << gw)
            assert 0 <= r["report_public_ns"] < r["cut_ns"] == batch_id * 5_000_000
            assert 0 <= r["used_IP_B"] <= r["capacity_IP_B"] == capacities[n]
            minimum = min(106, bisect_left(capacities, r["target_IP_B"], lo=1))
            assert r["min_width"] == minimum
            expected = 106 if policy == "whole" else minimum
            if policy == "share":
                expected = min(expected, 106 - r["first_prb"])
            assert n == expected
            totals["grants"] += 1
            totals["PUSCH_PRB_symbols_granted"] += 12 * n
            totals["used_IP_B"] += r["used_IP_B"]
            totals["BSR_B_in_TB"] += 2 * bool(r["used_IP_B"])
            totals["CCE_charged"] += 4
        for pos, group in groupby(batch, lambda r: r["pos"]):
            slot = list(group)
            first = slot[0]
            assert pos in (0, 1) and first["first_prb"] == 0
            assert sum(r["width"] for r in slot) <= 106
            scopes = ["all"]
            if first["gateway"] >= width.source.VEHICLE_OFFSET:
                scopes.append("vehicle_first")
            for scope in scopes:
                reuse[scope]["gross_PRB_symbols"] += 12 * (106 - first["width"])
            if len(slot) == 2:
                second = slot[1]
                assert policy in ("fit", "share") and pos == 0
                assert first["gateway"] != second["gateway"] and second["first_prb"] == first["width"]
                if second["used_IP_B"]:
                    if "vehicle_first" in scopes and second["gateway"] < width.source.VEHICLE_OFFSET:
                        scopes.append("vehicle_to_press")
                    for scope in scopes:
                        reuse[scope]["reused_PRB_symbols"] += 12 * second["width"]
                        reuse[scope]["second_UE_IP_B"] += second["used_IP_B"]
                        reuse[scope]["slots_reused"] += 1
    assert all(costs[k] == n for k, n in totals.items())
    return dict(reuse)


def check_messages(folder, baseline, costs):
    flows = defaultdict(Counter)
    streak = Counter()
    last_birth = {}
    seen = set()
    late, saved, lost, gate_flips = [], [], [], []
    for r in records(folder / "messages.jsonl.gz"):
        key = r["id"]
        assert key not in seen
        seen.add(key)
        old = baseline[key]
        for field in ("src", "dst", "gateway", "born_ns", "deadline_ns", "kind", "ip_B"):
            assert old[field] == r[field]
        assert r["timely"] == (r["end_ns"] <= r["deadline_ns"])
        assert r["open_timely"] == (r["open_end_ns"] <= r["deadline_ns"])
        if r["born_ns"] < 0:
            continue
        flow = (r["src"], r["dst"], r["kind"])
        assert r["born_ns"] >= last_birth.get(flow, -1)
        last_birth[flow] = r["born_ns"]
        stats = flows[flow]
        stats["total"] += 1
        stats["timely"] += r["timely"]
        delay = r["end_ns"] - r["born_ns"]
        stats["max_delay_ns"] = max(stats["max_delay_ns"], delay)
        streak[flow] = 0 if r["timely"] else streak[flow] + 1
        stats["max_consecutive_misses"] = max(stats["max_consecutive_misses"], streak[flow])
        if not r["timely"]:
            late.append(dict(id=key, gateway=r["gateway"], end_ns=r["end_ns"], deadline_ns=r["deadline_ns"]))
        if old["timely"] != r["timely"]:
            (saved if r["timely"] else lost).append(key)
        if r["open_timely"] != r["timely"]:
            gate_flips.append(key)
    assert seen == baseline.keys()
    assert sum(r["ip_B"] for r in baseline.values()) == costs["used_IP_B"]
    per_flow = [dict(src=s, dst=d, kind=k, **v) for (s, d, k), v in sorted(flows.items())]
    return dict(per_flow=per_flow, late=late, saved_vs_whole=saved, lost_vs_whole=lost,
                gate_vs_open_flips=gate_flips)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=width.ROOT)
    root = parser.parse_args().out
    result = {}
    for profile, (mcs, _) in width.peer.PROFILES.items():
        capacities = [0] + [net_capacity(w, mcs) for w in range(1, 107)]
        for segment in ("q1", "q3"):
            base = root / profile / segment
            archive = width.peer.DEFAULT_ROOT / profile / segment / "wait"
            baseline = {r["id"]: r for r in records(archive / "messages.jsonl.gz")}
            check_legacy(base / "whole", archive)
            for policy in width.POLICIES:
                folder = base / policy
                costs = json.loads((folder / "summary.json").read_text(encoding="utf-8"))["costs"]
                reuse = check_grants(folder, policy, capacities, costs)
                outcomes = check_messages(folder, baseline, costs)
                result[f"{profile}/{segment}/{policy}"] = dict(costs=costs, reuse=reuse, **outcomes)
    with (root / "audit.json").open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    print("Verified", len(result), "full trajectories.")


if __name__ == "__main__":
    main()
