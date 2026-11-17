"""Independently reconcile held-out physical grants, endpoints and the published CSVs."""
import argparse
from collections import Counter, defaultdict
import csv
import gzip
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.run_kj1_industrial_autonomous_ppo import ART, EVAL, REPLICAS, sha, write_json
from r20_6g_tsn.research.kj1_industrial_flow_profile_v1 import make_traffic


def expect(x, y, label):
    if x != y:
        raise ValueError(f"{label}: {str(x)[:120]} != {str(y)[:120]}")


def audit(out):
    run = json.loads((out / "run.json").read_text(encoding="utf-8"))
    expect(run["status"], "complete", "run completeness")
    for name, digest in {**run["frozen_before_evaluation"], **run["outputs_sha256"]}.items():
        expect(sha(out / name), digest, name)
    results = json.loads((out / "results.json").read_text(encoding="utf-8"))
    expected_diffs, expected_grants, direct = {}, {}, {}
    tables = defaultdict(Counter)
    endpoints, histories = {}, {}
    budget = {}
    for seed in EVAL:
        periodic, events = make_traffic("control", seed)
        budget[seed] = {(m.ue, m.seq): (m.born, m.due) for m in periodic + events}
    with gzip.open(out / "heldout_traces.jsonl.gz", "rt", encoding="utf-8") as f:
        for line in f:
            record = json.loads(line)
            seed, rep, arm = (record[k] for k in ("seed", "replica", "arm"))
            k = seed, rep, arm
            if k in endpoints:
                raise ValueError("duplicate replay")
            rows = {}
            granted = set()
            rx = set()
            exact = {}
            pending = {b: n for b, n, _ in record["inflight"]}
            for b, steps in record["batches"]:
                actions = []
                occupied = set()
                used_ue = set()
                for micro, (a, mask, zero) in enumerate(steps):
                    expect(bool(mask & (1 << a)), True, "legal action")
                    expect(bool(mask & (1 << 24)), True, "legal stop")
                    if zero is not None and a != zero:
                        direct[seed, rep, b, micro] = a, zero, mask, pending[b]
                    if a == 24:
                        expect(micro, len(steps) - 1, "stop ended batch")
                    else:
                        ue, slot = 12 + a // 2, 2 * b + a % 2
                        if slot in occupied or ue in used_ue:
                            raise ValueError("collision in scheduled positions")
                        used_ue.add(ue)
                        occupied.add(slot)
                        granted.add((ue, slot))
                        actions.append(a)
                exact[b] = actions
            expect(set(exact), set(range(205)), "decision horizons")
            status, src = Counter(), {}
            for ue, seq, born, due, slot, decoded, end, opened, timely in record["messages"]:
                src[ue, seq] = born, due
                expect(timely, bool(end is not None and end <= due * 1000), "gated deadline")
                expect(slot is None, decoded is None, "ideal radio")
                expect(decoded is None, end is None, "gateway settlement")
                if slot is not None:
                    expected_radio = (slot // 2 * 5000 + 4500 + (slot % 2) * 500) * 1000
                    expect(decoded, expected_radio, "radio clock")
                    if end < decoded + 500000 or opened < decoded + 500000:
                        raise ValueError("egress before forward ready")
                if ue < 12:
                    status[ue] += int(timely)
                else:
                    rows[ue, seq] = (timely, born, due, slot, decoded, end)
                    if slot is not None:
                        if (ue, slot) in rx or (ue, slot) not in granted:
                            raise ValueError("unlinked or reused dynamic grant")
                        rx.add((ue, slot))
            expect(src, budget[seed], "original source identities and deadlines")
            sm = record["metrics"]
            expect(list(status[u] for u in range(12)), sm["status"], "periodic flows")
            expect(sum(m[0] for m in rows.values()), sm["timely"], "events")
            expect(len(granted) - len(rx), sm["resource"]["empty_dg"], "empty grants")
            expect(len(granted) * 180, sm["resource"]["dg_reserved_prb_symbols"], "DG budget")
            expect(len(rx) * 180, sm["resource"]["dg_actual_prb_symbols"], "DG usage")
            expect(len(granted) * 4, sm["resource"]["dci_cce"], "CCE")
            expect(sm, (results["by_source"][str(seed)]["rule"] if arm == "rule" else
                        results["by_source"][str(seed)][str(rep)][arm]), "trace vs published summary")
            endpoints[k], histories[k] = rows, exact
            tab = tables[rep, arm]
            tab.update(sm["resource"])
            tab.update({"events": len(rows), "timely": sm["timely"], "status": sum(status.values()),
                        "grants": len(granted), "gate_crossed": sm["gate_crossed"],
                        "decisions": sm["decisions"], "discretionary": sm["contested"],
                        "event_inflight_batches": sm["event_inflight_batches"],
                        "inflight_multiple": sm["inflight_and_multiple_UE"]})
    expect(len(endpoints), len(EVAL) * (1 + len(REPLICAS) * 4), "coverage")
    for seed in EVAL:
        for rep in REPLICAS:
            key = seed, rep, "vq"
            def slot_results(replay_key):
                outcomes = {2 * b + a % 2: "empty" for b, actions in histories[replay_key].items()
                            for a in actions}
                for ok, _, _, slot, _, _ in endpoints[replay_key].values():
                    if slot is not None:
                        outcomes[slot] = "timely" if ok else "late"
                return outcomes
            physical_vq = slot_results(key)
            physical_rule = slot_results((seed, 0, "rule"))
            empty_ref = Counter(physical_rule.get(slot, "unused") for slot, value in physical_vq.items()
                                if value == "empty")
            for case, n in empty_ref.items():
                tables[rep, "vq"]["empty_slot_rule_" + case] += n
            for arm in ("rule", "bc", "no_vq", "masked"):
                ref = (seed, 0 if arm == "rule" else rep, arm)
                counts = Counter(saved=0, lost=0, physical=0, order_only=0)
                for msg, v in endpoints[key].items():
                    o = endpoints[ref][msg]
                    if o[0] != v[0]:
                        sign = 1 if v[0] else -1
                        expected_diffs[(seed, rep, arm) + msg] = (sign, *v[1:3], o[3], v[3], o[4], v[4], o[5], v[5])
                        counts["saved" if sign > 0 else "lost"] += 1
                for b, v in histories[key].items():
                    o = histories[ref][b]
                    if o != v:
                        kind = "order_only" if set(o) == set(v) else "physical"
                        counts[kind] += 1
                        expected_grants[seed, rep, arm, b] = (kind, o, v, sorted(set(o)-set(v)), sorted(set(v)-set(o)))
                expect(dict(counts), results["pairs"][f"{seed}/{rep}"][arm], "paired summary")
    sizes = {"events": len(expected_diffs), "grants": len(expected_grants), "direct": len(direct)}
    def integer(s):
        return int(s) if s else None
    with (out / "event_differences.csv").open(encoding="utf-8", newline="") as f:
        for d in csv.DictReader(f):
            key = int(d["seed"]), int(d["replica"]), d["other"], int(d["ue"]), int(d["seq"])
            fields = "sign born_us due_us other_slot vq_slot other_radio_ns vq_radio_ns other_exit_ns vq_exit_ns"
            expect(tuple(integer(d[s]) for s in fields.split()), expected_diffs.pop(key), "event CSV")
    with (out / "grant_differences.csv").open(encoding="utf-8", newline="") as f:
        for d in csv.DictReader(f):
            key = int(d["seed"]), int(d["replica"]), d["other"], int(d["batch"])
            vals = [list(map(int, d[s].split())) for s in ("other_order", "vq_order", "removed", "added")]
            expect((d["type"], *vals), expected_grants.pop(key), "grant CSV")
    branches = defaultdict(Counter)
    alone = Counter()
    with (out / "intervention_events.csv").open(encoding="utf-8", newline="") as f:
        for d in csv.DictReader(f):
            case = tuple(int(d[s]) for s in ("seed", "replica", "intervention_batch", "intervention_micro"))
            v = endpoints[case[0], case[1], "vq"][int(d["ue"]), int(d["seq"])]
            expect(bool(int(d["sign"]) > 0), v[0], "one-change reference")
            expect(v[1:], tuple(integer(d[s]) for s in ("born_us", "due_us", "vq_slot", "vq_radio_ns", "vq_exit_ns")), "one-change endpoint")
            end = integer(d["other_exit_ns"])
            expect(end is not None and end <= v[2] * 1000, not v[0], "one-change alternative")
            branches[case]["saved" if v[0] else "lost"] += 1
    with (out / "same_state_changes.csv").open(encoding="utf-8", newline="") as f:
        for d in csv.DictReader(f):
            key = tuple(int(d[s]) for s in ("seed", "replica", "batch", "micro"))
            expect(tuple(int(d[s]) for s in ("vq_action", "masked_action", "legal_mask", "previous_event_inflight")),
                   direct.pop(key), "ablation choices")
            if int(d["replayed"]):
                counts = branches.pop(key, Counter())
                saved, lost = (int(d[s]) for s in ("saved", "lost"))
                expect((saved, lost), (counts["saved"], counts["lost"]), "single-action endpoints")
                alone.update({"replayed": 1, "positive": int(saved > lost), "negative": int(saved < lost),
                              "net_zero": int(saved == lost), "changed_identities": int(saved + lost > 0),
                              "with_event_inflight": int(d["previous_event_inflight"]) > 0})
    expect([len(x) for x in (expected_diffs, expected_grants, direct, branches)], [0]*4, "exhaustive CSV coverage")
    return {"replays": len(endpoints), "differing_rows": sizes, "single_action": alone,
            "totals": {f"{rep}/{arm}": val for (rep, arm), val in tables.items()}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ART)
    out = parser.parse_args().out
    receipt = audit(out)
    write_json(out / "audit.json", receipt)
    print(f"Verified {receipt['replays']} complete traces, differences {receipt['differing_rows']}")
