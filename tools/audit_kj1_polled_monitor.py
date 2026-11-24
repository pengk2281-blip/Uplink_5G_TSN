"""Paired finite-source audit; run with python -m tools.audit_kj1_polled_monitor."""
import csv
import gzip
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from r20_6g_tsn.research.kj1_polled_monitor_v1 import Episode, Profile, make_messages
from r20_6g_tsn.research.kj1_polled_monitor_rules_v1 import Rule

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "r20_6g_tsn/artifacts/kj1_polled_monitor_v1"
PROTOCOL = "a0bdbadc78588911f4e6c5266c45faa72cdf1ba3172d834ea40a292090fdc6de"


def group(msg):
    if msg.ue < 12:
        return "critical"
    return "event" if msg.ue < 24 else "monitor"


def timely(msg, end):
    if end is None:
        return False
    deadline = msg.due * 1000
    return end < deadline if group(msg) == "monitor" else end <= deadline


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def physical(plan):
    return tuple(sorted((int(ue), int(offset)) for ue, offset in plan))


class Observed:
    def __init__(self, arm, examine=False):
        self.rule = Rule(arm)
        self.arm = arm
        self.last_tick = None
        self.rows = {}
        self.examine = examine

    def choose(self, state):
        grant = self.rule.choose(state)
        if self.examine and self.last_tick != state.tick:
            self.last_tick = state.tick
            decision = self.rule.decisions[self.rule.batch_number]
            pair = physical(decision["pair"])
            progress = physical(decision["progress"])
            selected = pair if self.arm == "pair" else progress
            eligible = sorted({g.ue for g in state.legal_actions()})
            row = dict(eligible=eligible, pair=pair, progress=progress, selected=selected,
                       monitor_status=decision["monitor_status"],
                       last_monitor_rx=dict(state.last_monitor_rx), last_chance=decision["last_chance"])
            if pair != progress:
                row.update(
                    requests={u: [req.first_us, req.low_us, req.high_us] for u, req in state.pending.items()},
                    committed={u: value[0].slot for u, value in state.committed.items()},
                    fixed_monitor=physical(decision["forced_pair_monitors"]),
                )
            self.rows[state.tick] = row
        return grant


def run(profile, messages, arm, rich=False):
    policy = Observed(arm, rich)
    ep = Episode(profile, messages, policy)
    while not ep.complete:
        ep.step()
    results = ep.result()
    assert set(results) == set(messages) and len(results) == len(messages)
    assert all(bool(ok) == timely(m, end) for m, (end, ok) in results.items())
    plans = defaultdict(list)
    for tick, ue, width, interval, pid, ndi in ep.grant_log:
        offset = (interval[0] % 5_000_000 - 4_000_000) // 500_000
        assert offset in (0, 1) and width == profile.width(ue)
        plans[tick].append((ue, offset))
    for tick, grants in plans.items():
        assert len(grants) == len({u for u, _ in grants}) <= 4
        assert all(sum(profile.width(u) for u, o in grants if o == offset) <= 24 for offset in (0, 1))
    for tick, row in policy.rows.items():
        assert physical(plans[tick]) == row["selected"], (tick, row, plans[tick])
    return ep, results, plans, policy.rows


def per_flow(results):
    rows = []
    for ue in sorted({m.ue for m in results}):
        stream = sorted((m for m in results if m.ue == ue), key=lambda m: m.seq)
        run_length = max_run = n = 0
        for m in stream:
            ok = results[m][1]
            n += int(ok)
            run_length = 0 if ok else run_length + 1
            max_run = max(run_length, max_run)
        rows.append((ue, group(stream[0]), len(stream), n, max_run))
    return rows


def audit():
    assert digest(OUT / "PROTOCOL.md") == PROTOCOL
    profile = Profile.create()
    assert (profile.state_width, profile.event_width, profile.monitor_width) == (9, 15, 7)
    summary = {"protocol_sha256": PROTOCOL, "seeds": {}}
    with (OUT / "flows.csv").open("w", newline="", encoding="utf-8") as ff, \
            (OUT / "changed_events.csv").open("w", newline="", encoding="utf-8") as fc, \
            gzip.open(OUT / "endpoints.csv.gz", "wt", newline="", encoding="utf-8") as fe, \
            gzip.open(OUT / "decisions.jsonl.gz", "wt", encoding="utf-8") as fd, \
            gzip.open(OUT / "grants.csv.gz", "wt", newline="", encoding="utf-8") as fg:
        fw, cw, ew, gw = (csv.writer(f) for f in (ff, fc, fe, fg))
        fw.writerow(("seed", "arm", "ue", "class", "generated", "timely", "max_consecutive_misses"))
        cw.writerow(("seed", "reference", "alternative", "ue", "seq", "born_us", "due_us",
                     "reference_slot", "alternative_slot", "reference_end_ns", "alternative_end_ns", "change"))
        ew.writerow(("seed", "arm", "ue", "seq", "born_us", "due_us", "slot", "end_ns", "open_end_ns", "timely"))
        gw.writerow(("seed", "arm", "dci_ns", "ue", "width", "tx_start_ns", "tx_end_ns", "pid", "ndi"))
        for seed in range(8000, 8012):
            full = make_messages(seed, profile)
            original = [m for m in full if group(m) != "monitor"]
            records, totals = {}, {}
            for arm, mode, source in [
                ("pair", "pair", full), ("progress", "progress", full), ("literal", "literal", full),
                ("pair_events", "pair", original), ("progress_events", "progress", original),
            ]:
                ep, res, plans, rows = run(profile, source, mode, arm in ("pair", "progress"))
                records[arm] = (res, ep.runtime.sent)
                opens = ep.runtime.egress.always_open
                flips = Counter()
                for m, (end, ok) in sorted(res.items()):
                    ew.writerow((seed, arm, m.ue, m.seq, m.born, m.due, ep.runtime.sent.get(m), end, opens.get(m), int(ok)))
                    if ok != timely(m, opens.get(m)):
                        flips[group(m)] += 1
                for tick, ue, width, interval, pid, ndi in ep.grant_log:
                    gw.writerow((seed, arm, tick, ue, width, *interval, pid, ndi))
                for row in per_flow(res):
                    fw.writerow((seed, arm, *row))
                delivery = {c: sum(ok for m, (_, ok) in res.items() if group(m) == c)
                            for c in ("critical", "event", "monitor")}
                diagnostics = Counter()
                for tick, row in rows.items():
                    fd.write(json.dumps(dict(seed=seed, arm=arm, freeze_ns=tick-500_000, **row)) + "\n")
                    pair, progress = row["pair"], row["progress"]
                    if pair != progress:
                        diagnostics["plan_difference"] += 1
                        if [a for a in pair if a[0]>=24] != [a for a in progress if a[0]>=24]:
                            diagnostics["monitor_position_difference"] += 1
                        if row["fixed_monitor"] != pair:
                            diagnostics["difference_with_fixed_monitor"] += 1
                    if sum(u>=24 for u in row["eligible"]) == 2:
                        diagnostics["both_monitors_eligible"] += 1
                packing = Counter()
                for grants in plans.values():
                    mons = [o for u,o in grants if u >= 24]
                    if len(mons)==2:
                        packing["same_slot" if mons[0]==mons[1] else "split_slots"] += 1
                totals[arm] = dict(delivery=delivery, resources=dict(ep.runtime.resource),
                                   gate_flips=dict(flips), diagnostics=dict(diagnostics), packing=dict(packing),
                                   max_positive_sr_run=ep.runtime.max_run)
            comparisons = {}
            for left, right in (("pair","progress"), ("literal","pair"), ("pair_events","pair"),
                                ("progress_events","progress"), ("pair_events","progress_events")):
                a, sa = records[left]
                b, sb = records[right]
                counts = Counter()
                for m, (end, ok) in sorted(a.items()):
                    if group(m) != "event":
                        continue
                    other, okb = b[m]
                    counts["events"] += 1
                    if end != other:
                        counts["end_changed"] += 1
                    if sa.get(m) != sb.get(m):
                        counts["slot_changed"] += 1
                    if ok != okb:
                        sign = "rescued" if okb else "displaced"
                        counts[sign] += 1
                        cw.writerow((seed,left,right,m.ue,m.seq,m.born,m.due,sa.get(m),sb.get(m),end,other,sign))
                comparisons[left+"->"+right] = dict(counts)
            summary["seeds"][seed] = dict(arms=totals, comparisons=comparisons)
            print(seed, {k:v["delivery"]["event"] for k,v in totals.items()}, flush=True)
    files = [Path(__file__), *(ROOT / ("r20_6g_tsn/research/kj1_polled_monitor"+suffix+".py")
                              for suffix in ("_v1", "_rules_v1"))]
    summary["implementation_sha256"] = {str(p.relative_to(ROOT)):digest(p) for p in files}
    (OUT/"summary.json").write_text(json.dumps(summary, indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    audit()
