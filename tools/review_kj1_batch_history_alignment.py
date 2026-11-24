"""Read finished development branches; evaluate public choices without running a scheduler."""
from collections import Counter, defaultdict
from itertools import combinations, product
from pathlib import Path
import gzip
import hashlib
import json

import numpy as np

from tools.eval_kj1_frozen_quota import EVENT_COST, STATE_COST, policy, required_after


ROOT = Path(__file__).resolve().parents[1] / "r20_6g_tsn" / "artifacts"
BATCH = ROOT / "industrial_batch_horizon_20261117"
SKIP = ROOT / "industrial_skip_option_20261117"
FUTURES = ROOT / "industrial_contention_futures_20261116"
OUT = ROOT / "kj1_batch_history_alignment_v1"
COMMON = (1.0, 0.8996, 0.7976)
FLEX = tuple(policy.FLEX)
CAP = (702, 100152)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def due(batch):
    return policy.dyn.flex_ues(batch)


def required(batch, last_miss):
    return {u for u in due(batch) if batch // 2 - last_miss[u] < policy.WINDOW}


def advance(batch, served, last_miss):
    after = last_miss.copy()
    for u in set(due(batch)) - set(served):
        after[u] = batch // 2
    return after


def floor_from(batch, last_miss):
    return sum(required_after((batch + int(u // 6 != batch % 2)) // 2, last_miss[u])
               for u in FLEX)


def subsets(batch, last_miss):
    mandatory = required(batch, last_miss)
    optional = sorted(set(due(batch)) - mandatory)
    for size in range(len(optional) + 1):
        for more in combinations(optional, size):
            yield mandatory.union(more)


def fits(state_count, first, second):
    remaining = [33 - 15 * first, 33 - 15 * second]
    return (first + second + state_count <= 4 and min(remaining) >= 0
            and sum(x // 9 for x in remaining) >= state_count)


def endpoint_slots(batch):
    return (*policy.previous.window_ends(batch), *policy.previous.window_ends(batch + 2)[:2])


def opportunity_vector(public, ue, kind, batch):
    row = public["retries" if kind == "retry" else "pending"][str(ue)]
    req = policy.air.Request(row[0], row[0], row[1])
    fractions = policy.ppo.opportunity_values(req, endpoint_slots(batch)[:4])
    assert all(abs(a - b) < 1e-10 for a, b in zip(fractions, row[2:]))
    return row


def head_positions(public, batch, layout, lag, criterion):
    """One unresolved head per UE. CRC-dependent retries enter only the indicated sensitivity."""
    ends = endpoint_slots(batch)
    chosen = {u: (slot, kind) for u, slot, kind in layout if kind != "state"}
    pending, retries = public["pending"], public["retries"]
    assert not (pending.keys() & retries.keys())
    heads = {}
    for kind, table in (("new", pending), ("retry", retries)):
        for key in table:
            if key in public["inflight"]:
                continue
            u = int(key)
            row = opportunity_vector(public, u, kind, batch)
            heads[u] = (row[0], row[1], -1)
    assert set(chosen) <= set(heads)
    bound = 0 if criterion == "every_birth" else 1
    now = sum(ends[slot] <= heads[u][bound] + 20000 for u, (slot, _) in chosen.items())
    for u in chosen:
        del heads[u]
    if criterion == "if_outstanding_fails":
        possible = [(int(key), *v[:3], *v[3:5]) for key, v in public["inflight"].items()]
        # This sensitivity includes both earlier and just-issued unconfirmed first grants.
        for u, (slot, kind) in chosen.items():
            if kind == "new":
                lo, hi = pending[str(u)][:2]
                possible.append((u, batch, slot, 0, lo, hi))
        # Count a just-issued first transmission once: in this conditional world it failed.
        for u, prior, slot, retry, lo, hi in possible:
            if retry:
                continue
            if u in chosen and prior == batch:
                now -= int(ends[slot] <= hi + 20000)
            start = prior * 5000 + 4000 + slot * 500
            ready = start + 500 + lag
            head = policy.dyn.harq.possible_head(policy.air.Request(lo, lo, hi), start, 20000)
            if head:
                assert u not in heads
                heads[u] = (head.low_us, head.high_us, ready)
    remaining = []
    for u, head in sorted(heads.items()):
        remaining.append((u, tuple(j for j, end in enumerate(ends[2:])
                                  if (batch + 1 + j // 2) * 5000 > head[2]
                                  and end <= head[bound] + 20000)))
    return now, remaining


def matching(public, batch, layout, state_ue, lag, criterion, keep_history):
    last = {int(k): v for k, v in public["last_miss"].items()}
    if not keep_history:
        last = {u: v if u == state_ue else -policy.WINDOW for u, v in last.items()}
    states = {u for u, _, k in layout if k == "state"}
    last = advance(batch, states, last)
    current_events = len(layout) - len(states)
    ctrl = public["budget"][0] - len(layout)
    area = public["budget"][1] - len(states) * STATE_COST - current_events * EVENT_COST
    now, heads = head_positions(public, batch, layout, lag, criterion)
    patterns = {(0, 0, 0, 0)}
    for _, slots in heads:
        added = set()
        for counts in patterns:
            for j in slots:
                if counts[j] < 2:
                    other = list(counts)
                    other[j] += 1
                    added.add(tuple(other))
        patterns |= added
    highest = -1
    for first in subsets(batch + 1, last):
        after_first = advance(batch + 1, first, last)
        for second in subsets(batch + 2, after_first):
            after_second = advance(batch + 2, second, after_first)
            eventual_states = len(first) + len(second) + floor_from(batch + 3, after_second)
            for counts in patterns:
                n = sum(counts)
                if (n > highest and fits(len(first), *counts[:2]) and fits(len(second), *counts[2:])
                        and n + eventual_states <= ctrl and EVENT_COST*n + STATE_COST*eventual_states <= area):
                    highest = n
    assert highest >= 0
    return now + highest


def align_layouts(physical):
    maps = {k: {u: (i, kind) for u, i, kind in v} for k, v in physical.items()}
    only = {k: maps[k].keys() - maps[other].keys() for k, other in (("A", "B"), ("B", "A"))}
    assert len(only["A"]) == len(only["B"]) == 1
    s = next(k for k in maps if maps[k][next(iter(only[k]))][1] == "state")
    e = "A" if s == "B" else "B"
    state, event = next(iter(only[s])), next(iter(only[e]))
    pos, kind = maps[e][event]
    assert kind == "new"
    return s, state, event, pos


def current_union_fits(public, batch, physical, state, event, focal_only):
    """Can this set share the present batch under the two slots, four DCIs and end quota?"""
    items = {u: k for v in physical.values() for u, _, k in v}
    if focal_only:
        items = {u: items[u] for u in set(public["required"]) | {state, event}}
    states = {u for u, k in items.items() if k == "state"}
    event_ues = [u for u, k in items.items() if k != "state"]
    left = advance(batch, states, {int(k): v for k, v in public["last_miss"].items()})
    total_states = len(states) + floor_from(batch + 1, left)
    ctrl, area = public["budget"]
    if (len(items) > 4 or total_states + len(event_ues) > ctrl
            or STATE_COST*total_states + EVENT_COST*len(event_ues) > area):
        return False
    choices = [tuple(i for i in (0, 1) if items[u] != "retry" or public["retries"][str(u)][2+i] > 0)
               for u in event_ues]
    return any(fits(len(states), slots.count(0), slots.count(1)) for slots in product(*choices))


def receipt(path, expected, seed, lag, aliases, batch, base_side):
    assert digest(path) == expected
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        records = [json.loads(line) for line in stream]
    assert len(records) == 2 and all(k[:2] == [seed, lag] for k, _ in records)
    blocks = {aliases[k[2]]: value for k, value in records}
    assert blocks.keys() == {"S", "E"}
    period = {}
    costs = {}
    grants = {}
    attempts = {}
    for side, block in blocks.items():
        by_ue = defaultdict(list)
        for u, seq, birth, deadline, end, ok, _ in block["messages"]:
            assert bool(ok) == (end is not None and end <= deadline*1000)
            if u < 12:
                assert seq == len(by_ue[u])
                by_ue[u].append(ok)
        assert sorted(by_ue) == list(range(12))
        windows = [min(sum(v[i:i+10]) for i in range(91)) for _, v in sorted(by_ue.items())]
        assert all(len(v) == 100 for v in by_ue.values())
        assert all(v >= (9 if u in FLEX else 10) for u, v in enumerate(windows))
        period[side] = {"timely": [sum(by_ue[u]) for u in range(12)], "min_in_ten": windows}
        c = block["cost"]
        costs[side] = {"actual": c["dg_actual_prb_symbols"], "locked": c["dg_reserved_prb_symbols"],
                       "grants": len(block["grants"]), "cce": c["dci_cce"],
                       "empty": c.get("empty_dg", 0), "regrants": c.get("regrant", 0),
                       "positive_sr": c["positive_sr"], "sr_reserved": c["sr_reserved_prb_symbols"],
                       "cg_actual": c["cg_actual_prb_symbols"], "cg_reserved": c["cg_reserved_prb_symbols"],
                       "pdcch_reserved": c["pdcch_reserved_cce"]}
        assert costs[side]["grants"] <= CAP[0] and costs[side]["locked"] <= CAP[1]
        assert 4*costs[side]["grants"] == costs[side]["cce"]
        assert costs[side]["locked"] - costs[side]["actual"] == EVENT_COST*costs[side]["empty"]
        grants[side] = {g[0]: (g[1]%2, g[3], g[6]) for g in block["grants"] if g[1]//2 == batch}
        attempts[side] = defaultdict(list)
        for slot, u, retry, _, _, attempt, seq, success in block["attempts"]:
            if seq is not None:
                attempts[side][u, seq].append([slot, int(retry), attempt, int(success)])
    flip = []
    a, b = blocks["S"]["messages"], blocks["E"]["messages"]
    assert len(a) == len(b) and len({(m[0], m[1]) for m in a}) == len(a)
    for left, right in zip(a, b):
        assert left[:4] == right[:4]
        if left[5] != right[5]:
            msg = dict(ue=left[0], seq=left[1], born_us=left[2], due_us=left[3],
                       timely_side="S" if left[5] else "E", S_end_ns=left[4], E_end_ns=right[4],
                       S_open_ns=left[6], E_open_ns=right[6])
            if left[0] >= 12:
                missing = "E" if left[5] else "S"
                a = {s: attempts[s][left[0], left[1]] for s in ("S", "E")}
                missed = right if left[5] else left
                if missed[4] is not None:
                    assert any(x[-1] for x in a[missing])
                    outcome = "decoded_delivered_late"
                elif a[missing]:
                    assert not any(x[-1] for x in a[missing])
                    outcome = "attempted_no_decode"
                else:
                    outcome = "never_transmitted"
                msg.update(attempts=a, untimely_outcome=outcome)
            flip.append(msg)
    counts = {k: sum(m[5] for m in v["messages"] if m[0] >= 12) for k, v in blocks.items()}
    shared = grants["S"].keys() & grants["E"].keys()
    moved = [u for u in sorted(shared) if grants["S"][u] != grants["E"][u]]
    return dict(baseline=base_side, archive_sha256=expected, on=counts, costs=costs, period=period,
                changed_messages=flip, other_moved=moved, issued=grants)


def orientation(choices, aliases):
    return aliases["B" if choices["B"] > choices["A"] else "A"]


def batch_case(row):
    seed, lag = row["seed"], row["lag"]
    entry = row["entry"]
    p, b, layouts = entry["public"], entry["anchor"], entry["physical"]
    s, state, event, slot = align_layouts(layouts)
    aliases = {side: "S" if side == s else "E" for side in ("A", "B")}
    v = opportunity_vector(p, event, "new", b)
    key = [v[2+slot], v[4], v[5]]
    scores = {}
    choices = {}
    for criterion in ("possible_birth", "every_birth", "if_outstanding_fails"):
        for keep, mode in ((False, "ablated"), (True, "history")):
            name = criterion + "_" + mode
            by_side = {k: matching(p, b, plan, state, lag, criterion, keep) for k, plan in layouts.items()}
            choices[name] = orientation(by_side, aliases)
            scores[name] = {aliases[k]: v for k, v in by_side.items()}
    last = {int(k): v for k, v in p["last_miss"].items()}
    due_next = sorted(required(b + 2, last) - {state})
    choices["overlap"] = "S" if due_next else "E"
    result = receipt(BATCH / f"source_{seed}.jsonl.gz", row["archive"], seed, lag, aliases, b, aliases["A"])
    for k, v in layouts.items():
        assert {u: (i, 9 if kind == "state" else 15, int(kind == "retry")) for u, i, kind in v} == result["issued"][aliases[k]]
        assert result["on"][aliases[k]] == row["metrics"][k]["on"]
    return dict(seed=seed, lag=lag, batch=b, state=state, event=event, coverage=key, scores=scores,
                overlap=bool(due_next), other_due_at_next_same_phase=due_next, choices=choices,
                focal_both_fit=current_union_fits(p, b, layouts, state, event, True),
                union_fits=current_union_fits(p, b, layouts, state, event, False),
                public_digest=p["digest"], inflight_ues=sorted(map(int, p["inflight"])), **result)


def late_case(row):
    seed, lag, b = row["seed"], row["lag"], row["pos"][0]
    basic, richer = row["x"]
    overlap = richer[11] > 0
    result = receipt(SKIP / f"dev_{seed}.jsonl.gz", row["archive"], seed, lag,
                     {"S": "S", "E": "E"}, b, row["choices"]["deadline"])
    state, event = (row["grants"][key][0] for key in ("S", "E"))
    assert state in result["issued"]["S"] and state not in result["issued"]["E"]
    assert event in result["issued"]["E"] and event not in result["issued"]["S"]
    for k in ("S", "E"):
        assert result["on"][k] == row["sides"][k]["metrics"]["on"]
    return dict(seed=seed, lag=lag, batch=b, micro=row["pos"][1], coverage=basic[-3:], overlap=overlap,
                other_obligated_dates=int(richer[11]), state=state, event=event, public_digest=row["history"],
                choices={"overlap": "S" if overlap else "E"}, **result)


def interval(values):
    if not values:
        return None
    data = np.asarray(values)
    samples = np.random.default_rng(4096).choice(data, (10000, len(data)), replace=True)
    return [round(float(x), 4) for x in np.quantile(samples.mean(axis=1), [.025, .975])]


def direction(values):
    return {"positive": sum(v > 0 for v in values), "tie": sum(v == 0 for v in values),
            "negative": sum(v < 0 for v in values)}


def side(case, name):
    if name == "baseline":
        return case["baseline"]
    if name in ("S", "E"):
        return name
    return case["choices"][name]


def compare(rows, rule, ref):
    gaps, actual = [], []
    saved = lost = changed = 0
    after_freeze = Counter()
    failure = Counter()
    resource = Counter()
    states = np.zeros(12, dtype=int)
    minimum = np.full(12, 10)
    weakest_worse = 0
    flow_decreases = np.zeros(12, dtype=int)
    waves = []
    for r in rows:
        x, y = side(r, rule), side(r, ref)
        gap = r["on"][x] - r["on"][y]
        gaps.append(gap)
        if x != y:
            changed += 1
            waves.append(gap)
            flipped = [v for v in r["changed_messages"] if v["ue"] >= 12]
            s = sum(v["timely_side"] == x for v in flipped)
            l = len(flipped) - s
            assert s - l == gap
            saved += s
            lost += l
            for v in flipped:
                scope = "generated_by_cut" if v["born_us"] < r["batch"] * 5000 else "generated_since_cut"
                suffix = "_saved" if v["timely_side"] == x else "_lost"
                after_freeze[scope + suffix] += 1
                failure[v["untimely_outcome"] + suffix] += 1
        delta = {k: v - r["costs"][y][k] for k, v in r["costs"][x].items()}
        resource.update(delta)
        actual.append(delta["actual"])
        x_states = np.asarray(r["period"][x]["timely"])
        y_states = np.asarray(r["period"][y]["timely"])
        states += x_states - y_states
        flow_decreases += x_states < y_states
        weakest_worse += int(x_states.min() < y_states.min())
        minimum = np.minimum(minimum, r["period"][x]["min_in_ten"])
    assert sum(gaps) == saved - lost
    return dict(sources=len(rows), changed=changed, changed_directions=direction(waves), saved=saved, lost=lost,
                net=sum(gaps), mean_interval=interval(gaps), costs_delta=dict(resource),
                actual_mean_interval=interval(actual), state_gains=states.tolist(),
                min_in_ten=(minimum.tolist() if rows else []), weakest_worse_sources=weakest_worse,
                source_counts_with_lower_flow_total=flow_decreases.tolist(), generated=dict(after_freeze),
                missed_side_outcome=dict(failure))


def summarize(rows, is_batch):
    common = [r for r in rows if tuple(r["coverage"]) == COMMON]
    selected = {"all": rows, "same_urgency": common,
                "same_fast": [r for r in common if not r["lag"]],
                "same_slow": [r for r in common if r["lag"]],
                "all_fast": [r for r in rows if not r["lag"]],
                "all_slow": [r for r in rows if r["lag"]]}
    pairs = [("overlap", "baseline"), ("overlap", "E")]
    if is_batch:
        for crit in ("possible_birth", "every_birth", "if_outstanding_fails"):
            pairs += [(crit+"_history", crit+"_ablated"), (crit+"_history", "baseline")]
    comparisons = {g: {a+"-vs-"+b: compare(records, a, b) for a, b in pairs}
                   for g, records in selected.items()}
    groups = {}
    for overlap in (False, True):
        group = [r for r in common if r["overlap"] == overlap]
        gaps = [r["on"]["S"] - r["on"]["E"] for r in group]
        groups[str(overlap)] = dict(n=len(group), sum=sum(gaps), **direction(gaps))
    coverage = Counter(str(r["coverage"]) for r in rows)
    info = dict(n=len(rows), coverage=coverage, common_overlap=groups, comparisons=comparisons)
    if is_batch:
        counts = Counter()
        for r in rows:
            counts["focal_both_fit"] += int(r["focal_both_fit"])
            counts["full_union_fits"] += int(r["union_fits"])
            counts["third_party_moved"] += int(bool(r["other_moved"]))
            counts["third_party_advanced_under_S"] += int(any(r["issued"]["S"][u][0] < r["issued"]["E"][u][0] for u in r["other_moved"]))
        for crit in ("possible_birth", "every_birth", "if_outstanding_fails"):
            for side_name in ("S", "E"):
                counts[f"{crit}_capacity_changed_{side_name}"] = sum(
                    r["scores"][crit+"_history"][side_name] != r["scores"][crit+"_ablated"][side_name] for r in rows)
            counts[f"{crit}_both_score_tie"] = sum(r["scores"][crit+"_history"]["S"] == r["scores"][crit+"_history"]["E"] for r in rows)
        info["layout_and_capacity"] = counts
    else:
        info["only_focal_membership_or_position_changed"] = sum(
            not r["other_moved"] and len(r["issued"]["S"].keys() ^ r["issued"]["E"].keys()) == 2 for r in rows)
    return info


def futures_summary(rows):
    out = []
    for r in rows:
        path = FUTURES / f"source_{r['seed']}.json"
        old = read(path)
        assert old["history"] == r["history"] and old["lag"] == r["lag"] and len(old["groups"]) == 12
        gaps = {}
        for name in ("bc", "vq"):
            gaps[name] = [f["sides"][name]["S"]["metrics"]["on"] - f["sides"][name]["E"]["metrics"]["on"]
                          for f in old["groups"]]
        assert gaps["bc"] == r["gaps"]
        out.append(dict(seed=r["seed"], lag=r["lag"], common=tuple(r["x"][0][-3:]) == COMMON,
                        overlap=r["x"][1][11] > 0, history=r["history"], gains_across_futures=gaps,
                        archive_sha256=digest(path)))
    stats = {}
    for overlap in (False, True):
        group = [r for r in out if r["overlap"] == overlap and r["common"]]
        stats[str(overlap)] = {"sources": len(group)}
        for name in ("bc", "vq"):
            totals = [sum(r["gains_across_futures"][name]) for r in group]
            both_signs = sum(min(r["gains_across_futures"][name]) < 0 < max(r["gains_across_futures"][name]) for r in group)
            stats[str(overlap)][name] = {"average_net": sum(totals)/(12*len(group)) if group else None,
                                       "both_signs_at_one_prefix": both_signs, **direction(totals)}
    return out, stats


def main():
    fit, held = read(BATCH / "fit.json"), read(BATCH / "held.json")
    skip_fit = read(SKIP / "fit.json")["rows"]
    late = read(SKIP / "development.json")
    assert len({r["seed"] for r in fit + held + late}) == len(fit) + len(held) + len(late)
    assert {r["seed"] for r in fit} == {r["seed"] for r in skip_fit}
    segments = ((0, 67), (67, 134), (134, 200))
    census = []
    for index, (lo, hi) in enumerate(segments):
        blocks = [r["census"][index] for r in skip_fit]
        assert all(len(v) == len(set(v)) and all(lo <= i < hi for i in v) for v in blocks)
        census.append(dict(batch_start=lo, batch_stop=hi, all_batches=len(skip_fit)*(hi-lo),
                           conflicts=sum(map(len, blocks))))
    groups = {"whole_fit": [batch_case(r) for r in fit if r.get("entry")],
              "whole_development": [batch_case(r) for r in held if r.get("entry")],
              "late_development": [late_case(r) for r in late]}
    multi, multi_summary = futures_summary(skip_fit)
    evidence = (BATCH / "fit.json", BATCH / "held.json", SKIP / "fit.json", SKIP / "development.json")
    summary = dict(protocol_sha256=digest(OUT / "PROTOCOL.md"), analysis_sha256=digest(Path(__file__)),
                   inputs={f.relative_to(ROOT).as_posix(): digest(f) for f in evidence},
                   census=census, absent_whole_fit=[r["seed"] for r in fit if not r.get("entry")],
                   cohorts={k: summarize(v, k.startswith("whole")) for k, v in groups.items()},
                   source_averaged_futures=multi_summary, branches_read=2*sum(map(len,groups.values())))
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    records = [(g, r) for g, rows in groups.items() for r in rows] + [("late_multi_future", r) for r in multi]
    payload = "\n".join(json.dumps({"cohort": g, **r}, separators=(",", ":")) for g, r in records)+"\n"
    (OUT / "cases.jsonl.gz").write_bytes(gzip.compress(payload.encode("utf-8"), mtime=0))
    print("Verified archived branches:", summary["branches_read"], " | groups:", {k: len(v) for k, v in groups.items()})


if __name__ == "__main__":
    main()
