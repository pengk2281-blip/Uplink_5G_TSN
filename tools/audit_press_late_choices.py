"""Assess what a grant issuer could distinguish before the delayed press updates."""

import csv
import gzip
import json
from collections import Counter, defaultdict
from pathlib import Path


ART = Path(__file__).resolve().parents[1] / "r20_6g_tsn" / "artifacts"
OUT = ART / "vibration_press_late_v1"
OLD = ART / "vibration_five_windows_v1"
MS = 1_000_000
SECOND = 1_000 * MS
BATCH = 5 * MS


def rows(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f)


def write_csv(name, data):
    with (OUT / name).open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(data[0]))
        w.writeheader()
        w.writerows(data)


def missed_operations():
    ops = defaultdict(lambda: defaultdict(list))
    for row in rows(OLD / "all_misses.csv"):
        if int(row["born_ns"]) < SECOND // 2:
            continue
        assert row["kind"] == "PressState" and row["cycle_targeted"] == "False"
        key = (int(row["born_ns"]) // SECOND, int(row["gateway"]))
        ops[key][int(row["seed"])].append(int(row["id"]))
    for arms in ops.values():
        groups = {tuple(sorted(ids)) for ids in arms.values()}
        assert len(groups) == 1 and len(next(iter(groups))) == 2
    return ops


def read_seed(seed):
    base = OUT / str(seed)
    obs = defaultdict(dict)
    for r in rows(base / "five_public.csv.gz"):
        rec = {k: int(v) for k, v in r.items() if k != "pending_start_public_capacity"}
        cut = rec["cut_ns"]
        assert max(rec["bsr_public_ns"], rec["sr_public_ns"]) < cut
        obs[cut][rec["gateway"]] = rec
    private = defaultdict(lambda: defaultdict(dict))
    for r in rows(base / "five_queue.csv.gz"):
        private[int(r["cut_ns"])][int(r["gateway"])][int(r["id"])] = {
            k: int(v) for k, v in r.items()}
    grants = defaultdict(list)
    for r in rows(base / "grants.csv.gz"):
        grants[int(r["cut_ns"])].append({k: int(v) for k, v in r.items()})
    for g in grants.values():
        g.sort(key=lambda r: r["order"])
    receipts = {int(r["id"]): {k: int(v) for k, v in r.items()} for r in rows(base / "receipts.csv.gz")}
    return obs, private, grants, receipts


def public_score(view):
    # Score has no action ID or private label. Older unsatisfied public demand
    # comes first after visible payload recognition and pending commitments.
    return (-view["press_short_recognized"], int(view["pending_count"] > 0),
            max(view["waiting_since_ns"], view["last_issue_start_ns"]))


def decide(views, grant, earlier):
    incumbent = grant["chosen"]
    mask = grant["mask"]
    assert mask & (1 << incumbent)
    pool = {gw for gw in range(9) if mask & (1 << gw) and gw not in earlier}
    if incumbent >= 9 or not pool:
        return incumbent, pool
    assert all(views[gw]["eligible"] for gw in pool)
    return min(pool, key=lambda gw: (public_score(views[gw]), gw != incumbent, gw)), pool


def has_press_bytes(private_gw):
    return any(r["queue_class"] == 0 and 0 <= r["gateway"] < 9 for r in private_gw.values())


def public_controls(seed, cycles, obs, private, grants):
    result = []
    for sec in cycles:
        for cut in range(sec * SECOND, sec * SECOND + 100 * MS, BATCH):
            gg = grants[cut]
            if not gg:
                continue
            g = gg[-1]
            earlier = [v["chosen"] for v in gg[:-1]]
            alternative, pool = decide(obs[cut], g, earlier)
            if g["chosen"] >= 9 or not pool:
                continue
            actual_press = sorted(gw for gw in pool if has_press_bytes(private[cut][gw]))
            waits = {gw: (cut - public_score(obs[cut][gw])[-1]) / MS for gw in pool}
            result.append(dict(seed=seed, second=sec, cut_ns=cut, order=g["order"], incumbent=g["chosen"],
                               public_rule=alternative, changed=int(alternative != g["chosen"]),
                               eligible_presses=" ".join(map(str, sorted(pool))),
                               actually_waiting_press=" ".join(map(str, actual_press)),
                               incumbent_has_short=int(g["chosen"] in actual_press),
                               choice_has_short=int(alternative in actual_press),
                               choice_recognized=obs[cut][alternative]["press_short_recognized"],
                               choice_wait_ms=waits[alternative],
                               max_wait_ms=max(waits.values())))
    return result


def assess(seed, other_seed, ops, seed_data):
    obs, private, grants, receipts = seed_data[seed]
    other_obs, other_private, other_grants, other_receipts = seed_data[other_seed]
    facts, alternatives, peers, rivals = [], [], [], []
    for (second, gw), arms in sorted(ops.items()):
        if seed not in arms:
            continue
        ids = sorted(arms[seed])
        pair = [receipts[i] for i in ids]
        born = min(r["born_ns"] for r in pair)
        due = min(r["deadline_ns"] for r in pair)
        first = min(r["first_cut_ns"] for r in pair)
        cut = first - BATCH
        selected = grants[cut]
        assert len(obs[cut]) == 17
        assert all(r["end_ns"] > r["deadline_ns"] for r in pair)
        prev_target = [r for r in selected if r["chosen"] == gw]
        legal = [r for r in selected if r["mask"] & (1 << gw) and r["chosen"] != gw]
        probe = legal[-1] if legal else selected[-1] if selected else None
        decision, pool = None, set()
        if probe is not None:
            earlier = [r["chosen"] for r in selected if r["order"] < probe["order"]]
            decision, pool = decide(obs[cut], probe, earlier)
        v = obs[cut][gw]
        eligible_after_birth = [t for t in sorted(obs) if born < t <= first and obs[t][gw]["eligible"]]
        # Earliest possible exit lies strictly after cut+5ms including serialization.
        last_timely_cut = (due - BATCH - 1) // BATCH * BATCH
        earlier_legal = [t for t in eligible_after_birth if t <= last_timely_cut]
        if prev_target:
            status = "target_already_granted"
        elif not legal:
            status = "no_legal_replacement"
        else:
            status = "legal"
        agrees = status == "legal" and decision == gw
        if status == "legal":
            alternatives.append(dict(seed=seed, cut_ns=cut, order=probe["order"], alternative_gateway=gw,
                                     baseline_gateway=probe["chosen"], target_ids=ids, public_rule_agrees=int(agrees)))
        direct = []
        for g in sorted(pool):
            w = obs[cut][g]
            actual = private[cut][g].values()
            short_ids = sorted(r["id"] for r in actual if r["queue_class"] == 0)
            d = dict(seed=seed, second=second, cut_ns=cut, target=gw, candidate=g, chosen_by_rule=int(g==decision),
                     incumbent=int(probe and g==probe["chosen"]), target_ids=" ".join(map(str, ids)),
                     short_recognized=w["press_short_recognized"], eligible=w["eligible"],
                     estimate=w["demand_estimate"], sr_public_ns=w["sr_public_ns"], bsr_public_ns=w["bsr_public_ns"],
                     pending_count=w["pending_count"], pending_capacity_ip=w["pending_capacity_ip"],
                     last_issue_ns=w["last_issue_start_ns"], waiting_since_ns=w["waiting_since_ns"],
                     wait_ms=(cut-public_score(w)[-1])/MS, queued_short_ids=" ".join(map(str,short_ids)))
            rivals.append(d)
            if g != gw and public_score(w)==public_score(v):
                direct.append(g)
        peer = other_obs[cut][gw]
        other_pair = [other_receipts[i] for i in ids]
        peers.append(dict(delayed_seed=seed, peer_seed=other_seed, second=second, cut_ns=cut, gateway=gw,
                          peer_timely=all(r["end_ns"] <= r["deadline_ns"] for r in other_pair),
                          peer_short_in_queue=sum(1 for i in ids if i in other_private[cut][gw]),
                          peer_public_estimate=peer["demand_estimate"], peer_short_recognized=peer["press_short_recognized"],
                          peer_pending=peer["pending_count"], peer_wait_ms=(cut-public_score(peer)[-1])/MS,
                          peer_target_granted=int(any(r["chosen"]==gw for r in other_grants[cut])),
                          peer_first_cut_ns=min(r["first_cut_ns"] for r in other_pair),
                          peer_end_ns=max(r["end_ns"] for r in other_pair)))
        facts.append(dict(seed=seed, second=second, gateway=gw, ids=" ".join(map(str,ids)),
                          cut_ns=cut, first_service_cut_ns=first, born_ns=born, earliest_deadline_ns=due,
                          latest_optimistic_cut_ns=last_timely_cut, latest_earlier_legal_ns=max(earlier_legal, default=-1),
                          early_exit_physically_possible=int(cut<=last_timely_cut), eligible=v["eligible"],
                          recognized=v["press_short_recognized"], estimate=v["demand_estimate"],
                          current_stat_release_to_last_empty_ms=(second*SECOND-v["last_empty_sample_ns"])/MS,
                          first_eligible_after_birth_ns=min(eligible_after_birth,default=-1),
                          wait_ms=(cut-public_score(v)[-1])/MS, pending_count=v["pending_count"],
                          prev_status=status, prev_grants=" ".join(str(g["chosen"]) for g in selected),
                          order=probe["order"] if probe else -1, public_rule=decision if decision is not None else -1,
                          agrees=int(agrees), other_tied_by_rule=" ".join(map(str,direct)),
                          current_evidence_public_ns=(v["sr_public_ns"] if v["demand_estimate"]<0 else v["bsr_public_ns"])))
    return facts, alternatives, peers, rivals


def main():
    ops = missed_operations()
    cycles = sorted({k[0] for k in ops})
    seeds = (1811, 1812)
    by_seed = {s: read_seed(s) for s in seeds}
    report, plan, peers, rivals, controls = [], [], [], [], []
    for s, o in (seeds, seeds[::-1]):
        extras = assess(s, o, ops, by_seed)
        for target, additional in zip((report, plan, peers, rivals), extras):
            target.extend(additional)
        obs, private, grants, _ = by_seed[s]
        controls.extend(public_controls(s, cycles, obs, private, grants))
    write_csv("public_choices.csv", report)
    write_csv("other_seed_comparison.csv", peers)
    write_csv("public_rivals.csv", rivals)
    write_csv("public_controls.csv", controls)
    out = {"cases": plan}
    path = OUT / "fork_plan.json"
    if path.exists() and json.loads(path.read_text(encoding="utf-8")) != out:
        raise ValueError("Published fork specification differs")
    path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print("cases", len(report), "legal", len(plan), "public rule matches", sum(r["agrees"] for r in report))
    for s in seeds:
        h = [r for r in controls if r["seed"]==s]
        print(s, len(h), Counter((r["changed"], r["choice_has_short"]) for r in h))


if __name__ == "__main__":
    main()
