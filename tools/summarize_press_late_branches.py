"""Pair the isolated press-calendar changes with the original endpoints and public evidence."""

from collections import defaultdict
import json

from tools.replay_vibration_press_late import ROOT, SECOND, rows
from tools.audit_press_late_choices import write_csv


def signaling_witness(base, cases):
    queues = defaultdict(list)
    for r in rows(base / "five_queue.csv.gz"):
        queues[int(r["cut_ns"]), int(r["gateway"])].append(r)
    grants = list(rows(base / "grants.csv.gz"))
    receipts = {int(r["id"]): r for r in rows(base / "receipts.csv.gz")}
    checks = []
    for case in cases:
        cut = case["cut_ns"]
        gateway = case["alternative_gateway"]
        event = [receipts[i] for i in case["target_ids"]]
        born = min(int(r["born_ns"]) for r in event)
        cycle = born // (60 * SECOND) * (60 * SECOND)
        station = queues[cut, gateway]
        present = {int(r["id"]) for r in station if int(r["unsent_ip"]) > 0}
        assert set(case["target_ids"]) <= present
        press = [r for r in station if r["queue_class"] == "1" and int(r["born_ns"]) == cycle]
        assert len(press) == 1
        # Scan actual scheduled air starts, including a batch frozen before the births.
        used = [r for r in grants if int(r["chosen"]) == gateway and
                born <= int(r["cut_ns"]) + 4_000_000 + int(r["pos"]) * 500_000 < cut]
        checks.append(dict(seed=case["seed"], cycle_s=cycle // SECOND, gateway=gateway, prior_cut_ns=cut,
                           early_short_born_ns=born, report_born_ns=cycle, report_id=press[0]["id"],
                           current_report_unserved_ip=press[0]["unsent_ip"],
                           target_air_grants_since_birth=len(used),
                           positive_demand_persists_without_short=int(cycle <= born and not used and
                                                                     int(press[0]["unsent_ip"]) > 0)))
    return checks


def main():
    cases = json.loads((ROOT / "fork_plan.json").read_text(encoding="utf-8"))["cases"]
    contacts, results, changes = [], [], []
    cost_keys = ("grants", "positive_SR", "empty_grants", "CCE_charged", "PUSCH_PRB_symbols_granted",
                 "BSR_B_in_TB", "extra_feedback_bytes", "used_IP_B")
    for seed in sorted({c["seed"] for c in cases}):
        base = ROOT / str(seed)
        by_id = {int(r["id"]): r for r in rows(base / "receipts.csv.gz")}
        group = [c for c in cases if c["seed"] == seed]
        contacts += signaling_witness(base, group)
        for case in group:
            cut, order, gw = case["cut_ns"], case["order"], case["alternative_gateway"]
            branch = ROOT / "forks" / f"{seed}_{cut}_{order}_{gw}"
            compare = json.loads((branch / "comparison.json").read_text(encoding="utf-8"))
            after = {int(r["id"]): r for r in rows(branch / "receipts.csv.gz")}
            ids = set(case["target_ids"])
            saved, displaced = set(compare["rescued"]), set(compare["displaced"])
            for name, messages in (("saved", saved), ("displaced", displaced)):
                for msg in sorted(messages):
                    orig, alt = by_id[msg], after[msg]
                    assert (orig["flow"], orig["born_ns"], orig["deadline_ns"]) == (
                        alt["flow"], alt["born_ns"], alt["deadline_ns"])
                    changes.append(dict(seed=seed, intervention_cut_ns=cut, changed=name, id=msg,
                                        target=int(msg in ids), gateway=orig["gateway"], flow=orig["flow"],
                                        deadline_ns=orig["deadline_ns"], original_end_ns=orig["end_ns"],
                                        branch_end_ns=alt["end_ns"]))
            def worst_delay(book):
                return max(int(book[i]["end_ns"])-int(book[i]["born_ns"]) for i in ids)/1e6
            target_pair_timely = all(int(after[i]["end_ns"]) <= int(after[i]["deadline_ns"]) for i in ids)
            assert target_pair_timely == (ids <= saved)
            g = next(r for r in rows(branch / "grants.csv.gz") if int(r["cut_ns"]) == cut and int(r["order"]) == order)
            assert int(g["chosen"]) == gw and int(g["forced"]) == 1
            results.append(dict(seed=seed, cycle_s=(cut // (60 * SECOND)) * 60, cut_ns=cut,
                                gateway=gw, original_recipient=case["baseline_gateway"],
                                rule_would_choose=case["public_rule_agrees"], actual_position=g["pos"],
                                original_pair_delay_ms=worst_delay(by_id), branch_pair_delay_ms=worst_delay(after),
                                target_pair_timely=int(target_pair_timely), saved_ids=" ".join(map(str,sorted(saved))),
                                displaced_ids=" ".join(map(str,sorted(displaced))), net_messages=len(saved)-len(displaced),
                                **{"delta_"+k:compare["delta_cost"][k] for k in cost_keys}))
    write_csv("signaling_check.csv", contacts)
    write_csv("branch_outcomes.csv", results)
    write_csv("changed_endpoints.csv", changes)
    # Exploratory reading of the already logged pools, after seeing tied waits.
    # This is not the preregistered score and does not create another policy run.
    rivals = defaultdict(list)
    for rival in rows(ROOT / "public_rivals.csv"):
        rivals[int(rival["seed"]), int(rival["cut_ns"])].append(rival)
    old_service = []
    for result in results:
        key = result["seed"], result["cut_ns"]
        pick = min(rivals[key], key=lambda r: (-int(r["short_recognized"]), int(int(r["pending_count"]) > 0),
                                              int(r["last_issue_ns"]), -int(r["incumbent"]), int(r["candidate"])))
        target = int(pick["candidate"]) == result["gateway"]
        old_service.append(dict(seed=key[0], cut_ns=key[1], retrospective_target=result["gateway"],
                                original_rule_matched=int(result["rule_would_choose"]),
                                older_issue_choice=int(pick["candidate"]), matches_target=int(target),
                                last_grant_branch_was_timely=result["target_pair_timely"]))
    write_csv("exploratory_old_service.csv", old_service)


if __name__ == "__main__":
    main()
