"""Matched public BSR-continuation and press-protection policies with causal audit."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path

from tools import nist_infeed_overlap as nist
from tools import replay_infeed_overlap as replay
from tools.prepare_infeed_overlap import LAYOUT

SOURCE = replay.ROOT
ROOT = SOURCE.parent / "vehicle_workcell_continuation_v1"
SECOND = 1_000_000_000
POLICIES = ("fit", "vehicle_first", "press_first")


def info(path):
    return json.loads(path.read_text(encoding="utf-8"))


def run(condition, policy, root, forced=None, tag=None):
    meta, _, _ = replay.certified_inputs(SOURCE)
    input_file = SOURCE/"inputs/source.bin"
    targets = set()
    with input_file.open("rb") as f:
        while chunk := f.read(65536 * LAYOUT.size):
            for msg, _, flow in LAYOUT.iter_unpack(chunk):
                if meta["flows"][flow]["kind"] == "TransportCompleted":
                    targets.add(msg)
    calendar = {}
    end = meta["final_original_time_ns"] + 1
    if condition == "nist":
        end = 780 * SECOND
        offset = 180 * SECOND // replay.PERIOD
        background = replay.prior.previous.background.load_calendar(nist.previous.ROOT, "wide")
        calendar = {b+offset: widths for b,widths in background.items()}
    horizon = (end+replay.PERIOD-1)//replay.PERIOD*replay.PERIOD + 5*SECOND
    out = root/condition/(tag or policy)
    summary = replay.run_case(input_file, meta["flows"], end,horizon,0,0,targets,[],calendar,out,
                              policy=policy, forced=forced, continuation_audit=True, all_receipts=condition=="nist")
    if policy=="fit" and forced is None:
        old = SOURCE/("nist_capture" if condition=="nist" else "full")
        assert summary["foreground_costs"] == info(old/"summary.json")["foreground_costs"]
        assert list(replay.rows(out/"flows.csv")) == list(replay.rows(old/"flows.csv"))
        by_id = {r["id"]:r for r in replay.rows(out/"receipts.csv")}
        for r in replay.rows(old/"receipts.csv"):
            if r["id"] in by_id:
                assert by_id[r["id"]] == r
    return out


def tabulate(box, flows, condition):
    receipts = {r["id"]: r for r in replay.rows(box/"receipts.csv")}
    batches = {r["cut_ns"]: {r["first_gateway"],r["second_gateway"]} for r in replay.rows(box/"contested_batches.csv")}
    with (box/"choices.csv").open(encoding="utf-8",newline="") as stream:
        choices = list(csv.DictReader(stream))
    left = 0 if condition=="clear" else 180*SECOND
    right = 68524474273201 if condition=="clear" else left+599338638623
    choices = [r for r in choices if left <= int(r["cut_ns"]) < right]
    waves, cuts, true_cuts, actual_ids = set(),set(),set(),set()
    true_waves, exclusive, active_decisions = set(),set(),0
    for x in choices:
        cut = int(x["cut_ns"])
        cuts.add(cut)
        wave = cut // (60*SECOND)
        waves.add(wave)
        get_ids = lambda key: [int(i) for i in x[key].split("|") if i]
        vehicles = [i for i in get_ids("all_matching_vehicle_ids") if flows[receipts[i]["flow"]]["kind"] == "TransportCompleted"]
        press = get_ids("all_matching_press_ids")
        assert all(flows[receipts[i]["flow"]]["kind"] == "PressStatistics" and receipts[i]["born_ns"]<=cut for i in press)
        if vehicles and press:
            true_cuts.add(cut)
            true_waves.add(wave)
            actual_ids.update(vehicles)
        car = int(x["vehicle_first"])
        station = int(x["press_first"])
        mask = int(x["vehicle_mask"]) | int(x["press_mask"])
        active_decisions += bool(mask & (1 << int(x["fit_first"])))
        if (car in batches[cut]) != (station in batches[cut]):
            exclusive.add(cut)
    late = {i for i,r in receipts.items() if r["end_ns"]>r["deadline_ns"] and
            (condition=="clear" or left<=r["born_ns"] and r["deadline_ns"]<=right)}
    flow_rows = list(replay.rows(box/"flows.csv"))
    periodic = [r for r in flow_rows if flows[r["flow"]]["kind"] in replay.PERIODIC]
    assert len(periodic)==14
    covered = Counter()
    if condition=="nist":
        assert len(receipts)==sum(f["generated"] for f in flow_rows)
        covered.update(flows[r["flow"]]["kind"] for r in receipts.values() if
                       left<=r["born_ns"] and r["deadline_ns"]<=right)
    return dict(decisions=len(choices), active_decisions=active_decisions, public_batches=len(cuts),
                normal_public_batches=sum(c>=60*SECOND for c in cuts), normal_public_waves=len(waves-{0}),
                waves=len(waves), true_batches=len(true_cuts), true_waves=len(true_waves),
                true_normal_batches=sum(cut>=60*SECOND for cut in true_cuts),
                true_normal_waves=len(true_waves-{0}), partial_transport_ids=sorted(actual_ids),
                partial_normal_transport_ids=sorted(i for i in actual_ids if receipts[i]["born_ns"]>0),
                batches_where_exactly_one_of_pair_scheduled=len(exclusive),late_ids=sorted(late),
                complete_covered_counts=covered,
                examined_prefix_periodic_misses={r["gateway"]:r["generated"]-r["timely"] for r in periodic},
                examined_prefix_costs=info(box/"summary.json")["foreground_costs"],receipts=receipts)


def audit(root):
    flows = info(SOURCE/"inputs/source_meta.json")["flows"]
    result = {}
    for cond in ("clear","nist"):
        arms = {name:tabulate(root/cond/name,flows,cond) for name in POLICIES}
        fit = arms["fit"]
        for arm, data in arms.items():
            data["saved_vs_fit"] = sorted(set(fit["late_ids"])-set(data["late_ids"]))
            data["displaced_vs_fit"] = sorted(set(data["late_ids"])-set(fit["late_ids"]))
        results = {}
        for name,data in arms.items():
            table = data.pop("receipts")
            results[name] = {i:table[i] for i in set.union(*(set(x["late_ids"]) for x in arms.values())) if i in table}
        result[cond] = dict(arms=arms,affected_receipts=results)
    (root/"audit.json").write_text(json.dumps(result, indent=2)+"\n",encoding="utf-8")


def first_normal_fork(root):
    base = root/"clear/fit"
    flows = info(SOURCE/"inputs/source_meta.json")["flows"]
    fit_receipts = {r["id"]:r for r in replay.rows(base/"receipts.csv")}
    with (base/"choices.csv").open(encoding="utf-8",newline="") as f:
        for decision in csv.DictReader(f):
            partial = [int(i) for i in decision["partial_vehicle_ids"].split("|") if i]
            partial = [i for i in partial if flows[fit_receipts[i]["flow"]]["kind"]=="TransportCompleted"]
            if int(decision["cut_ns"])>=60*SECOND and partial and decision["actual_press_ids"]:
                break
        else:
            raise ValueError("no post-startup physical conflict")
    detail = dict(before=decision, arms={})
    other_ids = [int(i) for i in decision["all_matching_press_ids"].split("|") if i]
    for name in ("vehicle_first","press_first"):
        gw = int(decision[name])
        forced = (int(decision["cut_ns"]),int(decision["order"]),gw)
        box = base if gw == int(decision["fit_first"]) else run("clear","fit",root,forced,"first_fork_"+name)
        results = {r["id"]:r for r in replay.rows(box/"receipts.csv")}
        fit_late = {i for i,r in fit_receipts.items() if r["end_ns"]>r["deadline_ns"]}
        now_late = {i for i,r in results.items() if r["end_ns"]>r["deadline_ns"]}
        summary = info(box/"summary.json")
        detail["arms"][name] = dict(forced=forced,used_identical_baseline=box==base,
            endpoints={i:results[i] for i in partial+other_ids},saved=sorted(fit_late-now_late),
            displaced=sorted(now_late-fit_late),costs=summary["foreground_costs"],
            periodic_misses={r["gateway"]:r["generated"]-r["timely"] for r in replay.rows(box/"flows.csv")
                             if flows[r["flow"]]["kind"] in replay.PERIODIC})
    (root/"first_fork.json").write_text(json.dumps(detail,indent=2)+"\n",encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=ROOT)
    parser.add_argument("--condition",choices=("clear","nist"),default="clear")
    parser.add_argument("--policy",choices=POLICIES,default="fit")
    parser.add_argument("--audit",action="store_true")
    parser.add_argument("--first-normal-fork",action="store_true")
    args=parser.parse_args()
    if args.first_normal_fork:
        first_normal_fork(args.root)
    elif args.audit:
        audit(args.root)
    else:
        run(args.condition,args.policy,args.root)
