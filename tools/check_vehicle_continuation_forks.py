"""At each post-startup public conflict wave, change only the first eligible decision."""
import csv
import json
from concurrent.futures import ThreadPoolExecutor

from tools import replay_vehicle_continuation as case


def first_public_choices(box):
    choices = {}
    with (box/"choices.csv").open(encoding="utf-8",newline="") as stream:
        for r in csv.DictReader(stream):
            wave = int(r["cut_ns"]) // (60*case.SECOND)
            group = int(r["vehicle_mask"]) | int(r["press_mask"])
            if wave and group & (1 << int(r["fit_first"])):
                choices.setdefault(wave,r)
    return choices


def run():
    root = case.ROOT
    base = root/"clear/fit"
    picks = first_public_choices(base)
    meta, _, _ = case.replay.certified_inputs(case.SOURCE)
    base_receipts = {r["id"]:r for r in case.replay.rows(base/"receipts.csv")}
    base_late = {i for i,r in base_receipts.items() if r["end_ns"]>r["deadline_ns"]}
    base_cost = case.info(base/"summary.json")["foreground_costs"]
    end=meta["final_original_time_ns"]+1
    horizon=(end+case.replay.PERIOD-1)//case.replay.PERIOD*case.replay.PERIOD+5*case.SECOND

    def evaluate(item):
        wave,r=item
        fit=int(r["fit_first"])
        assert fit in (int(r["vehicle_first"]),int(r["press_first"]))
        other = int(r["press_first"] if fit==int(r["vehicle_first"]) else r["vehicle_first"])
        force = (int(r["cut_ns"]),int(r["order"]),other)
        with case.replay.scratch(root) as out:
            res=case.replay.run_case(case.SOURCE/"inputs/source.bin",meta["flows"],end,horizon,0,0,
                base_late,[],{},out,policy="fit",forced=force)
            late={x["id"] for x in case.replay.rows(out/"receipts.csv") if x["deadline_ns"]<x["end_ns"]}
            periodic_misses=sum(x["generated"]-x["timely"] for x in case.replay.rows(out/"flows.csv")
                                if meta["flows"][x["flow"]]["kind"] in case.replay.PERIODIC)
        assert res["scored_source_messages"]==meta["selected_rows"]
        return dict(wave=wave,cut_ns=force[0],order=force[1],original_gateway=fit,changed_to_gateway=other,
            public_vehicle_estimate_IP_B=int(r["bsr_after_booking_IP_B"]),
            public_press_uncovered_IP_B=int(r["press_floor_IP_B"]),
            audited_partial_vehicle_ids=[int(x) for x in r["partial_vehicle_ids"].split("|") if x],
            saved_relative_to_fit=sorted(base_late-late),displaced_relative_to_fit=sorted(late-base_late),
            periodic_misses=periodic_misses,
            cost_delta={k:res["foreground_costs"][k]-base_cost[k] for k in ("grants","positive_SR","PUSCH_PRB_symbols_granted")})

    with ThreadPoolExecutor(max_workers=2) as pool:
        result=list(pool.map(evaluate,picks.items()))
    (root/"normal_public_forks.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print("Independent interventions on a common baseline:",len(result))


if __name__=="__main__":
    run()
