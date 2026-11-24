"""Aggregate signed differences between checked per-grant area ledgers."""
import argparse
import csv
from collections import Counter, defaultdict

from tools.replay_vibration_grant_cost import ROOT, SEEDS
from tools.replay_vibration_five_windows import json_file


FIELDS=("grants","empty_grants","PUSCH_PRB_symbols_granted","empty_area",
        "nonempty_excess_area","nonempty_minimum_area","used_IP_B")


def ledger(seed,arm):
    data=defaultdict(Counter)
    with (ROOT/str(seed)/arm/"grant_area.csv").open(encoding="utf-8-sig",newline="") as handle:
        for row in csv.DictReader(handle):
            period=row["phase"]
            groups=["all",row["role"],"gateway_"+row["gateway"],
                    "bare_SR_"+row["bare_SR"],"pending_"+row["pending_prior_grant"],
                    "same_batch_prior_"+row["same_batch_prior_grant"],
                    "bsr_positive_lower_"+row["positive_bsr_lower_after_bookings"]]
            if row["gateway"] in ("0","1"):
                groups+=["monitor","monitor_pending_"+row["pending_prior_grant"]]
            for phase in ("full",period)+(("normal",) if period in ("discovery","validation") else ()):
                for group in groups:
                    data[phase,group].update({k:int(row[k]) for k in FIELDS})
    return data


def compare(arm,reference,filename):
    rows=[]
    for seed in SEEDS:
        new=ledger(seed,arm)
        old=ledger(seed,reference)
        for (phase,group) in sorted(set(new)|set(old)):
            after=new[phase,group]
            before=old[phase,group]
            diff={k:after[k]-before[k] for k in FIELDS}
            assert diff["PUSCH_PRB_symbols_granted"]==sum(diff[k] for k in
                        ("empty_area","nonempty_excess_area","nonempty_minimum_area"))
            rows.append(dict(seed=seed,phase=phase,group=group,**diff))
    with (ROOT/filename).open("w",newline="",encoding="utf-8") as dest:
        writer=csv.DictWriter(dest,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return [r for r in rows if r["group"]=="all"]


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("baselines","candidate"))
    mode=parser.parse_args().mode
    if mode=="baselines":
        rows=compare("last_issue","calendar","last_issue_minus_calendar_area.csv")
    else:
        rows=compare("public_fit","last_issue","public_fit_minus_last_issue_area.csv")
        compare("public_fit","calendar","public_fit_minus_calendar_area.csv")
        absolute=[]
        for seed in SEEDS:
            for arm in ("calendar","last_issue","public_fit"):
                groups=ledger(seed,arm)
                for phase in ("startup","discovery","validation","normal","drain","full"):
                    absolute.append(dict(seed=seed,arm=arm,phase=phase,
                                         **{k:groups[phase,"all"][k] for k in FIELDS}))
        with (ROOT/"absolute_area.csv").open("w",encoding="utf-8",newline="") as stream:
            writer=csv.DictWriter(stream,fieldnames=list(absolute[0]))
            writer.writeheader()
            writer.writerows(absolute)
    json_file(ROOT/(mode+"_area.json"),rows)
