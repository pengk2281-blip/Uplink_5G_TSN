"""Run the preregistered three-arm continuous scheduling comparison and bounded forks."""
import csv
import gzip
import hashlib
import json
import os
from collections import Counter
from pathlib import Path
import shutil
import tempfile

from tools import compare_vibration_service as local
from tools.vibration_continuous_audit import ARMS, summarize_seed
from tools.vibration_continuous_forks import audit_seed, read_actions
from tools.vibration_continuous_policy import compile_policy


OUT = local.OUT.parent / "vibration_continuous_v1"
PROTOCOL_SHA = "06ceb0b6d3d590d2cec70fcdec13dee9ba6515e4b7cfa3d3d7ea517a16169e93"
INPUTS = ("mixed.bin","original.bin","first_wave_flow","windows","calendar","targets","tbs")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def freeze_json(path,obj):
    partial = path.with_suffix(".part")
    partial.write_text(json.dumps(obj, ensure_ascii=False, separators=(",",":"))+"\n",encoding="utf-8")
    os.replace(partial,path)


def pack(source, target):
    with source.open("rb") as src, gzip.open(target,"wb",compresslevel=3) as dest:
        shutil.copyfileobj(src,dest)


def write_table(path, rows):
    with path.open("w",encoding="utf-8-sig",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def export_tables():
    by_flow, changes, collisions = [], [], []
    for seed in (1811,1812):
        result=json.loads((OUT/str(seed)/"outcomes.json").read_text(encoding="utf-8"))
        for phase in ("startup","normal"):
            for index,flow in enumerate(result["flow_catalog"]):
                row=dict(seed=seed,phase=phase,flow=index,**flow)
                for mode in ARMS:
                    stats=result["arms"][mode]["per_flow"][phase][index]
                    row["generated"]=stats["generated"]
                    row[mode+"_timely"]=stats["timely"]
                for cmp,info in result["comparisons"].items():
                    for side,count in info["per_flow"][phase][index].items():
                        row[cmp+"_"+side]=count
                by_flow.append(row)
        for cmp,info in result["comparisons"].items():
            for side in ("gained","lost"):
                for message in info[side]:
                    changes.append(dict(seed=seed,comparison=cmp,outcome=side,**message))
        for case in result["collision_cases"]:
            row=dict(seed=seed,second=case["second"],historical_28=case["historical_28_grant_target"])
            for mode,arm in case["arms"].items():
                row[mode+"_timely"]=arm["timely"]
                row[mode+"_ids_not_timely"]=" ".join(str(m["id"]) for m in arm["waves"] if not m["timely"])
                row[mode+"_other_losses_by_birth_window"]=" ".join(map(str,arm["other_ids_lost_in_birth_window"]))
            collisions.append(row)
    write_table(OUT/"per_flow.csv",by_flow)
    write_table(OUT/"changed_messages.csv",changes)
    write_table(OUT/"collisions.csv",collisions)


def check_grants(journal, costs):
    count = Counter()
    separation = Counter()
    last_cut, last_order = -1,-1
    for row in read_actions(journal):
        cut = row["cut_ns"]
        chosen = row["chosen"]
        assert (cut,row["order"])>(last_cut,last_order)
        assert row["order"] in (0,1) and 0<=chosen<17 and row["mask"] & (1<<chosen)
        assert 0 <= row["chosen_public_ns"] < cut and row["forced"]==0
        last_cut,last_order = cut,row["order"]
        count["grants"] += 1
        count["PRB_symbols"] += 12*row["width"]
        if row["short_gateway"]>=0:
            assert row["short_public_ns"]<cut and row["short_estimate"]>0
            separation["eligible_decisions"] += 1
            separation["actual_short_grants"] += int(chosen==row["short_gateway"])
            separation["actual_changes_from_wave_choice"] += int(chosen!=row["alternative"] and chosen==row["short_gateway"])
        if row.get("probe_bare",0):
            separation["bare_press_probes"]+=1
            separation["identifiable_short_probes"]+=row["probe_identified"]
    assert count["grants"]==costs["grants"] and count["PRB_symbols"]==costs["PUSCH_PRB_symbols_granted"]
    return dict(separation)


def run_seed(box,exe,flows,seed,folder):
    output_seed = folder/str(seed)
    output_seed.mkdir()
    def run(mode, fork=None):
        with tempfile.TemporaryDirectory(dir=box) as name:
            work=Path(name)
            for filename in INPUTS:
                shutil.copyfile(box/filename,work/filename)
            prescribed="" if fork is None else ",".join(map(str,fork))
            (work/"continuous.cfg").write_text(mode+"\n"+prescribed+"\n",encoding="utf-8")
            results=local.execute(work,exe,flows,seed,"global_feedback")
            dest=work/f"{seed}_global_feedback"
            if fork is not None:
                # Scored immediately by audit_seed; only one temporary journal needed.
                journal=box/"fork_actions.csv"
                os.replace(dest/"continuous_actions.csv",journal)
                return results,journal
            for key,src in (("actions","continuous_actions.csv"),("receipts","receipts.csv")):
                pack(dest/src,output_seed/f"{mode}_{key}.csv.gz")
            shutil.copyfile(dest/"wave_admission.csv",output_seed/f"{mode}_admission.csv")
            return results,output_seed/f"{mode}_actions.csv.gz"
    arms={}
    choice_counts={}
    for mode in ARMS:
        print(f"{seed}: {mode}",flush=True)
        arms[mode],journal=run(mode)
        choice_counts[mode]=check_grants(journal,arms[mode][1])
    summary=summarize_seed(seed,flows,arms)
    summary["public_grants"]=choice_counts
    freeze_json(output_seed/"outcomes.json",summary)
    fork_count=0
    def substitute(cut,order,other):
        nonlocal fork_count
        fork_count+=1
        assert fork_count<=12
        print(f"{seed}: paired fork {fork_count}",flush=True)
        return run("combined",(cut,order,other))
    forks=audit_seed(seed,flows,arms["combined"],output_seed/"combined_actions.csv.gz",substitute)
    freeze_json(output_seed/"paired_forks.json",forks)
    return {"main_runs":len(arms),"one_action_forks":fork_count}


def main():
    if digest(OUT/"PROTOCOL.md")!=PROTOCOL_SHA:
        raise ValueError("Research protocol changed since registration")
    archived=local.OUT.parent/"vibration_global_v1"/"results.json"
    reference=json.loads(archived.read_text(encoding="utf-8"))
    manifest={"protocol_sha256":PROTOCOL_SHA,"reference_results_sha256":digest(archived),
              "source_sha256":reference["source_sha256"],"runs":{}}
    with tempfile.TemporaryDirectory(dir=local.HERE/"tmp") as name:
        box=Path(name)
        main_out=box/"results"
        main_out.mkdir()
        flows,n_original,n_wave=local.prepare(box)
        assert len(flows)==48 and n_original==63258 and n_wave==2400
        manifest["mixed_input_sha256"]=digest(box/"mixed.bin")
        exe=compile_policy(box)
        for seed in (1811,1812):
            radio_hash=digest(local.RADIO/f"{seed}.bin")
            assert radio_hash==reference["results"][str(seed)]["radio_sha256"]
            info=run_seed(box,exe,flows,seed,main_out)
            manifest["runs"][seed]=dict(info,radio_sha256=radio_hash)
            # Make each fully verified seed durable as soon as its forks finish.
            target=OUT/str(seed)
            target.mkdir(exist_ok=True)
            for result in (main_out/str(seed)).iterdir():
                os.replace(result,target/result.name)
        freeze_json(OUT/"manifest.json",manifest)
    export_tables()


if __name__ == "__main__":
    main()
