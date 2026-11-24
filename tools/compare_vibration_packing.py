"""Continuous paired packing/scheduling comparison. Run as a module at the repository root."""
import argparse
import csv
import gzip
import hashlib
import json
import shutil
import tempfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from tools import compare_vibration_global as frozen
from tools import compare_vibration_service as local
from tools.compare_vibration_continuous import digest, freeze_json, pack


OUT = local.OUT.parent / "vibration_packing_v1"
PROTOCOL = "5cb0c8194e59a9191dfe5c99da93fb01993ac9d279b1739c343fea9ba3625991"
SEEDS = (1811, 1812)
ARMS = ("old_calendar", "newpack_oldcalendar", "new_calendar", "new_history")
GRANT = ("cut_ns", "order", "chosen", "pos", "first_prb", "width", "capacity_ip")


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def csv_rows(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8-sig", newline="") as stream:
        yield from csv.DictReader(stream)


def compare_old(seed, records, flows, costs, counters, dest, archived):
    actual = local.summarize(records, costs, counters, flows)[0]
    for key in ("per_flow_and_period", "late_ids", "gate_identity_flips", "costs"):
        if actual[key] != archived[key]:
            raise ValueError(f"Frozen global calendar differs on {key} for {seed}")
    if counters != archived["decision_counters"]:
        raise ValueError("Frozen decision/resource counts differ")
    archive = frozen.OUT / f"choices_{seed}_global_calendar.csv.gz"
    if list(csv_rows(archive)) != list(csv_rows(dest/"global_choices.csv")):
        raise ValueError("Frozen decision journal differs")
    by_id = {r[0]: r[3] for r in records}
    times = [r for r in csv_rows(frozen.OUT/"collision_receipts.csv") if int(r["seed"]) == seed]
    if len(times) != 38 or any(by_id[int(r["id"])] != int(r["global_calendar_end_ns"]) for r in times):
        raise ValueError("Frozen collision endpoints differ")


def verify_resources(path, costs, seed, fork):
    totals = Counter()
    for row in csv_rows(path):
        cut, order, gw, pos, first, width, _ = (int(row[k]) for k in GRANT)
        used = int(row["used_ip"])
        if not (0 <= int(row["public_ns"]) < cut and int(row["mask"]) & (1 << gw)
                and order in (0, 1) and pos in (0, 1) and 0 <= first < first + width <= 106):
            raise ValueError(f"Illegal grant {seed} {cut} {order}")
        if used != sum(int(row[k]) for k in ("short_ip", "wave_ip", "stat_ip")):
            raise ValueError("Packed traffic classes do not equal transmitted payload")
        if int(row["forced"]):
            if fork != (cut, order, gw):
                raise ValueError("Unexpected intervention")
            totals["forced"] += 1
        totals["grants"] += 1
        totals["used_IP_B"] += used
        totals["empty_grants"] += int(used == 0)
        totals["PUSCH_PRB_symbols_granted"] += width * 12
        totals["CCE_charged"] += 4
        totals["extra_feedback_bytes"] += 5 * int(gw < 2 and used > 0)
        totals["monitor_reserved_bytes"] += 5 * int(gw < 2)
    for k in ("grants", "empty_grants", "used_IP_B", "PUSCH_PRB_symbols_granted", "CCE_charged", "extra_feedback_bytes"):
        if totals[k] != costs[k]:
            raise ValueError(f"Grant ledger and resource counter disagree on {k}")
    if totals["forced"] != int(fork is not None):
        raise ValueError("Expected exactly one registered override per fork")
    return dict(totals)


def grant_prefix(path, cut, order):
    prior = []
    target = None
    for row in csv_rows(path):
        stamp = int(row["cut_ns"]), int(row["order"])
        if stamp < (cut, order):
            prior.append(tuple(int(row[k]) for k in GRANT))
        elif stamp == (cut, order):
            if target is not None:
                raise ValueError("Duplicate grant at fork")
            target = row
        elif stamp[0] > cut:
            break
    return sorted(prior), target


def verify_fork(dest, reference, fork, records):
    cut, order, gw = fork
    before, orig = grant_prefix(reference/"grants.csv.gz", cut, order)
    after, alt = grant_prefix(dest/"packing_grants.csv", cut, order)
    if before != after or not orig or not alt or int(orig["chosen"]) == gw or int(alt["chosen"]) != gw:
        raise ValueError("Counterfactual does not share the complete physical prefix or prescribed change")
    if orig["mask"] != alt["mask"]:
        raise ValueError("Different eligible targets at fork")
    public = []
    for path in (reference/"decisions.csv.gz", dest/"packing_choices.csv"):
        match = [r for r in csv_rows(path) if (int(r["cut_ns"]),int(r["order"])) == (cut,order)]
        if len(match) != 1:
            raise ValueError("Missing or duplicate decision at the intervention")
        public.append({k:v for k,v in match[0].items() if k not in ("chosen","forced")})
    if public[0] != public[1] or gw != int(public[0]["calendar"]) or int(orig["chosen"]) != int(public[0]["history"]):
        raise ValueError("The prescribed substitute is not the calendar recommendation on the same public history")
    reference_receipts = {int(r["id"]): r for r in csv_rows(reference/"receipts.csv.gz")}
    gated = opened = 0
    for mid, flow, born, end, open_end, due in records:
        r = reference_receipts.pop(mid)
        if (flow, born, due) != tuple(int(r[k]) for k in ("flow", "born_ns", "deadline_ns")):
            raise ValueError("Changed message identity at fork")
        for current, name in ((end, "end_ns"), (open_end, "open_end_ns")):
            baseline = int(r[name])
            if min(current, baseline) <= cut:
                if current != baseline:
                    raise ValueError("Receipt before decision changed")
                gated += int(name == "end_ns")
                opened += int(name == "open_end_ns")
    if reference_receipts:
        raise ValueError("Fork omitted baseline source messages")
    prefix_sha = hashlib.sha256(json.dumps(before, separators=(",",":")).encode()).hexdigest()
    return {"matched_grants":len(before), "matched_public_observation":public[0], "matched_gated_receipts":gated,
            "matched_open_receipts":opened, "grant_prefix_sha256":prefix_sha,
            "original_gateway":int(orig["chosen"]), "substitute_gateway":gw}


def freeze_run(box, seed, arm, exe, flows, inputs, reference, fork=None):
    label = arm if fork is None else "forks/" + "_".join(map(str, fork))
    target = OUT/str(seed)/label
    provenance = {k:inputs[k] for k in ("protocol_sha256","mixed_input_sha256","source_sha256","implementation_sha256")}
    provenance.update(seed=seed, arm=arm, radio_sha256=inputs["radio_sha256"][str(seed)],
                      override=list(fork) if fork else None)
    if target.exists():
        previous = load(target/"manifest.json")
        if any(previous.get(k) != v for k,v in provenance.items()):
            raise ValueError(f"Existing run has different inputs: {target}")
        for name, sha in previous["artifact_sha256"].items():
            if digest(target/name) != sha:
                raise ValueError(f"Existing run changed: {target/name}")
        return
    print(f"{seed} {label} starting", flush=True)
    (box/"packing.cfg").write_text(arm+"\n"+(",".join(map(str,fork)) if fork else "")+"\n",encoding="utf-8")
    records, costs, counters = local.execute(box, exe, flows, seed, "global_calendar")
    dest = box/f"{seed}_global_calendar"
    if len(records) != inputs["original_messages"] + inputs["waveforms"] or len({r[0] for r in records}) != len(records):
        raise ValueError("Incomplete receipt ledger")
    grants = verify_resources(dest/"packing_grants.csv",costs,seed,fork)
    details = dict(provenance, receipt_count=len(records), grant_validation=grants)
    if arm == "old_calendar":
        compare_old(seed,records,flows,costs,counters,dest,reference["results"][str(seed)]["arms"]["global_calendar"])
        details["archived_calendar_matched"] = True
    if fork:
        details["fork_validation"] = verify_fork(dest,OUT/str(seed)/"new_history",fork,records)
    stage = dest/"package"
    stage.mkdir()
    for src, name in (("receipts","receipts"),("packing_grants","grants"),("packing_choices","decisions")):
        pack(dest/(src+".csv"),stage/(name+".csv.gz"))
    freeze_json(stage/"costs.json",costs)
    details["artifact_sha256"] = {p.name:digest(p) for p in sorted(stage.iterdir())}
    freeze_json(stage/"manifest.json",details)
    target.parent.mkdir(parents=True,exist_ok=True)
    stage.rename(target)
    if dest.resolve().parent != box.resolve() or dest.name != f"{seed}_global_calendar":
        raise ValueError("Unexpected temporary executor output path")
    shutil.rmtree(dest)
    print(f"{seed} {label} verified",flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--forks",type=Path,help="JSON list of preregistered same-prefix alternatives")
    args = parser.parse_args()
    if digest(OUT/"PROTOCOL.md") != PROTOCOL:
        raise ValueError("Registration has changed")
    from tools import vibration_packing_policy as policy
    frozen_inputs = load(local.OUT.parent/"vibration_continuous_v1"/"manifest.json")
    reference_path = frozen.OUT/"results.json"
    if digest(reference_path) != frozen_inputs["reference_results_sha256"]:
        raise ValueError("Archived reference changed")
    reference = load(reference_path)
    work = {seed:[(arm,None) for arm in ARMS] for seed in SEEDS}
    if args.forks:
        cases = load(args.forks)
        cases = cases["cases"] if isinstance(cases,dict) else cases
        if len(cases)>8:
            raise ValueError("Fork budget exceeded")
        work = {seed:[] for seed in SEEDS}
        for case in cases:
            seed = int(case["seed"])
            fork = int(case["cut_ns"]), int(case["order"]), int(case.get("alternative",case.get("alternative_gateway")))
            if ("new_history",fork) in work[seed]:
                raise ValueError("Duplicate fork")
            work[seed].append(("new_history",fork))
        requested = {(s, "_".join(map(str,f))) for s,jobs in work.items() for _,f in jobs}
        existing = {(s,p.parent.name) for s in SEEDS for p in (OUT/str(s)/"forks").glob("*/manifest.json")}
        if len(requested | existing)>8:
            raise ValueError("Cumulative fork budget exceeded")
    with tempfile.TemporaryDirectory(dir=local.HERE/"tmp") as name:
        box = Path(name)
        flows,nbase,nwaves = local.prepare(box)
        assert (len(flows),nbase,nwaves)==(48,63258,2400)
        mixed = digest(box/"mixed.bin")
        if mixed != frozen_inputs["mixed_input_sha256"]:
            raise ValueError("Business stream changed")
        exe = policy.compile_policy(box)
        implementation = [Path(__file__), Path(policy.__file__)]
        implementation.extend(local.radio.HERE/name for name in
                              ("VibrationPacking.cs","VibrationGlobal.cs","VibrationService.cs","VibrationContinuous.cs"))
        # Hash generated C# too, including the inherited executable logic.
        implementation.extend(sorted(box.glob("*.cs")))
        inputs = {"protocol_sha256":PROTOCOL,"mixed_input_sha256":mixed,
                  "source_sha256":reference["source_sha256"],"original_messages":nbase,"waveforms":nwaves,
                  "reference_results_sha256":digest(reference_path),"radio_sha256":{},
                  "implementation_sha256":{p.name:digest(p) for p in implementation if p.is_file()},
                  "flows":[dict(f,flow=i) for i,f in enumerate(flows)]}
        if load(local.base.ROOT/"inputs/source_meta.json")["binary_sha256"] != inputs["source_sha256"]:
            raise ValueError("Source and archived reference differ")
        for gw in range(2):
            inputs["flows"].append(dict(flow=len(flows)+gw,kind="Vibration",gateway=gw,size=25000,
                                        ip_B=25476,deadline_ns=100000000))
        for seed in SEEDS:
            sha = digest(local.RADIO/f"{seed}.bin")
            if sha != frozen_inputs["runs"][str(seed)]["radio_sha256"]:
                raise ValueError("Radio stream changed")
            inputs["radio_sha256"][str(seed)] = sha
        if (OUT/"inputs.json").exists() and load(OUT/"inputs.json") != inputs:
            raise ValueError("Existing input manifest differs")
        freeze_json(OUT/"inputs.json",inputs)
        def run_seed(seed):
            sub = box/str(seed)
            sub.mkdir()
            for n in ("mixed.bin","original.bin","first_wave_flow","windows","calendar","targets","tbs"):
                shutil.copyfile(box/n,sub/n)
            for arm,fork in work[seed]:
                freeze_run(sub,seed,arm,exe,flows,inputs,reference,fork)
        with ThreadPoolExecutor(max_workers=2) as pool:
            list(pool.map(run_seed,SEEDS))
        outputs = sorted(OUT.glob("*/*/manifest.json")) + sorted(OUT.glob("*/forks/*/manifest.json"))
        freeze_json(OUT/"manifest.json",{"protocol_sha256":PROTOCOL,"inputs_sha256":digest(OUT/"inputs.json"),
                    "runs":{p.relative_to(OUT).as_posix():digest(p) for p in outputs}})


if __name__=="__main__":
    main()
