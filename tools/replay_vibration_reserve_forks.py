"""Replay one registered, narrower reserve from a common full-production prefix."""
import argparse
import csv
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from tools import replay_vibration_grant_cost as frozen
from tools.compare_vibration_service import change


OLD = frozen.previous
OUT = frozen.ROOT.parent / "vibration_pair_reserve_v1"
HERE = Path(__file__).parent


def build(box):
    _, hashes = frozen.build(box, True)
    assert hashes == OLD.load(frozen.ROOT/"1811/public_fit/manifest.json")["sources"]
    text = (HERE/"VibrationGrantCostPolicy.cs").read_text(encoding="utf-8")
    text = change(text, "bool publicWaveFit;", "bool publicWaveFit; long pairCut; int pairOrder, pairGw;")
    text = change(text, 'string arm=File.ReadAllText', '''var intervention=File.ReadAllLines(Path.Combine(config,"single.cfg"));
        pairCut=long.Parse(intervention[0]);pairOrder=int.Parse(intervention[1]);pairGw=int.Parse(intervention[2]);
        string arm=File.ReadAllText''')
    text = change(text, "bool PublicWaveFit(int gw,long cut,int estimate,",
                  "bool PublicWaveFit(int gw,long cut,int order,int estimate,")
    assert text.count("PublicWaveFit(gw,cut,estimate,out f)")==2
    text = text.replace("PublicWaveFit(gw,cut,estimate,out f)", "PublicWaveFit(gw,cut,order,estimate,out f)")
    text = change(text, "f.Requested=Math.Max(f.BsrFloor,Math.Max(0,f.Wave+TwinStatusBytes-f.Pending));",
                  '''int reserve=cut==pairCut && gw==pairGw && order==pairOrder ? 1028 : TwinStatusBytes;
        f.Requested=Math.Max(f.BsrFloor,Math.Max(0,f.Wave+reserve-f.Pending));''')
    custom = box/"Fork.cs"
    custom.write_text(text,encoding="utf-8")
    inputs = [box/"Executor.cs", box/"Radio.cs", frozen.old.local.radio.HERE/"VibrationService.cs",
              frozen.old.local.radio.HERE/"VibrationGlobal.cs", box/"Packing.cs",
              HERE/"VibrationServiceInterval.cs", frozen.AREA_CS, custom]
    exe = box/"Fork.exe"
    compiler = Path(os.environ["SystemRoot"])/"Microsoft.NET/Framework64/v4.0.30319/csc.exe"
    subprocess.run([str(compiler),"/nologo","/optimize+","/platform:x64","/out:"+str(exe),
                    *map(str,inputs)],check=True,env={**os.environ,"TEMP":str(box),"TMP":str(box)})
    return exe, {p.name:frozen.old.digest(p) for p in inputs}


def run_case(case, box, common, exe, inp):
    seed,cut,order,gw = (case[k] for k in ("seed","cut_ns","order","gw"))
    name = f"{seed}_{cut}_{order}_{gw}"
    cfg = box/name
    shutil.copytree(common,cfg)
    dest = cfg/"out"
    dest.mkdir()
    (cfg/"radio").write_text(str(frozen.old.local.RADIO/f"{seed}.bin")+"\n17\n",encoding="utf-8")
    (cfg/"interval.cfg").write_text("oldest",encoding="utf-8")
    (cfg/"cost.cfg").write_text("public_fit",encoding="utf-8")
    (cfg/"single.cfg").write_text(f"{cut}\n{order}\n{gw}\n",encoding="utf-8")
    base=frozen.old.local.base
    settings=[str(box/"mixed.bin"),f"{inp['source_end_exclusive_ns']},{inp['drain_end_ns']},0,0",
              "0","0",",".join(map(str,base.prior.previous.width.minimum_widths(28))),
              ",".join(map(str,frozen.old.local.radio.SHORT_LIMITS)),"global_calendar",""]
    (cfg/"settings").write_text("\n".join(settings)+"\n",encoding="utf-8")
    proc=subprocess.Popen([str(exe),str(cfg),str(dest)])
    print(f"{name} PID {proc.pid}",flush=True)
    if proc.wait(): raise RuntimeError(f"Fork failed: {name}")
    assert [r["generated"] for r in base.rows(dest/"flows.csv")] == inp["flow_counts"]
    costs, = base.rows(dest/"costs.csv")
    costs.update(next(base.rows(dest/"radio_costs.csv")))
    wave,=base.rows(dest/"wave_stats.csv")
    assert wave["reported_wave_IP_0"]==wave["reported_wave_IP_1"]==inp["flow_counts"][-1]*25476
    costs["extra_feedback_bytes"]=5*wave["positive_extra_reports"]
    frozen.old.json_file(dest/"costs.json",costs)
    assert (dest/"widths.bin").stat().st_size==15*costs["grants"]
    assert (dest/"receipts.bin").stat().st_size==44*sum(inp["flow_counts"])
    print(f"{name} finished",flush=True)


def load_cases(path):
    with path.open(encoding="utf-8-sig",newline="") as f:
        cases=list(csv.DictReader(f))
    for case in cases:
        for field in ("seed","cut_ns","order","gw","width2056","width1028"):
            case[field]=int(case[field])
        assert case["width2056"]>case["width1028"]>=0
    assert 0<len(cases)<=16 and len({(r["seed"],r["cut_ns"],r["order"],r["gw"]) for r in cases})==len(cases)
    return cases


def main(path, scorer, workers):
    assert (OUT/"PROTOCOL.md").is_file() and not (OUT/"forks.json").exists()
    cases = load_cases(path)
    base=frozen.old.local.base
    meta,_,_=base.certified_inputs(base.ROOT)
    with tempfile.TemporaryDirectory(prefix="reserve_forks_",dir=frozen.old.local.HERE/"tmp") as tmp:
        box=Path(tmp)
        exe,hashes=build(box)
        inp=OLD.make_source(box,meta)
        recorded=OLD.load(frozen.ROOT/"inputs.json")
        assert all(recorded[k]==v for k,v in inp.items())
        assert {str(s):frozen.old.digest(frozen.old.local.RADIO/f"{s}.bin") for s in frozen.SEEDS}==recorded["radio_sha256"]
        common=OLD.physical_config(box,meta["flows"])
        with ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(lambda case:run_case(case,box,common,exe,inp),cases))
        frozen.old.json_file(box/"run_hashes.json",dict(case_sha256=frozen.old.digest(path),
                    protocol_sha256=frozen.old.digest(OUT/"PROTOCOL.md"),sources=hashes))
        subprocess.run([scorer,"-m","tools.score_vibration_reserve_forks",str(path),str(box)],check=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases",type=Path)
    parser.add_argument("--score-python",default=sys.executable,help="Python with NumPy for endpoint scoring")
    parser.add_argument("--workers",type=int,default=4,choices=range(1,5))
    args=parser.parse_args()
    main(args.cases,args.score_python,args.workers)
