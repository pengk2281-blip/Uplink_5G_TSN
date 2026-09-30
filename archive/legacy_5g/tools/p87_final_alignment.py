"""P87: final closure verification of Fig.9/10 alignment after the
Beta/Poisson digitized-label correction.

Evidence chain for the label correction (2026-08-19):
  - p83/p84 vector dash analysis: solid curve objects (single long object /
    near-continuous segments) vs dashed (short segments + regular gaps).
  - p86 legend crops + browser reading: legend rows are
    "CQF, Beta"=red solid circle, "AoS+CQF, Beta"=blue solid cross,
    "CQF, Poisson"=red dashed circle, "AoS+CQF, Poisson"=blue dashed cross.
  => Beta = SOLID, Poisson = DASHED in both Fig.9 panels.
  - In fig9a the single long solid red object spans val 4721..18225 (the
    LOWER red curve) and in fig9b it spans 2556..8925 (the slowly-rising red
    curve labeled "poisson" by p77/p78). So the p77/p78 digitized reference
    had Beta/Poisson REVERSED. Reproduction code itself is correct.

This script compares the CURRENT reproduction against:
  1. Fig.9 success counts with CORRECTED labels (swap of p78 PAPER dict).
  2. Fig.10 latency with both same-label and swapped-label readings, to
     determine the correct Fig.10 per-curve assignment.
  3. Fig.10(c)(d) utilization under both queue_occupied and psfp_metered.
"""
from __future__ import annotations

import sys as _repo_sys
from pathlib import Path as _RepoPath
_REPO_ROOT = _RepoPath(__file__).resolve().parents[3]
for _path in (_REPO_ROOT, _REPO_ROOT / "extensions/legacy_5g/tools", _REPO_ROOT / "archive/legacy_5g/tools"):
    if str(_path) not in _repo_sys.path:
        _repo_sys.path.insert(0, str(_path))
from extensions.legacy_5g.paths import tool_path

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from reproduction.fig910 import run_tsn_per_flow_type  # noqa: E402
from reproduction.core.system_model_v3 import SystemParameters  # noqa: E402

X6 = [10000, 20000, 30000, 40000, 50000, 60000]

# p78 digitized Fig.9 reference (labels as digitized = REVERSED vs truth)
PAPER9_RAW = {
    "cl_la": {
        "beta": {"cqf": [10000, 19068, 22891, 23397, 23424, 23441],
                 "aos": [9624, 18806, 23179, 23764, 23808, 23808]},
        "poisson": {"cqf": [9432, 14285, 16005, 16956, 17584, 18091],
                    "aos": [9624, 14530, 16275, 17253, 17890, 18335]},
    },
    "es_cl": {
        "beta": {"cqf": [5309, 9873, 11233, 11167, 11083, 11041],
                 "aos": [5426, 10658, 15589, 19110, 20579, 20804]},
        "poisson": {"cqf": [6610, 7261, 7962, 8363, 8613, 8822],
                    "aos": [5125, 11392, 12351, 13553, 14296, 14830]},
    },
}
# corrected: swap beta<->poisson
PAPER9 = {g: {"beta": PAPER9_RAW[g]["poisson"],
              "poisson": PAPER9_RAW[g]["beta"]} for g in PAPER9_RAW}

# p70 digitized Fig.10 reference (labels from p70_fig10_verify_fix.py)
PAPER10 = {
    "cl_la": {
        "beta": {"cqf": [643, 690, 710, 733, 740, 742],
                 "aos": [644, 689, 708, 732, 739, 742]},
        "poisson": {"cqf": [628, 661, 704, 713, 716, 719],
                    "aos": [627, 658, 708, 711, 717, 718]},
        "util_cqf": [98.3, 98.1, 97.7, 97.6, 97.6, 97.6],
        "util_aos": [99.9, 99.6, 99.2, 98.9, 99.1, 99.0],
    },
    "es_cl": {
        "beta": {"cqf": [564, 605, 622, 646, 653, 655],
                 "aos": [548, 572, 595, 607, 613, 631]},
        "poisson": {"cqf": [551, 583, 578, 626, 630, 632],
                    "aos": [548, 552, 564, 587, 620, 620]},
        "util_cqf": [53.2, 51.2, 48.1, 47.2, 46.8, 46.7],
        "util_aos": [99.6, 99.0, 97.0, 93.7, 90.0, 88.5],
    },
}


def errs(repro, paper):
    return [round((r / p - 1) * 100, 1) if p else 0.0 for r, p in zip(repro, paper)]


def mean_abs(e):
    return round(sum(abs(x) for x in e) / len(e), 1) if e else 0.0


def main() -> int:
    params = SystemParameters()
    results = run_tsn_per_flow_type(
        params, injection_counts=X6, num_subframes=1000, num_trials=2)

    report = {}

    print("\n" + "=" * 100)
    print("1) FIG.9 SUCCESS COUNTS vs CORRECTED paper reference (Beta=solid/Poisson=dashed)")
    print("=" * 100)
    fig9 = {}
    for group in ("cl_la", "es_cl"):
        g = results[group]
        fig9[group] = {}
        for dist in ("beta", "poisson"):
            fig9[group][dist] = {}
            for sched, key in (("cqf", "cqf_success"), ("aos", "aos_cqf_success")):
                repro = [round(v) for v in g[dist][key]]
                paper = PAPER9[group][dist][sched]
                e = errs(repro, paper)
                tag = f"{group}/{dist}/{sched}"
                print(f"  {tag:24s} repro={repro}")
                print(f"  {'':24s} paper={paper}")
                print(f"  {'':24s} err%={e}  mean|err|={mean_abs(e)}%")
                fig9[group][dist][sched] = {"repro": repro, "paper": paper, "err": e,
                                            "mean_abs_err": mean_abs(e)}
    report["fig9_corrected"] = fig9

    print("\n" + "=" * 100)
    print("2) FIG.10 LATENCY: same-label vs swapped-label (determine correct reading)")
    print("=" * 100)
    fig10 = {}
    for group in ("cl_la", "es_cl"):
        g = results[group]
        fig10[group] = {}
        for dist in ("beta", "poisson"):
            other = "poisson" if dist == "beta" else "beta"
            fig10[group][dist] = {}
            for sched, key in (("cqf", "cqf_latency"), ("aos", "aos_cqf_latency")):
                repro = [round(v) for v in g[dist][key]]
                same = errs(repro, PAPER10[group][dist][sched])
                swap = errs(repro, PAPER10[group][other][sched])
                tag = f"{group}/{dist}/{sched}"
                print(f"  {tag:24s} repro={repro}")
                print(f"  {'':24s} same-label err%={same} (mean {mean_abs(same)})  "
                      f"swapped err%={swap} (mean {mean_abs(swap)})")
                fig10[group][dist][sched] = {
                    "repro": repro, "same_err": same, "swap_err": swap,
                    "same_mean": mean_abs(same), "swap_mean": mean_abs(swap)}
    report["fig10_latency"] = fig10

    print("\n" + "=" * 100)
    print("3) FIG.10(c,d) UTILIZATION: queue_occupied (default) vs psfp_metered")
    print("=" * 100)
    util = {}
    for group in ("cl_la", "es_cl"):
        g = results[group]
        util[group] = {}
        for dist in ("beta", "poisson"):
            util[group][dist] = {}
            for sched, keys in (("cqf", ("cqf_utilization", "cqf_utilization_modes")),
                                ("aos", ("aos_cqf_utilization", "aos_cqf_utilization_modes"))):
                main_v = [round(v, 1) for v in g[dist][keys[0]]]
                psfp = [round(v, 1) for v in g[dist][keys[1]]["psfp_metered"]]
                paper_key = "util_cqf" if sched == "cqf" else "util_aos"
                paper = PAPER10[group][paper_key]
                tag = f"{group}/{dist}/{sched}"
                print(f"  {tag:24s} queue_occ={main_v}")
                print(f"  {'':24s} psfp_meter={psfp}")
                print(f"  {'':24s} paper(beta)={paper}")
                e_q = errs(main_v, paper)
                e_p = errs(psfp, paper)
                print(f"  {'':24s} err%: queue_occ={e_q} (mean {mean_abs(e_q)})  "
                      f"psfp={e_p} (mean {mean_abs(e_p)})")
                util[group][dist][sched] = {
                    "queue_occupied": main_v, "psfp_metered": psfp, "paper": paper,
                    "err_queue_occupied": e_q, "err_psfp_metered": e_p,
                    "mean_queue_occupied": mean_abs(e_q), "mean_psfp_metered": mean_abs(e_p)}
    report["fig10_utilization"] = util

    (ROOT / "artifacts/legacy_5g/logs" / "p87_final_alignment.json").write_text(
        json.dumps(report, indent=1), encoding="utf-8")
    print("\nsaved artifacts/legacy_5g/logs/p87_final_alignment.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
