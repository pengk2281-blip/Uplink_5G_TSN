"""P90: verify the R70 production rerun (Fig.9/10, fig910_aos_tail profile,
1000sf x 10 trials) against the paper digitized references.

Reads the PRODUCTION pkl (artifacts/legacy_5g/results/paper_figures_results.pkl) — no new
simulation. Compares the same panels/metrics as P89 so the production
numbers can be checked against the probe's pre-adoption predictions
(c1_calibrated @ 2 trials) and the paper (PAPER9/PAPER10, digitized by
p70/p77/p87 with Beta/Poisson labels corrected by p83-p86).

Saves artifacts/legacy_5g/logs/p90_production_verify_r70.json.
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
import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

IDX6 = [1, 3, 5, 7, 9, 11]  # 10k..60k (digitized paper points)

PAPER9 = {
    "cl_la": {
        "beta": {"cqf": [9432, 14285, 16005, 16956, 17584, 18091],
                 "aos": [9624, 14530, 16275, 17253, 17890, 18335]},
        "poisson": {"cqf": [10000, 19068, 22891, 23397, 23424, 23441],
                    "aos": [9624, 18806, 23179, 23764, 23808, 23808]},
    },
    "es_cl": {
        "beta": {"cqf": [6610, 7261, 7962, 8363, 8613, 8822],
                 "aos": [5125, 11392, 12351, 13553, 14296, 14830]},
        "poisson": {"cqf": [5309, 9873, 11233, 11167, 11083, 11041],
                    "aos": [5426, 10658, 15589, 19110, 20579, 20804]},
    },
}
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

# P89 pre-adoption probe predictions (c1_calibrated, 1000sf x 2 trials)
P89_FIG10C_C1 = {
    "beta": {"cqf": [98.4, 98.33, 98.39, 98.45, 98.37, 98.36, 98.18, 98.07,
                     97.92, 97.84, 97.79, 97.63],
             "aos": [99.98, 99.8, 99.83, 99.79, 99.75, 99.79, 99.81, 99.76,
                     99.75, 99.77, 99.73, 99.7]},
    "poisson": {"cqf": [98.41, 98.44, 98.32, 98.21, 98.33, 98.42, 98.51,
                        98.52, 98.49, 98.38, 98.22, 98.06],
                "aos": [99.99, 99.95, 99.84, 99.75, 99.76, 99.76, 99.78,
                        99.81, 99.81, 99.78, 99.73, 99.68]},
}


def pct_err(repro, paper):
    return [round((r / p - 1) * 100, 1) if p else 0.0
            for r, p in zip(repro, paper)]


def pp_err(repro, paper):
    return [round(r - p, 2) for r, p in zip(repro, paper)]


def mabs(e):
    return round(sum(abs(x) for x in e) / len(e), 2) if e else 0.0


def main() -> int:
    with (ROOT / "artifacts/legacy_5g/results" / "paper_figures_results.pkl").open("rb") as f:
        package = pickle.load(f)

    config = package.get("config", {})
    fig910_meta = config.get("fig910_assumption_profile") or {}
    print("production config: gateway_aos_model="
          f"{fig910_meta.get('gateway_aos_model')}, "
          f"utilization_mode={config.get('utilization_mode')}, "
          f"profile={fig910_meta.get('profile')}")
    if fig910_meta.get("profile") != "fig910_aos_tail":
        print("WARNING: production pkl was not generated under fig910_aos_tail!")

    res = package["fig9_10"]
    report = {}
    panels = {}

    for group, panel in (("cl_la", "fig9a"), ("es_cl", "fig9b")):
        errs = []
        for dist in ("beta", "poisson"):
            for sched, key in (("cqf", "cqf_success"), ("aos", "aos_cqf_success")):
                repro = [round(v) for v in res[group][dist][key]]
                paper = PAPER9[group][dist][sched]
                e = pct_err([repro[i] for i in IDX6], paper)
                errs += e
                report[f"{panel}/{dist}/{sched}"] = {
                    "repro": repro, "paper": paper, "err": e}
        panels[panel] = mabs(errs)

    for group, panel in (("cl_la", "fig10a"), ("es_cl", "fig10b")):
        errs = []
        for dist in ("beta", "poisson"):
            for sched, key in (("cqf", "cqf_latency"), ("aos", "aos_cqf_latency")):
                repro = [round(v) for v in res[group][dist][key]]
                paper = PAPER10[group][dist][sched]
                e = pct_err([repro[i] for i in IDX6], paper)
                errs += e
                report[f"{panel}/{dist}/{sched}"] = {
                    "repro": repro, "paper": paper, "err": e}
        panels[panel] = mabs(errs)

    for group, panel in (("cl_la", "fig10c"), ("es_cl", "fig10d")):
        errs = []
        for dist in ("beta", "poisson"):
            for sched, key, pk in (
                ("cqf", "cqf_utilization", "util_cqf"),
                ("aos", "aos_cqf_utilization", "util_aos"),
            ):
                repro = [round(v, 2) for v in res[group][dist][key]]
                paper = PAPER10[group][pk]
                e = pp_err([repro[i] for i in IDX6], paper)
                errs += e
                report[f"{panel}/{dist}/{sched}"] = {
                    "repro": repro, "paper": paper, "err": e}
        panels[panel] = mabs(errs)

    panels["composite"] = round(
        sum(panels[p] for p in
            ("fig9a", "fig9b", "fig10a", "fig10b", "fig10c", "fig10d")) / 6, 2)

    print("\nPRODUCTION panel mean|err| (vs paper digitized):")
    for k, v in panels.items():
        print(f"  {k:10s} {v}")

    print("\n----- Fig.10(c) production vs paper vs p89-probe (10k..60k) -----")
    for dist in ("beta", "poisson"):
        for sched in ("cqf", "aos"):
            d = report[f"fig10c/{dist}/{sched}"]
            probe = P89_FIG10C_C1[dist][sched]
            print(f"  {dist}/{sched}:")
            print(f"    prod ={[d['repro'][i] for i in IDX6]}")
            print(f"    p89  ={[probe[i] for i in IDX6]}")
            print(f"    paper={d['paper']}")
            print(f"    err  ={d['err']}")

    (ROOT / "artifacts/legacy_5g/logs" / "p90_production_verify_r70.json").write_text(
        json.dumps({"panels": panels, "detail": report,
                    "config": {"gateway_aos_model": fig910_meta.get("gateway_aos_model"),
                               "utilization_mode": config.get("utilization_mode"),
                               "profile": fig910_meta.get("profile")}},
                   indent=1),
        encoding="utf-8")
    print("\nsaved artifacts/legacy_5g/logs/p90_production_verify_r70.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
