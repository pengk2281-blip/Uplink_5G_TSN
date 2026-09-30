"""P70 verify fix: 验证 latency 口径修正后的 Fig.10 数值 vs 论文 digitized 值."""
from __future__ import annotations

import sys as _repo_sys
from pathlib import Path as _RepoPath
_REPO_ROOT = _RepoPath(__file__).resolve().parents[3]
for _path in (_REPO_ROOT, _REPO_ROOT / "extensions/legacy_5g/tools", _REPO_ROOT / "archive/legacy_5g/tools"):
    if str(_path) not in _repo_sys.path:
        _repo_sys.path.insert(0, str(_path))
from extensions.legacy_5g.paths import tool_path

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from reproduction.fig910 import run_tsn_per_flow_type  # noqa: E402
from reproduction.core.system_model_v3 import SystemParameters  # noqa: E402

PAPER = {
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

X6 = [10000, 20000, 30000, 40000, 50000, 60000]


def main() -> int:
    params = SystemParameters()
    results = run_tsn_per_flow_type(
        params,
        injection_counts=X6,
        num_subframes=1000,
        num_trials=2,
        psfp_metering_alpha=0.1,
        gateway_aos_model="stratified_frame",
    )
    for group in ("cl_la", "es_cl"):
        g = results[group]
        print(f"\n=== {group} ===")
        for dist in ("beta", "poisson"):
            d = g[dist]
            for sched, key in (("cqf", "cqf_latency"), ("aos_cqf", "aos_cqf_latency")):
                vals = [round(v) for v in d[key]]
                paper = PAPER[group][dist][sched if sched == "cqf" else "aos"]
                print(f"  {dist} {sched}: repro={vals}")
                print(f"  {dist} {sched}: paper={paper}  (err={[round(a-b) for a, b in zip(vals, paper)]})")
        for sched, key in (("cqf", "cqf_utilization"), ("aos_cqf", "aos_cqf_utilization")):
            pkey = "util_cqf" if sched == "cqf" else "util_aos"
            vals = [round(v, 1) for v in g["beta"][key]]
            print(f"  beta {sched} util: repro={vals} paper={PAPER[group][pkey]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
