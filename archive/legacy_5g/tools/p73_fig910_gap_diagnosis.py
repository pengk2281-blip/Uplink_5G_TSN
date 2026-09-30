"""P73: gap diagnosis — current reproduction vs digitized paper values (Fig.9/10).

Paper reference values (digitized from PDF vector data, extensions/legacy_5g/tools/p71+ p72):
Fig.9(a) cl_la success @60k: Beta ~23.4k, Poisson ~18.1k (AoS ≈ CQF)
Fig.9(b) es_cl success @60k: AoS-Beta ~20.8k, AoS-Poisson ~14.8k,
                             CQF-Beta ~11.0k (flat from 30k), CQF-Poisson ~8.8k
Fig.10(a) cl_la latency 627-742us; (b) es_cl 548-655us
Fig.10(c) cl_la util ~97.3-99.9%; (d) es_cl CQF 46.7-53.2%, AoS 88.5-99.6%
"""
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

from reproduction.fig910 import run_tsn_per_flow_type
from reproduction.core.system_model_v3 import SystemParameters

X6 = [10000, 20000, 30000, 40000, 50000, 60000]

PAPER_FIG9 = {
    "cl_la": {  # (a) AoS ≈ CQF; values from markers @60k: Beta 23.4k, Poisson 18.1k
        "beta_cqf_60k": 23400, "poisson_cqf_60k": 18100,
    },
    "es_cl": {  # (b) @60k
        "aos_beta_60k": 20800, "aos_poisson_60k": 14800,
        "cqf_beta_60k": 11000, "cqf_poisson_60k": 8800,
    },
}


def main() -> int:
    params = SystemParameters()
    results = run_tsn_per_flow_type(
        params,
        injection_counts=X6,
        num_subframes=1000,
        num_trials=2,
    )
    print("\n" + "=" * 78)
    print("FIG.9 SUCCESS COUNTS (repro vs paper digitized)")
    print("=" * 78)
    for group in ("cl_la", "es_cl"):
        g = results[group]
        print(f"\n--- {group} ---")
        for dist in ("beta", "poisson"):
            d = g[dist]
            cqf = [round(v) for v in d["cqf_success"]]
            aos = [round(v) for v in d["aos_cqf_success"]]
            print(f"  {dist:7s} CQF success: {cqf}")
            print(f"  {dist:7s} AoS success: {aos}")
            if aos[-1] and cqf[-1]:
                print(f"  {dist:7s} AoS gain @60k: {(aos[-1]/cqf[-1]-1)*100:.1f}%")
        if group == "es_cl":
            p = PAPER_FIG9["es_cl"]
            print(f"  paper @60k: AoS-Beta {p['aos_beta_60k']}, AoS-Poisson {p['aos_poisson_60k']}, "
                  f"CQF-Beta {p['cqf_beta_60k']}, CQF-Poisson {p['cqf_poisson_60k']}")

    print("\n" + "=" * 78)
    print("FIG.10 LATENCY (us) and UTILIZATION (all modes)")
    print("=" * 78)
    for group in ("cl_la", "es_cl"):
        g = results[group]
        print(f"\n--- {group} ---")
        for dist in ("beta", "poisson"):
            d = g[dist]
            print(f"  {dist:7s} CQF lat: {[round(v) for v in d['cqf_latency']]}")
            print(f"  {dist:7s} AoS lat: {[round(v) for v in d['aos_cqf_latency']]}")
            for mode in ("queue_occupied", "psfp_metered"):
                cu = [round(v, 1) for v in d["cqf_utilization_modes"][mode]]
                au = [round(v, 1) for v in d["aos_cqf_utilization_modes"][mode]]
                print(f"  {dist:7s} [{mode}] CQF: {cu}")
                print(f"  {dist:7s} [{mode}] AoS: {au}")

    # extra diagnostics: injection/arrival/discard at 60k
    print("\n" + "=" * 78)
    print("DIAGNOSTICS @60k (arrived/injected/discarded)")
    print("=" * 78)
    from reproduction.fig910 import _build_tsn_arrivals, _simulate_tsn_scheduler, TSN_GROUPS
    for group_name, flow_types in TSN_GROUPS.items():
        for dist in ("beta", "poisson"):
            arrivals = _build_tsn_arrivals(params, 60000, dist, flow_types, 1000)
            for sched in ("cqf", "aos_cqf"):
                r = _simulate_tsn_scheduler(
                    params, arrivals, sched,
                    preserve_arrival_slot=True, carry_gateway_pending=True,
                )
                print(f"  {group_name} {dist:7s} {sched:7s}: "
                      f"arrived={r['arrived']:.0f} injected={r['injected']:.0f} "
                      f"discarded={r['discarded']:.0f} success={r['success']:.0f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
