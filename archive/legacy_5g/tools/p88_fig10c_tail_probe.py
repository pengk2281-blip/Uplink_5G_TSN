"""P88: sensitivity probe for the Fig.10(c) flat-100% residual (R69 #4).

Diagnosis chain (why cl_la utilization is exactly 100% in the paper-public
profile):
  - queue_occupied util = success_hops / injected_hops, where deadline
    misses of INJECTED flows are the only sub-100% mechanism (gateway-cap
    drops and gate discards happen before injection).
  - cl_la deadlines are loose (CL=2ms=16 slots, LA=5ms=40 slots, Table III).
  - stratified_frame synthesizes aos in [0, T_frame+2) = [0, 10) slots;
    with gw_wait <= 2 and cl_la hops, aos+wait+hops+align <= 16 always
    holds => zero deadline misses => flat 100%.
  - Paper Fig.10(c) (digitized): CQF 98.3->97.6, AoS 99.9->99.0, i.e.
    1.7-2.4% / 0.1-1.0% of injected flows miss deadline. Reproducing that
    requires a 5G-side age TAIL crossing the deadline -- the aos
    distribution for Fig.9/10 is unpublished (paper only defines
    g_m(t) = t - t^g_m in Eq.2).

This probe runs the already-registered diagnostic candidate
(fig910_aos_tail_candidate profile: gateway_aos_model=stratified_with_tail,
1% of CLOSED_LOOP flows get aos=12 slots vs CL deadline 16 slots) and
quantifies:
  1. Fig.10(c) cl_la utilization shape vs paper digitized values.
  2. The COST on Fig.9 cl_la success counts (must stay small).

Probe only -- production stays on the paper-public fig910_public profile.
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

X12 = [5000 * (i + 1) for i in range(12)]

# paper digitized Fig.10(c) (p70): 6 points at 10k..60k
PAPER_CQF = [98.3, 98.1, 97.7, 97.6, 97.6, 97.6]
PAPER_AOS = [99.9, 99.6, 99.2, 98.9, 99.1, 99.0]
# paper digitized Fig.9(a) cl_la success (corrected labels, p87)
PAPER9 = {
    "beta": {"cqf": [9432, 14285, 16005, 16956, 17584, 18091],
             "aos": [9624, 14530, 16275, 17253, 17890, 18335]},
    "poisson": {"cqf": [10000, 19068, 22891, 23397, 23424, 23441],
                "aos": [9624, 18806, 23179, 23764, 23808, 23808]},
}


def main() -> int:
    params = SystemParameters()
    out = {}
    for tag, model in (("public_stratified_frame", "stratified_frame"),
                       ("tail_candidate", "stratified_with_tail")):
        res = run_tsn_per_flow_type(
            params, injection_counts=X12, num_subframes=1000, num_trials=2,
            gateway_aos_model=model)
        cl = res["cl_la"]
        out[tag] = {}
        print(f"\n===== {tag} ({model}) — cl_la =====")
        for dist in ("beta", "poisson"):
            blk = cl[dist]
            u_cqf = [round(v, 2) for v in blk["cqf_utilization"]]
            u_aos = [round(v, 2) for v in blk["aos_cqf_utilization"]]
            s_cqf = [round(v) for v in blk["cqf_success"]]
            s_aos = [round(v) for v in blk["aos_cqf_success"]]
            out[tag][dist] = {"util_cqf": u_cqf, "util_aos": u_aos,
                              "succ_cqf": s_cqf, "succ_aos": s_aos}
            print(f"  {dist} util_cqf: {u_cqf}")
            print(f"  {dist} util_aos: {u_aos}")
            print(f"  {dist} succ_cqf: {s_cqf}")
            print(f"  {dist} succ_aos: {s_aos}")
            # err vs paper at the 6 digitized points (idx 1,3,5,7,9,11)
            idx6 = [1, 3, 5, 7, 9, 11]
            if dist == "beta":
                ec = [round(u_cqf[i] - p, 2) for i, p in zip(idx6, PAPER_CQF)]
                ea = [round(u_aos[i] - p, 2) for i, p in zip(idx6, PAPER_AOS)]
                sc = [round((s_cqf[i] / p - 1) * 100, 1)
                      for i, p in zip(idx6, PAPER9["beta"]["cqf"])]
                sa = [round((s_aos[i] / p - 1) * 100, 1)
                      for i, p in zip(idx6, PAPER9["beta"]["aos"])]
                print(f"  beta util_cqf-paper: {ec}")
                print(f"  beta util_aos-paper: {ea}")
                print(f"  beta succ_cqf err%:  {sc}")
                print(f"  beta succ_aos err%:  {sa}")

    (ROOT / "artifacts/legacy_5g/logs" / "p88_fig10c_tail_probe.json").write_text(
        json.dumps(out, indent=1), encoding="utf-8")
    print("\npaper Fig.10(c): CQF", PAPER_CQF, " AoS", PAPER_AOS)
    print("saved artifacts/legacy_5g/logs/p88_fig10c_tail_probe.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
