"""P78: full-curve verification of the Beta/Poisson swap hypothesis.

Digitized paper values (extensions/legacy_5g/tools/p77 pixel-column scan, artifacts/legacy_5g/logs/p77_fig9_pixel_columns.json):
  fig9a (cl_la) @60k: CQF-Beta 23441, AoS-Beta 23808, CQF-Poisson 18091, AoS-Poisson 18335
  fig9b (es_cl) @60k: CQF-Beta 11041, AoS-Beta 20804, CQF-Poisson 8822, AoS-Poisson 14830

Current reproduction @60k (es_cl AoS): Beta=14529 ~ paper Poisson(14830),
Poisson=20321 ~ paper Beta(20804). This script runs the FULL injection sweep
and compares every point to test whether the swap holds curve-wide.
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

from reproduction.fig910 import run_tsn_per_flow_type
from reproduction.core.system_model_v3 import SystemParameters

X6 = [10000, 20000, 30000, 40000, 50000, 60000]

# paper digitized values at the 6 common injection points (from p77 columns)
PAPER = {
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


def main() -> int:
    params = SystemParameters()
    results = run_tsn_per_flow_type(
        params, injection_counts=X6, num_subframes=1000, num_trials=2)

    print("\n" + "=" * 100)
    print("FULL-CURVE SWAP VERIFICATION (repro vs paper digitized @10k..60k)")
    print("=" * 100)

    def err_pct(repro, paper):
        return (repro / paper - 1) * 100 if paper else 0.0

    for group in ("cl_la", "es_cl"):
        g = results[group]
        print(f"\n--- {group} ---")
        for dist in ("beta", "poisson"):
            d = g[dist]
            cqf = [round(v) for v in d["cqf_success"]]
            aos = [round(v) for v in d["aos_cqf_success"]]
            p = PAPER[group][dist]
            print(f"  [{dist}] repro CQF: {cqf}")
            print(f"  [{dist}] paper CQF(same-label):    {p['cqf']}")
            print(f"  [{dist}] paper CQF(swapped-label): {PAPER[group]['poisson' if dist=='beta' else 'beta']['cqf']}")
            print(f"  [{dist}] repro AoS: {aos}")
            print(f"  [{dist}] paper AoS(same-label):    {p['aos']}")
            print(f"  [{dist}] paper AoS(swapped-label): {PAPER[group]['poisson' if dist=='beta' else 'beta']['aos']}")

        # aggregate error: same-label vs swapped-label (success counts only)
        for metric, key in (("CQF", "cqf_success"), ("AoS", "aos_cqf_success")):
            same_errs, swap_errs = [], []
            for dist in ("beta", "poisson"):
                repro = g[dist][key]
                other = "poisson" if dist == "beta" else "beta"
                for i, x in enumerate(X6):
                    same_errs.append(abs(err_pct(repro[i], PAPER[group][dist][metric.lower()][i])))
                    swap_errs.append(abs(err_pct(repro[i], PAPER[group][other][metric.lower()][i])))
            print(f"  [{metric}] mean|err| same-label: {sum(same_errs)/len(same_errs):.1f}%  "
                  f"swapped-label: {sum(swap_errs)/len(swap_errs):.1f}%")

    (ROOT / "artifacts/legacy_5g/logs" / "p78_swap_verify.json").write_text(
        json.dumps({'results': {
            g: {d: {"cqf": results[g][d]["cqf_success"],
                    "aos": results[g][d]["aos_cqf_success"]}
                for d in ("beta", "poisson")} for g in ("cl_la", "es_cl")}},
            indent=1), encoding="utf-8")
    print("\nsaved artifacts/legacy_5g/logs/p78_swap_verify.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
