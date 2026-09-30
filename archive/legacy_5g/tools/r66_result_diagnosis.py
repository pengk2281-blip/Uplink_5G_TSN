"""R66 result diagnosis: extract Fig.8/Fig.9 metrics from the fresh pkl
and compare against paper targets.

Paper targets (verified from docs/literature/original_paper.md):
  Fig.8: proposed (GB-enhanced MCG) vs MCG improvement in successfully
         transmitted flows "up to 24.02%, especially Poisson" (L2148-2151).
         SCG has LOW efficiency in both scenarios (L2127-2133).
  Fig.9a (cl_la): AoS-CQF ~= CQF (nearly the same flow numbers).
  Fig.9b (es_cl): AoS-CQF vs CQF improvement 82.22% (Beta) / 70.29%
         (Poisson) as injected flow number increases (L2178-2183).
"""

import sys as _repo_sys
from pathlib import Path as _RepoPath
_REPO_ROOT = _RepoPath(__file__).resolve().parents[3]
for _path in (_REPO_ROOT, _REPO_ROOT / "extensions/legacy_5g/tools", _REPO_ROOT / "archive/legacy_5g/tools"):
    if str(_path) not in _repo_sys.path:
        _repo_sys.path.insert(0, str(_path))
from extensions.legacy_5g.paths import tool_path
import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import numpy as np

pkg = pickle.load(open(ROOT / "artifacts/legacy_5g/results" / "paper_figures_results.pkl", "rb"))
print(f"config_track={pkg['config'].get('config_track')}  "
      f"generated_at={pkg.get('generated_at')}")

# ---------------- Fig.8 ----------------
print("\n" + "=" * 72)
print("Fig.8: successfully transmitted flows (mean over 10 runs)")
print("=" * 72)
order = ["scg_cqf", "scg_aos_cqf", "mcg_cqf", "mcg_aos_cqf",
         "proposed_cqf", "proposed_aos_cqf"]
for key in ("light_beta", "light_poisson", "heavy_beta", "heavy_poisson"):
    data = pkg["fig8"][key]
    means = {s: float(np.mean(data[s])) for s in order}
    print(f"\n[{key}]")
    for s in order:
        print(f"  {s:<18} {means[s]:10.1f}")
    imp_cqf = (means["proposed_cqf"] - means["mcg_cqf"]) / means["mcg_cqf"] * 100
    imp_aos = (means["proposed_aos_cqf"] - means["mcg_aos_cqf"]) / means["mcg_aos_cqf"] * 100
    imp_vs_scg = (means["proposed_cqf"] - means["scg_cqf"]) / means["scg_cqf"] * 100
    print(f"  proposed vs MCG (CQF):    {imp_cqf:+.2f}%")
    print(f"  proposed vs MCG (AoS):    {imp_aos:+.2f}%")
    print(f"  proposed vs SCG (CQF):    {imp_vs_scg:+.2f}%")
print("\npaper: 'up to 24.02%, especially Poisson'; SCG lowest in all 4")

# ---------------- Fig.9 ----------------
print("\n" + "=" * 72)
print("Fig.9: AoS-CQF vs CQF success-count improvement by injection count")
print("=" * 72)
for group, label in (("cl_la", "Fig.9a closed-loop+level-alarm"),
                     ("es_cl", "Fig.9b emergency-stop+closed-loop")):
    g = pkg["fig9_10"][group]
    counts = g["injection_counts"]
    for dist in ("beta", "poisson"):
        d = g[dist]
        aos = np.asarray(d["aos_cqf_success"], dtype=float)
        cqf = np.asarray(d["cqf_success"], dtype=float)
        with np.errstate(divide="ignore", invalid="ignore"):
            imp = (aos - cqf) / cqf * 100
        print(f"\n[{label} / {dist}]")
        print(f"  {'injected':>9} {'cqf':>9} {'aos_cqf':>9} {'imp%':>8}")
        for i, n in enumerate(counts):
            print(f"  {n:>9} {cqf[i]:>9.1f} {aos[i]:>9.1f} {imp[i]:>+8.2f}")
        print(f"  improvement @60k = {imp[-1]:+.2f}% | max over curve = {np.nanmax(imp):+.2f}%")
print("\npaper Fig.9b target: Beta 82.22% / Poisson 70.29% (as injection increases)")
print("paper Fig.9a: AoS-CQF ~= CQF (improvement near 0)")

# ---------------- Fig.10 quick look ----------------
print("\n" + "=" * 72)
print("Fig.10: latency & psfp_metered utilization @60k injection")
print("=" * 72)
for group in ("cl_la", "es_cl"):
    g = pkg["fig9_10"][group]
    for dist in ("beta", "poisson"):
        d = g[dist]
        lat_aos = d["aos_cqf_latency"][-1]
        lat_cqf = d["cqf_latency"][-1]
        # R68b (2026-08-15): 生产口径已切为 queue_occupied; psfp_metered
        # 仅存于 R68b 前的历史 pkl. 此处按可用口径输出, 缺键时跳过避免误导。
        util_aos_modes = d.get("aos_cqf_utilization_modes") or {}
        util_cqf_modes = d.get("cqf_utilization_modes") or {}
        util_key = "queue_occupied" if "queue_occupied" in util_cqf_modes else (
            "psfp_metered" if "psfp_metered" in util_cqf_modes else None)
        if util_key is not None:
            util_aos = util_aos_modes.get(util_key, [None])[-1]
            util_cqf = util_cqf_modes.get(util_key, [None])[-1]
            print(f"[{group}/{dist}] latency cqf={lat_cqf:.3f} aos={lat_aos:.3f} | "
                  f"util({util_key}) cqf={util_cqf:.2f}% aos={util_aos:.2f}%")
        else:
            print(f"[{group}/{dist}] latency cqf={lat_cqf:.3f} aos={lat_aos:.3f} | "
                  f"util: 无可用口径键")
