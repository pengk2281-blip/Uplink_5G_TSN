"""P101c: report B1' (fixed harness, new state) Fig.8 canonical values."""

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

SCHEMES = ["scg_cqf", "scg_aos_cqf", "mcg_cqf", "mcg_aos_cqf",
           "proposed_cqf", "proposed_aos_cqf"]

with open(ROOT / "artifacts/legacy_5g/results" / "paper_figures_results.pkl", "rb") as f:
    fig8 = pickle.load(f)["fig8"]

out = {}
for scen in ["light_beta", "light_poisson", "heavy_beta", "heavy_poisson"]:
    s = fig8[scen]
    means = {k: float(sum(s[k]) / len(s[k])) for k in SCHEMES}
    mcg, prop = means["mcg_aos_cqf"], means["proposed_aos_cqf"]
    gb = 100.0 * (prop - mcg) / mcg
    out[scen] = {"gb_eff": round(gb, 4), "mcg": round(mcg, 1),
                 "prop": round(prop, 1)}
    print(f"{scen:14s} gb_eff={gb:+7.2f}%  (mcg={mcg:.0f}, prop={prop:.0f})")

print()
print("G2 check (bands: light_beta [7.3,13.3], light_poisson [3.3,9.3]):")
print("  light_beta   :", 7.3 <= out["light_beta"]["gb_eff"] <= 13.3,
      "->", out["light_beta"]["gb_eff"])
print("  light_poisson:", 3.3 <= out["light_poisson"]["gb_eff"] <= 9.3,
      "->", out["light_poisson"]["gb_eff"])
