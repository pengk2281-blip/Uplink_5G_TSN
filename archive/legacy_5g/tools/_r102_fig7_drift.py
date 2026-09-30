"""R102 fig7 probe: drift of fresh-seed poisson vs registered values."""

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

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))


def pol_poh(path: Path):
    with open(path, "rb") as f:
        pkg = pickle.load(f)
    out = {}
    for scen in ("light", "heavy"):
        d = pkg["fig6_7"]["poisson"][scen]
        gb = np.asarray(d["gb_enhanced"], dtype=float)
        mcg = np.asarray(d["mcg_no_gb"], dtype=float)
        fc = np.asarray(d["flow_counts"], dtype=float)
        pk = int(np.argmax(fc))
        w = slice(max(pk - 5, 0), min(pk + 6, len(fc)))
        out[scen] = {
            "peak": 100.0 * (gb[w].mean() - mcg[w].mean()) / mcg[w].mean(),
            "overall": 100.0 * (gb.mean() - mcg.mean()) / mcg.mean(),
        }
    return out


probe = pol_poh(ROOT / "artifacts/legacy_5g/results" / "r102_fig7_probe.pkl")
prod = pol_poh(ROOT / "artifacts/legacy_5g/results" / "backup_pre_r102_section_reseed"
               / "paper_figures_results.pkl")

print(f"PoL registered (prod): overall={prod['light']['overall']:.2f} "
      f"peak={prod['light']['peak']:.2f}")
print(f"PoL fresh-seed (probe): overall={probe['light']['overall']:.2f} "
      f"peak={probe['light']['peak']:.2f}  "
      f"d overall={probe['light']['overall'] - prod['light']['overall']:+.2f}pp")
print(f"PoH registered (prod): overall={prod['heavy']['overall']:.2f} "
      f"peak={prod['heavy']['peak']:.2f}")
print(f"PoH fresh-seed (probe): overall={probe['heavy']['overall']:.2f} "
      f"peak={probe['heavy']['peak']:.2f}  "
      f"d overall={probe['heavy']['overall'] - prod['heavy']['overall']:+.2f}pp")

pol_ok = 6.2 <= probe['light']['overall'] <= 11.2
poh_drift = abs(probe['heavy']['overall'] - prod['heavy']['overall'])
print(f"\nC2a PoL in [6.2, 11.2]: {pol_ok}")
print(f"C2b |PoH drift| <= 1.0pp: {poh_drift <= 1.0} ({poh_drift:.2f}pp)")
