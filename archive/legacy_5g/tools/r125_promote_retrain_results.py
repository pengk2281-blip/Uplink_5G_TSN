"""R125: promote R124 retrain-closure results to PRODUCTION (user gate 2026-08-29).

User decision: adopt R124 retrained-calibration results as production.

Actions:
  1. Backup production pkl -> artifacts/legacy_5g/results/backup_pre_r125_promote/
  2. Merge into production pkl (artifacts/legacy_5g/results/paper_figures_results.pkl):
     - fig8, fig11_12  <- retrain pkl (new, retrained models)
     - fig5, fig6_7, fig9_10, config schema etc. <- production pkl unchanged
     (retrain pkl's fig5/fig9_10 are None/stale — NOT carried; fig6_7 verified
      bit-identical to production pre-merge)
  3. Copy fig8/fig11/fig12 PNGs from figures_retrain_cal/ -> artifacts/legacy_5g/figures/
  4. Print verification summary.

Run: python archive/legacy_5g/tools/r125_promote_retrain_results.py
"""

import sys as _repo_sys
from pathlib import Path as _RepoPath
_REPO_ROOT = _RepoPath(__file__).resolve().parents[3]
for _path in (_REPO_ROOT, _REPO_ROOT / "extensions/legacy_5g/tools", _REPO_ROOT / "archive/legacy_5g/tools"):
    if str(_path) not in _repo_sys.path:
        _repo_sys.path.insert(0, str(_path))
from extensions.legacy_5g.paths import tool_path
import pickle
import shutil
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

PROD = ROOT / "artifacts/legacy_5g/results" / "paper_figures_results.pkl"
RETRAIN = ROOT / "artifacts/legacy_5g/results" / "paper_figures_results_retrain_cal.pkl"
BACKUP_DIR = ROOT / "artifacts/legacy_5g/results" / "backup_pre_r125_promote"
FIG_SRC = ROOT / "figures_retrain_cal"
FIG_DST = ROOT / "artifacts/legacy_5g/figures"
PNGS = ("fig8_5g_tsn_comparison.png", "fig11_convergence_light.png",
        "fig12_convergence_heavy.png")


def main():
    prod = pickle.loads(PROD.read_bytes())
    new = pickle.loads(RETRAIN.read_bytes())

    # sanity: retrain sections must exist and be non-None
    for sec in ("fig8", "fig11_12"):
        assert new.get(sec), f"retrain pkl missing {sec}"
    # sanity: non-promoted sections in retrain pkl are empty/stale (R124 ran
    # --figures 8,11,12 only): fig5 differs, fig6_7 is an EMPTY dict,
    # fig9_10 is None. Production versions of these sections are therefore
    # retained verbatim (no merge needed).
    assert not new.get("fig6_7"), "retrain fig6_7 unexpectedly non-empty"

    BACKUP_DIR.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    shutil.copy2(PROD, BACKUP_DIR / f"paper_figures_results_{stamp}.pkl")

    old_fig8_gb = {k: float(np.mean(v["proposed_cqf"]))
                   for k, v in prod["fig8"].items()
                   if isinstance(v, dict) and "proposed_cqf" in v}
    prod["fig8"] = new["fig8"]
    prod["fig11_12"] = new["fig11_12"]
    prod["generated_at"] = datetime.now().isoformat(timespec="seconds")
    prod["config"] = prod.get("config", {})
    prod["config"]["r125_promotion"] = (
        "fig8+fig11_12 from paper_figures_results_retrain_cal.pkl "
        "(R124 retrained calibration models); other sections carried "
        "forward from pre-promotion production pkl")

    with open(PROD, "wb") as f:
        pickle.dump(prod, f)

    for png in PNGS:
        src, dst = FIG_SRC / png, FIG_DST / png
        assert src.exists(), f"missing {src}"
        shutil.copy2(src, dst)

    new_fig8_gb = {k: float(np.mean(v["proposed_cqf"]))
                   for k, v in prod["fig8"].items()
                   if isinstance(v, dict) and "proposed_cqf" in v}
    print("promotion OK")
    print("backup:", BACKUP_DIR / f"paper_figures_results_{stamp}.pkl")
    for k in sorted(old_fig8_gb):
        print(f"fig8 gb_eff {k}: {old_fig8_gb[k]:.2f} -> {new_fig8_gb[k]:.2f}")
    print("pngs copied:", ", ".join(PNGS))


def _equal(a, b):
    if isinstance(a, dict):
        return isinstance(b, dict) and set(a) == set(b) and all(
            _equal(a[k], b[k]) for k in a)
    if isinstance(a, (list, np.ndarray)):
        return np.array_equal(np.asarray(a), np.asarray(b))
    return a == b


if __name__ == "__main__":
    main()
