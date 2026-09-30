# -*- coding: utf-8 -*-
"""R148: promote R136 deterministic-retrain Fig.8 results to PRODUCTION (user gate 2026-09-01).

Actions:
  1. Backup production pkl -> artifacts/legacy_5g/results/backup_pre_r136_promote/
  2. Merge into production pkl: fig8 <- r136 fig8 pkl (R136 retrained models);
     fig5/fig6_7/fig9_10/fig11_12/config <- production unchanged
     (r136 pkl ran --figures 8 only: fig5 None, fig6_7 EMPTY, fig9_10 None,
      fig11_12 EMPTY — nothing else to carry)
  3. Copy fig8 PNG from figures_r136/ -> artifacts/legacy_5g/figures/
  4. Print verification summary.
"""

import sys as _repo_sys
from pathlib import Path as _RepoPath
_REPO_ROOT = _RepoPath(__file__).resolve().parents[3]
for _path in (_REPO_ROOT, _REPO_ROOT / "extensions/legacy_5g/tools", _REPO_ROOT / "archive/legacy_5g/tools"):
    if str(_path) not in _repo_sys.path:
        _repo_sys.path.insert(0, str(_path))
from extensions.legacy_5g.paths import tool_path
import pickle, shutil, sys
from datetime import datetime
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

PROD = ROOT / "artifacts/legacy_5g/results" / "paper_figures_results.pkl"
SRC = ROOT / "artifacts/legacy_5g/results" / "paper_figures_results_r136_fig8.pkl"
BACKUP_DIR = ROOT / "artifacts/legacy_5g/results" / "backup_pre_r136_promote"
FIG_SRC = ROOT / "figures_r136"
FIG_DST = ROOT / "artifacts/legacy_5g/figures"
PNGS = ("fig8_5g_tsn_comparison.png",)

def main():
    prod = pickle.loads(PROD.read_bytes())
    new = pickle.loads(SRC.read_bytes())
    assert new.get("fig8"), "r136 pkl missing fig8"
    assert not new.get("fig6_7"), "r136 fig6_7 unexpectedly non-empty"
    assert not new.get("fig11_12"), "r136 fig11_12 unexpectedly non-empty"
    assert new.get("fig5") is None, "r136 fig5 unexpectedly non-None"
    assert new.get("fig9_10") is None, "r136 fig9_10 unexpectedly non-None"

    BACKUP_DIR.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    shutil.copy2(PROD, BACKUP_DIR / f"paper_figures_results_{stamp}.pkl")

    old = {k: float(np.mean(v["proposed_cqf"])) for k, v in prod["fig8"].items()}
    prod["fig8"] = new["fig8"]
    prod["generated_at"] = datetime.now().isoformat(timespec="seconds")
    prod["config"]["r136_promotion"] = (
        "fig8 from paper_figures_results_r136_fig8.pkl (R136 deterministic "
        "retrained calibration models, user gate 2026-09-01); fig11_12/fig5/"
        "fig6_7/fig9_10 carried forward from pre-promotion production pkl")

    with open(PROD, "wb") as f:
        pickle.dump(prod, f)

    for png in PNGS:
        src, dst = FIG_SRC / png, FIG_DST / png
        assert src.exists(), f"missing {src}"
        shutil.copy2(src, dst)

    newv = {k: float(np.mean(v["proposed_cqf"])) for k, v in prod["fig8"].items()}
    print("promotion OK")
    print("backup:", BACKUP_DIR / f"paper_figures_results_{stamp}.pkl")
    for k in sorted(old):
        print(f"fig8 proposed_cqf {k}: {old[k]:.1f} -> {newv[k]:.1f} ({100*(newv[k]-old[k])/old[k]:+.2f}%)")
    print("pngs copied:", ", ".join(PNGS))

if __name__ == "__main__":
    main()
