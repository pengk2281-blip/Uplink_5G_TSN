"""P99: 检查 fig6_7 与 fig8 的内部一致性 (曲线长度/均值/峰值/子帧数)."""
from __future__ import annotations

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

with open(ROOT / "artifacts/legacy_5g/results" / "paper_figures_results.pkl", "rb") as f:
    d = pickle.load(f)

print("config:", {k: v for k, v in d.get("config", {}).items()})

f67 = d["fig6_7"]
print("\nfig6_7 keys:", list(f67.keys())[:8])
for k, v in f67.items():
    if not isinstance(v, dict):
        continue
    for dist, vv in v.items():
        if not isinstance(vv, dict):
            continue
        for scheme, curve in vv.items():
            if not isinstance(curve, (list, np.ndarray)):
                continue
            c = np.asarray(curve, dtype=float)
            if c.size and np.issubdtype(c.dtype, np.number):
                print(f"{k}/{dist}/{scheme}: len={len(c)} mean={c.mean():.2f} "
                      f"max={c.max():.2f}")
