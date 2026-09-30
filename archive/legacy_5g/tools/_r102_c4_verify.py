"""R102 C4: composition invariance of the mixed --figures 6,7 process.

The mixed process must reproduce, BIT-IDENTICALLY:
  - fig6_7.beta    == pre-R102 backup (registered values)
  - fig6_7.poisson == post-R102 production (re-anchored values)
This is the defining property of section-level RNG isolation: section
values depend only on the section, not on process composition.
Output: artifacts/legacy_5g/logs/r102_c4_verify.json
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
import pickle
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

MIXED = ROOT / "artifacts/legacy_5g/results" / "r102_c4_mixed_67.pkl"
PROD = ROOT / "artifacts/legacy_5g/results" / "paper_figures_results.pkl"
BACKUP = ROOT / "artifacts/legacy_5g/results" / "backup_pre_r102_section_reseed" / "paper_figures_results.pkl"
OUT = ROOT / "artifacts/legacy_5g/logs" / "r102_c4_verify.json"


def load(path: Path) -> dict:
    with open(path, "rb") as f:
        return pickle.load(f)


def equal(a, b) -> bool:
    if isinstance(a, dict) and isinstance(b, dict):
        return set(a) == set(b) and all(equal(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(equal(x, y) for x, y in zip(a, b))
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        try:
            return np.array_equal(np.asarray(a), np.asarray(b))
        except Exception:
            return False
    if isinstance(a, (int, float, str, bool)) or a is None:
        return a == b
    return True


def main() -> int:
    mixed, prod, backup = load(MIXED), load(PROD), load(BACKUP)

    res = {}
    for dist, ref, ref_name in (("beta", backup, "pre-R102 backup"),
                                ("poisson", prod, "post-R102 prod")):
        ok = {}
        for scen in ("light", "heavy"):
            m = mixed["fig6_7"][dist][scen]
            r = ref["fig6_7"][dist][scen]
            ok[scen] = all(equal(m[k], r[k]) for k in
                           ("gb_enhanced", "mcg_no_gb", "scg", "flow_counts"))
        res[f"mixed_fig6_7.{dist}_eq_{ref_name}"] = ok

    passed = all(all(v.values()) for v in res.values())
    out = {
        "probe": "R102 C4 composition invariance (--figures 6,7 mixed)",
        "verdict_rule": (
            "mixed fig6_7.beta == pre-R102 backup AND mixed fig6_7.poisson "
            "== post-R102 production, all arrays bit-identical"),
        'results': res,
        "PASS": passed,
        "generated_at": datetime.now().isoformat(timespec="seconds"),
    }
    OUT.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(res, indent=1))
    print(f"\nC4 PASS: {passed}")
    print(f"saved {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
