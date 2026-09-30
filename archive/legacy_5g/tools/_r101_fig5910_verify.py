"""P101 follow-up (2026-08-27): verify the fig5/9/10 rerun.

Checks:
  1. carry-forward: fig6_7 / fig8 / fig11_12 value diffs vs the pre-rerun
     backup (artifacts/legacy_5g/results/backup_pre_r101_fig5910/) must be zero (agent-object
     reference diffs in fig11_12 are expected and excluded).
  2. rerun determinism: fig5 / fig9_10 values vs the same backup must be
     BIT-IDENTICAL — fig910 has no _set_calibration_params call site (G5)
     and fig5 uses a seeded independent path, so seed 42 must reproduce
     the R70-registered values exactly.
Output: artifacts/legacy_5g/logs/r101_fig5910_verify.json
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

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

NEW = ROOT / "artifacts/legacy_5g/results" / "paper_figures_results.pkl"
OLD = ROOT / "artifacts/legacy_5g/results" / "backup_pre_r101_fig5910" / "paper_figures_results.pkl"
OUT = ROOT / "artifacts/legacy_5g/logs" / "r101_fig5910_verify.json"


def load(path: Path) -> dict:
    with open(path, "rb") as f:
        return pickle.load(f)


def diff_values(a, b, path="root", out=None):
    """Collect value-level diffs; skip uncomparable objects."""
    if out is None:
        out = []
    if type(a) is not type(b) and not (
        isinstance(a, (int, float)) and isinstance(b, (int, float))
    ):
        out.append(f"{path}: TYPE {type(a).__name__} vs {type(b).__name__}")
        return out
    if isinstance(a, dict):
        for k in sorted(set(a) | set(b), key=str):
            if k not in a:
                out.append(f"{path}.{k}: only in NEW")
            elif k not in b:
                out.append(f"{path}.{k}: only in OLD")
            else:
                diff_values(a[k], b[k], f"{path}.{k}", out)
    elif isinstance(a, (list, tuple)):
        if len(a) != len(b):
            out.append(f"{path}: LEN {len(a)} vs {len(b)}")
        else:
            for i, (x, y) in enumerate(zip(a, b)):
                diff_values(x, y, f"{path}[{i}]", out)
    elif isinstance(a, (int, float, str, bool)) or a is None:
        if a != b:
            out.append(f"{path}: {a!r} vs {b!r}")
    else:
        # non-value objects (e.g. agent instances): skip silently
        pass
    return out


def main() -> int:
    new, old = load(NEW), load(OLD)
    report = {}
    for key in sorted(new, key=str):
        if key not in old:
            report[key] = {"status": "only-in-new"}
            continue
        d = diff_values(new[key], old[key])
        report[key] = {
            "value_diffs": len(d),
            "first_diffs": d[:5],
        }
    carry_keys = [k for k in report
                  if any(t in str(k) for t in ("fig6_7", "fig8", "fig11_12"))]
    rerun_keys = [k for k in report
                  if any(t in str(k) for t in ("fig5", "fig9_10"))]
    carry_ok = all(report[k]["value_diffs"] == 0 for k in carry_keys)
    rerun_identical = all(report[k]["value_diffs"] == 0 for k in rerun_keys)
    out = {
        "probe": "R101 fig5/9/10 rerun verification",
        "carry_forward_zero_diff": carry_ok,
        "rerun_bit_identical_to_pre_rerun": rerun_identical,
        "per_section": report,
        "PASS": carry_ok and rerun_identical,
        "generated_at": datetime.now().isoformat(timespec="seconds"),
    }
    OUT.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps({k: report[k] for k in sorted(report)}, indent=1)[:2000])
    print(f"\ncarry_forward_zero_diff: {carry_ok}")
    print(f"rerun_bit_identical: {rerun_identical}")
    print(f"PASS: {out['PASS']}")
    print(f"saved {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
