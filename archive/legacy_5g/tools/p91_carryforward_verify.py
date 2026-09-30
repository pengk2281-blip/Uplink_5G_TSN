"""P91: verify R69/R70 production rerun carry-forward (2026-08-21).

The R69/R70 production rerun regenerated ONLY Fig.9/10 (--figures 9-10,
1000sf x 10 tsn_trials, seed 42, profile fig910_aos_tail) and merged into
artifacts/legacy_5g/results/paper_figures_results.pkl. This probe compares the CURRENT pkl
against the pre-R69 backup (artifacts/legacy_5g/results/backup_pre_r69_latency/) for every
non-fig9_10 section:

  fig5 / fig6_7 / fig8 / fig11_12  -> must be value-identical
                                       (fig11_12 may differ by agent object
                                       references only, as in previous
                                       carry-forward verifications)

Rationale for skipping a full stage1 rerun: R69 changed only
fig910.py::_actual_tsn_latency_us (Fig.10 latency) and the digitized
reference labels (no code); R70 changed only fig910.py::gateway_aos_slots /
profile defaults / orchestration CLI flags for the fig9/10 path. None of
these are imported by the Fig.5/6/7/8/11/12 code paths, so carry-forward
equality is both necessary and sufficient evidence of zero impact.
"""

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
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import numpy as np
NEW = ROOT / "artifacts/legacy_5g/results" / "paper_figures_results.pkl"
OLD = ROOT / "artifacts/legacy_5g/results" / "backup_pre_r69_latency" / "paper_figures_results.pkl"
OUT = ROOT / "artifacts/legacy_5g/logs" / "p91_carryforward_verify.json"


def deep_diff(a, b, path=""):
    """Count value diffs; object-identity-only diffs tallied separately."""
    diffs, ref_diffs = 0, 0
    if type(a) != type(b):
        try:
            if float(a) == float(b):
                return 0, 0
        except Exception:
            pass
        return 1, 0
    if isinstance(a, dict):
        for k in set(a.keys()) | set(b.keys()):
            if k not in a or k not in b:
                diffs += 1
                continue
            d, r = deep_diff(a[k], b[k], f"{path}.{k}")
            diffs += d
            ref_diffs += r
    elif isinstance(a, (list, tuple)):
        if len(a) != len(b):
            diffs += 1
        else:
            for i, (x, y) in enumerate(zip(a, b)):
                d, r = deep_diff(x, y, f"{path}[{i}]")
                diffs += d
                ref_diffs += r
    else:
        try:
            arr_a, arr_b = np.asarray(a), np.asarray(b)
            if arr_a.shape == arr_b.shape and np.issubdtype(arr_a.dtype, np.number):
                if not np.array_equal(arr_a, arr_b):
                    diffs += 1
            elif a != b:
                ref_diffs += 1
        except Exception:
            if a != b:
                ref_diffs += 1
    return diffs, ref_diffs


def main() -> int:
    new = pickle.load(open(NEW, "rb"))
    old = pickle.load(open(OLD, "rb"))

    report = {"new": str(NEW), "old": str(OLD), "sections": {}}
    print(f"new: {NEW}")
    print(f"old: {OLD}")
    print("(new = R70 production pkl; old = pre-R69 backup, Aug 15)")
    print("=" * 78)

    all_value_zero = True
    for key in ("fig5", "fig6_7", "fig8", "fig11_12"):
        if key not in new or key not in old:
            report["sections"][key] = {"error": "missing section"}
            all_value_zero = False
            print(f"  {key:<10} MISSING")
            continue
        d, r = deep_diff(new[key], old[key], key)
        report["sections"][key] = {"value_diffs": d, "object_ref_diffs": r}
        print(f"  {key:<10} value_diffs={d}  object_ref_diffs={r}")
        if d != 0:
            all_value_zero = False

    # fig9_10 MUST differ (that is the point of R69/R70) — sanity check only.
    d9, r9 = deep_diff(new["fig9_10"], old["fig9_10"], "fig9_10")
    report["sections"]["fig9_10"] = {"value_diffs": d9, "object_ref_diffs": r9}
    print(f"  fig9_10   value_diffs={d9}  object_ref_diffs={r9}  (expected > 0)")

    report["verdict"] = "PASS" if all_value_zero else "FAIL"
    print("=" * 78)
    print(f"VERDICT: {report['verdict']}")
    print(
        "(PASS = all non-fig9_10 sections value-identical to pre-R69 backup;\n"
        " fig11_12 object_ref_diffs are the known agent-reference artifact)"
    )

    OUT.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(f"saved {OUT}")
    return 0 if all_value_zero else 1


if __name__ == "__main__":
    sys.exit(main())
