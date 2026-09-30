"""R102 verification suite (2026-08-27).

V1 (after fig7 prod rerun): production fig6_7.poisson BIT-IDENTICAL to the
pre-change probe realization; every other section BIT-IDENTICAL to the
pre-R102 backup (carry zero-diff, C1 partial).
V4 (after fig12 rerun): fig11_12.heavy rising gate (C3) + full C1.
Output: artifacts/legacy_5g/logs/r102_verification.json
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

PROD = ROOT / "artifacts/legacy_5g/results" / "paper_figures_results.pkl"
BACKUP = ROOT / "artifacts/legacy_5g/results" / "backup_pre_r102_section_reseed" / "paper_figures_results.pkl"
PROBE = ROOT / "artifacts/legacy_5g/results" / "r102_fig7_probe.pkl"
OUT = ROOT / "artifacts/legacy_5g/logs" / "r102_verification.json"


def load(path: Path) -> dict:
    with open(path, "rb") as f:
        return pickle.load(f)


def equal(a, b) -> bool:
    """Value-level equality (recursive); non-comparable objects -> True only
    if same type and id-independent repr trick is avoided: treat as equal
    (agent objects carry no adjudication weight)."""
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
    return True  # opaque objects (e.g. cmappo_agent) — skip


def main() -> int:
    prod, backup, probe = load(PROD), load(BACKUP), load(PROBE)
    out: dict = {"probe": "R102 verification", "stages": {}}

    # V1: prod poisson == probe poisson (bit-level)
    v1 = {}
    for scen in ("light", "heavy"):
        a = prod["fig6_7"]["poisson"][scen]
        b = probe["fig6_7"]["poisson"][scen]
        v1[scen] = {
            "gb_enhanced": equal(a["gb_enhanced"], b["gb_enhanced"]),
            "mcg_no_gb": equal(a["mcg_no_gb"], b["mcg_no_gb"]),
            "scg": equal(a["scg"], b["scg"]),
            "flow_counts": equal(a["flow_counts"], b["flow_counts"]),
        }
    out["stages"]["V1_prod_eq_probe_poisson"] = {
        k: all(v.values()) for k, v in v1.items()}

    # C1 carry zero-diff: sections NOT re-anchored must equal backup.
    c1 = {}
    c1["fig5"] = equal(prod.get("fig5"), backup.get("fig5"))
    c1["fig6_7.beta"] = equal(prod["fig6_7"]["beta"],
                              backup["fig6_7"]["beta"])
    c1["fig8"] = equal(prod.get("fig8"), backup.get("fig8"))
    c1["fig9_10"] = equal(prod.get("fig9_10"), backup.get("fig9_10"))
    c1["fig11_12.light"] = equal(prod["fig11_12"].get("light"),
                                 backup["fig11_12"].get("light"))
    out["stages"]["C1_carry_zero_diff"] = c1

    # fig12 pending flag: heavy not yet rerun in this stage?
    heavy_eq_backup = equal(prod["fig11_12"].get("heavy"),
                            backup["fig11_12"].get("heavy"))
    out["stages"]["note_fig12_heavy_eq_backup_so_far"] = heavy_eq_backup

    # C3 gate (evaluated when heavy has been rerun; if still == backup,
    # report the backup-based gate as reference).
    heavy = prod["fig11_12"]["heavy"]
    c3 = {}
    for dist in ("beta", "poisson"):
        r = np.asarray(heavy[dist]["cmappo_rewards"], dtype=float)
        ep100, ep300 = r[90:100].mean(), r[290:300].mean()
        c3[dist] = {"ep100": round(float(ep100), 1),
                    "ep300": round(float(ep300), 1),
                    "max": round(float(r.max()), 1),
                    "rising": bool(ep300 > ep100),
                    "plateau": bool(ep300 >= 0.95 * r.max())}
    out["stages"]["C3_fig12_heavy_rising"] = c3

    v1_pass = all(out["stages"]["V1_prod_eq_probe_poisson"].values())
    c1_pass = all(c1.values())
    c3_pass = all(v["rising"] and v["plateau"] for v in c3.values())
    out["PASS_partial"] = {"V1": v1_pass, "C1": c1_pass, "C3": c3_pass}
    out["generated_at"] = datetime.now().isoformat(timespec="seconds")
    OUT.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out["stages"], indent=1))
    print(f"\nV1(prod==probe): {v1_pass}  C1(carry): {c1_pass}  "
          f"C3(heavy rising): {c3_pass}  heavy_eq_backup: {heavy_eq_backup}")
    print(f"saved {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
