"""R67c SCG V1 adoption: production-rerun verification.

Compares artifacts/legacy_5g/results/paper_figures_results.pkl (post-adoption, fig6_7+fig8
rerun) against artifacts/legacy_5g/results/backup_pre_r67c_scg_v1/paper_figures_results.pkl:

1. fig6_7 vs-MCG main targets: new vs old (isolation => statistically
   preserved, NOT bit-identical because isolation changed the RNG stream
   relative to the pre-adoption production run).
2. fig6_7 vs-SCG: new vs old vs V1 diagnostic expectations.
3. fig8: scheme means, proposed-vs-MCG interval, AoS==CQF identity,
   SCG baseline strengthening, SCG lowest in all 4 scenarios.
4. carry-forward: fig5 / fig9_10 / fig11_12 unchanged (fig11_12 may
   differ only by agent object references).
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

NEW = ROOT / "artifacts/legacy_5g/results" / "paper_figures_results.pkl"
OLD = ROOT / "artifacts/legacy_5g/results" / "backup_pre_r67c_scg_v1" / "paper_figures_results.pkl"

# V1 diagnostic expectations (archive/legacy_5g/tools/scg_v1_decode_parity.py, 1000sf x 1 run)
V1_EXPECT_VS_SCG = {
    "beta_light": 23.71,
    "poisson_light": 33.18,
    "poisson_heavy": 91.65,
    "beta_heavy": 109.74,
}
PAPER_VS_SCG = {
    "beta_light": 18.29,
    "poisson_light": 12.97,
    "poisson_heavy": 88.06,
    "beta_heavy": 600.0,  # rough graph reading
}

new = pickle.load(open(NEW, "rb"))
old = pickle.load(open(OLD, "rb"))

print(f"new generated_at={new['generated_at']}  old generated_at={old['generated_at']}")

CASES = [("beta", "light"), ("beta", "heavy"), ("poisson", "light"), ("poisson", "heavy")]

# ---------------------------------------------------------------- fig6_7
print("\n" + "=" * 78)
print("1) fig6_7: vs-MCG main target preservation (new vs old, totals criterion)")
print("=" * 78)
rows = []
for dist, scen in CASES:
    for tag, pkg in (("new", new), ("old", old)):
        raw = pkg["fig6_7"][dist][scen]["raw"]
        gb, mcg, scg = raw["gb_total"], raw["mcg_total"], raw["scg_total"]
        rows.append((f"{dist}_{scen}", tag, gb, mcg, scg,
                     (gb / mcg - 1) * 100, (gb / scg - 1) * 100))
for case in [f"{d}_{s}" for d, s in CASES]:
    n = [r for r in rows if r[0] == case and r[1] == "new"][0]
    o = [r for r in rows if r[0] == case and r[1] == "old"][0]
    print(f"\n[{case}]")
    print(f"  totals(new)  gb={n[2]:.1f} mcg={n[3]:.1f} scg={n[4]:.1f}")
    print(f"  totals(old)  gb={o[2]:.1f} mcg={o[3]:.1f} scg={o[4]:.1f}")
    print(f"  vs-MCG(new)={n[5]:+.2f}%  vs-MCG(old)={o[5]:+.2f}%  d={n[5]-o[5]:+.2f}pp")
    print(f"  vs-SCG(new)={n[6]:+.2f}%  vs-SCG(old)={o[6]:+.2f}%  "
          f"V1-expect={V1_EXPECT_VS_SCG[case]:+.2f}%  paper={PAPER_VS_SCG[case]:+.2f}%")

# per-run scg totals for heavy cases (variance check)
print("\nper-run SCG totals (variance check):")
for dist, scen in CASES:
    for tag, pkg in (("new", new), ("old", old)):
        raw = pkg["fig6_7"][dist][scen]["raw"]
        per_run = raw.get("scg")
        if per_run is None or not isinstance(per_run, list):
            continue
        if isinstance(per_run[0], (list, tuple, np.ndarray)):
            tots = [float(np.sum(r)) for r in per_run]
            print(f"  {dist}_{scen} {tag}: mean={np.mean(tots):.1f} "
                  f"std={np.std(tots, ddof=1):.1f} min={np.min(tots):.1f} "
                  f"max={np.max(tots):.1f}")

# ---------------------------------------------------------------- fig8
print("\n" + "=" * 78)
print("2) fig8: six-scheme means, proposed vs MCG, AoS==CQF, SCG baseline")
print("=" * 78)
SCHEMES = ["scg_cqf", "scg_aos_cqf", "mcg_cqf", "mcg_aos_cqf",
           "proposed_cqf", "proposed_aos_cqf"]
for case in ("light_beta", "light_poisson", "heavy_beta", "heavy_poisson"):
    nd, od = new["fig8"][case], old["fig8"][case]
    nm = {s: float(np.mean(nd[s])) for s in SCHEMES}
    om = {s: float(np.mean(od[s])) for s in SCHEMES}
    imp_new = (nm["proposed_cqf"] - nm["mcg_cqf"]) / nm["mcg_cqf"] * 100
    imp_old = (om["proposed_cqf"] - om["mcg_cqf"]) / om["mcg_cqf"] * 100
    aos_eq = all(
        np.array_equal(np.asarray(nd[f"{p}_aos_cqf"]), np.asarray(nd[f"{p}_cqf"]))
        for p in ("scg", "mcg", "proposed")
    )
    scg_lowest = max(nm["scg_cqf"], nm["scg_aos_cqf"]) <= min(
        nm["mcg_cqf"], nm["mcg_aos_cqf"], nm["proposed_cqf"], nm["proposed_aos_cqf"])
    print(f"\n[{case}]")
    for s in SCHEMES:
        print(f"  {s:<18} new={nm[s]:8.1f}  old={om[s]:8.1f}  d={nm[s]-om[s]:+8.1f}")
    print(f"  proposed vs MCG: new={imp_new:+.2f}%  old={imp_old:+.2f}%  "
          f"(paper 'up to 24.02%')")
    print(f"  AoS-CQF==CQF elementwise: {aos_eq}   SCG lowest of 6: {scg_lowest}")

# ---------------------------------------------------------------- carry-forward
print("\n" + "=" * 78)
print("3) carry-forward: fig5 / fig9_10 / fig11_12 new vs backup")
print("=" * 78)


def deep_diff(a, b, path=""):
    """Count value diffs; object-identity-only diffs tallied separately."""
    diffs, ref_diffs = 0, 0
    if type(a) != type(b):
        # numeric vs numeric-like (np scalars) tolerated
        try:
            if float(a) == float(b):
                return 0, 0
        except Exception:
            pass
        return 1, 0
    if isinstance(a, dict):
        keys = set(a.keys()) | set(b.keys())
        for k in keys:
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


for key in ("fig5", "fig9_10", "fig11_12"):
    d, r = deep_diff(new[key], old[key], key)
    print(f"  {key:<10} value_diffs={d}  object_ref_diffs={r}")

print("\nschema_version new/old:", new.get("schema_version"), old.get("schema_version"))
print("config new:", {k: new["config"].get(k) for k in
                    ("num_subframes", "eval_runs", "seed", "config_track")})
