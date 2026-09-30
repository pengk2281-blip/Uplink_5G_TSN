"""R207 (2026-09-14): deployable-algorithm cost profile + determinism.

Direction D (algorithm-artefact layer).  Substantiates the signalling /
complexity comparison table of the manuscript (Sec.VII-B) with MEASURED
numbers instead of prose, and verifies the three properties the "zero-
signalling deterministic" narrative rests on:

  * **statelessness / table size** -- what each family member must store,
  * **zero RNG** -- the table is bitwise identical across repeated runs
    (no randomisation is consumed), so the rounding of the phase assignment
    cannot differ between two gNBs holding the same census,
  * **runtime scaling** -- measured wall time vs N and K, against the
    registered claims O(N) (index-mod / balance_class) and O(P*K + N) (DBP).

Family members (all reused verbatim from the production constructors so the
measurement is of the deployed code, not a re-implementation):
  * index-mod      slot = device_idx mod K        (ABP/balance4; P1)
  * balance_class  class-internal rank mod K      (SRp-family; P2)
  * DBP            residual least-loaded greedy   (dual-balanced; P3)
and, as a clearly-labelled MICRO-benchmark of the bridge side, the f-EDF
ordering key (sort by effective deadline min(a + W, l)) at production F.

Output: artifacts/legacy_5g/logs/algo_cost_profile.json + .md.  Read-only, zero simulation.
"""
from __future__ import annotations

import sys as _repo_sys
from pathlib import Path as _RepoPath
_REPO_ROOT = _RepoPath(__file__).resolve().parents[3]
for _path in (_REPO_ROOT, _REPO_ROOT / "extensions/legacy_5g/tools", _REPO_ROOT / "archive/legacy_5g/tools"):
    if str(_path) not in _repo_sys.path:
        _repo_sys.path.insert(0, str(_path))
from extensions.legacy_5g.paths import tool_path

import argparse
import importlib.util
import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
PROD_UNIVERSE = (1, 2, 5)
REAL_PROBS = {1: 0.3, 2: 0.6, 5: 0.1}


def _load_tool(name: str, filename: str):
    path = tool_path(filename)
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


_ks = _load_tool("perturb_arrival_balance_ksweep_gate",
                 "perturb_arrival_balance_ksweep_gate.py")
_balance_class = _ks._balance_class_slots
_dual = _ks._dual


def _census(rng, n: int) -> np.ndarray:
    """Production-shaped census: real-heavy {1,2,5} mixture."""
    u = np.asarray(PROD_UNIVERSE, dtype=int)
    p = np.array([REAL_PROBS[int(x)] for x in u], dtype=float)
    p /= p.sum()
    return rng.choice(u, size=n, p=p)


# ---- the three constructors, exactly as deployed -------------------------

def build_index_mod(periods: np.ndarray, k: int) -> np.ndarray:
    """ABP / balance4: stateless index-mod.  O(N), no census needed."""
    return np.arange(periods.size, dtype=int) % k


def build_balance_class(periods: np.ndarray, k: int) -> np.ndarray:
    """SRp-family: class-internal rank mod K.  O(N) with a P-slot counter."""
    return _balance_class(periods, k)


def build_dbp(periods: np.ndarray, k: int) -> np.ndarray:
    """Dual-balanced: O(P*K + N) residual least-loaded greedy, no RNG."""
    return _dual(periods, k, universe=list(PROD_UNIVERSE), class_order="asc")


FAMILY = {
    "index_mod": build_index_mod,
    "balance_class": build_balance_class,
    "dbp": build_dbp,
}


def _time(fn, periods, k, reps: int = 5) -> float:
    best = float("inf")
    for _ in range(reps):
        t0 = time.perf_counter()
        fn(periods, k)
        best = min(best, time.perf_counter() - t0)
    return best


def arm_scale(smoke: bool) -> list:
    """Runtime vs N and K, plus bitwise determinism of every constructor."""
    rng = np.random.RandomState(207)
    ns = (1000, 10000) if smoke else (1000, 5000, 10000, 20000, 40000)
    ks = (4,) if smoke else (2, 4, 8, 16, 32)
    rows = []
    for n in ns:
        periods = _census(rng, n)
        for k in ks:
            rec = {"n": int(n), "k": int(k)}
            for name, fn in FAMILY.items():
                a = fn(periods, k)
                b = fn(periods, k)
                rec[name + "_t_ms"] = round(_time(fn, periods, k) * 1e3, 4)
                rec[name + "_deterministic"] = bool(np.array_equal(a, b))
                rec[name + "_table_ints"] = int(a.size)
            # class-census table (what DBP uniquely must consume)
            cnt = np.bincount(np.searchsorted(np.sort(PROD_UNIVERSE), periods))
            rec["census_cells"] = int(PROD_UNIVERSE.__len__() * k)
            rows.append(rec)
    return rows


def arm_scan(smoke: bool) -> list:
    """Linear-scaling check: time at fixed K against N."""
    rng = np.random.RandomState(2071)
    ks = (4,) if smoke else (8,)
    ns = (2000, 4000, 8000, 16000, 32000, 64000) if not smoke else (2000, 8000)
    rows = []
    for k in ks:
        for n in ns:
            periods = _census(rng, n)
            rec = {"n": int(n), "k": int(k)}
            for name, fn in FAMILY.items():
                rec[name + "_t_ms"] = round(_time(fn, periods, k, reps=7) * 1e3, 4)
            rows.append(rec)
    return rows


def arm_fedf(smoke: bool) -> dict:
    """MICRO-benchmark: f-EDF ordering key at production flow counts.

    f-EDF sorts the pending gateway queue by the effective deadline
    min(a + W, l) per subframe; this measures only that sort, i.e. the
    per-subframe ordering cost, NOT a gateway simulation.
    """
    rng = np.random.RandomState(2072)
    fss = (100, 1000) if smoke else (100, 1000, 5000, 20000)
    W = 2.0
    out = []
    for F in fss:
        a = rng.uniform(0, 5, F)
        l = rng.uniform(2, 10, F)
        key = np.minimum(a + W, l)
        best = float("inf")
        for _ in range(7):
            t0 = time.perf_counter()
            np.argsort(key, kind="stable")
            best = min(best, time.perf_counter() - t0)
        out.append({"flows": int(F), "sort_t_ms": round(best * 1e3, 4),
                    "f_log_f": round(F * np.log2(max(F, 2)), 1)})
    return {"window_w_slots": W, "rows": out,
            "note": "ordering-key sort micro-benchmark only (O(F log F)); "
                    "not a gateway simulation"}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    t0 = datetime.now()
    scale = arm_scale(args.smoke)
    scan = arm_scan(args.smoke)
    fedf = arm_fedf(args.smoke)

    all_det = all(r[name + "_deterministic"]
                  for r in scale for name in FAMILY)
    # linear-scaling fit on the scan arm (log-log slope against N)
    slopes = {}
    for name in FAMILY:
        xs = np.log(np.array([r["n"] for r in scan], dtype=float))
        ys = np.log(np.array([max(r[name + "_t_ms"], 1e-6) for r in scan]))
        slopes[name] = round(float(np.polyfit(xs, ys, 1)[0]), 3)

    out = {
        "protocol": {
            "probe": "R207 deployable-algorithm cost profile + determinism",
            "universe": list(PROD_UNIVERSE),
            "family": list(FAMILY),
            "metric": "best-of-N wall time (ms); bitwise determinism across runs",
            "generated_at": t0.isoformat(timespec="seconds"),
            "wall_s": round((datetime.now() - t0).total_seconds(), 2),
        },
        "verdicts": {
            "all_constructors_deterministic": bool(all_det),
            "loglog_slope_vs_n": slopes,
            "slope_note": ("expected ~1.0 for a single O(N) pass; DBP also "
                           "carries the O(P*K) greedy, negligible at K<=32"),
        },
        "arm_scale": scale,
        "arm_scan": scan,
        "arm_fedf_microbench": fedf,
    }
    (ROOT / "artifacts/legacy_5g/logs" / "algo_cost_profile.json").write_text(
        json.dumps(out, indent=1), encoding="utf-8")

    md = [
        "# R207 -- deployable-algorithm cost profile + determinism",
        "",
        "Simulation-free. All three constructors are the production functions "
        "(`_balance_class_slots`, `_dual_balanced_slots`) plus the stateless "
        "index-mod rule, so the measurement is of the deployed code.",
        "",
        "## Determinism (zero-RNG claim)",
        "",
        f"- every constructor bitwise identical across repeated runs: "
        f"**{all_det}**",
        "",
        "## Measured runtime (best-of-N, ms)",
        "",
        "| N | K | index-mod | balance_class | DBP |",
        "|---|---|---|---|---|",
    ]
    for r in scale:
        md.append(f"| {r['n']} | {r['k']} | {r['index_mod_t_ms']:.3f} | "
                  f"{r['balance_class_t_ms']:.3f} | {r['dbp_t_ms']:.3f} |")
    md += [
        "",
        "## Log-log slope of runtime vs N (K=8)",
        "",
        "| constructor | slope |",
        "|---|---|",
    ]
    for name, s in slopes.items():
        md.append(f"| {name} | {s} |")
    md += [
        "",
        "## f-EDF ordering-key micro-benchmark (O(F log F) per subframe)",
        "",
        "| flows F | sort ms | F log2 F |",
        "|---|---|---|",
    ]
    for r in fedf["rows"]:
        md.append(f"| {r['flows']} | {r['sort_t_ms']:.4f} | {r['f_log_f']} |")
    md += ["", f"Generated {datetime.now().isoformat(timespec='seconds')}."]
    (ROOT / "artifacts/legacy_5g/logs" / "algo_cost_profile.md").write_text(
        "\n".join(md) + "\n", encoding="utf-8")

    print("all deterministic:", all_det)
    print("loglog slopes vs N:", slopes)
    print(f"saved artifacts/legacy_5g/logs/algo_cost_profile.json + .md "
          f"({out['protocol']['wall_s']}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
