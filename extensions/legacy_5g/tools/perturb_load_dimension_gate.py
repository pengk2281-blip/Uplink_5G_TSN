"""R180 load-dimension conserved e2e gate (TCCN G1/G2/G3 boundary evidence).

Template-B claim scope: the aligned collapse and its SRp repair hold only in
the heavy saturated uplink; light and intermediate loads must show no cliff
(standard Sec.4.3 scene matrix: light 10k + 25k middle point, e2e aos_cqf).

Grid: loads {light=10000, mid=25000} x distributions {beta, poisson} x
phi {0 (anchor), 0.25, 0.5, 0.75, 1.0} x cols {base_slot0, srp, random_base}
x seeds 42..46 x 300 sf; identical machinery to R172/R173/R177
(run_static_e2e_cell with num_devices override; budget_constant generator).

PREREGISTERED VERDICTS (paired per-seed diffs, t-95% CI, e2e aos_cqf):
  V1: aligned base vs phi=0 at phi=0.75 and 1.0 -- report CI; collapse is
      claimed only where the CI lower bound < 0 (heavy: yes at 0.75/1.0;
      expectation at light: no collapse at any phi).
  V2: SRp vs base at phi=0.75 -- report CI (mechanism repair where present).
  V3: random phase vs phi0 -- report CI (structure-blind spreading near or
      above the anchor; should hold at every load).
  V4: conservation -- per-seed audit mean_per_sf dev vs same-seed phi0 anchor
      within +-6% (info band); 5-seed mean within +-3% (expectation gate).

Evidence: artifacts/legacy_5g/logs/perturb_load_dimension_gate.json + artifacts/legacy_5g/logs/load_dimension_summary.json.
Read-only probe (only r172.run_static_e2e_cell is invoked).
"""
from __future__ import annotations

import sys as _repo_sys
from pathlib import Path as _RepoPath
_REPO_ROOT = _RepoPath(__file__).resolve().parents[3]
for _path in (_REPO_ROOT, _REPO_ROOT / "extensions/legacy_5g/tools", _REPO_ROOT / "archive/legacy_5g/tools"):
    if str(_path) not in _repo_sys.path:
        _repo_sys.path.insert(0, str(_path))
from extensions.legacy_5g.paths import tool_path
import argparse, importlib.util, io, json, os, sys, time
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(os.environ.get("TEMP", "/tmp")) / "mplcache_r180"))
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
import numpy as np

def _load_tool(name, filename):
    path = tool_path(filename)
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod

r172 = _load_tool("perturb_static_e2e_gate_probe", "perturb_static_e2e_gate.py")

SEEDS = (42, 43, 44, 45, 46)
PHI_GRID = (0.0, 0.25, 0.5, 0.75, 1.0)
COLUMNS = (("base_slot0", "slot0_r155", False),
           ("srp", "stagger", True),
           ("random_base", "random_per_device", False))
LOAD_SCEN = (("light", "beta", 10000), ("light", "poisson", 10000),
             ("mid", "beta", 25000), ("mid", "poisson", 25000))
_TCRIT = {4: 2.776}
MAIN = "aos_cqf"

def t_crit(n):
    return _TCRIT.get(n - 1, 1.96)

def _stats(vals):
    a = np.asarray(vals, dtype=float); n = int(a.size)
    mean = float(a.mean())
    if n > 1:
        sd = float(a.std(ddof=1)); sem = sd / np.sqrt(n)
    else:
        sd = sem = 0.0
    half = t_crit(n) * sem
    return {"n": n, "mean": mean, "std": sd, "ci95": half,
            "lo": mean - half, "hi": mean + half}

def _pair(a_vals, b_vals):
    a = np.asarray(a_vals, float); b = np.asarray(b_vals, float)
    d = a - b
    rel = np.where(b != 0.0, (a / b - 1.0) * 100.0, np.nan)
    rel = rel[np.isfinite(rel)]
    out = {"abs_diff": _stats(d.tolist())}
    if rel.size:
        out["rel_pct"] = _stats(rel.tolist())
    else:
        out["rel_pct"] = _stats([])
    return out

def run(sf, smoke):
    scenarios = LOAD_SCEN[:1] if smoke else LOAD_SCEN
    phis = (0.75,) if smoke else PHI_GRID
    seeds = (42,) if smoke else SEEDS
    cells = []
    t_all = time.time()
    for scenario, dist, nd in scenarios:
        for phi in phis:
            cols = (("base_slot0", "slot0_r155", False),) if abs(phi) < 1e-9 else COLUMNS
            for col, phase_mode, realloc in cols:
                for seed in seeds:
                    t0 = time.time()
                    cell = r172.run_static_e2e_cell(
                        scenario, dist, sf, phi, phase_mode, realloc,
                        seed=seed, num_devices=nd)
                    cell["col"] = col
                    cell["num_devices"] = int(nd)
                    cell["wall_s"] = round(time.time() - t0, 1)
                    cells.append(cell)
                    print(f"{scenario}_{dist} phi={phi:g} {col} seed={seed} "
                          f"e2e={cell['e2e_success'][MAIN]} gb={cell['gb_total_5g']} "
                          f"({cell['wall_s']}s)", flush=True)
    return {"cells": cells, "wall_total_s": round(time.time() - t_all, 1)}

def summarize(cells, sf, smoke):
    series = {}
    for c in cells:
        key = (c["scenario"], float(c["phi"]))
        series.setdefault(key, {}).setdefault(c["col"], []).append(c)
    out = {"summary": {}}
    for (scenario, phi), cols in series.items():
        if abs(phi) < 1e-9:
            base0 = cols.get("base_slot0", [])
            if not base0:
                continue
            out["summary"].setdefault(scenario, {})["phi0"] = {
                "e2e": _stats([c["e2e_success"][MAIN] for c in base0]),
                "gb": _stats([c["gb_total_5g"] for c in base0]),
                "audit_mean_per_sf": _stats([c["audit"]["mean_per_sf"] for c in base0])}
            continue
        col_series = {}
        for col in ("base_slot0", "srp", "random_base"):
            lst = cols.get(col, [])
            if lst:
                col_series[col] = {
                    "e2e": _stats([c["e2e_success"][MAIN] for c in lst]),
                    "gb": _stats([c["gb_total_5g"] for c in lst])}
        out["summary"].setdefault(scenario, {})[f"{phi:g}"] = col_series
    # paired verdicts vs the same-seed phi0 anchor
    verdicts = {}
    for (scenario, phi), cols in series.items():
        if abs(phi) < 1e-9:
            continue
        sc = scenario
        ph = f"{phi:g}"
        phi0_series = series.get((sc, 0.0), {}).get("base_slot0", [])
        if not phi0_series:
            continue  # smoke grids without the phi=0 anchor have no paired verdicts
        e2e0 = {c["seed"]: c["e2e_success"][MAIN] for c in phi0_series}
        by_seed = {}
        for col in ("base_slot0", "srp", "random_base"):
            by_seed[col] = {c["seed"]: c["e2e_success"][MAIN] for c in cols.get(col, [])}
        order = sorted(e2e0)
        if not all(k in by_seed["base_slot0"] for k in order):
            continue
        def pair_of(col):
            return _pair([by_seed[col][k] for k in order], [e2e0[k] for k in order])
        verdicts.setdefault(sc, {})[ph] = {
            "base_minus_phi0": pair_of("base_slot0"),
            "srp_minus_phi0": pair_of("srp"),
            "random_minus_phi0": pair_of("random_base"),
            "srp_minus_base": _pair([by_seed["srp"][k] for k in order],
                                    [by_seed["base_slot0"][k] for k in order])}
    return out, verdicts

def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--sf", type=int, default=300)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    sf = 40 if args.smoke else args.sf
    res = run(sf, args.smoke)
    summ, verdicts = summarize(res["cells"], sf, args.smoke)
    out = {"protocol": {"probe": "R180 load-dimension conserved e2e gate",
                        "sf": sf, "seeds": [42, 43, 44, 45, 46] if not args.smoke else [42],
                        "generator": "budget_constant (R170)",
                        "loads": {"light": 10000, "mid": 25000},
                        "metric": "gb_total_5g / e2e_success[aos_cqf]",
                        "tool": "extensions/legacy_5g/tools/perturb_load_dimension_gate.py",
                        "smoke": bool(args.smoke)},
           "cells": res["cells"],
           "summary": summ.get("summary", {}),
           "verdicts": verdicts,
           "wall_total_s": res["wall_total_s"]}
    outp = ROOT / ("artifacts/legacy_5g/logs/perturb_load_dimension_gate_smoke.json" if args.smoke
                   else "artifacts/legacy_5g/logs/perturb_load_dimension_gate.json")
    io.open(outp, "w", encoding="utf-8").write(json.dumps(out, indent=1, ensure_ascii=False))
    print("saved", outp, "cells", len(res["cells"]), "wall", res["wall_total_s"])
    for sc in sorted(verdicts):
        for ph in sorted(verdicts[sc], key=float):
            v = verdicts[sc][ph]
            print(f"--- {sc} phi={ph}")
            for k, d in v.items():
                a = d["abs_diff"]; r = d["rel_pct"]
                print(f"  {k}: diff {a['mean']:+.0f} +-{a['ci95']:.0f} "
                      f"(rel {r['mean']:+.1f}% +-{r['ci95']:.1f})")

if __name__ == "__main__":
    main()
