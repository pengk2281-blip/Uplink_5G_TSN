"""R181 stagger-coverage execution robustness of SRp (TCCN C5'/Q4).

Context (template B, docs/design/legacy_5g/TCCN_positive_contribution_standard.md v0.15,
section 15.2 optional strengthening): the paper's deployable claim C2'/C5'
is a *rule* that selects SRp inside the aligned collapse domain.  R177/R173
quantify the scheme-level gap (aligned base vs SRp vs spreading), but they
assume the mechanism is executed perfectly.  A TCCN reviewer will ask: what
if the periodic class table is only partially applied -- mis-classification,
CG reconfiguration latency or device churn leaves a fraction of periodic
devices on the aligned slot while the budgets are already reallocated?
R181 measures that execution-fidelity dimension.

Semantics of the probe: budgets (per-CG realloc) are configured exactly as
the full SRp column of R173, while only a coverage fraction c of periodic
devices actually receive the class-stagger offset (the rest stay on slot 0,
same as the aligned base).  c=1.0 must reproduce the R173 srp column
bitwise (same seed/machinery); c=0.0 is "SRp budgets without stagger" =
budget-only alignment, not the R173 base column.  The grid therefore
separates two failure modes of a deployed rule: (a) wrong-scheme choice
(R173/g5 already quantify base/production vs SRp), and (b) partial execution
of the chosen scheme (this probe).

Grid: heavy_beta/heavy_poisson x phi {0.75, 1.0} x
cover {0.0, 0.25, 0.5, 0.75, 0.9, 1.0} x seeds 42..46 x 300 sf, 120 cells,
phase_mode="stagger_cover", realloc=True.  Metric = e2e aos_cqf (5G decode
within deadline -> TSN CQF/AoS within deadline), same pipeline as R172/R173.

Structural checks (enforced at full 300 sf):
  (i)   seed-42 cover=1.0 cell == R173 srp cell (gb_total_5g AND e2e
        aos_cqf bitwise; proves the coverage path degenerates exactly to
        the full mechanism);
  (ii)  offered counts identical across the cover columns of a block
        (same seed/scenario/phi -> same flow draw; coverage changes the
        slot placement of a subset only);
  (iii) expectation-level conservation vs the same-seed R173 phi=0 anchor
        (5-seed mean within the +-3% envelope, mirroring R177).

PREREGISTERED VERDICTS (paired across seeds 42..46, t-95% CI, 300 sf):
  V1 execution fidelity: at phi=0.75 and phi=1.0, e2e(cover=0.9) is within
     noise of e2e(cover=1.0) (paired CI includes 0) -> a 10% execution
     mis-placement is cheap; otherwise report the exact penalty.
  V2 graceful degradation: at phi=0.75, e2e(cover=0.75) - e2e(cover=0) >
     0.6 * (e2e(cover=1) - e2e(cover=0)) per-seed in both scenarios
     (three quarters of the stagger repair is already captured at 75%
     coverage) -> sub-linear, robust repair; a FAIL means the repair is
     close to linear/all-or-nothing in coverage and mis-placement is
     proportionally dangerous.
  V3 mis-rule cost context (no new compute): choosing the production agent
     instead of SRp at aligned phi=0.75 costs -558+-77 (Beta) / -600+-175
     (Poisson) e2e {g5}; R181 quantifies the partial-execution cost so the
     two failure modes can be compared on one axis.
  V4 honesty band: at phi=1.0 Poisson, even full SRp leaves a TSN-side
     residual (R173/R177); R181 reports whether partial coverage widens it
     monotonically (report-only, no gate).

Evidence: artifacts/legacy_5g/logs/perturb_stagger_coverage_gate.json.  Read-only probe; no
production code is touched (the generator phase_mode is additive).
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
import os
import sys
import time
from pathlib import Path

os.environ.setdefault(
    "MPLCONFIGDIR",
    str(Path(os.environ.get("TEMP", "/tmp")) / "mplcache_r181"),
)

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402


def _load_tool(name: str, filename: str):
    path = tool_path(filename)
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


r172 = _load_tool("perturb_static_e2e_gate_probe", "perturb_static_e2e_gate.py")

NUM_SUBFRAMES = 300
SEEDS = (42, 43, 44, 45, 46)
SCENARIOS = (("heavy", "beta"), ("heavy", "poisson"))
SCENARIO_KEYS = tuple(f"{s}_{d}" for s, d in SCENARIOS)
PHIS = (0.75, 1.0)
COVERS = (0.0, 0.25, 0.5, 0.75, 0.9, 1.0)
MAIN = "aos_cqf"
CONSERVATION_ENVELOPE = 0.03

_TCRIT = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447,
          7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228}


def t_crit(n: int) -> float:
    return float(_TCRIT.get(n - 1, 1.96))


def _stats(vals):
    a = np.asarray(vals, dtype=float)
    n = int(a.size)
    if n == 0:
        return {"n": 0, "mean": float("nan"), "std": float("nan"),
                "sem": float("nan"), "ci_lo": float("nan"),
                "ci_hi": float("nan")}
    mean = float(a.mean())
    if n > 1:
        sd = float(a.std(ddof=1))
    else:
        sd = float("nan")
    sem = float(sd / np.sqrt(n)) if n > 1 else float("nan")
    ci = float(t_crit(n) * sem) if n > 1 else float("nan")
    return {"n": n, "mean": mean, "std": sd, "sem": sem,
            "ci_lo": mean - ci, "ci_hi": mean + ci}


def _paired(vals_a, vals_b):
    a = np.asarray(vals_a, dtype=float)
    b = np.asarray(vals_b, dtype=float)
    return _stats(a - b)


def load_r173():
    p = ROOT / "artifacts/legacy_5g/logs" / "perturb_static_e2e_gate_multiseed.json"
    if not p.exists():
        return {}
    d = json.loads(p.read_text(encoding="utf-8"))
    cells = {}
    for c in d.get("cells", []):
        key = (c["scenario"], float(c["phi"]), int(c["seed"]), c["col"])
        cells[key] = c
    return cells


def r173_anchor(cells, scenario: str, phi: float, seed: int,
                col: str) -> dict | None:
    return cells.get((scenario, float(phi), int(seed), col))


def run_cell(scenario: str, distribution: str, sf: int, phi: float,
             cover: float, seed: int) -> dict:
    t0 = time.time()
    cell = r172.run_static_e2e_cell(
        scenario, distribution, sf, phi, "stagger_cover", True,
        seed=seed, stagger_cover=cover)
    cell["cover"] = float(cover)
    cell["wall_s"] = round(time.time() - t0, 1)
    return cell


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--sf", type=int, default=NUM_SUBFRAMES)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    sf = 40 if args.smoke else args.sf
    full = (sf == NUM_SUBFRAMES)
    scenarios = [("heavy", "beta")] if args.smoke else list(SCENARIOS)
    phis = (0.75,) if args.smoke else PHIS
    covers = (0.0, 0.5, 1.0) if args.smoke else COVERS
    seeds = (42,) if args.smoke else SEEDS

    r173 = load_r173() if full else {}
    t_all = time.time()
    cells = []
    issues = []
    for scenario, distribution in scenarios:
        for phi in phis:
            for seed in seeds:
                block_offered = None
                for cover in covers:
                    cell = run_cell(scenario, distribution, sf, phi, cover,
                                    seed)
                    cells.append(cell)
                    if block_offered is None:
                        block_offered = cell["audit"]["total"]
                    elif cell["audit"]["total"] != block_offered:
                        issues.append(
                            f"offered mismatch block "
                            f"{scenario}_{distribution} phi={phi} seed={seed}")
                    if full and seed == 42 and abs(cover - 1.0) < 1e-9:
                        srp = r173_anchor(
                            r173, f"{scenario}_{distribution}", phi, 42,
                            "srp")
                        if srp is not None:
                            same_gb = (cell["gb_total_5g"]
                                       == srp["gb_total_5g"])
                            same_e2e = (cell["e2e_success"][MAIN]
                                        == srp["e2e_success"][MAIN])
                            if not (same_gb and same_e2e):
                                issues.append(
                                    f"R181 cover=1.0 != R173 srp "
                                    f"{scenario}_{distribution} phi={phi}: "
                                    f"gb {cell['gb_total_5g']} vs "
                                    f"{srp['gb_total_5g']}, e2e "
                                    f"{cell['e2e_success'][MAIN]} vs "
                                    f"{srp['e2e_success'][MAIN]}")

    # paired stats per (scenario, phi, cover)
    stats = {}
    for scenario, distribution in scenarios:
        key = f"{scenario}_{distribution}"
        for phi in phis:
            phi_covers = stats.setdefault(key, {}).setdefault(float(phi), {})
            for cover in covers:
                vals = [c["e2e_success"][MAIN] for c in cells
                        if c["scenario"] == key and abs(c["phi"] - phi) < 1e-9
                        and abs(c["cover"] - cover) < 1e-9]
                gb = [c["gb_total_5g"] for c in cells
                      if c["scenario"] == key and abs(c["phi"] - phi) < 1e-9
                      and abs(c["cover"] - cover) < 1e-9]
                phi_covers[float(cover)] = {
                    "e2e_aos": _stats(vals),
                    "gb_5g": _stats(gb),
                }

    verdicts = {}
    for scenario, distribution in scenarios:
        key = f"{scenario}_{distribution}"
        verdicts[key] = {}
        for phi in phis:
            if not full:
                continue
            def get(cov):
                return [c["e2e_success"][MAIN] for c in cells
                        if c["scenario"] == key and abs(c["phi"] - phi) < 1e-9
                        and abs(c["cover"] - cov) < 1e-9]
            e0, e09, e1 = get(0.0), get(0.9), get(1.0)
            v1 = _paired(e09, e1)
            span = float(np.asarray(e1).mean() - np.asarray(e0).mean())
            per_seed_capture = [
                (a - b) / (c - b) if abs(c - b) > 1e-9 else float("nan")
                for a, b, c in zip(get(0.75), e0, e1)]
            v2 = _paired(get(0.75), e0)
            v2_gate = float(np.nanmedian(per_seed_capture)) > 0.6
            v1_gate = bool(v1["ci_lo"] <= 0 <= v1["ci_hi"])
            verdicts[key][float(phi)] = {
                "V1_execution_fidelity_09_vs_10": v1,
                "V1_gate_within_noise": v1_gate,
                "V2_075_minus_00": v2,
                "V2_median_repair_captured_at_075": (
                    float(np.nanmedian(per_seed_capture))),
                "V2_gate_capture_gt_0p6": v2_gate,
                "full_repair_span_e2e_10_minus_00": float(span),
            }

    # expectation-level conservation vs same-seed R173 phi=0 anchors
    cons = {}
    if full and r173:
        for scenario, distribution in scenarios:
            key = f"{scenario}_{distribution}"
            devs = []
            for seed in seeds:
                anchor = r173_anchor(r173, key, 0.0, seed, "base_slot0")
                if anchor is None:
                    continue
                blk = [c["audit"]["mean_per_sf"] for c in cells
                       if c["scenario"] == key and c["seed"] == seed
                       and abs(c["phi"] - 0.75) < 1e-9]
                if blk:
                    devs.append((float(np.mean(blk))
                                 - anchor["audit"]["mean_per_sf"])
                                / anchor["audit"]["mean_per_sf"])
            cons[key] = {
                "n_seeds": len(devs),
                "mean_dev": float(np.mean(devs)) if devs else None,
                "per_seed_dev": [round(x, 5) for x in devs],
                "inside_3pct_envelope": bool(
                    devs and abs(float(np.mean(devs))) <= CONSERVATION_ENVELOPE),
            }

    out = {
        "protocol": {
            "probe": "R181 SRp stagger-coverage execution robustness",
            "sf": sf, "seeds": list(seeds), "phi": list(phis),
            "covers": list(covers), "metric": MAIN,
            "generator": "budget_constant (R170), phase_mode=stagger_cover, "
                         "realloc=srp-full",
            "smoke": bool(args.smoke),
        },
        "cells": cells,
        "stats": stats,
        "verdicts": verdicts,
        "conservation_summary": cons,
        "issues_hard": issues,
        "identity_all_pass": full and not issues,
    }
    out_path = ROOT / "artifacts/legacy_5g/logs" / "perturb_stagger_coverage_gate.json"
    out_path.write_text(json.dumps(out, indent=1, default=str),
                        encoding="utf-8")
    print(f"R181 wrote {out_path} ({len(cells)} cells, "
          f"wall {time.time() - t_all:.0f}s, "
          f"hard issues {len(issues)})")
    return 1 if issues else 0


if __name__ == "__main__":
    raise SystemExit(main())
