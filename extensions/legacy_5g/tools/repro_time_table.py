# -*- coding: utf-8 -*-
"""G9 appendix artifact: reproduction time table for the template-B evidence chain.

Scans the archived logs / checkpoint metadata of the R170-R186 audit chain and
emits artifacts/legacy_5g/logs/repro_time_table.md (paper appendix "machine time per table/figure").
Durations come from in-log cell wall_s sums or checkpoint metadata wall_s; rows
without a machine-recorded duration are flagged (n/a) and must be measured
before submission, not estimated.

Read-only w.r.t. logs.  Regenerate: python extensions/legacy_5g/tools/repro_time_table.py
"""
from __future__ import annotations

import sys as _repo_sys
from pathlib import Path as _RepoPath
_REPO_ROOT = _RepoPath(__file__).resolve().parents[3]
for _path in (_REPO_ROOT, _REPO_ROOT / "extensions/legacy_5g/tools", _REPO_ROOT / "archive/legacy_5g/tools"):
    if str(_path) not in _repo_sys.path:
        _repo_sys.path.insert(0, str(_path))
from extensions.legacy_5g.paths import tool_path
import io
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]

# (R#, probe short name, [log paths], [ckpt metadata paths], note,
#  optional measured_wall_s for eval rows without an in-log clock)
ENTRIES = [
    ("R170", "load+phase control probe",
     ["artifacts/legacy_5g/logs/perturb_load_phase_control.json"], [], ""),
    ("R171", "static mechanism re-check (5G)",
     ["artifacts/legacy_5g/logs/perturb_load_phase_mech_recheck.json"], [], ""),
    ("R172", "static e2e gate grid (300sf)",
     ["artifacts/legacy_5g/logs/perturb_static_e2e_gate.json"], [], ""),
    ("R173", "static e2e gate 5-seed CI (300sf)",
     ["artifacts/legacy_5g/logs/perturb_static_e2e_gate_multiseed.json"], [], ""),
    ("R174", "agent-track conserved re-gate (eval)",
     ["artifacts/legacy_5g/logs/perturb_p1b_agent_budget_regate.json"], [], ""),
    ("R175", "conserved-load D7-B retrain (train)",
     [],
     ["artifacts/legacy_5g/models_budget_p1b/cmappo_heavy_beta_d6phi75_stg_budget.pt.metadata.json",
      "artifacts/legacy_5g/models_budget_p1b/cmappo_heavy_poisson_d6phi75_stg_budget.pt.metadata.json"],
     "two models trained in parallel; per-model wall_s from .metadata.json"),
    ("R175", "conserved-load D7-B retrain (eval)",
     ["artifacts/legacy_5g/logs/perturb_p1b_retrain_budget_heavy_beta.json",
      "artifacts/legacy_5g/logs/perturb_p1b_retrain_budget_heavy_poisson.json"], [],
     "eval 300sf x 3 runs x seed42..44; measured 2026-09-04 "
     "--skip-train: heavy_beta 69 s + heavy_poisson 70 s (probe wall incl. imports)",
     140),
    ("R176", "regime boundary re-check 0.375/0.875",
     ["artifacts/legacy_5g/logs/perturb_static_e2e_gate_boundary_0375_0875.json"], [],
     "60 cells; probe wall incl. import/init = 232 s"),
    ("R177", "1000sf x 5-seed main-verdict upgrade",
     ["artifacts/legacy_5g/logs/perturb_static_e2e_gate_1000sf.json"], [], ""),
    ("R178", "external access-scheme gate (SCG/MCG no-GB)",
     ["artifacts/legacy_5g/logs/perturb_external_scheme_gate.json"], [],
     "gb cells identity-checked vs R173; scheme summary in artifacts/legacy_5g/logs/external_scheme_summary.json"),
    ("R179", "B1 deterministic dedicated-grant gate",
     ["artifacts/legacy_5g/logs/perturb_dedicated_grant_gate.json"], [],
     "three det modes bitwise-identical to the R173 phi0 anchor; paired "
     "summary in artifacts/legacy_5g/logs/dedicated_grant_summary.json"),
    ("R180", "load-dimension gate (light 10k / mid 25k)",
     ["artifacts/legacy_5g/logs/perturb_load_dimension_gate.json"], [],
     "260 cells x 300 sf, wall 411.6 s (in-log wall_total_s); merged "
     "load x phi boundary summary + Fig.14 in "
     "artifacts/legacy_5g/logs/load_dimension_summary.json/md + "
     "artifacts/legacy_5g/figures/paper_d13/fig14_load_phi_boundary.png"),
    ("R181", "SRp stagger-coverage execution gate",
     ["artifacts/legacy_5g/logs/perturb_stagger_coverage_gate.json"], [],
     "120 cells (2 scenarios x phi {0.75,1.0} x cover {0..1.0} x 5 seeds, "
     "300 sf), sum of in-cell wall_s = 603 s, issues=0, identity all PASS; "
     "summary in artifacts/legacy_5g/logs/stagger_coverage_summary.json/md (Sec.V-C)"),
    ("R182", "deterministic arrival-balanced phase (ABP) gate",
     ["artifacts/legacy_5g/logs/perturb_arrival_balance_gate.json"], [],
     "40 cells (2 scenarios x phi {0,0.5,0.75,1.0} x 5 seeds, 300 sf), "
     "probe wall = 227 s, issues=0, identity all PASS (phi0 bitwise = R173 "
     "base_slot0; audit totals equal across phases); paired summary in "
     "artifacts/legacy_5g/logs/arrival_balance_summary.json/md (Sec.V / C2' upgrade)"),
    ("R182b", "ABP 1000sf x 5-seed main-verdict upgrade (G3 parity)",
     ["artifacts/legacy_5g/logs/perturb_arrival_balance_gate_1000sf.json"], [],
     "30 cells (2 scenarios x phi {0.5,0.75,1.0} x 5 seeds, 1000 sf), "
     "in-log wall = 555 s, issues=0, U1-U3 PASS (paired vs R177 1000sf rows; "
     "audit totals equal R177); III-F 1000sf paragraph source"),
    ("R182c", "per-class arrival-balanced phase gate (balance_class)",
     ["artifacts/legacy_5g/logs/perturb_arrival_balance_class_gate.json"], [],
     "30 cells (2 scenarios x phi {0.5,0.75,1.0} x 5 seeds, 300 sf), "
     "wall_total_s = 175.6 s, issues=0, U1-U4 + S1 PASS; summary in "
     "artifacts/legacy_5g/logs/arrival_balance_class_summary.json/md (Sec.III-F, ordering-"
     "robust constructive form of ABP)"),
    ("R182c", "residue-ordering e2e probe",
     ["artifacts/legacy_5g/logs/perturb_arrival_ordering_probe.json"], [],
     "40 cells (2 scenarios x phi {0.75,1.0} x 5 seeds x 2 modes, 300 sf, "
     "order_mode = residue), wall_total_s = 226.5 s, issues=0; P1/P2 "
     "verdicts in the same summary"),
    ("R182d", "ABP on light/mid load frontier (R180 populations)",
     ["artifacts/legacy_5g/logs/perturb_arrival_balance_loaddim_gate.json"], [],
     "40 cells (light 10k / mid 25k x beta/poisson x phi {0.75,1.0} x 5 "
     "seeds, 300 sf), wall_total_s = 100.9 s, issues=0; mid ABP > SRp "
     "4/4 sig, light direction-positive 4/4, ABP ~= random 8/8"),
    ("R182e", "dual-balanced constructive phase gate (balance_dual)",
     ["artifacts/legacy_5g/logs/perturb_arrival_balance_dual_gate.json"], [],
     "50 cells (grid A: 2 scenarios x phi {0.5,0.75,1.0} x 5 seeds random "
     "order; grid B: x phi {0.75,1.0} x 5 seeds residue order; 300 sf), "
     "wall_total_s = 233.8 s, issues=0, U1-U8 + S1/S2 PASS; summary in "
     "artifacts/legacy_5g/logs/arrival_balance_dual_summary.json/md (Sec.III-F, dominating "
     "member of the ABP/balance_class family)"),
    ("R183", "execution-coverage gate of ABP/DBP (balance_dual_cover/"
     "balance4_cover)",
     ["artifacts/legacy_5g/logs/perturb_balance_coverage_gate.json"], [],
     "240 cells (2 scenarios x phi {0.75,1.0} x 2 modes x cover {0..1.0} x "
     "5 seeds, 300 sf), sum of in-cell wall_s = 1020 s, issues=0, identity "
     "all PASS (cover=1.0 = R182e/R182 bitwise, cover=0 = R173 base_slot0); "
     "summary in artifacts/legacy_5g/logs/balance_coverage_summary.json/md (Sec.V-C Table V.3, "
     "coverage floor c*=0.5)"),
    ("R184", "K/period-universe/census/numbering structural gate (ksweep)",
     ["artifacts/legacy_5g/logs/perturb_arrival_balance_ksweep_gate.json"], [],
     "5120 cells (k in {2..32} x 5 period universes x 4 census shapes x 4 "
     "numberings x 10 draws, N in 1..40000) + 6000 churn ops + 360 desc-order "
     "cells, in-log wall_total_s = 102.1 s, all 6 gates True (Sec.III-F "
     "propositional block P1-P5, R184)"),
    ("R185", "churn index-maintenance gate (O(P*K) census index)",
     ["artifacts/legacy_5g/logs/perturb_arrival_balance_churn_index_gate.json"], [],
     "20 churn streams (k in {4,8} x 10 seq x 300 random-position join/leave "
     "ops = 6000 ops, residue numbering, real_heavy {1,2,5}) + 1 scale "
     "scenario (k=4, N~=30000, 200 end-of-list ops), in-log wall_total_s = "
     "36.3 s, V1-V4 all True (Sec.III-F P5 / Sec.VII-D, no O(N) phase-table "
     "rewrite, R185)"),
    ("R186", "class-grouping skew -> forwarding-cost lower bound gate",
     ["artifacts/legacy_5g/logs/perturb_arrival_balance_ratecost_gate.json"], [],
     "460 simulation-free cells (k in {2,3,4,8,16} x universes {1,2,5}/"
     "{1,2}/{2,5} x shapes real_heavy/uniform/dominant/rate_dominant x 10 "
     "draws, N in 40..40000), in-log wall_total_s = 8.2 s, V1-V4 all True "
     "(Sec.III-F P6 rate-domain class-grouping penalty, R186)"),
    ("R187", "gateway WCTT bound + utilization probes (honest negatives)",
     ["artifacts/legacy_5g/logs/perturb_wctt_bound_probe.json",
      "artifacts/legacy_5g/logs/perturb_gateway_utilization_probe.json"], [],
     "48 cells production regime (W<=2 all cells, bound vacuous) + 40 "
     "cells saturated regime (weak freshness-cap form exact: 9.0/sf = "
     "(F+1)*C at phi=1.0); C7 / path-1 closed "
     "(docs/design/legacy_5g/wctt_bound_derivation_R187.md)"),
    ("R188", "f-EDF discovery probe (5G selection null / gateway strong)",
     ["artifacts/legacy_5g/logs/perturb_gb_edf_probe.json"], [],
     "2 scenarios x 5 seeds x 300 sf heavy agent (arms A0/A1/A2 x gw "
     "G0/G1 + MCG replay); V0-V8: 5G-layer selection null (-6.0/-5.2 "
     "flows), gateway f-EDF +753+-16/+451+-19 pure ordering "
     "(Sec.III-G Table III.5)"),
    ("R189", "f-EDF adoption extension gate (S1 light / S2 1000sf / S3 "
     "factorial)",
     ["artifacts/legacy_5g/logs/perturb_fedf_extension_gate.json"], [],
     "S1 light 10 cells + S3 phase x order factorial 30 cells (300 sf, "
     "G0 anchors bitwise 30/30 vs R173/R182) + S2 heavy 1000 sf 10 cells; "
     "wall 401 s; stacking verdict composes (Sec.III-G Table III.6)"),
    ("R190", "f-EDF bridge-optimality verification (Theorem 1 bitwise)",
     ["artifacts/legacy_5g/logs/r190_fedf_optimality_verify.json"], [],
     "40 cells (R189 S3 factorial + R188 heavy agent, 300 sf), wall "
     "167.4 s; theorem-model EDF == offline bipartite matching == "
     "production G1 bitwise (gap = 0, shortfall = 0, 40/40); capacity "
     "certificate abp 1285/1406 (Sec.III-G Theorem 1, docs/"
     "fedf_optimality_R190.md)"),
    ("R191", "stacking full-grid upgrade (1000 sf x phi grid)",
     ["artifacts/legacy_5g/logs/r191_fedf_stacking_fullgrid.json"], [],
     "Stage A 90 static cells ({beta,poisson} x phi {0.5,0.75,1.0} x "
     "{aligned,random,abp} x 5 seeds, 1000 sf) + Stage B 10 light agent "
     "cells; V1 composes 12/12 CI excludes 0, V5 theorem 90/90 bitwise, "
     "V7 anchors bitwise vs R177/R182b, certificate flat-in-phi / "
     "inflow-scaled corr 0.94 (Sec.III-G)"),
    ("R192", "input-free dominance closure + online phi/phase estimator gate",
     ["artifacts/legacy_5g/logs/perturb_phi_estimator_gate.json"], [],
     "Stage A 54 cells (light/mid phi {0.25,0.5} + heavy 0.25 closure cells "
     "+ 4 phi=0 anchors, 300 sf, 5 seeds) assembled into the 24-block "
     "dominance grid over R173/R180/R182/R182d references (21 SIG+ / 3 ns / "
     "0 SIG-, threshold-free rule) + Stage B 150 estimator replays (W in "
     "{30,100,300}, 0 FP/0 FN, phi error 0.0) + Stage C counterfactual "
     "table; probe wall 165 s (Sec.V-C Table V.2, Sec.VII-B)"),
    ("R193", "estimator observation-corruption robustness gate",
     ["artifacts/legacy_5g/logs/perturb_phi_estimator_robustness_gate.json"], [],
     "the same 150 R192 Stage-B replays x 8 corruption arms (clean / "
     "drop{.05,.10,.20} / stamp{.05,.10,.20} / offset+1), exact + tolerant "
     "classifiers at W in {100,300}; W1/W5 hard gates PASS, exact-form "
     "brittleness confirmed (recall 0.297/0.333 at 5% drop/stamp), tolerant "
     "envelope with the stamp-0.20 small-population boundary honestly "
     "registered (W=300 window-extension guidance); ABP table identity "
     "under all census sources = zero decision cost (Sec.VII-B)"),
    ("fig", "f-EDF two-layer Fig.15 (regen)",
     [], [],
     "extensions/legacy_5g/tools/paper_fedf_fig15.py, ~2 s wall; PNG regenerable"),
    ("fig", "conserved regime summary + Fig.12 (regen)",
     [], [],
     "extensions/legacy_5g/tools/paper_conserved_regime_figs.py, ~2 s wall; PNG regenerable"),
    ("fig", "load-dimension boundary summary + Fig.14 (regen)",
     [], [],
     "extensions/legacy_5g/tools/paper_load_dimension_summary.py, ~2 s wall; PNG regenerable"),
]


MARKERS = ("e2e_aos_mean", "e2e_success", "gb_5g_mean", "gb_total_5g",
           "gb_total")


def _load(p: Path):
    return json.load(io.open(p, encoding="utf-8"))


def _scan(obj, acc):
    """Recursively accumulate machine-measured durations and count cells."""
    if isinstance(obj, dict):
        if any(k in obj for k in MARKERS):
            acc["cells"] += 1
        for k, v in obj.items():
            if k in ("wall_s", "elapsed_s_mean") and isinstance(v, (int, float)):
                acc["time"] += float(v)
            else:
                _scan(v, acc)
    elif isinstance(obj, list):
        for v in obj:
            _scan(v, acc)


def _grid_summary(d: dict) -> str:
    p = d.get("protocol", {})
    parts = []
    for k in ("phis", "phi", "seeds", "cols", "covers", "windows"):
        v = p.get(k)
        if isinstance(v, list):
            parts.append("%s=%s" % (k, ",".join(str(x) for x in v)))
    sf = p.get("sf")
    if sf is not None:
        parts.insert(0, "sf=%s" % sf)
    return (" ".join(parts)) if parts else "-"


def main() -> int:
    rows = []
    for entry in ENTRIES:
        rnum, name, logs, ckpts, note = entry[:5]
        measured = entry[5] if len(entry) > 5 else None
        cell_s = 0.0
        n_cells = 0
        wall_total = None
        grid = []
        for lp in logs:
            p = ROOT / lp
            if not p.exists():
                rows.append((rnum, name, "MISSING " + lp, "", "", note))
                continue
            d = _load(p)
            acc = {"time": 0.0, "cells": 0}
            _scan(d, acc)
            n_cells += acc["cells"]
            cell_s += acc["time"]
            wt = d.get("wall_total_s")
            if wt is not None:
                wall_total = wall_total if wall_total is not None else 0.0
                wall_total += float(wt)
            g = _grid_summary(d)
            if g not in grid:
                grid.append(g)
        ckpt_s = 0.0
        n_ckpt = 0
        for cp in ckpts:
            p = ROOT / cp
            if not p.exists():
                rows.append((rnum, name, "MISSING " + cp, "", "", note))
                continue
            d = _load(p)
            w = float(d.get("wall_s", 0.0) or 0.0)
            ckpt_s += w
            n_ckpt += 1
        dur = None
        if measured is not None:
            dur = float(measured)
        elif wall_total is not None:
            dur = wall_total
        elif n_cells:
            dur = cell_s
        elif n_ckpt:
            dur = ckpt_s
        dur_s = ("%.0f" % dur) if dur else "n/a"
        rows.append((rnum, name, "; ".join(grid) or "-",
                     "%d cells" % n_cells if n_cells else
                     ("%d ckpt" % n_ckpt if n_ckpt else "0"),
                     dur_s, note))
    lines = [
        "# Reproduction time table (template-B evidence chain, machine: R175 budget "
        "train on this workstation, see note)",
        "",
        "| R# | probe | grid | load | total wall (s) | note |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for rnum, name, grid, load, dur, note in rows:
        lines.append("| %s | %s | %s | %s | %s | %s |" %
                     (rnum, name, grid, load, dur, note))
    lines.append("")
    lines.append("Hardware: single workstation; R175 training ran two models in "
                 "parallel (~2.7 h each).  n/a rows must be measured (not "
                 "estimated) before submission (standard G9).")
    out = ROOT / "artifacts/legacy_5g/logs" / "repro_time_table.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    print("wrote", out, "(%d rows)" % len(rows))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
