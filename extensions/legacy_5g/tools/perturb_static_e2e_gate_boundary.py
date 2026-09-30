# -*- coding: utf-8 -*-
"""R176: conserved-regime boundary re-check at phi 0.375 / 0.875.

Extends R173 (multiseed static e2e gate) with the two inner grid points the
standard G7 asks for as regime-boundary re-checks. Same driver as R172/R173:
run_static_e2e_cell, budget_constant generator, 300 sf, cols base_slot0 / srp
(stagger+realloc) / random_base, seeds 42..46.

Evidence: artifacts/legacy_5g/logs/perturb_static_e2e_gate_boundary_0375_0875.json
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
import io
import json
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))


def load_tool(name: str, filename: str):
    path = tool_path(filename)
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


PHIS = (0.375, 0.875)
SEEDS = (42, 43, 44, 45, 46)
SF = 300
# (col, phase_mode, realloc)
COLS = (("base_slot0", "slot0_r155", False),
        ("srp", "stagger", True),
        ("random_base", "random_per_device", False))
SCENS = (("heavy_beta", "beta"), ("heavy_poisson", "poisson"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sf", type=int, default=SF)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    sf = 40 if args.smoke else args.sf
    seeds = (42,) if args.smoke else SEEDS
    r172 = load_tool("perturb_static_e2e_gate", "perturb_static_e2e_gate.py")
    t0 = time.time()
    cells = []
    n = 0
    for sc, dist in SCENS:
        for phi in PHIS:
            for col, phase_mode, realloc in COLS:
                for seed in seeds:
                    c = r172.run_static_e2e_cell(sc, dist, sf, phi, phase_mode,
                                                 realloc, seed)
                    c.update({"scenario": sc, "col": col, "seed": seed})
                    cells.append(c)
                    n += 1
                    print(f" {sc} phi={phi} col={col} seed={seed} "
                          f"gb={c['gb_total_5g']} e2e={c['e2e_success']['aos_cqf']}",
                          flush=True)
    out = {
        "protocol": {
            "probe": "R176 conserved-regime boundary re-check",
            "phis": list(PHIS), "seeds": list(seeds), "sf": sf,
            "generator": "budget_constant (R170)", "cols": [c[0] for c in COLS],
            "tool": "extensions/legacy_5g/tools/perturb_static_e2e_gate_boundary.py",
            "generated": datetime.now().isoformat(timespec="seconds"),
        },
        "cells": cells,
        "issues": [],
    }
    out_path = ROOT / "artifacts/legacy_5g/logs" / "perturb_static_e2e_gate_boundary_0375_0875.json"
    out_path.write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
    print(f"R176 wrote {out_path} ({n} cells, wall {time.time() - t0:.0f}s)",
          flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
