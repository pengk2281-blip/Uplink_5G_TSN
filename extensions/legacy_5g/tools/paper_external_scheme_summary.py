# -*- coding: utf-8 -*-
"""External-scheme summary (R178 + R173 SRp pairing) for the G6 table.

Reads artifacts/legacy_5g/logs/perturb_external_scheme_gate.json (R178, 210 cells, 5 seeds 42..46,
300 sf, schemes scg/mcg_no_gb/gb_enhanced x aligned/random x phi
{0,0.5,0.75,1.0}) and pairs the gb_enhanced+SRp column from
artifacts/legacy_5g/logs/perturb_static_e2e_gate_multiseed.json (R173, same seeds/sf) to emit:
  - artifacts/legacy_5g/logs/external_scheme_summary.json  (per scenario/scheme/phi/phase e2e
    means +-95% CI and same-seed paired diffs: aligned loss vs phi0,
    random-aligned, srp_vs_{scg,mcg,gb_slot0} at the verdict phis)
Regenerate: python extensions/legacy_5g/tools/paper_external_scheme_summary.py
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
import math
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parents[3]
T95 = {4: 2.776}
SEEDS = [42, 43, 44, 45, 46]
MAIN = "aos_cqf"


def _ci95(xs):
    m = mean(xs)
    h = T95[len(xs) - 1] * stdev(xs) / math.sqrt(len(xs))
    return m, h


def main() -> int:
    d = json.load(io.open(ROOT / "artifacts/legacy_5g/logs"
                          / "perturb_external_scheme_gate.json",
                          encoding="utf-8"))
    r173 = json.load(io.open(ROOT / "artifacts/legacy_5g/logs"
                             / "perturb_static_e2e_gate_multiseed.json",
                             encoding="utf-8"))
    cells = d["cells"]

    def cell(sc, phi, scheme, phase, seed):
        for c in cells:
            if (c["scenario"] == sc and abs(c["phi"] - phi) < 1e-9
                    and c["scheme"] == scheme and c["phase_mode"] == phase
                    and c["seed"] == seed):
                return c["e2e_success"][MAIN]
        return None

    def srp(sc, phi, seed):
        for c in r173["cells"]:
            if (c["scenario"] == sc and abs(c["phi"] - phi) < 1e-9
                    and c["col"] == "srp" and c["seed"] == seed):
                return c["e2e_success"][MAIN]
        return None

    out = {}
    for sc in ("heavy_beta", "heavy_poisson"):
        out[sc] = {"phi0": {}, "grid": {}, "paired": {}}
        for scheme in ("scg", "mcg_no_gb", "gb_enhanced"):
            p0 = _ci95([cell(sc, 0.0, scheme, "slot0_r155", s) for s in SEEDS])
            out[sc]["phi0"][scheme] = p0
        for phi in (0.5, 0.75, 1.0):
            row = {}
            for scheme in ("scg", "mcg_no_gb", "gb_enhanced"):
                a = _ci95([cell(sc, phi, scheme, "slot0_r155", s)
                           for s in SEEDS])
                r = _ci95([cell(sc, phi, scheme, "random_per_device", s)
                           for s in SEEDS])
                row[scheme] = {"aligned": a, "random": r}
            out[sc]["grid"][phi] = row
        pd = {}
        for phi in (0.75, 1.0):
            dif = {}
            for label, fa, fb in (
                ("srp_minus_scg", lambda s, p=phi: srp(sc, p, s) - cell(
                    sc, p, "scg", "slot0_r155", s), None),
                ("srp_minus_mcg", lambda s, p=phi: srp(sc, p, s) - cell(
                    sc, p, "mcg_no_gb", "slot0_r155", s), None),
                ("srp_minus_gb_slot0", lambda s, p=phi: srp(sc, p, s) - cell(
                    sc, p, "gb_enhanced", "slot0_r155", s), None),
                ("mcg_aligned_minus_phi0", lambda s, p=phi: cell(
                    sc, p, "mcg_no_gb", "slot0_r155", s) - cell(
                    sc, 0.0, "mcg_no_gb", "slot0_r155", s), None),
                ("scg_aligned_minus_phi0", lambda s, p=phi: cell(
                    sc, p, "scg", "slot0_r155", s) - cell(
                    sc, 0.0, "scg", "slot0_r155", s), None),
                ("mcg_random_minus_aligned", lambda s, p=phi: cell(
                    sc, p, "mcg_no_gb", "random_per_device", s) - cell(
                    sc, p, "mcg_no_gb", "slot0_r155", s), None),
                ("gb_random_minus_aligned", lambda s, p=phi: cell(
                    sc, p, "gb_enhanced", "random_per_device", s) - cell(
                    sc, p, "gb_enhanced", "slot0_r155", s), None),
            ):
                xs = [fa(s) for s in SEEDS]
                assert all(x is not None for x in xs), label
                dif[label] = _ci95(xs)
            pd[phi] = dif
        out[sc]["paired"] = pd
    json_path = ROOT / "artifacts/legacy_5g/logs" / "external_scheme_summary.json"
    io.open(json_path, "w", encoding="utf-8").write(json.dumps({
        "protocol": {
            "source": ("artifacts/legacy_5g/logs/perturb_external_scheme_gate.json (R178) + "
                       "artifacts/legacy_5g/logs/perturb_static_e2e_gate_multiseed.json (R173 SRp)"),
            "seeds": SEEDS, "sf": 300, "metric": "e2e_success[aos_cqf]",
            "tool": "extensions/legacy_5g/tools/paper_external_scheme_summary.py"},
        "summary": out}, indent=1))
    for sc in ("heavy_beta", "heavy_poisson"):
        print("== %s" % sc)
        p0 = out[sc]["phi0"]
        print(" phi0 e2e: scg %.0f | mcg %.0f | gb %.0f" % (
            p0["scg"][0], p0["mcg_no_gb"][0], p0["gb_enhanced"][0]))
        for phi in (0.5, 0.75, 1.0):
            r = out[sc]["grid"][phi]
            print(" phi=%g aligned scg %.0f mcg %.0f gb %.0f | random "
                  "scg %.0f mcg %.0f gb %.0f" % (
                      phi, r["scg"]["aligned"][0], r["mcg_no_gb"]["aligned"][0],
                      r["gb_enhanced"]["aligned"][0], r["scg"]["random"][0],
                      r["mcg_no_gb"]["random"][0], r["gb_enhanced"]["random"][0]))
        for phi in (0.75, 1.0):
            pd = out[sc]["paired"][phi]
            print(" phi=%g srp-scg %+.0f+-%.0f | srp-mcg %+.0f+-%.0f | "
                  "mcg_align_p0 %+.0f+-%.0f" % (
                      phi, pd["srp_minus_scg"][0], pd["srp_minus_scg"][1],
                      pd["srp_minus_mcg"][0], pd["srp_minus_mcg"][1],
                      pd["mcg_aligned_minus_phi0"][0],
                      pd["mcg_aligned_minus_phi0"][1]))
    print("wrote", json_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
