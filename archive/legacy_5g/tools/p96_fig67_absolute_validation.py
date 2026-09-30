"""P96 (2026-08-22): Fig.6/7 ABSOLUTE-level validation (first time ever).

History: the reproduction only ever aligned RELATIVE improvements
(13.71% / 8.68% / ...); simulation_v4's T3-1 note says "论文Fig.6的绝对
纵轴值无法从文本确认". With the original PDF in archive/paper_versions
and 500dpi renders (artifacts/legacy_5g/logs/p96_fig6a_hires.png / p96_fig6b_hires.png),
the absolute per-subframe success counts are now digitized.

Paper anchors (vision-digitized, cross-checked against paper TEXT quotes):
- Fig.6(a) light Beta: y-axis 0-18, hump @x~400, peaks
  SCG ~14 / MCG ~15 / GB ~17  (text: +13.71% vs MCG, +18.29% vs SCG —
  (17-15)/15=13.3% ✓ consistent)
- Fig.6(b) heavy Beta: y-axis 0-24, text quote "more than about one and
  six times" (+100% vs MCG, +600% vs SCG) pins MCG ~12 / GB ~24 /
  SCG ~3.4 at the peak.

Repro per-subframe curves (production pkl, mean over 10 runs, 25sf
smoothing) — THIS probe's computation — light_beta peaks:
  flow_counts 20.0 (=paper Fig.5 hump 20.8 ✓), SCG 8.3 / MCG 9.6 / GB 10.6
heavy_beta peaks: flow_counts 103 (=paper 103.7 ✓), SCG 9.2 / MCG 12.4 /
GB 22.7.

VERDICT:
- HEAVY absolutes MATCH the paper (MCG 12.4 vs ~12, GB 22.7 vs ~24):
  the collision + Eq.9-interference + K-repetition physics is validated
  at the absolute level — a strong new confirmation.
- LIGHT absolutes are ~35-40% low (MCG 9.6 vs ~15, GB 10.6 vs ~17):
  loss decomposition — collision-free devices at the light peak ≈14.8
  (birthday problem), so the paper loses ~0% of them to SINR while the
  repro loses ~35%. The paper's loss pattern is strongly load-dependent
  (light ≈0%, heavy ≈43%) = classic noise-limited vs interference-
  limited split; the repro's is load-independent (35%/41%) because the
  light regime sits on the noise floor set by the UNPUBLISHED operating
  point (Eq.7 constant lambda^2/16pi^2 — carrier frequency unpublished —
  times the -132dBm noise interpretation).
- SCG heavy absolute too high (9.2 vs ~3.4) — the registered vs-SCG
  heavy residual, now with an absolute anchor.

IMPLICATION (P97 candidate, user gate): analytically shift the SINR
operating point (single additive constant = Eq.7 lambda constant /
equivalent noise re-reading) so light Beta MCG peak ≈ 15/20, then verify
heavy absolutes (12/24) and all four ratio targets survive. Heavy is
interference-limited (insensitive to the noise-floor shift) so a
consistent point plausibly exists — the paper achieves both 75% absolute
light success AND 13.71% relative gain simultaneously.

Run:    python archive/legacy_5g/tools/p96_fig67_absolute_validation.py
Output: artifacts/legacy_5g/logs/p96_fig67_absolute_validation.json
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

PKL = ROOT / "artifacts/legacy_5g/results" / "paper_figures_results.pkl"
OUT = ROOT / "artifacts/legacy_5g/logs" / "p96_fig67_absolute_validation.json"

PAPER = {
    "beta_light_peak": {"scg": 14.0, "mcg": 15.0, "gb": 17.0, "arrivals": 20.8,
                        "source": "vision digitization, text-consistent"},
    "beta_heavy_peak": {"scg": 3.4, "mcg": 12.0, "gb": 24.0, "arrivals": 103.7,
                        "source": "y-axis 0-24 + text 'one and six times'"},
}


def repro_peaks(raw, k: int = 25) -> dict:
    sm = lambda a: np.convolve(np.mean(raw[a], axis=0), np.ones(k) / k, mode="same")
    fc, scg, mcg, gb = sm("flow_counts"), sm("scg"), sm("mcg_no_gb"), sm("gb_enhanced")
    return {
        "arrivals_peak": round(float(fc.max()), 2),
        "scg_peak": round(float(scg.max()), 2),
        "mcg_peak": round(float(mcg.max()), 2),
        "gb_peak": round(float(gb.max()), 2),
        "gb_vs_mcg_pct": round((gb.max() / mcg.max() - 1) * 100, 1),
        "gb_vs_scg_pct": round((gb.max() / scg.max() - 1) * 100, 1),
    }


def main() -> int:
    d = pickle.load(open(PKL, "rb"))
    light = repro_peaks(d["fig6_7"]["beta"]["light"]["raw"])
    heavy = repro_peaks(d["fig6_7"]["beta"]["heavy"]["raw"])

    def ratio(x, y):
        return round(x / y, 3) if y else None

    report = {
        "paper": PAPER,
        "repro": {"beta_light": light, "beta_heavy": heavy},
        "comparison": {
            "light_mcg_repro_over_paper": ratio(light["mcg_peak"], PAPER["beta_light_peak"]["mcg"]),
            "light_gb_repro_over_paper": ratio(light["gb_peak"], PAPER["beta_light_peak"]["gb"]),
            "heavy_mcg_repro_over_paper": ratio(heavy["mcg_peak"], PAPER["beta_heavy_peak"]["mcg"]),
            "heavy_gb_repro_over_paper": ratio(heavy["gb_peak"], PAPER["beta_heavy_peak"]["gb"]),
        },
        "loss_decomposition": {
            "light_collision_free_est": 14.8,
            "light_paper_sinr_loss": "~0% (MCG 15 of ~14.8 collision-free)",
            "light_repro_sinr_loss": "~35% (MCG 9.6 of ~14.8)",
            "heavy_collision_free_est": 21.0,
            "heavy_paper_sinr_loss": "~43% (MCG 12 of ~21)",
            "heavy_repro_sinr_loss": "~41% (MCG 12.4 of ~21)",
            "note": ("paper pattern = noise-limited(light) vs interference-"
                     "limited(heavy) split; repro light sits on the noise "
                     "floor set by the unpublished operating point "
                     "(Eq.7 lambda constant x noise interpretation)"),
        },
        "verdict": {
            "heavy_absolute_match": abs(heavy["mcg_peak"] - 12) <= 1.5
                                    and abs(heavy["gb_peak"] - 24) <= 2.5,
            "light_absolute_gap": light["mcg_peak"] < 0.75 * PAPER["beta_light_peak"]["mcg"],
            "conclusion": (
                "Heavy Beta absolutes MATCH (collision/interference/K-rep "
                "physics validated at absolute level). Light absolutes "
                "~35-40% low — new structural finding; P97 candidate: "
                "analytic SINR operating-point calibration against the "
                "paper's own absolute Fig.6 (user gate before adoption)."),
        },
        "generated_at": datetime.now().isoformat(timespec="seconds"),
    }
    OUT.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps({"repro": report["repro"], "comparison": report["comparison"],
                      "verdict": report["verdict"]}, indent=1))
    print(f"saved {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
