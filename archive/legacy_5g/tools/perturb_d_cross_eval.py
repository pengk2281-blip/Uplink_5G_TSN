"""Perturbation D (roadmap §4.2): cross-scale generalization cliff.

Pre-registered expectations (roadmap §4.0 discipline — written BEFORE
running; reconcile after):

MECHANISM (expected):
  The CMA-PPO agents observe ABSOLUTE counts (collision/singleton/idle/
  success/failed CTU-and-flow counts, R110 paper order, un-normalized
  per Round 33 fix). Light models were trained at 10000 devices /
  ~4 flows-per-subframe-scale observations; heavy scenarios present
  50000 devices with proportionally larger counts. If the policy has
  learned count-scale-conditioned behavior, the mismatch should push
  actions toward extremes (e.g. max N_r for collision aversion).

EXPECTED CURVE SHAPE:
  (a) heavy scenario x light model: gb_enhanced (proposed_cqf) drops
      noticeably vs production heavy model — cliff if >= 15% relative;
  (b) light scenario x heavy model: smaller or negligible drop (light
      obs distribution is a SUBSET of heavy's range — the heavy model
      may still act reasonably); possibly near-zero delta;
  (c) mcg_no_gb (F1 config-symmetric baseline) drops less than
      gb_enhanced if the failure is GB-allocation-specific, or
      comparably if it is generic observation-scale mismatch.

ADOPTION THRESHOLDS (pre-registered):
  - "Cliff confirmed" (generalization direction viable as mainline):
    cross-model proposed_cqf drop >= 15% relative vs production model
    in the SAME (scenario, distribution) cell;
  - "Weak signal": 5-15% drop — combine with per-subframe action
    distribution forensics before deciding;
  - "No signal": < 5% — direction closed, log negative result.

RNG/CONFIRMATION DISCIPLINE:
  Eval-only (deterministic=True action selection), seed 42, production
  harness (run_fig8_schemes via generate_paper_figures_v2 CLI,
  --models-dir models_cross). No retraining. Baseline = production
  pkl fig8 section (R148/R136 models) — same seed and protocol, so
  cross vs production is a paired comparison by construction.

Outputs: artifacts/legacy_5g/results/perturb_D_cross_heavy.pkl (light models on heavy
scenarios) + artifacts/legacy_5g/results/perturb_D_cross_light.pkl (heavy models on light
scenarios) + comparison table printed from this script.
"""

from __future__ import annotations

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


def compare(prod_pkl: str, cross_pkl: str, label: str) -> None:
    prod = pickle.load(open(ROOT / "artifacts/legacy_5g/results" / prod_pkl, "rb"))["fig8"]
    cross = pickle.load(open(ROOT / "artifacts/legacy_5g/results" / cross_pkl, "rb"))["fig8"]
    f = lambda x: float(x[0]) if isinstance(x, list) else float(x)
    print(f"\n===== {label} (proposed_cqf, e2e success flows / 1000sf) =====")
    print(f"{'scenario':16s} {'production':>11s} {'cross':>9s} {'delta%':>8s}  verdict")
    for scen in ("light_beta", "light_poisson", "heavy_beta", "heavy_poisson"):
        p = f(prod[scen]["proposed_cqf"])
        c = f(cross[scen]["proposed_cqf"])
        if abs(p) < 1e-9:
            continue
        d = 100 * (c - p) / p
        verdict = ("cliff" if d <= -15 else
                   "weak" if d <= -5 else "no-signal")
        print(f"{scen:16s} {p:11.1f} {c:9.1f} {d:+8.2f}%  {verdict}")
    # also mcg_no_gb for mechanism attribution
    print(f"----- mcg_no_gb (mechanism attribution) -----")
    for scen in ("light_beta", "light_poisson", "heavy_beta", "heavy_poisson"):
        p = f(prod[scen]["mcg_cqf"])
        c = f(cross[scen]["mcg_cqf"])
        if abs(p) < 1e-9:
            continue
        d = 100 * (c - p) / p
        print(f"{scen:16s} {p:11.1f} {c:9.1f} {d:+8.2f}%")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "compare":
        compare("paper_figures_results.pkl", "perturb_D_cross_heavy.pkl",
                "Perturbation D: LIGHT models on HEAVY scenarios")
        compare("paper_figures_results.pkl", "perturb_D_cross_light.pkl",
                "Perturbation D: HEAVY models on LIGHT scenarios")
    else:
        print(__doc__)
