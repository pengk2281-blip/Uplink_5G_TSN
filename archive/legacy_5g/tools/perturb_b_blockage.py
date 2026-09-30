"""Perturbation B (roadmap §4.1): industrial blockage/shadowing sensitivity.

Pre-registered expectations (roadmap §4.0 discipline — written BEFORE
running; reconcile after):

MECHANISM (expected):
  Constant extra path loss L_extra (dB) shifts the ENTIRE received-power
  distribution down. Two competing effects on SIC waterfall decoding:
  (a) singleton CTUs: SINR = P/(I+N) — with dominant interference from
      other CTUs on the same RB, a uniform power drop hits signal and
      interference alike, so singleton SINR degrades only through the
      noise term (N fixed, P drops) — moderate degradation;
  (b) collision CTUs and the SIC ordering itself are power-RELATIVE,
      so ordering is preserved; but each decoded flow leaves more
      residual interference (weaker signal -> smaller decoding margin).
  Net expectation: monotone degradation, cliff-shaped at some L_extra
  where the strongest-link SINR crosses gamma_th = -3 dB for a
  nontrivial fraction of links.

EXPECTED CURVE SHAPE:
  - GF success rate: flat-ish 0-3 dB, accelerating drop 6-12 dB;
  - GB success rate: drops FASTER than GF (GB retransmits collision/
    SINR-failed flows whose links are already weak — selection effect);
  - gb_vs_mcg improvement (the BeL/BeH/PoL/PoH family): SHRINKS with
    L_extra (GB marginal value falls as fewer flows can be rescued);
  - heavy scenarios degrade faster than light (higher collision mass =
    more interference-dominated regime).

ADOPTION THRESHOLDS (pre-registered, per roadmap §4.1 note + §5.3):
  B is motivation material for the chase-combining repair direction,
  NOT an independent mainline. Thresholds here only classify the cliff:
  - "cliff confirmed": GF or GB success rate drops >= 30% relative at
    some L_extra <= 9 dB;
  - "gradual": monotone but < 30% at 9 dB;
  - "robust": < 10% at 12 dB (would weaken the blockage story).

RNG/CONFIRMATION DISCIPLINE:
  seed_all(42) per (scenario, L_extra) cell; static track (no agent in
  the loop — isolates the PHYSICS from policy adaptation, and Fig.6/7
  production anchors are static-track per R102); paired by construction
  (same seed => same flow realizations across L_extra levels, only the
  channel gain changes).

PATCH ORDERING (roadmap §4.1 rev3 fix): path_loss_linear is baked at
Device construction, so calculate_path_loss is monkeypatched BEFORE
make_sim_from_profile. L_extra=0 cell must reproduce the unpatched
baseline bit-exactly (patch identity check).

Outputs: artifacts/legacy_5g/logs/perturb_B_blockage.json + printed sensitivity table.
Read-only probe: production code/pkl/models untouched.
"""

from __future__ import annotations

import sys as _repo_sys
from pathlib import Path as _RepoPath
_REPO_ROOT = _RepoPath(__file__).resolve().parents[3]
for _path in (_REPO_ROOT, _REPO_ROOT / "extensions/legacy_5g/tools", _REPO_ROOT / "archive/legacy_5g/tools"):
    if str(_path) not in _repo_sys.path:
        _repo_sys.path.insert(0, str(_path))
from extensions.legacy_5g.paths import tool_path

import contextlib
import io
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from reproduction.entrypoints import generate_paper_figures_v2 as gp  # noqa: E402
from reproduction.core.system_model_v3 import ChannelModel  # noqa: E402
from reproduction import fig67  # noqa: E402

L_EXTRA_GRID = [0.0, 3.0, 6.0, 9.0, 12.0]
SCENARIOS = [("light", "beta"), ("light", "poisson"),
             ("heavy", "beta"), ("heavy", "poisson")]
NUM_SUBFRAMES = 300
SEED = 42


def patched_path_loss_factory(original, l_extra_db: float):
    def patched(self, distance_km: float) -> float:
        gain = original(self, distance_km)
        return gain * (10 ** (-l_extra_db / 10.0))
    return patched


def main() -> int:
    out = {}
    original_pl = ChannelModel.calculate_path_loss

    for scenario, distribution in SCENARIOS:
        key = f"{scenario}_{distribution}"
        out[key] = {}
        for l_extra in L_EXTRA_GRID:
            gp.seed_all(SEED)
            ChannelModel.calculate_path_loss = (
                original_pl if l_extra == 0
                else patched_path_loss_factory(original_pl, l_extra))
            try:
                sim = fig67.make_sim_from_profile(
                    fig67.scenario_devices(scenario),
                    NUM_SUBFRAMES, distribution, scenario,
                    fig67.paper_t_sub(distribution, scenario),
                    "paper_public",
                )
                with contextlib.redirect_stdout(io.StringIO()):
                    results = sim.run_5g_side_comparison(
                        num_runs=1, success_metric="bs_decoded",
                        paired_framework_randomness=True)
                # Aggregate per-framework decoded totals + diagnostics.
                cell = {
                    "gb_total": float(results.get("gb_enhanced_total", 0)),
                    "mcg_total": float(results.get("mcg_no_gb_total", 0)),
                    "scg_total": float(results.get("scg_total", 0)),
                    "flow_total": float(results.get("flow_counts_avg",
                                                    [0]) and sum(
                                                        results.get("flow_counts", [[0]])[0])),
                    "diag": {k: v for k, v in
                             (results.get("diagnostics") or {}).items()
                             if isinstance(v, (int, float))},
                }
                out[key][str(l_extra)] = cell
                print(f"{key} @ {l_extra:4.1f} dB: gb {cell['gb_total']:.0f} "
                      f"mcg {cell['mcg_total']:.0f} scg {cell['scg_total']:.0f} "
                      f"| diag {cell['diag']}", flush=True)
            finally:
                ChannelModel.calculate_path_loss = original_pl

    out_path = ROOT / "artifacts/legacy_5g/logs" / "perturb_B_blockage.json"
    out_path.write_text(json.dumps(out, indent=1, default=str),
                        encoding="utf-8")
    print(f"\nevidence -> {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
