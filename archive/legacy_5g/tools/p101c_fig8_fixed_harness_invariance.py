"""P101c (2026-08-26): Fig.8 fixed-harness heavy-invariance proof (B0').

CONTEXT. R101 adopts the P101 full-knob removal AND the Fig.8 RNG
isolation fix (restore rng_state_before_schemes after the last access
scheme, mirroring R67c — see run_fig8_schemes). Under the FIXED harness
the traffic stream of every Fig.8 scenario section depends only on
seed + traffic-side draws (device positions + arrivals), never on
scheme-side draws, so heavy-section results must be INVARIANT to any
change of the light sections (agents or physics).

PROBE (B0'). Replicate the figures=8 process (seed 42, main() order
light-beta, light-poisson, heavy-beta, heavy-poisson) under the CURRENT
(fixed) harness but with the OLD light state:
  - monkeypatch _set_calibration_params back to the R78 branchy version
    (light knobs decode_strongest+9dB / filter=all / polling=1.25)
  - temp models dir: backup_pre_p101 light models + current heavy models
B1' (the production --figures 8 rerun under the new state, same fixed
harness) runs separately and writes artifacts/legacy_5g/results/paper_figures_results.pkl.

VERDICT RULE (pre-registered here before B0' runs):
  PASS  = heavy_beta and heavy_poisson per-scheme means are EXACTLY
          equal (<= 1e-6 relative) between B0' (old light state) and
          B1' (new light state)  -> heavy provably invariant to the
          light-state change under the fixed harness: positive
          zero-regression proof (G4b resolved by construction).
          Light values are EXPECTED to differ (that is the P101 subject).
  FAIL  = any heavy scheme deviates -> the isolation fix is incomplete;
          investigate before R101 registration.

Writes artifacts/legacy_5g/logs/p101c_fig8_fixed_harness_invariance.json. Reads/writes NO
production files (models copied to artifacts/legacy_5g/logs/_p101c_models_oldstate/).

Run:  C:/Users/KPP/miniconda3/envs/myenv/python.exe archive/legacy_5g/tools/p101c_fig8_fixed_harness_invariance.py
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
import shutil
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from reproduction.entrypoints import generate_paper_figures_v2 as g  # noqa: E402

TMP_MODELS = ROOT / "artifacts/legacy_5g/logs" / "_p101c_models_oldstate"
OUT = ROOT / "artifacts/legacy_5g/logs" / "p101c_fig8_fixed_harness_invariance.json"
PKL = ROOT / "artifacts/legacy_5g/results" / "paper_figures_results.pkl"

SCHEMES = ["scg_cqf", "scg_aos_cqf", "mcg_cqf", "mcg_aos_cqf",
           "proposed_cqf", "proposed_aos_cqf"]


def old_set_calibration_params(p, scenario: str) -> None:
    """Verbatim R78 version (git HEAD 87e8008, pre-P101 diff)."""
    p.gb_sic_mode = "full_sic"
    if scenario == "light":
        p.gf_collision_mode = "decode_strongest"
        p.gf_collision_sinr_margin_db = 9.0
        p.gb_failure_filter = "all"
        p.gb_polling_ctus_per_reserved_slot = 1.25
    else:  # heavy
        p.gf_collision_mode = "all_fail"
        p.gf_collision_sinr_margin_db = 0.0
        p.gb_failure_filter = "collision_only"
        p.gb_polling_ctus_per_reserved_slot = 4.0


def build_tmp_models() -> None:
    if TMP_MODELS.exists():
        shutil.rmtree(TMP_MODELS)
    TMP_MODELS.mkdir(parents=True)
    for name in ("cmappo_light_beta.pt", "cmappo_light_poisson.pt"):
        shutil.copy(ROOT / "artifacts/legacy_5g/models" / "backup_pre_p101" / name, TMP_MODELS / name)
    for name in ("cmappo_heavy_beta.pt", "cmappo_heavy_poisson.pt"):
        shutil.copy(ROOT / "artifacts/legacy_5g/models" / name, TMP_MODELS / name)
    print("  temp models: old light (backup_pre_p101) + current heavy")


def main() -> int:
    print("P101c B0': fixed harness + OLD light state "
          "(heavy-invariance proof)")
    build_tmp_models()

    # Old light state only; harness (run_fig8_schemes) stays CURRENT,
    # i.e. WITH the R101 RNG isolation fix.
    g._set_calibration_params = old_set_calibration_params

    g.seed_all(42)
    b0p = {}
    for scenario in ("light", "heavy"):
        for distribution in ("beta", "poisson"):
            key = f"{scenario}_{distribution}"
            per_scheme = g.run_fig8_schemes(
                distribution,
                scenario,
                1000,
                10,
                track="agent",
                models_dir=str(TMP_MODELS),
                config_track="calibration",
            )
            b0p[key] = {k: float(np.mean(v)) for k, v in per_scheme.items()}

    # B1' reference: production pkl fig8 (written by the --figures 8
    # rerun under the NEW state + fixed harness).
    with open(PKL, "rb") as f:
        b1p_raw = pickle_load_fig8(f)
    b1p = {
        key: {k: float(np.mean(v)) for k, v in b1p_raw[key].items()}
        for key in b0p
    }

    heavy_equal = {}
    for key in ("heavy_beta", "heavy_poisson"):
        diffs = {}
        for s in SCHEMES:
            a, b = b0p[key][s], b1p[key][s]
            diffs[s] = {
                "b0prime": round(a, 3), "b1prime": round(b, 3),
                "rel_diff": (abs(a - b) / abs(b)) if b else 0.0,
            }
        heavy_equal[key] = all(diffs[s]["rel_diff"] <= 1e-6 for s in SCHEMES)

    def gb_eff(m):
        mcg, prop = m["mcg_aos_cqf"], m["proposed_aos_cqf"]
        return 100.0 * (prop - mcg) / mcg

    out = {
        "probe": "P101c-B0' old light state under fixed harness",
        "verdict_rule": ("heavy per-scheme means EXACTLY equal "
                         "(<=1e-6 rel) between B0' and B1'"),
        "gb_eff_b0prime": {k: round(gb_eff(m), 4) for k, m in b0p.items()},
        "gb_eff_b1prime": {k: round(gb_eff(m), 4) for k, m in b1p.items()},
        "heavy_scheme_comparison": {
            k: {
                s: {"b0prime": d["b0prime"], "b1prime": d["b1prime"],
                    "rel_diff": d["rel_diff"]}
                for s, d in diffs.items()}
            for k, diffs in [(k, {s: {"b0prime": b0p[k][s],
                                       "b1prime": b1p[k][s],
                                       "rel_diff": (abs(b0p[k][s] - b1p[k][s])
                                                    / abs(b1p[k][s]))
                                       if b1p[k][s] else 0.0}
                              for s in SCHEMES})
                             for k in ("heavy_beta", "heavy_poisson")]
        },
        "heavy_invariant": heavy_equal,
        "PASS": all(heavy_equal.values()),
        "note": ("light values differ by design (P101 subject); heavy "
                 "equality is the zero-regression proof"),
        "generated_at": datetime.now().isoformat(timespec="seconds"),
    }
    OUT.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("\ngb_eff B0' (old light):", json.dumps(out["gb_eff_b0prime"]))
    print("gb_eff B1' (new light):", json.dumps(out["gb_eff_b1prime"]))
    print("heavy_invariant:", heavy_equal)
    print(f"\nP101c PASS (heavy invariant under fixed harness): {out['PASS']}")
    print(f"saved {OUT}")
    return 0


def pickle_load_fig8(f):
    import pickle
    return pickle.load(f)["fig8"]


if __name__ == "__main__":
    sys.exit(main())
