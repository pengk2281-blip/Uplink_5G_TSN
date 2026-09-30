"""P101b (2026-08-26): Fig.8 G4b stream-coupling forensics.

CONTEXT. P101 stage B (figures=6,7,8, one process, seed 42) produced
Fig.8 heavy_beta gb_eff = 13.87 vs the R78-registered 13.53 (G4b band
13.53 +/- 0.3 -> miss by 0.04pp). Heavy physics params are code-identical
(git diff: only the light branch of _set_calibration_params changed) and
heavy model files are untouched (timestamps pre-P101), yet Fig.8 heavy
drifted while Fig.6/7 heavy reproduced EXACTLY (G4a 110.56/46.46).

MECHANISM HYPOTHESIS. run_fig8_schemes lacks the R67c post-scheme RNG
restore that run_5g_side_comparison has: after the last access scheme
(gb_enhanced) the global np.random stream is left advanced by the
gb_enhanced draws. Scenario sections share one process stream, so ANY
change in the light sections (retrained agents + literal physics) or in
the process prefix (stage B ran Fig.6/7 first; the R78 registration ran
figures=8 alone) shifts the stream entering the heavy sections -> heavy
gets a different, equally valid random realization. The 0.34pp gb_eff
shift is a ratio amplification of tiny absolute shifts
(dMCG=-0.24%, dProp=+0.06%).

PROBE (B0). Replicate the R78 r76b_fig8_rerun process EXACTLY:
  - monkeypatch _set_calibration_params back to the old branchy version
    (verbatim from git HEAD, commit 87e8008 minus the P101 diff)
  - temp models dir: backup_pre_p101 light models (the r76b retrain
    outputs that run loaded) + current heavy models (untouched since R78)
  - seed_all(42), then run_fig8_schemes in the main() fig8 order
    (light-beta, light-poisson, heavy-beta, heavy-poisson), 1000sf x 10
    runs, agent track, calibration config_track.
For figures=8 the original process consumed no RNG between seed_all and
the fig8 loop (verified: config assembly + pickle merge only), so this
probe reproduces the R78 RNG stream bit-for-bit.

VERDICT RULE (pre-registered here before running):
  PASS  = all four gb_eff reproduce the R78-registered values
          (p99 caliber) within 0.005pp  -> pipeline deterministic,
          heavy miss fully attributed to stream coupling (no regression).
  FAIL  = any scenario deviates -> investigate; the stream-coupling
          story is incomplete and G4b's miss may be real.
Writes artifacts/legacy_5g/logs/p101b_fig8_stream_forensics.json. Reads/writes NO
production files (models copied to artifacts/legacy_5g/logs/_p101b_models_oldstate/).

Run:  C:/Users/KPP/miniconda3/envs/myenv/python.exe archive/legacy_5g/tools/p101b_fig8_stream_forensics.py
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

TMP_MODELS = ROOT / "artifacts/legacy_5g/logs" / "_p101b_models_oldstate"
OUT = ROOT / "artifacts/legacy_5g/logs" / "p101b_fig8_stream_forensics.json"

# R78-registered calibration Fig.8 gb_eff (p99 caliber,
# artifacts/legacy_5g/logs/p99_fig8_paper_vs_repro.json "cal", from results pkl written by
# r76b_fig8_rerun, commit-time reference 80ef21f/R78).
R78_REGISTERED = {
    "light_beta": 10.877947869259415,
    "light_poisson": 9.234334859823532,
    "heavy_beta": 13.529170777790449,
    "heavy_poisson": 10.088054873219791,
}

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
    # light: pre-P101 (r76b retrain outputs used by r76b_fig8_rerun)
    for name in ("cmappo_light_beta.pt", "cmappo_light_poisson.pt"):
        src = ROOT / "artifacts/legacy_5g/models" / "backup_pre_p101" / name
        shutil.copy(src, TMP_MODELS / name)
        print(f"  light model: {name} <- backup_pre_p101 "
              f"(mtime {datetime.fromtimestamp(src.stat().st_mtime)})"
              )
    # heavy: current production (untouched since R78; fig1112's
    # try/finally restore preserves bytes, only mtime advanced)
    for name in ("cmappo_heavy_beta.pt", "cmappo_heavy_poisson.pt"):
        src = ROOT / "artifacts/legacy_5g/models" / name
        shutil.copy(src, TMP_MODELS / name)
        print(f"  heavy model: {name} <- artifacts/legacy_5g/models/ "
              f"(mtime {datetime.fromtimestamp(src.stat().st_mtime)})"
              )


def main() -> int:
    print("P101b B0: replicate r76b_fig8_rerun (figures=8, seed 42, "
          "old light state)")
    build_tmp_models()

    # Monkeypatch back to the R78 branchy calibration params.
    g._set_calibration_params = old_set_calibration_params

    # Replicate the original process RNG sequence: seed_all(42) then the
    # fig8 loop only (main() order: scenario outer, distribution inner).
    g.seed_all(42)
    per_scheme_means = {}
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
            per_scheme_means[key] = {
                k: float(np.mean(v)) for k, v in per_scheme.items()}

    # gb_eff (p99 caliber): 100*(Prop_AoS - MCG_AoS)/MCG_AoS
    gb_eff = {}
    for key, m in per_scheme_means.items():
        mcg, prop = m["mcg_aos_cqf"], m["proposed_aos_cqf"]
        gb_eff[key] = 100.0 * (prop - mcg) / mcg

    verdict = {}
    for key, ref in R78_REGISTERED.items():
        delta = gb_eff[key] - ref
        verdict[key] = {
            "probe": round(gb_eff[key], 4),
            "r78_registered": round(ref, 4),
            "delta_pp": round(delta, 4),
            "exact_reproduction": abs(delta) <= 0.005,
        }
    passed = all(v["exact_reproduction"] for v in verdict.values())

    out = {
        "probe": "P101b-B0 old-state replication of r76b_fig8_rerun",
        "mechanism_hypothesis": (
            "Fig.8 run_fig8_schemes lacks the R67c post-scheme RNG "
            "restore; scenario sections share the process np.random "
            "stream; changed light sections / process prefix shift the "
            "stream entering heavy sections. G4b miss = realization "
            "shift, not physics/agent regression."),
        "verdict_rule": "all four gb_eff within 0.005pp of R78 registered",
        "gb_eff": {k: round(v, 4) for k, v in gb_eff.items()},
        "per_scheme_means": {
            k: {s: round(v, 1) for s, v in m.items()}
            for k, m in per_scheme_means.items()},
        "comparison": verdict,
        "PASS": passed,
        "generated_at": datetime.now().isoformat(timespec="seconds"),
    }
    OUT.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("\n" + json.dumps(out["gb_eff"], indent=1))
    print("\n" + json.dumps(verdict, indent=1))
    print(f"\nB0 PASS (stream-coupling confirmed, no heavy regression): "
          f"{passed}")
    print(f"saved {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
