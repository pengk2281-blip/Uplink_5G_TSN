"""E6 verify-anchor recheck (roadmap D9-D12, E6) — Fig.6/7 four anchors.

Re-runs the four public Fig.6/7 cells (BeL/BeH/PoL/PoH) with the CURRENT
production pipeline and re-derives the improvement metrics with the
registered R108 caliber (beta -> peak via beta_theory_peak; poisson ->
overall), then compares each anchor against:
  (a) PAPER_TARGETS paper claims (5/15 pp PASS/WARN/FAIL; BeH qualitative:
      value > 100 % satisfies the paper wording),
  (b) the registered production anchor values (R125/R138: BeL 13.09 /
      BeH 110.56 / PoL 7.19 / PoH 47.29) -> drift pp,
  (c) the packaged production pkl (artifacts/legacy_5g/results/paper_figures_results.pkl, if
      present) -> fresh-minus-package drift pp.

TRACK: static, matching the registered production caliber (R68e adopted
fig6/7 track=static; R102 section-level RNG isolation re-anchored fig7;
R116/R117 fix production protocol check to fig67_track=static).  Seeding
choreography mirrors generate_paper_figures_v2.build_result_package
EXACTLY: seed_all(seed) once per Fig.6/7 section, then light -> heavy
inside the section sharing the stream (beta section, then reseeded
poisson section).  Cell order inside the section MATTERS (the second
cell consumes the continuing RNG stream) and is fixed here by
ANCHOR_ORDER — do not sort by dict/PAPER_TARGETS insertion order.
The agent track is NOT used for anchors (R68d: true-learning agent
overshoots BeL 22.95 / PoL 14.97 vs static 13.09 / 7.19); it is exposed
via --track agent for diagnostics only.

Read-only probe: no pkl/figure/model writes.  Evidence ->
artifacts/legacy_5g/logs/perturb_E6_verify_anchors.json.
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
import contextlib
import io
import json
import pickle
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from reproduction.entrypoints import generate_paper_figures_v2 as gp  # noqa: E402
from reproduction.assumptions import PAPER_TARGETS  # noqa: E402
from reproduction.scoring import improvement_metrics  # noqa: E402

NUM_SUBFRAMES = 1000
NUM_RUNS = 10
SEED = 42
PKL = ROOT / "artifacts/legacy_5g/results" / "paper_figures_results.pkl"

# Registered production anchors (R125 promote verify / R138 audit)
REGISTERED = {
    ("beta", "light"): 13.09,
    ("beta", "heavy"): 110.56,
    ("poisson", "light"): 7.19,
    ("poisson", "heavy"): 47.29,
}

# Fixed package order: beta section (light -> heavy), poisson section
# (light -> heavy); seed_all(42) at each section entry.
ANCHOR_ORDER = [
    ("beta", "light"),
    ("beta", "heavy"),
    ("poisson", "light"),
    ("poisson", "heavy"),
]

TOL_PASS = 5.0
TOL_WARN = 15.0


def status(dev_abs: float, qualitative: bool, value: float) -> str:
    if qualitative:
        return "PASS" if value > 100.0 else "FAIL"
    if dev_abs <= TOL_PASS:
        return "PASS"
    if dev_abs <= TOL_WARN:
        return "WARN"
    return "FAIL"


def run_cell(distribution: str, scenario: str, track: str,
             num_runs: int) -> dict:
    """One Fig.6/7 cell through the canonical figure-pipeline runner."""
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        res = gp.run_5g_for_figure(
            distribution=distribution,
            scenario=scenario,
            num_subframes=NUM_SUBFRAMES,
            num_runs=num_runs,
            track=track,
            models_dir="artifacts/legacy_5g/models",
            config_track=None,
        )
    return res


def derive(raw: dict, distribution: str, scenario: str) -> dict:
    spec = PAPER_TARGETS[(distribution, scenario)]
    metric_type = str(spec["metric"])
    peak_mode = ("beta_theory_peak" if metric_type == "peak" else "default")
    metrics = improvement_metrics(raw, peak_window_mode=peak_mode)
    metrics_paper_peak = (
        improvement_metrics(raw, peak_window_mode="paper_peak")
        if metric_type == "peak" else {})
    return {
        "metric_type": metric_type,
        "value": float(metrics[metric_type]),
        "overall": float(metrics.get("overall", 0.0)),
        "peak_beta_theory": float(metrics.get("peak", 0.0)),
        "peak_paper_peak": float(metrics_paper_peak.get("peak", 0.0)),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--num-runs", type=int, default=NUM_RUNS)
    ap.add_argument("--track", choices=("static", "agent"), default="static",
                    help="static = registered production caliber; agent is "
                         "diagnostic only (R68d overshoot)")
    ap.add_argument("--out", default="artifacts/legacy_5g/logs/perturb_E6_verify_anchors.json")
    ap.add_argument("--smoke", action="store_true",
                    help="tiny run: 1 run per case, beta_light only")
    args = ap.parse_args()
    num_runs = 1 if args.smoke else args.num_runs
    track = args.track

    t_start = time.time()
    package_metrics = {}
    if PKL.exists():
        try:
            with PKL.open("rb") as fh:
                pkg = pickle.load(fh)
            from reproduction.entrypoints import verify_results as vr
            package_metrics = vr.compute_fig67_metrics(pkg)
        except Exception as exc:
            print(f"[warn] pkl compare skipped: {exc}", file=sys.stderr)

    out = {"protocol": {
        "num_subframes": NUM_SUBFRAMES,
        "num_runs": num_runs,
        "seed": SEED,
        "track": track,
        "config_track": "calibration",
        "seeding": ("seed_all(42) per Fig.6/7 section; light -> heavy share "
                    "the section stream (mirrors build_result_package)"),
        "anchor_order": [f"{d}_{s}" for d, s in ANCHOR_ORDER],
        "peak_caliber": "beta_theory_peak for beta / default for poisson "
                        "(R108 registered)",
        "paper_targets": {f"{d}_{s}": dict(v) for (d, s), v
                          in PAPER_TARGETS.items()},
        "registered_anchors": {f"{d}_{s}": v for (d, s), v
                               in REGISTERED.items()},
        "package_pkl": str(PKL) if PKL.exists() else None,
    }, "anchors": {}}

    cases = [("beta", "light")] if args.smoke else list(ANCHOR_ORDER)
    for distribution in ("beta", "poisson"):
        block = [c for c in cases if c[0] == distribution]
        if not block:
            continue
        gp.seed_all(SEED)
        for distribution_c, scenario in block:
            spec = PAPER_TARGETS[(distribution_c, scenario)]
            metric_type = str(spec["metric"])
            target = (float(spec["target"])
                      if not spec.get("qualitative") else 100.0)
            qualitative = bool(spec.get("qualitative"))
            t0 = time.time()
            res = run_cell(distribution_c, scenario, track, num_runs)
            row = derive(res["raw"], distribution_c, scenario)
            value = row["value"]
            dev = value - target
            registered = REGISTERED[(distribution_c, scenario)]
            row.update({
                "target": target,
                "qualitative": qualitative,
                "paper_wording": spec.get("paper_wording", ""),
                "deviation_pp": dev,
                "abs_error_pp": abs(dev),
                "status_vs_paper": status(abs(dev), qualitative, value),
                "registered": registered,
                "drift_vs_registered_pp": value - registered,
            })
            pkey = f"{distribution_c}_{scenario}"
            if pkey in package_metrics:
                pv = float(package_metrics[pkey]["value"])
                row["package_value"] = pv
                row["drift_vs_package_pp"] = value - pv
            row["wall_s"] = round(time.time() - t0, 1)
            out["anchors"][pkey] = row

            print(f"{pkey:>16s} metric={metric_type:>8s} "
                  f"value={value:8.2f}  paper={target:7.2f} "
                  f"dev={dev:+7.2f}pp status={row['status_vs_paper']:>4s}  "
                  f"registered={registered:7.2f} "
                  f"drift={row['drift_vs_registered_pp']:+7.2f}pp")

    out["wall_s"] = round(time.time() - t_start, 1)
    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2),
                        encoding="utf-8")
    print(f"\ntrack={track}  wall_s={out['wall_s']}  saved -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())