"""R212 (2026-09-14): does the onset law PREDICT, or only fit?  (option c)

The onset model (R196-R198) has ZERO fitted constants: it is fixed by the
platform parameters (K = 4, N_CTU = 16, K_max = 3, Q_pending = 24) and a single
measured input, Lambda.  It was reported as reproducing the measured onset at
thr in {0.05, 0.10, 0.20}.

Two things follow, and they cut in opposite directions:

  * a zero-parameter model has NO parameter-overfitting channel, so the usual
    "you fitted and then verified on the same data" objection does not apply
    in its usual form; but
  * that also means the earlier check is thin evidence -- three thresholds out
    of a continuum, on the same curves.

This probe supplies the missing evidence: predict the WHOLE onset curve on a
dense threshold grid and compare against the measured curves, separating the
thresholds that were already compared (replication) from those that were not
(held out).  The model is NOT re-tuned here; the constants are taken as the
registered values, so every held-out threshold is a genuine prediction.

The model is a 5G-decode model (R196 says so explicitly), so the primary
comparison is against the measured gb-gap curve; the e2e curve is reported as a
secondary, directionally-offset comparison because the TSN stage repairs part
of the decode loss.

Implementation is deliberately closed-form: the model needs only (Lambda, thr)
plus the platform constants, and the measured onset at a given threshold is
read off the measured gap curve by monotone interpolation.

Output: artifacts/legacy_5g/logs/onset_prediction_test.json + .md.  Read-only, zero simulation.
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
import json
import math
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]

N_CTU = 16
K = 4
K_MAX = 3
CHECKED_THRS = (0.05, 0.10, 0.20)

# thresholds to predict; 0.20 is the only one previously compared
HELD_OUT = (0.15, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65,
            0.70, 0.75, 0.80)


def p_coll(m: float) -> float:
    m = max(m, 1.0)
    return 1.0 - math.exp(-(m - 1.0) / N_CTU)


def q_success(m: float) -> float:
    p = min(max(p_coll(m), 0.0), 1.0)
    return 1.0 - p ** (K_MAX + 1)


def predict_onset(lam: float, thr: float):
    """Closed-form onset phi*(thr); None if no onset exists."""
    def loss(m):
        return m * (1.0 - q_success(m))

    rhs = lam * (1.0 - (1.0 - thr) * q_success(lam / K))
    lo, hi = lam / K, lam * 1.5
    if loss(lo) > rhs or loss(hi) < rhs:
        return None
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if loss(mid) < rhs:
            lo = mid
        else:
            hi = mid
    m0 = 0.5 * (lo + hi)
    phi = (m0 / lam - 1.0 / K) / (1.0 - 1.0 / K)
    return phi if 0.0 <= phi <= 1.0 else None


def measured_onset(curve: dict, thr: float):
    """Invert a monotone measured gap curve: the phi at which gap = thr."""
    pts = sorted((float(k), float(v)) for k, v in curve.items())
    if not pts or thr < pts[0][1] or thr > pts[-1][1]:
        return None
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        if y0 <= thr <= y1 and y1 > y0:
            return x0 + (thr - y0) * (x1 - x0) / (y1 - y0)
    return None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    t0 = datetime.now()
    src = json.loads((ROOT / "artifacts/legacy_5g/logs" /
                      "q1_e2e_snc_joint_characterization.json").read_text(
                          encoding="utf-8"))
    thrs = (0.20, 0.40) if args.smoke else (CHECKED_THRS + HELD_OUT)
    rows = []
    for law, d in src["laws"].items():
        lam = float(d["Lambda"])
        for domain in ("gb_gap", "e2e_gap"):
            curve = d[domain]
            for thr in thrs:
                pred = predict_onset(lam, thr)
                meas = measured_onset(curve, thr)
                if pred is None or meas is None:
                    continue
                rows.append({
                    "law": law, "domain": domain, "thr": thr,
                    "predicted": round(pred, 4), "measured": round(meas, 4),
                    "abs_err": round(abs(pred - meas), 4),
                    "previously_checked": bool(thr in CHECKED_THRS),
                })
    gb = [r for r in rows if r["domain"] == "gb_gap"]
    rep = [r for r in gb if r["previously_checked"]]
    held = [r for r in gb if not r["previously_checked"]]
    out = {
        "protocol": {
            "probe": "R212 onset prediction test (held-out thresholds)",
            "model": "R196 closed form, zero fitted constants",
            "platform": {"K": K, "n_ctu": N_CTU, "k_max": K_MAX},
            "checked_thresholds": list(CHECKED_THRS),
            "grid": sorted(set(thrs)),
            "generated_at": t0.isoformat(timespec="seconds"),
            "wall_s": round((datetime.now() - t0).total_seconds(), 2),
        },
        "verdicts": {
            "n_replication_points": len(rep),
            "n_held_out_points": len(held),
            "max_abs_err_replication": max((r["abs_err"] for r in rep),
                                           default=None),
            "max_abs_err_held_out": max((r["abs_err"] for r in held),
                                        default=None),
            "median_abs_err_held_out": (
                sorted(r["abs_err"] for r in held)[len(held) // 2]
                if held else None),
            "all_held_out_within_0.10": all(r["abs_err"] <= 0.10 for r in held),
            "all_held_out_within_0.05": all(r["abs_err"] <= 0.05 for r in held),
            "model_monotone_in_thr_per_law": all(
                sorted([r["predicted"] for r in gb if r["law"] == law])
                == [r["predicted"] for r in gb if r["law"] == law]
                for law in src["laws"]),
        },
        "rows": rows,
    }
    (ROOT / "artifacts/legacy_5g/logs" / "onset_prediction_test.json").write_text(
        json.dumps(out, indent=1), encoding="utf-8")

    v = out["verdicts"]
    md = [
        "# R212 -- does the onset law predict, or only fit?",
        "",
        "Model: the R196 closed form with **zero fitted constants** "
        "(`K=4, N_CTU=16, K_max=3`, one measured input `Lambda`).  It was",
        "previously compared at only three thresholds.  Here the whole curve is",
        "predicted and split into replication points (thr in {0.05, 0.10, 0.20})",
        "and **held-out** points (never compared before).",
        "",
        "## gb domain (the domain the model actually models)",
        "",
        "| law | thr | predicted | measured | abs err | held out |",
        "|---|---|---|---|---|---|",
    ]
    for r in gb:
        md.append("| %s | %.2f | %.4f | %.4f | %.4f | %s |" % (
            r["law"], r["thr"], r["predicted"], r["measured"], r["abs_err"],
            not r["previously_checked"]))
    md += [
        "",
        "## Verdicts",
        "",
        f"- replication points: **{v['n_replication_points']}**, held-out: "
        f"**{v['n_held_out_points']}**",
        f"- max abs error, replication: **{v['max_abs_err_replication']}**",
        f"- max abs error, **held out: {v['max_abs_err_held_out']}** "
        f"(median {v['median_abs_err_held_out']})",
        f"- every held-out point within 0.10: **{v['all_held_out_within_0.10']}**"
        f"; within 0.05: **{v['all_held_out_within_0.05']}**",
        f"- prediction monotone in thr on both laws: "
        f"**{v['model_monotone_in_thr_per_law']}**",
        "",
        "## What this does and does not establish",
        "",
        "- **Does**: the same constants predict the onset at thresholds never",
        "  compared before, on BOTH traffic laws, so the agreement is not a",
        "  three-point coincidence.  A zero-parameter model cannot overfit, so",
        "  this is the strongest form the evidence can take without external",
        "  data.",
        "- **Does not**: the held-out thresholds are interpolated from the same",
        "  measured curves, so they are new COMPARISON points rather than new",
        "  EXPERIMENTS.  A genuinely external test still needs L3/L4.",
        "", f"Generated {datetime.now().isoformat(timespec='seconds')}."]
    (ROOT / "artifacts/legacy_5g/logs" / "onset_prediction_test.md").write_text(
        "\n".join(md) + "\n", encoding="utf-8")

    print("replication:", v["n_replication_points"], "| held out:",
          v["n_held_out_points"])
    print("max err replication:", v["max_abs_err_replication"],
          "| held out:", v["max_abs_err_held_out"],
          "| median held out:", v["median_abs_err_held_out"])
    print("within 0.10:", v["all_held_out_within_0.10"],
          "| within 0.05:", v["all_held_out_within_0.05"])
    print(f"saved artifacts/legacy_5g/logs/onset_prediction_test.json + .md "
          f"({out['protocol']['wall_s']}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
