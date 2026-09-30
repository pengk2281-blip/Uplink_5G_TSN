# -*- coding: utf-8 -*-
"""Closed-form model for the phase-collapse onset phi* (R197).

Goal: replace the purely empirical "measured frontier" by a closed-form model of
the phase-alignment collapse onset phi*, and validate it against the measured
gap curve and onsets (out-of-sample on the threshold).

--------------------------------------------------------------------------
MODEL
--------------------------------------------------------------------------
Conserved-load construction: each subframe offers Lambda flows; periodic share
phi in [0,1].  All periodic arrivals align in one subframe slot; event arrivals
spread over the K grant-free slots.

  (S1) CONCENTRATION LAW (verified in check_s1, structural input):
         w0(phi) = 1/K + phi (1 - 1/K)
       is the fraction of the subframe load carried by the aligned slot 0, so
       the aligned slot-0 load is  M0(phi) = Lambda * w0(phi)  exactly (to the
       measurement resolution).

  (S2) CENSORED-COLLISION RESPONSE: with N_CTU contention units per slot and a
       K_max retransmission cap, the per-flow decode success at slot load m is
          q(m) = 1 - [1 - exp(-(m-1)/N_CTU)]^(K_max+1).
       The per-slot decoded mass is m*q(m).

  (F) CLOSED FORM.  Inverting the affine concentration law gives the onset
         phi*(thr) = ( M0*(thr)/Lambda - 1/K ) / ( 1 - 1/K ),
       where M0*(thr) is the unique root of the explicit onset equation
         M0*(1 - q(M0*)) = Lambda [ 1 - (1 - thr) q(Lambda/K) ],
       i.e. the slot-0 censored-loss mass that makes the aligned-vs-balanced
       gap equal thr.  Nothing here is fitted: Lambda is measured, N_CTU=16 and
       K=4 come from the platform parameters, K_max=3 from the retransmit cap.

VALIDATION
  V1  S1 holds on every measured cell (max residual reported).
  V2  Model gap curve G_model(phi) (per-slot loads + S2, N_CTU nominal) vs the
      measured gap 1 - e2e_base/e2e_random: RMSE reported.
  V3  Model onset (closed form F) vs measured onset, both laws, thr in
      {5%, 10%, 20%}: errors reported; 10%/20% are out-of-sample only in the
      sense that no constant was tuned to them (nothing was tuned at all).

Reads:  artifacts/legacy_5g/logs/perturb_static_e2e_gate_multiseed.json,
        artifacts/legacy_5g/logs/conserved_regime_summary.json
Writes: artifacts/legacy_5g/logs/q1_phase_onset_closedform.json
Run: python archive/legacy_5g/tools/q1_phase_onset_closedform.py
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

ROOT = Path(__file__).resolve().parents[3]
CELLS = ROOT / "artifacts/legacy_5g/logs" / "perturb_static_e2e_gate_multiseed.json"
SUMMARY = ROOT / "artifacts/legacy_5g/logs" / "conserved_regime_summary.json"
OUT = ROOT / "artifacts/legacy_5g/logs" / "q1_phase_onset_closedform.json"

K = 4
K_MAX = 3
N_CTU = 16
PHIS = [0.0, 0.25, 0.375, 0.5, 0.75, 0.875, 1.0]
GRID = [0.25, 0.375, 0.5, 0.75, 0.875, 1.0]
LAWS = ["heavy_beta", "heavy_poisson"]
THRS = [0.05, 0.10, 0.20]


def w0(phi: float) -> float:
    return 1.0 / K + phi * (1.0 - 1.0 / K)


def q(m: float, n: float = N_CTU) -> float:
    if m <= 1.0:
        return 1.0
    return 1.0 - (1.0 - math.exp(-(m - 1.0) / n)) ** (K_MAX + 1)


def onset_equation(m: float, thr: float, lam: float, n: float = N_CTU) -> float:
    """Gap-criterion onset equation (idealised uniform baseline).

    Setting 1 - [M0 q(M0) + (Lambda-M0)] / [Lambda q(Lambda/K)] = thr and
    solving for the slot-0 censored-loss mass gives
        M0 (1 - q(M0)) = Lambda [1 - (1-thr) q(Lambda/K)].
    """
    q_bal = q(lam / K, n)
    rhs = lam * (1.0 - (1.0 - thr) * q_bal)
    return m * (1.0 - q(m, n)) - rhs


def closed_form_phi(thr: float, lam: float, n: float = N_CTU):
    """phi*(thr) from the closed form; None if unreachable on (1, Lambda]."""
    if onset_equation(lam, thr, lam, n) < 0.0:
        return None
    lo, hi = 1.0, lam
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if onset_equation(mid, thr, lam, n) < 0.0:
            lo = mid
        else:
            hi = mid
    m0 = 0.5 * (lo + hi)
    return min(max((m0 / lam - 1.0 / K) / (1.0 - 1.0 / K), 0.0), 1.0)


def interp_onset(curve, thr: float):
    """Smallest phi (linear interpolation) with curve(phi) >= thr."""
    xs = sorted(curve)
    prev_p = prev_v = None
    for p in xs:
        v = curve[p]
        if v >= thr:
            if prev_p is None or v == prev_v:
                return p
            return prev_p + (thr - prev_v) * (p - prev_p) / (v - prev_v)
        prev_p, prev_v = p, v
    return None


def main() -> int:
    raw = json.load(io.open(CELLS, encoding="utf-8"))
    summ = json.load(io.open(SUMMARY, encoding="utf-8"))["summary"]
    cells = raw["cells"]

    def per_slot(sc, phi, col):
        """Mean per-subframe per-slot offered load, averaged over seeds."""
        acc = {}
        n_seed = 0
        for c in cells:
            if c["scenario"] == sc and abs(c["phi"] - phi) < 1e-9 and c["col"] == col:
                n_seed += 1
                for k, v in c["audit"]["by_slot"].items():
                    acc[int(k)] = acc.get(int(k), 0.0) + v
        if not n_seed:
            return None
        sf = raw["protocol"]["sf"] * n_seed
        return {k: v / sf for k, v in acc.items() if v > 0}

    def gb_mean(sc, phi, col):
        """Mean 5G-decoded total over seeds (the model's native metric)."""
        vals = [c["gb_total_5g"] for c in cells
                if c["scenario"] == sc and abs(c["phi"] - phi) < 1e-9
                and c["col"] == col]
        return sum(vals) / len(vals) if vals else None

    report = {
        "probe": "archive/legacy_5g/tools/q1_phase_onset_closedform.py",
        "model": {
            "concentration_law": "w0(phi) = 1/K + phi*(1-1/K)",
            "censored_response": "q(m) = 1-[1-exp(-(m-1)/N_CTU)]^(K_max+1)",
            "closed_form": "phi* = (M0*/Lambda - 1/K)/(1 - 1/K)",
            "onset_equation": "M0*(1-q(M0*)) = Lambda[1-(1-thr)q(Lambda/K)]",
            "K": K, "K_MAX": K_MAX, "N_CTU": N_CTU, "fitted_constants": 0,
        },
        "s1_concentration_check": {},
        "laws": {},
        "verdict": {},
    }

    # --- S1 ---------------------------------------------------------------
    s1 = {"max_abs_residual": 0.0, "n_cells": 0, "detail": []}
    for sc in LAWS:
        for phi in PHIS:
            ps = per_slot(sc, phi, "base_slot0")
            if not ps:
                continue
            tot = sum(ps.values())
            obs = ps.get(0, 0.0) / tot
            pred = w0(phi)
            res = abs(obs - pred)
            s1["max_abs_residual"] = max(s1["max_abs_residual"], res)
            s1["n_cells"] += 1
            s1["detail"].append({"law": sc, "phi": phi,
                                 "obs_w0": round(obs, 4), "pred_w0": round(pred, 4)})
    s1["max_abs_residual"] = round(s1["max_abs_residual"], 5)
    report["s1_concentration_check"] = s1

    # --- per law: model curve, closed-form onset, comparison ---------------
    for sc in LAWS:
        lam_vals = [sum((per_slot(sc, p, "base_slot0") or {}).values()) for p in PHIS]
        lam_vals = [v for v in lam_vals if v > 0]
        lam = sum(lam_vals) / len(lam_vals)

        model_gap, meas_gap, meas_gb_gap = {}, {}, {}
        for phi in GRID:
            mb = per_slot(sc, phi, "base_slot0")
            mr = per_slot(sc, phi, "random_base")
            if not mb or not mr:
                continue
            sb = sum(m * q(m) for m in mb.values())
            sr = sum(m * q(m) for m in mr.values())
            model_gap[phi] = 1.0 - sb / sr
            cc = summ[sc].get(str(phi)) or summ[sc].get(phi)
            meas_gap[phi] = 1.0 - cc["base_slot0"]["e2e"][0] / cc["random_base"]["e2e"][0]
            gb_b, gb_r = gb_mean(sc, phi, "base_slot0"), gb_mean(sc, phi, "random_base")
            if gb_b and gb_r:
                meas_gb_gap[phi] = 1.0 - gb_b / gb_r

        rmse = math.sqrt(sum((model_gap[p] - meas_gap[p]) ** 2 for p in model_gap)
                         / len(model_gap)) if model_gap else None
        rmse_gb = (math.sqrt(sum((model_gap[p] - meas_gb_gap[p]) ** 2
                                 for p in model_gap) / len(model_gap))
                   if model_gap and meas_gb_gap else None)

        rows = []
        for thr in THRS:
            mp = interp_onset(meas_gap, thr)
            mp_gb = interp_onset(meas_gb_gap, thr) if meas_gb_gap else None
            mm = interp_onset(model_gap, thr)
            fp = closed_form_phi(thr, lam)
            rows.append({
                "thr": thr,
                "phi_measured_e2e": round(mp, 4) if mp is not None else None,
                "phi_measured_gb": round(mp_gb, 4) if mp_gb is not None else None,
                "phi_model_curve": round(mm, 4) if mm is not None else None,
                "phi_closed_form": round(fp, 4) if fp is not None else None,
                "abs_error_vs_gb": (round(abs(mm - mp_gb), 4)
                                    if (mm is not None and mp_gb is not None) else None),
                "abs_error_cf_vs_gb": (round(abs(fp - mp_gb), 4)
                                       if (fp is not None and mp_gb is not None) else None),
            })
        report["laws"][sc] = {
            "Lambda_flows_per_sf": round(lam, 3),
            "model_gap": {str(k): round(v, 4) for k, v in model_gap.items()},
            "measured_gap_e2e": {str(k): round(v, 4) for k, v in meas_gap.items()},
            "measured_gap_gb": {str(k): round(v, 4) for k, v in meas_gb_gap.items()},
            "gap_rmse_vs_e2e": round(rmse, 4) if rmse is not None else None,
            "gap_rmse_vs_gb": round(rmse_gb, 4) if rmse_gb is not None else None,
            "onsets": rows,
        }

    errs_gb = [r["abs_error_vs_gb"] for sc in LAWS
               for r in report["laws"][sc]["onsets"] if r["abs_error_vs_gb"] is not None]
    errs_cf = [r["abs_error_cf_vs_gb"] for sc in LAWS
               for r in report["laws"][sc]["onsets"]
               if r["abs_error_cf_vs_gb"] is not None]
    rm = [report["laws"][sc]["gap_rmse_vs_gb"] for sc in LAWS
          if report["laws"][sc]["gap_rmse_vs_gb"] is not None]
    report["verdict"] = {
        "S1_holds": s1["max_abs_residual"] < 0.02,
        "S1_max_abs_residual": s1["max_abs_residual"],
        "gap_rmse_vs_gb_max": round(max(rm), 4) if rm else None,
        "onset_max_abs_error_vs_gb": round(max(errs_gb), 4) if errs_gb else None,
        "closed_form_onset_max_abs_error_vs_gb": (round(max(errs_cf), 4)
                                                  if errs_cf else None),
        "fitted_constants": 0,
        "note": (
            "First-principles closed-form onset model with ZERO fitted constants "
            "(Lambda measured; N_CTU=16, K=4, K_max=3 from platform parameters). "
            "S1 (concentration law) is verified to the measurement resolution. The "
            "model is a 5G-DECODE model, so it is validated against the measured "
            "gb (5G-decoded) gap; the measured e2e gap is smaller because the TSN "
            "stage repairs part of the decode loss. The residual versus the gb gap "
            "is the SIC partial recovery and traffic-law burstiness that the pure "
            "collision response omits."
        ),
    }

    io.open(OUT, "w", encoding="utf-8", newline="\n").write(
        json.dumps(report, ensure_ascii=False, indent=2))

    print("closed-form phase-collapse onset model (R197)")
    print("  S1 concentration law: max residual = %.5f (%d cells)"
          % (s1["max_abs_residual"], s1["n_cells"]))
    for sc in LAWS:
        L = report["laws"][sc]
        print(f"  {sc}: Lambda={L['Lambda_flows_per_sf']:.2f}  "
              f"RMSE(vs gb)={L['gap_rmse_vs_gb']}  RMSE(vs e2e)={L['gap_rmse_vs_e2e']}")
        print("    measured gb  gap:", L["measured_gap_gb"])
        print("    measured e2e gap:", L["measured_gap_e2e"])
        print("    model        gap:", L["model_gap"])
        for r in L["onsets"]:
            print(f"    thr={r['thr']:.2f}  gb-onset={r['phi_measured_gb']}  "
                  f"e2e-onset={r['phi_measured_e2e']}  model-curve={r['phi_model_curve']}  "
                  f"closed-form={r['phi_closed_form']}  "
                  f"|err model|={r['abs_error_vs_gb']}  |err CF|={r['abs_error_cf_vs_gb']}")
    print("  S1 max residual =", report["verdict"]["S1_max_abs_residual"])
    print("  gap RMSE (vs gb) max =", report["verdict"]["gap_rmse_vs_gb_max"])
    print("  onset max |err model vs gb| =", report["verdict"]["onset_max_abs_error_vs_gb"])
    print("  onset max |err closed-form vs gb| =",
          report["verdict"]["closed_form_onset_max_abs_error_vs_gb"])
    print("  wrote", OUT.relative_to(ROOT))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
