"""Camera-Ready Publication Figures (`Fig. 19` & `Fig. 20`) for `v4.6-ExactCredit-CPPO` (`CERT13`).

Includes automatic collision-free callout label nudging and enforces `assert_svg_clean_layout()`
(ZERO text overflow + ZERO pairwise text overlap) on BOTH `dev` and `cert13`!
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

from r20_6g_tsn.hetero_vq.generate_c8_figures_v4 import assert_svg_clean_layout
from r20_6g_tsn.hetero_vq.stage_c5_oarc_dynv_closure_v4 import C5_STRESS_3
from r20_6g_tsn.std_rl.stage_v46_exact_credit_successor import V46_OUT_DIR


def _esc(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _estimate_box(x: float, y: float, txt: str, fs: float, anc: str) -> Tuple[float, float, float, float]:
    w = len(txt) * fs * 0.54
    h = fs * 1.10
    if anc == "middle":
        x0, x1 = x - 0.5 * w, x + 0.5 * w
    elif anc == "end":
        x0, x1 = x - w, x
    else:
        x0, x1 = x, x + w
    return (x0, y - 0.85 * h, x1, y + 0.25 * h)


def _boxes_overlap(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float], pad: float = 3.0) -> bool:
    return not (a[2] + pad <= b[0] or b[2] + pad <= a[0] or a[3] + pad <= b[1] or b[3] + pad <= a[1])


def _place_collision_free(
    candidates: List[Tuple[float, float, str, float, str, str, Tuple[Tuple[float, float, str], ...]]],
    bounds: Tuple[float, float, float, float],
    existing_boxes: List[Tuple[float, float, float, float]],
) -> List[Tuple[float, float, float, float, str, float, str, str]]:
    """Deterministically place callout labels without clipping `bounds` or overlapping any existing label."""
    placed = []
    used = list(existing_boxes)
    bx0, by0, bx1, by1 = bounds
    fallback_offsets = (
        (10, -10, "start"), (-10, -10, "end"), (10, 14, "start"), (-10, 14, "end"),
        (0, -16, "middle"), (0, 20, "middle"), (14, -22, "start"), (-14, -22, "end"),
        (14, 24, "start"), (-14, 24, "end"), (0, -28, "middle"), (0, 32, "middle"),
    )
    for px, py, txt, fs, col, weight, prefs in candidates:
        chosen = None
        for dx, dy, anc in tuple(prefs) + fallback_offsets:
            tx, ty = px + dx, py + dy
            box = _estimate_box(tx, ty, txt, fs, anc)
            if box[0] < bx0 + 4 or box[2] > bx1 - 4 or box[1] < by0 + 4 or box[3] > by1 - 4:
                continue
            if any(_boxes_overlap(box, ub, pad=3.5) for ub in used):
                continue
            chosen = (px, py, tx, ty, txt, fs, anc, col, weight, box)
            break
        if chosen is None:
            dx, dy, anc = prefs[0] if prefs else (10, -10, "start")
            tx = max(bx0 + 6, min(bx1 - 6, px + dx))
            ty = max(by0 + 16, min(by1 - 6, py + dy))
            box = _estimate_box(tx, ty, txt, fs, anc)
            chosen = (px, py, tx, ty, txt, fs, anc, col, weight, box)
        used.append(chosen[9])
        placed.append(chosen[:8])
    return placed


def generate_fig19(summary: dict, out_svg: Path) -> None:
    """Fig. 19: (a) 3-Generation & Complete `r=2..5` 2D Pareto Frontier; (b) Unified 7-Way LOO & Prop. 1 `k=1..8x`."""
    ind = summary["indist_3reg"]
    sh = summary["shifts"]
    p1c = summary["prop1_ood_logit_curve"]
    ph = summary["phase"].upper()
    n_ep = summary["n_episodes"]

    def s3(arm: str) -> float:
        return sum(sh[rg][arm]["all_slas_met_frac_mean"] for rg in C5_STRESS_3) / 3.0 * 100.0

    def asy(arm: str) -> float:
        return ind[arm]["async_event_rate_mean"] * 100.0

    W, H = 1280, 560
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="640" y="28" text-anchor="middle" font-family="Arial,sans-serif" font-size="16" font-weight="bold" fill="#111827">Fig. 19: v4.6 EC-CPPO-PID ({ph}, N={n_ep}) — (a) 3-Generation 2D Pareto Frontier; (b) 7-Way LOO &amp; Prop. 1 Surge</text>',
    ]

    # ---- Panel (a): 2D Pareto (x = Async 48..84%, y = 3-Stress 60..98%) ----
    px0, py0, pw, ph_h = 72, 62, 540, 420
    x_min, x_max, y_min, y_max = 48.0, 84.0, 62.0, 98.0
    sx = lambda v: px0 + (v - x_min) / (x_max - x_min) * pw
    sy = lambda v: py0 + ph_h - (v - y_min) / (y_max - y_min) * ph_h

    svg.append(f'<rect x="{px0}" y="{py0}" width="{pw}" height="{ph_h}" fill="#f9fafb" stroke="#d1d5db"/>')
    svg.append(f'<text x="{px0 + pw/2}" y="{py0 - 10}" text-anchor="middle" font-family="Arial,sans-serif" font-size="12.5" font-weight="bold" fill="#1f2937">(a) Equal-Budget 2D Efficiency-Robustness Frontier (10 Seeds)</text>')

    for xv in (50, 55, 60, 65, 70, 75, 80):
        xx = sx(xv)
        svg.append(f'<line x1="{xx:.1f}" y1="{py0}" x2="{xx:.1f}" y2="{py0+ph_h}" stroke="#e5e7eb" stroke-dasharray="3,3"/>')
        svg.append(f'<text x="{xx:.1f}" y="{py0+ph_h+17}" text-anchor="middle" font-family="Arial,sans-serif" font-size="10.5" fill="#374151">{xv}%</text>')
    for yv in (65, 70, 75, 80, 85, 90, 95):
        yy = sy(yv)
        svg.append(f'<line x1="{px0}" y1="{yy:.1f}" x2="{px0+pw}" y2="{yy:.1f}" stroke="#e5e7eb" stroke-dasharray="3,3"/>')
        svg.append(f'<text x="{px0-8}" y="{yy+4:.1f}" text-anchor="end" font-family="Arial,sans-serif" font-size="10.5" fill="#374151">{yv}%</text>')
    svg.append(f'<text x="{px0+pw/2}" y="{py0+ph_h+38}" text-anchor="middle" font-family="Arial,sans-serif" font-size="11.5" fill="#111827">In-Distribution Async Timely Rate (%)</text>')
    svg.append(f'<text x="22" y="{py0+ph_h/2}" text-anchor="middle" font-family="Arial,sans-serif" font-size="11.5" fill="#111827" transform="rotate(-90 22 {py0+ph_h/2})">3-Stress Non-Saturated Mean Met (%)</text>')

    # Draw EC_CPPO DynV & Static frontiers (`r=5 -> r=2`)
    for arms, col, dash in (
        (("EC_CPPO_DynV_r5", "EC_CPPO_DynV_r4", "EC_CPPO_DynV_r3", "EC_CPPO_DynV_r2"), "#1d4ed8", ""),
        (("EC_CPPO_Static_r5", "EC_CPPO_Static_r4", "EC_CPPO_Static_r3", "EC_CPPO_Static_r2"), "#93c5fd", 'stroke-dasharray="5,3"'),
    ):
        pts = " ".join(f"{sx(asy(a)):.1f},{sy(s3(a)):.1f}" for a in arms)
        svg.append(f'<polyline points="{pts}" fill="none" stroke="{col}" stroke-width="2.4" {dash}/>')

    dots = [
        ("EC_CPPO_DynV_r5", "EC-CPPO r5 (Default)", "#1d4ed8", 6.5, "bold", ((-10, -14, "end"), (10, -14, "start"))),
        ("EC_CPPO_DynV_r3", "EC-CPPO r3 (Eff)", "#1d4ed8", 6.0, "bold", ((8, -12, "start"), (-8, -14, "end"))),
        ("EC_CPPO_DynV_r4", "EC r4", "#2563eb", 4.5, "normal", ((8, -10, "start"), (-8, -10, "end"))),
        ("EC_CPPO_DynV_r2", "EC r2", "#2563eb", 4.5, "normal", ((8, 14, "start"), (-8, 14, "end"))),
        ("EC_CPPO_Static_r5", "EC Static r5", "#60a5fa", 4.5, "normal", ((10, 14, "start"), (-10, 14, "end"))),
        ("EC_CPPO_Static_r3", "EC Static r3", "#60a5fa", 4.5, "normal", ((-10, 15, "end"), (10, 15, "start"))),
        ("CPPO_v45_DynV_r5", "v4.5 CPPO r5", "#7c3aed", 5.2, "normal", ((-10, 14, "end"), (-10, -12, "end"))),
        ("CPPO_v45_DynV_r3", "v4.5 CPPO r3", "#7c3aed", 5.2, "normal", ((10, 14, "start"), (-10, 14, "end"))),
        ("CEM_Frozen_DynV_r5", "v4 CEM r5", "#d97706", 5.2, "normal", ((-10, 14, "end"), (-10, -12, "end"))),
        ("CEM_Frozen_DynV_r3", "v4 CEM r3", "#d97706", 5.2, "normal", ((-10, -12, "end"), (10, 14, "start"))),
        ("EC_CPPO_NoVQ_DynV_r5", "NoVQ r5", "#059669", 4.8, "normal", ((-10, -10, "end"), (10, -10, "start"))),
        ("Tuned120_MLWDF_r5_native", "MLWDF r5 (120ep)", "#dc2626", 4.8, "normal", ((8, 14, "start"), (-8, 14, "end"))),
        ("CG_Type1_PF", "3GPP CG", "#4b5563", 5.2, "normal", ((8, -10, "start"), (8, 14, "start"))),
    ]
    cands = []
    for arm, lbl, col, rad, wt, prefs in dots:
        cx, cy = sx(asy(arm)), sy(s3(arm))
        svg.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{rad}" fill="{col}" stroke="#ffffff" stroke-width="1.2"/>')
        cands.append((cx, cy, lbl, 9.5, col, wt, prefs))

    placed = _place_collision_free(cands, (px0, py0, px0 + pw, py0 + ph_h), [])
    for px, py, tx, ty, txt, fs, anc, col in placed:
        if abs(tx - px) > 14 or abs(ty - py) > 16:
            svg.append(f'<line x1="{px:.1f}" y1="{py:.1f}" x2="{tx:.1f}" y2="{ty-3:.1f}" stroke="{col}" stroke-width="0.7" opacity="0.6"/>')
        fw = ' font-weight="bold"' if "EC-CPPO" in txt else ""
        svg.append(f'<text x="{tx:.1f}" y="{ty:.1f}" text-anchor="{anc}" font-family="Arial,sans-serif" font-size="{fs}"{fw} fill="{col}">{_esc(txt)}</text>')

    # ---- Panel (b) Top: 7-Way LOO Impact Bars (`EC_CPPO_DynV_r5`) + Bottom: Prop. 1 `k=1..8x` Curve ----
    bx0, by0, bw, bh = 688, 62, 552, 185
    svg.append(f'<rect x="{bx0}" y="{by0}" width="{bw}" height="{bh}" fill="#f9fafb" stroke="#d1d5db"/>')
    svg.append(f'<text x="{bx0 + bw/2}" y="{by0 - 10}" text-anchor="middle" font-family="Arial,sans-serif" font-size="12.5" font-weight="bold" fill="#1f2937">(b1) Unified 7-Way LOO Degradation from EC-CPPO r5 (pp)</text>')

    loo_bars = [
        ("-CBF (Tighten)", sh["ood_sla_tighten_pure"]["EC_LOO_NoCBF_DynV"]["all_slas_met_frac_mean"]*100 - sh["ood_sla_tighten_pure"]["EC_CPPO_DynV_r5"]["all_slas_met_frac_mean"]*100, "#dc2626"),
        ("-RL (3-Stress)", s3("Tuned120_VQDPP_r5_native") - s3("EC_CPPO_DynV_r5"), "#ea580c"),
        ("-CBF (3-Stress)", s3("EC_LOO_NoCBF_DynV") - s3("EC_CPPO_DynV_r5"), "#e11d48"),
        ("-VQ (Async)", asy("EC_CPPO_NoVQ_DynV_r5") - asy("EC_CPPO_DynV_r5"), "#059669"),
        ("-DynV (3-Stress)", s3("EC_CPPO_Static_r5") - s3("EC_CPPO_DynV_r5"), "#2563eb"),
        ("-4.30ms (3-Stress)", s3("EC_LOO_No430ms_r5") - s3("EC_CPPO_DynV_r5"), "#7c3aed"),
        ("-CRC (OLLA)", sh["phy_olla_inspired_shock"]["EC_LOO_NoCRC_r5"]["all_slas_met_frac_mean"]*100 - sh["phy_olla_inspired_shock"]["EC_CPPO_DynV_r5"]["all_slas_met_frac_mean"]*100, "#0891b2"),
    ]
    max_drop = max(20.0, max(abs(v) for _, v, _ in loo_bars) + 5.0)
    bar_x0 = bx0 + 135
    bar_w_max = bw - 200
    row_h = (bh - 18) / float(len(loo_bars))
    for i, (lbl, dv, col) in enumerate(loo_bars):
        cy = by0 + 12 + (i + 0.5) * row_h
        w_b = min(bar_w_max, abs(dv) / max_drop * bar_w_max)
        svg.append(f'<text x="{bar_x0 - 8}" y="{cy + 3.5:.1f}" text-anchor="end" font-family="Arial,sans-serif" font-size="10" fill="#1f2937">{_esc(lbl)}</text>')
        svg.append(f'<rect x="{bar_x0:.1f}" y="{cy - 7:.1f}" width="{w_b:.1f}" height="14" rx="2" fill="{col}" opacity="0.88"/>')
        svg.append(f'<text x="{bar_x0 + w_b + 6:.1f}" y="{cy + 3.5:.1f}" font-family="Arial,sans-serif" font-size="9.5" font-weight="bold" fill="{col}">{dv:+.1f} pp</text>')

    # ---- Panel (b2): Prop. 1 `k=1..8x` `BLER20` Curve ----
    cx0, cy0, cw, ch = 688, 295, 552, 187
    svg.append(f'<rect x="{cx0}" y="{cy0}" width="{cw}" height="{ch}" fill="#f9fafb" stroke="#d1d5db"/>')
    svg.append(f'<text x="{cx0 + cw/2}" y="{cy0 - 10}" text-anchor="middle" font-family="Arial,sans-serif" font-size="12.5" font-weight="bold" fill="#1f2937">(b2) Prop. 1 OOD Logit-Scale Surge (BLER20 Met%, EC-CPPO)</text>')
    ks = (1, 2, 4, 8)
    kx = lambda idx: cx0 + 46 + idx * ((cw - 92) / 3.0)
    ky = lambda v: cy0 + ch - 24 - (v - 30.0) / 72.0 * (ch - 40)
    for yv in (40, 60, 80, 100):
        yy = ky(yv)
        svg.append(f'<line x1="{cx0}" y1="{yy:.1f}" x2="{cx0+cw}" y2="{yy:.1f}" stroke="#e5e7eb" stroke-dasharray="3,3"/>')
        svg.append(f'<text x="{cx0-6}" y="{yy+3.5:.1f}" text-anchor="end" font-family="Arial,sans-serif" font-size="9.5" fill="#374151">{yv}%</text>')
    for idx, kv in enumerate(ks):
        svg.append(f'<text x="{kx(idx):.1f}" y="{cy0+ch-6}" text-anchor="middle" font-family="Arial,sans-serif" font-size="10" fill="#374151">k={kv}x</text>')

    series = [
        ("r5_bounded_tanh", "r5 V(t)*tanh", "#1d4ed8", ""),
        ("r5_linear_scaled", "r5 Linear", "#93c5fd", 'stroke-dasharray="5,3"'),
        ("r3_bounded_tanh", "r3 V(t)*tanh", "#059669", ""),
        ("r3_linear_scaled", "r3 Linear", "#dc2626", 'stroke-dasharray="5,3"'),
    ]
    for pref, lbl, col, dash in series:
        pts = [(kx(i), ky(p1c[f"{pref}_k{kv}"]["bler20_met"] * 100.0)) for i, kv in enumerate(ks)]
        svg.append(f'<polyline points="{" ".join(f"{x:.1f},{y:.1f}" for x, y in pts)}" fill="none" stroke="{col}" stroke-width="2.2" {dash}/>')
        for x, y in pts:
            svg.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.5" fill="{col}"/>')
    # Compact legend inside bottom-left of b2
    leg_items = [("r5 V*tanh", "#1d4ed8"), ("r5 Linear", "#93c5fd"), ("r3 V*tanh", "#059669"), ("r3 Linear", "#dc2626")]
    for i, (lt, lc) in enumerate(leg_items):
        lx = cx0 + 18 + i * 132
        svg.append(f'<rect x="{lx}" y="{cy0+ch+12}" width="12" height="8" fill="{lc}"/>')
        svg.append(f'<text x="{lx+16}" y="{cy0+ch+20}" font-family="Arial,sans-serif" font-size="10" fill="#1f2937">{lt}</text>')

    svg.append("</svg>")
    out_svg.parent.mkdir(parents=True, exist_ok=True)
    out_svg.write_text("\n".join(svg), encoding="utf-8")
    assert_svg_clean_layout(out_svg)


def generate_fig20(summary: dict, out_svg: Path) -> None:
    """Fig. 20: (a) 8x Sensitivity & Counterfactual Orthogonality; (b) Full ExtVal & 20/24/32 UE Transfer."""
    sens = summary["oarc_dynv_sensitivity_r5"]
    cf = summary["counterfactual_audit"]["EC_CPPO_DynV_r3"]
    ext = summary["external_validity"]
    sc = summary["cross_scale_transfer"]
    ph = summary["phase"].upper()
    n_ep = summary["n_episodes"]

    W, H = 1280, 540
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="640" y="28" text-anchor="middle" font-family="Arial,sans-serif" font-size="16" font-weight="bold" fill="#111827">Fig. 20: v4.6 EC-CPPO ({ph}, N={n_ep}) — (a) Sensitivity &amp; Orthogonal Audit; (b) ExtVal &amp; 20/24/32 UE Transfer</text>',
    ]

    # ---- Panel (a1): 8x Hyperparameter Sensitivity ----
    ax0, ay0, aw, ah = 68, 62, 548, 175
    svg.append(f'<rect x="{ax0}" y="{ay0}" width="{aw}" height="{ah}" fill="#f9fafb" stroke="#d1d5db"/>')
    svg.append(f'<text x="{ax0 + aw/2}" y="{ay0 - 10}" text-anchor="middle" font-family="Arial,sans-serif" font-size="12" font-weight="bold" fill="#1f2937">(a1) OARC-DynV 8x Sensitivity (EC-CPPO r5: Met / 3-Stress / Async)</text>')
    s_keys = list(sens.keys())
    short_k = ["g1", "g2", "g4*", "g8", "v.15", "v.70", "v1.2"]
    slot_w = (aw - 30) / float(len(s_keys))
    sy_a = lambda v: ay0 + ah - 22 - (v - 55.0) / 48.0 * (ah - 38)
    for yv in (60, 75, 90, 100):
        yy = sy_a(yv)
        svg.append(f'<line x1="{ax0}" y1="{yy:.1f}" x2="{ax0+aw}" y2="{yy:.1f}" stroke="#e5e7eb" stroke-dasharray="3,3"/>')
        svg.append(f'<text x="{ax0-6}" y="{yy+3.5:.1f}" text-anchor="end" font-family="Arial,sans-serif" font-size="9.5" fill="#374151">{yv}%</text>')
    for i, (k, sk) in enumerate(zip(s_keys, short_k)):
        r = sens[k]
        gx = ax0 + 18 + i * slot_w
        for j, (val, col) in enumerate(((r["met"]*100, "#059669"), (r["stress3"]*100, "#1d4ed8"), (r["async"]*100, "#d97706"))):
            bh_v = max(2.0, sy_a(55.0) - sy_a(val))
            svg.append(f'<rect x="{gx + j*16:.1f}" y="{sy_a(val):.1f}" width="14" height="{bh_v:.1f}" fill="{col}" opacity="0.88"/>')
        svg.append(f'<text x="{gx + 22:.1f}" y="{ay0+ah-6}" text-anchor="middle" font-family="Arial,sans-serif" font-size="9.5" fill="#374151">{sk}</text>')

    # ---- Panel (a2): Counterfactual Orthogonality (`EC_CPPO_DynV_r3`) ----
    bx0, by0, bw, bh = 68, 285, 548, 195
    svg.append(f'<rect x="{bx0}" y="{by0}" width="{bw}" height="{bh}" fill="#f9fafb" stroke="#d1d5db"/>')
    svg.append(f'<text x="{bx0 + bw/2}" y="{by0 - 10}" text-anchor="middle" font-family="Arial,sans-serif" font-size="12" font-weight="bold" fill="#1f2937">(a2) Bit-Exact Counterfactual Channel Activation (EC-CPPO r3)</text>')
    cf_rgs = [("nominal_inf", "Nominal"), ("imp_high_bler_20pct", "BLER 20%"), ("ns_bler_recover_28pct_10s", "Recov 28%"), ("ood_sla_tighten_pure", "SLA Tighten")]
    sy_c = lambda v: by0 + bh - 24 - v / 105.0 * (bh - 42)
    for yv in (0, 25, 50, 75, 100):
        yy = sy_c(yv)
        svg.append(f'<line x1="{bx0}" y1="{yy:.1f}" x2="{bx0+bw}" y2="{yy:.1f}" stroke="#e5e7eb" stroke-dasharray="3,3"/>')
        svg.append(f'<text x="{bx0-6}" y="{yy+3.5:.1f}" text-anchor="end" font-family="Arial,sans-serif" font-size="9.5" fill="#374151">{yv}%</text>')
    g_w = (bw - 32) / 4.0
    for i, (rg, lbl) in enumerate(cf_rgs):
        r = cf[rg]
        gx = bx0 + 28 + i * g_w
        vals = [(r["cbf_true_override_frac"]*100, "#dc2626"), (r["dynv_action_change_frac"]*100, "#1d4ed8")]
        for j, (v, col) in enumerate(vals):
            bar_h = max(1.5, sy_c(0) - sy_c(v))
            svg.append(f'<rect x="{gx + j*34:.1f}" y="{sy_c(v):.1f}" width="28" height="{bar_h:.1f}" fill="{col}" opacity="0.88"/>')
            svg.append(f'<text x="{gx + j*34 + 14:.1f}" y="{sy_c(v)-4:.1f}" text-anchor="middle" font-family="Arial,sans-serif" font-size="9" font-weight="bold" fill="{col}">{v:.1f}%</text>')
        svg.append(f'<text x="{gx + 30:.1f}" y="{by0+bh-7}" text-anchor="middle" font-family="Arial,sans-serif" font-size="10" fill="#1f2937">{lbl}</text>')
    svg.append(f'<rect x="{bx0+130}" y="{by0+bh+14}" width="12" height="8" fill="#dc2626"/><text x="{bx0+146}" y="{by0+bh+22}" font-family="Arial,sans-serif" font-size="10" fill="#1f2937">CBF True Override%</text>')
    svg.append(f'<rect x="{bx0+305}" y="{by0+bh+14}" width="12" height="8" fill="#1d4ed8"/><text x="{bx0+321}" y="{by0+bh+22}" font-family="Arial,sans-serif" font-size="10" fill="#1f2937">DynV Action-Change%</text>')

    # ---- Panel (b): Unified External Validity + Cross-Scale (`EC_CPPO_r5` vs `v4.5` vs `CEM_r5` vs `CG`) ----
    ex0, ey0, ew, eh = 682, 62, 558, 418
    svg.append(f'<rect x="{ex0}" y="{ey0}" width="{ew}" height="{eh}" fill="#f9fafb" stroke="#d1d5db"/>')
    svg.append(f'<text x="{ex0 + ew/2}" y="{ey0 - 10}" text-anchor="middle" font-family="Arial,sans-serif" font-size="12.5" font-weight="bold" fill="#1f2937">(b) External Validity &amp; 20/24/32 UE Transfer (r=5 Async%)</text>')

    groups = [
        ("PLC-Heavy", [ext["mix_plc_heavy"][a]["async_event_rate_mean"]*100 for a in ("EC_CPPO_DynV_r5", "CPPO_v45_DynV_r5", "CEM_Frozen_DynV_r5", "CG_Type1_PF")]),
        ("2-Hop TSN", [ext["tsn_2hop_tandem_unaligned"][a]["async_event_rate_mean"]*100 for a in ("EC_CPPO_DynV_r5", "CPPO_v45_DynV_r5", "CEM_Frozen_DynV_r5", "CG_Type1_PF")]),
        ("Multi-ICI", [ext["multicell_ici_surge"][a]["async_event_rate_mean"]*100 for a in ("EC_CPPO_DynV_r5", "CPPO_v45_DynV_r5", "CEM_Frozen_DynV_r5", "CG_Type1_PF")]),
        ("20 UE", [sc["load_20ue"][a]["nom_async"]*100 for a in ("EC_CPPO_DynV_r5", "CPPO_v45_DynV_r5", "CEM_Frozen_DynV_r5", "CG_Type1_PF")]),
        ("24 UE", [sc["bw30_24ue"][a]["nom_async"]*100 for a in ("EC_CPPO_DynV_r5", "CPPO_v45_DynV_r5", "CEM_Frozen_DynV_r5", "CG_Type1_PF")]),
        ("32 UE", [sc["bw40_32ue"][a]["nom_async"]*100 for a in ("EC_CPPO_DynV_r5", "CPPO_v45_DynV_r5", "CEM_Frozen_DynV_r5", "CG_Type1_PF")]),
    ]
    sy_e = lambda v: ey0 + eh - 30 - (v - 25.0) / 78.0 * (eh - 52)
    for yv in (30, 45, 60, 75, 90, 100):
        yy = sy_e(yv)
        svg.append(f'<line x1="{ex0}" y1="{yy:.1f}" x2="{ex0+ew}" y2="{yy:.1f}" stroke="#e5e7eb" stroke-dasharray="3,3"/>')
        svg.append(f'<text x="{ex0-6}" y="{yy+3.5:.1f}" text-anchor="end" font-family="Arial,sans-serif" font-size="9.5" fill="#374151">{yv}%</text>')
    gw_e = (ew - 28) / float(len(groups))
    cols = ("#1d4ed8", "#7c3aed", "#d97706", "#6b7280")
    for i, (glbl, vals) in enumerate(groups):
        gx = ex0 + 20 + i * gw_e
        for j, (v, col) in enumerate(zip(vals, cols)):
            bh_e = max(2.0, sy_e(25.0) - sy_e(v))
            svg.append(f'<rect x="{gx + j*16:.1f}" y="{sy_e(v):.1f}" width="14" height="{bh_e:.1f}" fill="{col}" opacity="0.9"/>')
        svg.append(f'<text x="{gx + 30:.1f}" y="{ey0+eh-10}" text-anchor="middle" font-family="Arial,sans-serif" font-size="10" fill="#1f2937">{glbl}</text>')

    for i, (lt, lc) in enumerate((("v4.6 EC-CPPO r5", "#1d4ed8"), ("v4.5 CPPO r5", "#7c3aed"), ("v4 CEM r5", "#d97706"), ("3GPP CG", "#6b7280"))):
        lx = ex0 + 18 + i * 134
        svg.append(f'<rect x="{lx}" y="{ey0+eh+14}" width="12" height="8" fill="{lc}"/>')
        svg.append(f'<text x="{lx+16}" y="{ey0+eh+22}" font-family="Arial,sans-serif" font-size="10" fill="#1f2937">{lt}</text>')

    svg.append("</svg>")
    out_svg.parent.mkdir(parents=True, exist_ok=True)
    out_svg.write_text("\n".join(svg), encoding="utf-8")
    assert_svg_clean_layout(out_svg)


def generate_all_v46_figures(phase: str = "cert13", out_dir: Path = V46_OUT_DIR) -> Tuple[Path, Path]:
    s = json.loads((out_dir / f"summary_{phase}.json").read_text(encoding="utf-8"))
    f19 = out_dir / "figures" / f"fig19_v46_ec_cppo_pareto_loo_prop1_{phase}.svg"
    f20 = out_dir / "figures" / f"fig20_v46_ec_cppo_sens_cf_extval_scale_{phase}.svg"
    generate_fig19(s, f19)
    generate_fig20(s, f20)
    print(f"Generated & zero-overflow + zero-overlap verified: {f19} {f20}", flush=True)
    return f19, f20


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("dev", "cert13"), default="cert13")
    args = parser.parse_args()
    generate_all_v46_figures(args.phase)


if __name__ == "__main__":
    main()
