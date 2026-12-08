"""Zero-Dependency Pure-Python Vector PDF Figure Generator for `v9.1` `PredVQ-RL` (Times-Roman + Adobe Symbol).

Reads locked `summary_v9_1_cert19.json`, `v9_1_dev64_gate_and_latency_summary.json`, and `summary_v7_5_cert17.json`
(for locked `5s-QMIX` learning curve) directly and emits 3 crisp, print-legible PDF 1.4 vector figures in
`paper/icc_globecom_maintrack/figures/` with automated bounding-box & marker collision assertions:
  - `fig1_tdd_tsn_timing_and_arch.pdf` (`252 x 140 pt` = `3.50 x 1.94 in`)
  - `fig2_timing_contract_and_learning.pdf` (`516 x 146 pt` = `7.17 x 2.03 in`)
  - `fig3_pareto_and_c99_latency.pdf` (`516 x 146 pt` = `7.17 x 2.03 in`)
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys
from typing import List, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.generate_icc_paper_figures_pdf import (
    PAPER_FIG_DIR,
    PureVectorPDFCanvas,
    _measure_rich_width_pt,
)
from r20_6g_tsn.std_rl.v7_5_cert17_core_and_study import V75_SUMMARY_PATH

V91_CERT19_SUMMARY = (
    ROOT / "r20_6g_tsn" / "artifacts" / "v9_1_predvq_cert19_final_20261208" / "summary_v9_1_cert19.json"
)
V91_DEV64_LAT_SUMMARY = (
    ROOT / "r20_6g_tsn" / "artifacts" / "v9_1_predvq_dev104_20261208" / "v9_1_dev64_gate_and_latency_summary.json"
)


def _build_fig1_v91(dev19: dict, out_dir: Path) -> Path:
    """Single-column (`252 x 140 pt`) cross-domain TDD-HARQ-802.1Qbv timing & risk-conditioned `PredVQ-RL` pipeline."""
    W, H = 252.0, 140.0
    c = PureVectorPDFCanvas(W, H)

    c.text(W / 2, 10.0, "5 ms TDD Uplink, Causal HARQ-TAS Survival, & PredVQ-RL", size=7.0, bold=True, anchor="middle")

    x0, x1 = 38.0, 244.0
    tmax = 10.5

    def tx(ms: float) -> float:
        return x0 + (ms / tmax) * (x1 - x0)

    y_tdd = 19.0
    c.text(35.0, y_tdd + 8.5, "NR TDD", size=6.3, bold=True, anchor="end")
    for b_idx, b_start in ((0, 0.0), (1, 5.0)):
        c.rect(tx(b_start), y_tdd, tx(b_start + 4.0) - tx(b_start), 12.0, fill="#f3f4f6", stroke="#9ca3af", width=0.6)
        c.text(
            (tx(b_start + 0.65) + tx(b_start + 4.0)) / 2,
            y_tdd + 8.5,
            f"DL/S (b+{b_idx})" if b_idx else "DL/S (Batch b)",
            size=5.8,
            color="#4b5563",
            anchor="middle",
        )
        xc = tx(b_start + 0.5)
        c.line(xc, y_tdd - 1.5, xc, y_tdd + 13.5, stroke="#dc2626", width=0.8, dash=(2.0, 1.5))
        c.text(xc + 1.5, y_tdd - 2.3, f"Cut+{b_start+0.5:.1f}", size=5.3, color="#dc2626")
        c.rect(tx(b_start + 4.0), y_tdd, tx(0.5) - tx(0.0), 12.0, fill="#bfdbfe", stroke="#1d4ed8", width=0.7)
        c.text(tx(b_start + 4.25), y_tdd + 8.5, "U_{0}", size=5.7, bold=True, color="#1e40af", anchor="middle")
        c.rect(tx(b_start + 4.5), y_tdd, tx(0.5) - tx(0.0), 12.0, fill="#fde68a", stroke="#b45309", width=0.7)
        c.text(tx(b_start + 4.75), y_tdd + 8.5, "U_{1}", size=5.7, bold=True, color="#92400e", anchor="middle")

    y_tas = 42.0
    c.text(35.0, y_tas + 8.0, "802.1Qbv", size=6.3, bold=True, anchor="end")
    c.line(x0, y_tas + 5.5, x1, y_tas + 5.5, stroke="#9ca3af", width=0.6)
    for cyc_ms in (0.0, 5.0, 10.0):
        gx = tx(cyc_ms + 0.10)
        gw = max(3.4, tx(cyc_ms + 0.42) - gx)
        c.rect(gx, y_tas, gw, 11.0, fill="#bbf7d0", stroke="#059669", width=0.7)
        c.text(gx + gw / 2, y_tas + 17.0, f"Gate {cyc_ms:.0f}ms", size=5.2, color="#047857", anchor="middle")

    c.arrow(tx(4.25), y_tdd + 12.2, tx(5.18), y_tas, color="#1d4ed8", width=0.8, head=3.0)
    c.arrow(tx(4.75), y_tdd + 12.2, tx(10.10), y_tas, color="#b45309", width=0.8, head=3.0)
    c.text(
        138.0,
        66.5,
        "U_{0} ({kappa}_{U0}=1): {pi}_{U0} multi-TB survival; U_{1} ({kappa}_{U1}=2): {tau}_{U0}=14.60 ms",
        size=5.6,
        color="#1e40af",
        anchor="middle",
    )
    c.text(
        138.0,
        74.0,
        "Risk-Cond. PredVQ: (Q_{u}'+1.4w_{p}s_{u})g_{p} + s_{u}{eta}(Q_{u}'+0.5w_{q})[{pi}_{skip}-{pi}_{p}]",
        size=5.35,
        bold=True,
        color="#92400e",
        anchor="middle",
    )

    lat32 = dev19["c99_kernel_latency_v9_1"]["32ue_congested"]
    c.line(6.0, 79.5, W - 6.0, 79.5, stroke="#e5e7eb", width=0.8)
    y_b = 84.0
    bh = 42.5
    c.rect(5.0, y_b, 75.0, bh, fill="#eff6ff", stroke="#2563eb", width=0.8)
    c.text(42.5, y_b + 9.8, "1. Contract & Risk", size=6.1, bold=True, color="#1e3a8a", anchor="middle")
    c.text(42.5, y_b + 18.5, "Contract-Only (21-d)", size=5.6, anchor="middle")
    c.text(42.5, y_b + 27.0, "SPRT + Avg-LA + Bud.", size=5.5, anchor="middle")
    c.text(42.5, y_b + 35.5, "Per-UE Risk s_{u}(b)", size=5.5, color="#4b5563", anchor="middle")

    c.arrow(80.5, y_b + bh / 2, 88.0, y_b + bh / 2, color="#374151", width=0.9, head=3.2)

    c.rect(88.5, y_b, 79.0, bh, fill="#f5f3ff", stroke="#7c3aed", width=0.8)
    c.text(128.0, y_b + 9.8, "2. PredVQ Actor (255w)", size=6.1, bold=True, color="#5b21b6", anchor="middle")
    c.text(128.0, y_b + 18.5, "Train=Deploy PredVQ", size=5.6, anchor="middle")
    c.text(128.0, y_b + 27.0, "Unified U_{1}/Skip Risk", size=5.6, bold=True, color="#6d28d9", anchor="middle")
    c.text(128.0, y_b + 35.5, "0.00% Rule Override", size=5.5, color="#4b5563", anchor="middle")

    c.arrow(168.0, y_b + bh / 2, 175.5, y_b + bh / 2, color="#374151", width=0.9, head=3.2)

    c.rect(176.0, y_b, 71.0, bh, fill="#ecfdf5", stroke="#059669", width=0.8)
    c.text(211.5, y_b + 9.8, "3. ISO C99 Kernel", size=6.1, bold=True, color="#065f46", anchor="middle")
    c.text(211.5, y_b + 18.5, f"{lat32['ctx_bytes']:,} B Static RAM", size=5.6, anchor="middle")
    c.text(211.5, y_b + 27.0, f"P99 {lat32['p99_us']:.2f} {{mu}}s (32 UE)", size=5.6, bold=True, color="#047857", anchor="middle")
    c.text(211.5, y_b + 35.5, f"Max {lat32['max_us']:.1f} {{mu}}s (0 Exc.)", size=5.5, color="#4b5563", anchor="middle")

    c.text(
        W / 2,
        135.5,
        "Risk-conditioned survival credit {to} 0-malloc C99 kernel (< 500 {mu}s budget)",
        size=5.6,
        italic=True,
        color="#4b5563",
        anchor="middle",
    )
    c.assert_no_collisions("fig1_v91", check_markers=False)
    return c.save(out_dir / "fig1_tdd_tsn_timing_and_arch.pdf")


def _build_fig2_v91(s19: dict, dev19: dict, s75: dict, out_dir: Path) -> Path:
    """Double-column (`516 x 146 pt`) Blind Multi-Contract Gains (`cfg3, cfg4`) & `5s` Learning Curves."""
    W, H = 516.0, 146.0
    c = PureVectorPDFCanvas(W, H)

    # Panel (a): Grouped Bar Chart co-reporting Nominal Async (%) & BLER20 SLA (%) on blind `cfg3` & `cfg4` (N=104)
    pb = s19["panel_b_cert19_multi_timing"]
    ax0, ay0, ax1, ay1 = 36.0, 24.0, 250.0, 118.0
    ymin_a, ymax_a = 60.0, 98.0

    for yv in (65, 75, 85, 95):
        y = ay1 - (yv - ymin_a) / (ymax_a - ymin_a) * (ay1 - ay0)
        c.line(ax0, y, ax1, y, stroke="#e5e7eb", width=0.6)
        c.text(ax0 - 3.0, y + 2.1, f"{yv}%", size=5.9, color="#374151", anchor="end")
    c.line(ax0, ay0, ax0, ay1, stroke="#374151", width=0.9)
    c.line(ax0, ay1, ax1, ay1, stroke="#374151", width=0.9)
    c.text((ax0 + ax1) / 2, ay1 + 21.0, "(a) Blind Multi-Contract Regimes (N=104, 10 Seeds)", size=6.7, bold=True, anchor="middle")

    arms_a = [
        ("PredVQ_v9_1", "PredVQ (Contract)", "#1d4ed8"),
        ("StaticContract_Alpha98", "StaticContract", "#7c3aed"),
        ("StaticClass_CPT_Only", "StaticClass", "#d97706"),
        ("HARQSlack_AnalyticTau", "HARQSlack", "#059669"),
    ]
    for si, (_, nm, col) in enumerate(arms_a):
        lx = ax0 + (si % 2) * 105.0
        ly = 5.5 + (si // 2) * 8.5
        c.rect(lx, ly - 2.2, 7.5, 4.8, fill=col)
        c.text(lx + 10.0, ly + 2.0, nm, size=5.7, bold=(si == 0), color="#1f2937")

    groups = [
        ("Mixed\nAsync", "cfg3_mixed_intraclass", "nom_async"),
        ("Mixed\nBLER20", "cfg3_mixed_intraclass", "bler20_sla"),
        ("Cont. BAT\nAsync (H2)", "cfg4_continuous_nonaligned", "nom_async"),
        ("Cont. BAT\nBLER20", "cfg4_continuous_nonaligned", "bler20_sla"),
    ]
    gw = (ax1 - ax0) / float(len(groups))
    bw = gw * 0.175
    for gi, (glbl, rg, mk) in enumerate(groups):
        gx_c = ax0 + (gi + 0.5) * gw
        for ai, (ak, _, col) in enumerate(arms_a):
            val = pb[rg][ak][mk]["mean"] * 100.0
            bx = gx_c + (ai - 1.5) * (bw + 1.1) - bw * 0.5
            yt = ay1 - (max(ymin_a, min(ymax_a, val)) - ymin_a) / (ymax_a - ymin_a) * (ay1 - ay0)
            c.rect(bx, yt, bw, max(1.5, ay1 - yt), fill=col)
            if ai == 0:
                c.text(bx + bw * 0.5, yt - 2.3, f"{val:.1f}", size=5.2, bold=True, color=col, anchor="middle")
        parts = glbl.split("\n")
        c.text(gx_c, ay1 + 8.0, parts[0], size=5.5, bold=("H2" in glbl), color="#1f2937", anchor="middle")
        c.text(
            gx_c,
            ay1 + 14.0,
            parts[1],
            size=5.3,
            bold=("H2" in glbl),
            color=("#1d4ed8" if "H2" in glbl else "#4b5563"),
            anchor="middle",
        )

    # Panel (b): 5s Validation Learning Curves (`355.2k` `PredVQ-RL` vs `600k` `5s-QMIX`)
    pvq_c = dev19["mean_predvq_v9_1_learning_curve"]
    qm_c = s75["qmix_5s_learning_curve_characterization"]["mean_qmix_5s_learning_curve"]
    bx0, by0, bx1, by1 = 286.0, 24.0, 508.0, 118.0
    xmin_b, xmax_b = 45000.0, 615000.0
    ymin_b, ymax_b = 58.0, 103.5

    for yv in (60, 70, 80, 90, 100):
        y = by1 - (yv - ymin_b) / (ymax_b - ymin_b) * (by1 - by0)
        c.line(bx0, y, bx1, y, stroke="#e5e7eb", width=0.6)
        c.text(bx0 - 3.0, y + 2.1, f"{yv}%", size=5.9, color="#374151", anchor="end")
    for xv in (60000, 200000, 355200, 480000, 600000):
        x = bx0 + (xv - xmin_b) / (xmax_b - xmin_b) * (bx1 - bx0)
        is_cut = xv == 355200
        c.line(
            x,
            by0,
            x,
            by1,
            stroke=("#2563eb" if is_cut else "#e5e7eb"),
            width=(0.95 if is_cut else 0.6),
            dash=((3.0, 2.0) if is_cut else None),
        )
        lbl = "355k (1{times})" if is_cut else f"{int(round(xv/1000.0))}k"
        c.text(x, by1 + 9.0, lbl, size=5.8, bold=is_cut, color=("#1d4ed8" if is_cut else "#374151"), anchor="middle")
    c.line(bx0, by0, bx0, by1, stroke="#374151", width=0.9)
    c.line(bx0, by1, bx1, by1, stroke="#374151", width=0.9)
    c.text((bx0 + bx1) / 2, by1 + 21.0, "(b) Training Batches ({times}1000) {to} 5 s Validation (10 Seeds)", size=6.7, bold=True, anchor="middle")

    b_series = [
        ([(float(p["train_batches"]), p["val5s_met_mean"] * 100) for p in pvq_c], "#059669", "PredVQ SLA (355k)", None),
        ([(float(p["train_batches"]), p["val5s_async_timely_mean"] * 100) for p in pvq_c], "#1d4ed8", "PredVQ Async (355k)", None),
        ([(float(p["train_batches"]), p["val5s_met_mean"] * 100) for p in qm_c], "#10b981", "5s-QMIX SLA (600k)", (3.2, 2.2)),
        ([(float(p["train_batches"]), p["val5s_async_timely_mean"] * 100) for p in qm_c], "#dc2626", "5s-QMIX Async (600k)", None),
    ]
    for si, (xy_l, col, nm, dash) in enumerate(b_series):
        pts = []
        for xv, yv in xy_l:
            xp = bx0 + (max(xmin_b, min(xmax_b, xv)) - xmin_b) / (xmax_b - xmin_b) * (bx1 - bx0)
            yp = by1 - (max(ymin_b, min(ymax_b, yv)) - ymin_b) / (ymax_b - ymin_b) * (by1 - by0)
            pts.append((xp, yp))
        c.polyline(pts, stroke=col, width=1.4, dash=dash)
        for xp, yp in pts:
            c.circle(xp, yp, 1.9, fill=col, stroke="#ffffff", width=0.45)
        lx = bx0 + (si % 2) * 112.0
        ly = 6.8 + (si // 2) * 8.5
        c.line(lx, ly, lx + 9.5, ly, stroke=col, width=1.5, dash=dash)
        c.text(lx + 12.0, ly + 2.1, nm, size=5.7, color="#1f2937")

    note_str = f"PredVQ 10/10 100% Val SLA (Final {pvq_c[-1]['val5s_async_timely_mean']*100:.2f}%) vs QMIX 1.69{{times}} budget"
    nw = _measure_rich_width_pt(note_str, 5.3) + 6.0
    c.rect(bx0 + 4.0, by1 - 13.0, nw, 10.0, fill="#ffffff", stroke="#cbd5e1", width=0.5)
    c.text(bx0 + 7.0, by1 - 5.8, note_str, size=5.3, color="#374151")
    c.assert_no_collisions("fig2_v91", check_markers=False)
    return c.save(out_dir / "fig2_timing_contract_and_learning.pdf")


def _build_fig3_v91(s19: dict, dev19: dict, out_dir: Path) -> Path:
    """Double-column (`516 x 146 pt`) `0.00%`-Override Single-Model Pareto Frontier & Paired C99 Latency."""
    W, H = 516.0, 146.0
    c = PureVectorPDFCanvas(W, H)

    pa = s19["panel_a_cert19_16ue"]
    ax0, ay0, ax1, ay1 = 34.0, 12.0, 260.0, 114.0
    xmin, xmax = 60.0, 84.5
    ymin, ymax = 63.0, 98.5

    for xv in (60, 65, 70, 75, 80):
        x = ax0 + (xv - xmin) / (xmax - xmin) * (ax1 - ax0)
        c.line(x, ay0, x, ay1, stroke="#e5e7eb", width=0.6)
        c.text(x, ay1 + 9.0, f"{xv}%", size=5.9, color="#374151", anchor="middle")
    for yv in (65, 70, 75, 80, 85, 90, 95):
        y = ay1 - (yv - ymin) / (ymax - ymin) * (ay1 - ay0)
        c.line(ax0, y, ax1, y, stroke="#e5e7eb", width=0.6)
        c.text(ax0 - 3.0, y + 2.1, f"{yv}%", size=5.9, color="#374151", anchor="end")
    c.line(ax0, ay0, ax0, ay1, stroke="#374151", width=0.9)
    c.line(ax0, ay1, ax1, ay1, stroke="#374151", width=0.9)
    c.text((ax0 + ax1) / 2, ay1 + 21.5, "(a) Blind Nominal Async (%) vs. 3-Stress SLA (%) [N=104]", size=6.6, bold=True, anchor="middle")

    def _pt(arm_nm: str) -> Tuple[float, float]:
        xv = pa[arm_nm]["nom_async"]["mean"] * 100.0
        yv = pa[arm_nm]["stress3_sla"]["mean"] * 100.0
        return (
            ax0 + (xv - xmin) / (xmax - xmin) * (ax1 - ax0),
            ay1 - (yv - ymin) / (ymax - ymin) * (ay1 - ay0),
        )

    # Single-Model 0%-override PredVQ Pareto sweep `s = 0.00..1.50`
    pvq_sweep = [
        "PredVQ_v9_1_s0.00",
        "PredVQ_v9_1_s0.30",
        "PredVQ_v9_1_s0.65",
        "PredVQ_v9_1_s1.00",
        "PredVQ_v9_1_s1.50",
    ]
    pvq_xy = [_pt(a) for a in pvq_sweep]
    c.polyline(pvq_xy, stroke="#2563eb", width=1.6)
    for xp, yp in pvq_xy:
        c.circle(xp, yp, 2.2, fill="#2563eb", stroke="#ffffff", width=0.5)
    c.text(pvq_xy[4][0] - 2.0, pvq_xy[4][1] - 4.8, "Single-Model s=1.5", size=5.2, bold=True, color="#2563eb", anchor="start")
    c.text(pvq_xy[2][0], pvq_xy[2][1] + 9.2, "s=0.65", size=5.0, color="#2563eb", anchor="middle")
    c.line(pvq_xy[0][0] + 2.4, pvq_xy[0][1] + 0.8, pvq_xy[0][0] + 7.8, pvq_xy[0][1] + 3.2, stroke="#93c5fd", width=0.55)
    c.text(pvq_xy[0][0] + 8.8, pvq_xy[0][1] + 4.4, "s=0.0 (Plain VQ)", size=5.0, color="#2563eb")

    # Retrained 4-Model NoVQ curve `lam = 2.2..8.0`
    novq_sweep = ["NoVQ_v9_1_lam2.2", "NoVQ_v9_1_lam4.0", "NoVQ_v9_1_lam6.0", "NoVQ_v9_1_lam8.0"]
    nv_xy = [_pt(a) for a in novq_sweep]
    c.polyline(nv_xy, stroke="#d97706", width=1.2, dash=(3.0, 2.0))
    for xp, yp in nv_xy:
        c.circle(xp, yp, 2.0, fill="#d97706", stroke="#ffffff", width=0.45)

    # Highlighted PredVQ Adapt s_u(b) (red diamond) + labeled comparator points
    ax_p, ay_p = _pt("PredVQ_v9_1_Adapt")
    c.diamond(ax_p, ay_p, 3.4, fill="#dc2626", stroke="#ffffff", width=0.6)
    c.line(ax_p + 3.1, ay_p - 1.4, ax_p + 8.8, ay_p - 6.2, stroke="#dc2626", width=0.6)
    c.text(ax_p + 9.8, ay_p - 5.2, "PredVQ Adapt (0% Ovr)", size=5.3, bold=True, color="#dc2626")

    pts_cfg = [
        ("HardPLC_PredVQ_v9_1", "Hard-PLC+RL", "#7c3aed", 2.2, -6.5, -6.8, "end", True),
        ("NoVQ_v9_1_lam6.0", "NoVQ ({lambda}=6)", "#b45309", 2.1, -4.0, 1.8, "end", False),
        ("NoVQ_v9_1_lam2.2", "NoVQ ({lambda}=2.2)", "#d97706", 2.1, 4.5, 2.0, "start", False),
        ("LinearIdxV91_46p", "Linear-46 RL", "#059669", 2.2, 16.0, 2.5, "start", True),
        ("CausalExact1Batch_BnB_v2", "1-Batch B&B", "#0891b2", 2.2, 12.0, 8.5, "start", True),
        ("FixedPLCPrio_PureVQDPP", "Hard-PLC+VQ-DPP", "#6b7280", 2.1, 4.2, -3.5, "start", False),
        ("QMIX_2Tier_5s_FullShell", "5s-QMIX+Shell", "#991b1b", 2.1, 4.2, 2.2, "start", False),
    ]
    for arm, lbl, col, rad, dx, dy, anc, use_ldr in pts_cfg:
        xp, yp = _pt(arm)
        if use_ldr:
            c.line(
                xp + (2.5 if dx > 0 else -2.5),
                yp,
                xp + dx - (1.2 if dx > 0 else -1.2),
                yp + dy - 1.5,
                stroke="#94a3b8",
                width=0.55,
            )
        c.circle(xp, yp, rad, fill=col, stroke="#ffffff", width=0.5)
        c.text(xp + dx, yp + dy, lbl, size=5.2, color=col, anchor=anc)

    # Panel (b): Paired Side-by-Side P99 & Max Latency Bars (`12,015 / 12,023` batches, `< 500 us` budget)
    bx0, by0, bx1, by1 = 296.0, 12.0, 508.0, 114.0
    lat = dev19["c99_kernel_latency_v9_1"]
    lmin, lmax = math.log10(0.8), math.log10(14000.0)
    for us_v, lbl_u in ((1.0, "1 {mu}s"), (10.0, "10 {mu}s"), (100.0, "100 {mu}s"), (500.0, "500 {mu}s"), (5000.0, "5 ms")):
        y = by1 - (math.log10(us_v) - lmin) / (lmax - lmin) * (by1 - by0)
        is_b = us_v == 500.0
        c.line(
            bx0,
            y,
            bx1,
            y,
            stroke=("#dc2626" if is_b else "#e5e7eb"),
            width=(1.05 if is_b else 0.6),
            dash=((3.5, 2.2) if is_b else None),
        )
        c.text(bx0 - 3.0, y + 2.1, lbl_u, size=5.8, bold=is_b, color=("#dc2626" if is_b else "#374151"), anchor="end")
    c.line(bx0, by0, bx0, by1, stroke="#374151", width=0.9)
    c.line(bx0, by1, bx1, by1, stroke="#374151", width=0.9)

    y500 = by1 - (math.log10(500.0) - lmin) / (lmax - lmin) * (by1 - by0)
    c.text(bx0 + 3.5, y500 - 3.5, "500 {mu}s Budget (0 C99 Exc.)", size=5.4, bold=True, color="#dc2626")
    c.rect(bx0 + 4.0, by0 + 1.5, 7.2, 5.0, fill="#1d4ed8")
    c.text(bx0 + 13.0, by0 + 6.0, "P99 ({mu}s)", size=5.5, bold=True, color="#1f2937")
    c.rect(bx0 + 48.0, by0 + 1.5, 7.2, 5.0, fill="#dbeafe", stroke="#1d4ed8", width=0.6)
    c.text(bx0 + 57.0, by0 + 6.0, "Max ({mu}s)", size=5.5, color="#374151")
    c.text((bx0 + bx1) / 2, by1 + 21.5, "(b) Kernel-Only P99 & Max Latency (>12,000 Batches)", size=6.6, bold=True, anchor="middle")

    lat_bars = [
        ("PredVQ C99\n(16 UE)", lat["16ue_nominal"]["p99_us"], lat["16ue_nominal"]["max_us"], "#1d4ed8", "#dbeafe"),
        ("PredVQ C99\n(32 UE)", lat["32ue_congested"]["p99_us"], lat["32ue_congested"]["max_us"], "#2563eb", "#dbeafe"),
        ("PredVQ Py\n(16 UE)", lat["16ue_nominal"]["python_eager_p99_us"], lat["16ue_nominal"]["python_eager_max_us"], "#475569", "#e2e8f0"),
        ("PredVQ Py\n(32 UE)", lat["32ue_congested"]["python_eager_p99_us"], lat["32ue_congested"]["python_eager_max_us"], "#6b7280", "#f3f4f6"),
    ]
    gw = (bx1 - bx0) / float(len(lat_bars))
    for i, (bl, p99_u, max_u, col, tint) in enumerate(lat_bars):
        xc = bx0 + (i + 0.5) * gw
        sbw = gw * 0.34
        yt = by1 - (math.log10(max(0.9, p99_u)) - lmin) / (lmax - lmin) * (by1 - by0)
        ym = by1 - (math.log10(max(0.9, min(11500.0, max_u))) - lmin) / (lmax - lmin) * (by1 - by0)
        c.rect(xc - sbw - 0.8, yt, sbw, max(1.5, by1 - yt), fill=col)
        c.rect(xc + 0.8, ym, sbw, max(1.5, by1 - ym), fill=tint, stroke=col, width=0.6)
        p_lbl = f"{p99_u:.1f}" if p99_u < 100.0 else (f"{p99_u:.0f}" if p99_u < 1000.0 else f"{p99_u/1000.0:.2f}k")
        m_lbl = f"{max_u:.1f}" if max_u < 100.0 else f"{max_u/1000.0:.1f}k"
        c.text(xc - sbw * 0.5 - 0.8, yt - 2.5, p_lbl, size=5.3, bold=True, color=col, anchor="middle")
        c.text(xc + sbw * 0.5 + 0.8, ym - 2.5, m_lbl, size=5.1, color="#4b5563", anchor="middle")
        parts_lbl = bl.split("\n")
        c.text(xc, by1 + 8.5, parts_lbl[0], size=5.4, color="#374151", anchor="middle")
        c.text(xc, by1 + 14.5, parts_lbl[1], size=5.2, color="#4b5563", anchor="middle")

    c.assert_no_collisions("fig3_v91", check_markers=True)
    return c.save(out_dir / "fig3_pareto_and_c99_latency.pdf")


def generate_v91_paper_pdf_figures(
    s19_path: Path = V91_CERT19_SUMMARY,
    dev19_path: Path = V91_DEV64_LAT_SUMMARY,
    s75_path: Path = V75_SUMMARY_PATH,
    out_dir: Path = PAPER_FIG_DIR,
) -> List[Path]:
    s19 = json.loads(s19_path.read_text(encoding="utf-8"))
    dev19 = json.loads(dev19_path.read_text(encoding="utf-8"))
    s75 = json.loads(s75_path.read_text(encoding="utf-8"))
    f1 = _build_fig1_v91(dev19, out_dir)
    f2 = _build_fig2_v91(s19, dev19, s75, out_dir)
    f3 = _build_fig3_v91(s19, dev19, out_dir)
    print(f"GENERATED V9.1 VECTOR PDF FIGURES: {f1.name}, {f2.name}, {f3.name}")
    return [f1, f2, f3]


if __name__ == "__main__":
    generate_v91_paper_pdf_figures()
