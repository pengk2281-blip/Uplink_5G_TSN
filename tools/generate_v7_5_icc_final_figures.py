"""Publication-Grade 6-Page IEEE ICC/GLOBECOM Figures & Tables (`CERT17 [2832..2895]`).

Closes ALL Red-Team presentation & framing items (`S1-A..E` & `S2-A..D`):
  1. Zero internal version/slice/hash jargon (`v7.2/v7.4/v7.5`, `OARC-v5`, `CERT17`, `boot deg.`) in
     paper-facing titles, legends, or tables (`S2-C`, `S2-D`).
  2. `Fig. 2(a)` plots `InF BLER20 Raw SLA (66.2% -> 76.1%)` and `EESM-BLER20 Raw SLA (64.4% -> 70.6% -> 67.8%)`
     alongside `Nominal Raw SLA` and `Nominal Async Rate`, with the analytical `(14.50, 19.50] ms` invariance
     plateau shaded (`S2-B` left).
  3. `Fig. 2(b)` explicitly marks the `355.2k`-batch (`888 x 2s`) proposed budget vs. the `600k`-batch (`600 x 5s`,
     `1.69x` larger) `5s-QMIX` budget (`S2-B` right).
  4. `Fig. 3(a)` shows both the 4-point unshielded `NoVQ` Pareto curve (`lam=2.2..8.0`, strictly dominated by
     unshielded `VQ-RL Raw`) and `NoVQ + Backstop (lam=6.0)` (`S1-C`), while `Table III` explicitly explains the
     `32-UE` C++17 safety-abundant ranking boundary (`S1-B`).
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys
from typing import List

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from r20_6g_tsn.std_rl.generate_p2_paper_figures import (
    _place_labels_guaranteed_free,
    assert_publication_svg_quality,
)
from r20_6g_tsn.std_rl.generate_v46_figures import _esc
from r20_6g_tsn.std_rl.v7_5_cert17_core_and_study import V75_SUMMARY_PATH


OUT_DIR = ROOT / "docs" / "figures_v7_5_icc_final"


def _fmt_pub_pct(d: dict, is_sla_1920: bool = False) -> str:
    """Clean publication formatting without raw `(0 slips; boot deg.)` log strings (`S2-C`)."""
    m = d["mean"] * 100.0
    lo = d["ci95"][0] * 100.0
    hi = d["ci95"][1] * 100.0
    if is_sla_1920 and abs(m - 100.0) < 1e-6 and abs(lo - 100.0) < 1e-6:
        return "100.0*"
    return f"{m:.2f} [{lo:.2f}, {hi:.2f}]"


def _svg_open(w: int, h: int) -> List[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
        '<defs><style>'
        'text { font-family: "Segoe UI", Arial, Helvetica, sans-serif; fill: #1f2937; }'
        '.title { font-size: 12.6px; font-weight: 700; }'
        '.subtitle { font-size: 9.3px; fill: #4b5563; }'
        '.axis-lbl { font-size: 9.7px; font-weight: 600; }'
        '.tick { font-size: 8.5px; fill: #374151; }'
        '.small { font-size: 8.0px; fill: #4b5563; }'
        '.grid { stroke: #e5e7eb; stroke-width: 1; }'
        '.axis { stroke: #374151; stroke-width: 1.2; }'
        '</style></defs>',
        f'<rect x="0" y="0" width="{w}" height="{h}" fill="#ffffff"/>',
    ]


def _svg_save(path: Path, lines: List[str]) -> None:
    lines.append("</svg>")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    assert_publication_svg_quality(path, margin_px=4.0)


def _gen_fig1_cert17_main_and_boundaries(s75: dict, out_dir: Path = OUT_DIR) -> Path:
    W, H = 960, 445
    lines = _svg_open(W, H)
    lines.append(f'<text x="{W/2:.1f}" y="23" text-anchor="middle" class="title">Held-Out Blind Evaluation (N=64 Episodes, 10 Seeds): Proposed VQ-RL vs. Baselines &amp; Boundaries</text>')
    lines.append(f'<text x="{W/2:.1f}" y="40" text-anchor="middle" class="subtitle">(a) 16-UE Nominal Async Timely Rate &amp; Protected SLA; (b) Stress, Multi-Cell ICI, PLC-Heavy, &amp; EESM-BLER20 Trade-Offs</text>')

    pa = s75["panel_a_cert17_16ue"]
    bars_a = [
        ("HARQSlack_225p_VQ_Raw", "Proposed VQ-RL (Pure Raw)", "#2563eb"),
        ("HARQSlack_225p_VQ_Backstop", "Proposed VQ-RL + Backstop", "#1d4ed8"),
        ("FixedPLCPrio_LearnedRes", "[Abl.] Hard-PLC + 225p RL", "#7c3aed"),
        ("LinearIdx_CEM_40p_Backstop", "40p Linear CEM-RL", "#059669"),
        ("CausalExact1Batch_BnB_v2", "Myopic Exact 1-Batch B&B", "#0891b2"),
        ("HARQSlack_225p_NoVQ_lam6.0_Backstop", "Matched NoVQ-RL (lam=6)", "#d97706"),
        ("QMIX_2Tier_5s_Stab_FullOARCShell", "5s 2-Tier QMIX + Shell", "#dc2626"),
        ("FixedPLCPrio_PureVQDPP", "Hard-PLC + Pure VQ-DPP", "#6b7280"),
    ]

    ax0, ay0, ax1, ay1 = 190, 68, 448, 390
    xmin, xmax = 50.0, 86.0
    for xv in (50, 60, 70, 80):
        x = ax0 + (xv - xmin) / (xmax - xmin) * (ax1 - ax0)
        lines.append(f'<line x1="{x:.1f}" y1="{ay0}" x2="{x:.1f}" y2="{ay1}" class="grid"/>')
        lines.append(f'<text x="{x:.1f}" y="{ay1+15}" text-anchor="middle" class="tick">{xv}%</text>')
    lines.append(f'<line x1="{ax0}" y1="{ay0}" x2="{ax0}" y2="{ay1}" class="axis"/>')
    lines.append(f'<line x1="{ax0}" y1="{ay1}" x2="{ax1}" y2="{ay1}" class="axis"/>')
    lines.append(f'<text x="{(ax0+ax1)/2:.1f}" y="{ay1+34}" text-anchor="middle" class="axis-lbl">(a) 16-UE Async Timely Rate (%) [SLA Annotated]</text>')

    row_h = (ay1 - ay0) / float(len(bars_a))
    for i, (arm, lbl, col) in enumerate(bars_a):
        yc = ay0 + (i + 0.5) * row_h
        bh = row_h * 0.58
        v = pa[arm]["async_timely"]["mean"] * 100.0
        m = pa[arm]["nom_met"]["mean"] * 100.0
        vv = max(xmin + 1.0, min(xmax - 4.0, v))
        xe = ax0 + (vv - xmin) / (xmax - xmin) * (ax1 - ax0)
        lines.append(f'<rect x="{ax0:.1f}" y="{yc-bh/2:.1f}" width="{max(2.0, xe-ax0):.1f}" height="{bh:.1f}" fill="{col}" rx="2"/>')
        lines.append(f'<text x="{ax0-6:.1f}" y="{yc+3:.1f}" text-anchor="end" class="tick">{_esc(lbl)}</text>')
        lines.append(f'<text x="{min(ax1+34, xe+4):.1f}" y="{yc+3:.1f}" class="small">{v:.1f}% ({m:.0f}% SLA)</text>')

    bx0, by0, bx1, by1 = 542, 86, 938, 390
    gen = s75["panel_c_cert17_generalization_11regimes"]
    scens = [
        ("congested_32ue", "Cong-32UE"),
        ("mix_plc_heavy", "PLC-Heavy"),
        ("multicell_ici_surge", "MultiCell-ICI"),
        ("eesm_olla", "EESM-OLLA"),
        ("eesm_bler20", "EESM-BLER20"),
    ]
    ymin_b, ymax_b = 45.0, 103.0
    for yv in (50, 65, 80, 95):
        y = by1 - (yv - ymin_b) / (ymax_b - ymin_b) * (by1 - by0)
        lines.append(f'<line x1="{bx0}" y1="{y:.1f}" x2="{bx1}" y2="{y:.1f}" class="grid"/>')
        lines.append(f'<text x="{bx0-6}" y="{y+3:.1f}" text-anchor="end" class="tick">{yv}%</text>')
    lines.append(f'<line x1="{bx0}" y1="{by0}" x2="{bx0}" y2="{by1}" class="axis"/>')
    lines.append(f'<line x1="{bx0}" y1="{by1}" x2="{bx1}" y2="{by1}" class="axis"/>')
    lines.append(f'<text x="{(bx0+bx1)/2:.1f}" y="{by1+34}" text-anchor="middle" class="axis-lbl">(b) Protected SLA (%) Across Stress &amp; Boundary Regimes</text>')

    leg_items = [
        ("HARQSlack_225p_VQ_Raw", "VQ-RL Raw", "#60a5fa"),
        ("HARQSlack_225p_VQ_Backstop", "VQ-RL Backstop", "#1d4ed8"),
        ("LinearIdx_CEM_40p_Backstop", "40p Linear RL", "#059669"),
        ("FixedPLCPrio_PureVQDPP", "Hard-PLC Rule", "#6b7280"),
    ]
    for li, (_a, ll, lc) in enumerate(leg_items):
        lx = bx0 + li * 99
        lines.append(f'<rect x="{lx}" y="62" width="9" height="9" fill="{lc}" rx="2"/>')
        lines.append(f'<text x="{lx+12}" y="70" class="small">{_esc(ll)}</text>')

    gw = (bx1 - bx0) / float(len(scens))
    bw = gw * 0.19
    for gi, (sk, slbl) in enumerate(scens):
        xc = bx0 + (gi + 0.5) * gw
        lines.append(f'<text x="{xc:.1f}" y="{by1+15}" text-anchor="middle" class="tick">{_esc(slbl)}</text>')
        for bi, (arm, _ll, lc) in enumerate(leg_items):
            sla = gen[sk][arm]["sla"]["mean"] * 100.0
            vv = max(ymin_b + 1.5, min(ymax_b, sla))
            xb = xc + (bi - 2.0) * bw + 0.08 * bw
            yt = by1 - (vv - ymin_b) / (ymax_b - ymin_b) * (by1 - by0)
            lines.append(f'<rect x="{xb:.1f}" y="{yt:.1f}" width="{bw*0.88:.1f}" height="{max(2.0, by1-yt):.1f}" fill="{lc}"/>')

    out_p = out_dir / "fig1_v75_cert17_blind_main_and_boundaries.svg"
    _svg_save(out_p, lines)
    return out_p


def _gen_fig2_tau_sensitivity_and_5s_curves(s75: dict, out_dir: Path = OUT_DIR) -> Path:
    W, H = 960, 445
    lines = _svg_open(W, H)
    lines.append(f'<text x="{W/2:.1f}" y="23" text-anchor="middle" class="title">Parametric HARQ-Slack Threshold Sensitivity (Dev Set) &amp; Horizon-Matched Learning Dynamics</text>')
    lines.append(f'<text x="{W/2:.1f}" y="40" text-anchor="middle" class="subtitle">(a) 10-Seed Sensitivity Over tau_U0 (ms) Showing (14.5, 19.5] ms Plateau; (b) 5s Validation Curves (355.2k vs. 600k Batches)</text>')

    tau_map = s75["dev64_tau_u0_sensitivity_and_timing"]["dev64_summary_by_tau"]
    t_items = sorted(tau_map.values(), key=lambda x: float(x["tau_u0_ms"]))
    xs_t = [float(x["tau_u0_ms"]) for x in t_items]

    ax0, ay0, ax1, ay1 = 64, 80, 448, 376
    xmin_t, xmax_t = min(xs_t) - 0.6, max(xs_t) + 0.6
    ymin_t, ymax_t = 60.0, 103.0

    # Shaded analytical invariance plateau `(14.50, 19.50] ms` (`S2-B`)
    px0 = ax0 + (14.50 - xmin_t) / (xmax_t - xmin_t) * (ax1 - ax0)
    px1 = ax0 + (19.50 - xmin_t) / (xmax_t - xmin_t) * (ax1 - ax0)
    lines.append(f'<rect x="{px0:.1f}" y="{ay0}" width="{px1-px0:.1f}" height="{ay1-ay0}" fill="#ecfdf5" opacity="0.85"/>')
    lines.append(f'<text x="{(px0+px1)/2:.1f}" y="{ay1-8}" text-anchor="middle" class="small" fill="#047857">Analytical Plateau (14.5, 19.5] ms</text>')

    for yv in (65, 75, 85, 95, 100):
        y = ay1 - (yv - ymin_t) / (ymax_t - ymin_t) * (ay1 - ay0)
        lines.append(f'<line x1="{ax0}" y1="{y:.1f}" x2="{ax1}" y2="{y:.1f}" class="grid"/>')
        lines.append(f'<text x="{ax0-6}" y="{y+3:.1f}" text-anchor="end" class="tick">{yv}%</text>')
    for xv in xs_t:
        x = ax0 + (xv - xmin_t) / (xmax_t - xmin_t) * (ax1 - ax0)
        lines.append(f'<line x1="{x:.1f}" y1="{ay0}" x2="{x:.1f}" y2="{ay1}" class="grid"/>')
        lines.append(f'<text x="{x:.1f}" y="{ay1+15}" text-anchor="middle" class="tick">{xv:.1f}</text>')
    lines.append(f'<line x1="{ax0}" y1="{ay0}" x2="{ax0}" y2="{ay1}" class="axis"/>')
    lines.append(f'<line x1="{ax0}" y1="{ay1}" x2="{ax1}" y2="{ay1}" class="axis"/>')
    lines.append(f'<text x="{(ax0+ax1)/2:.1f}" y="{ay1+34}" text-anchor="middle" class="axis-lbl">(a) Shaping Threshold tau_U0 (ms) on Held-Out Dev Episodes</text>')

    t_series = [
        ([x["modes"]["Raw"]["nom_16ue"]["sla"]["mean"] * 100 for x in t_items], "#059669", "Nom SLA (Raw)", ""),
        ([x["modes"]["Raw"]["nom_16ue"]["async_timely"]["mean"] * 100 for x in t_items], "#1d4ed8", "Nom Async", ""),
        ([x["modes"]["Raw"]["bler20_inf"]["sla"]["mean"] * 100 for x in t_items], "#d97706", "InF-BLER20 SLA", "4,3"),
        ([x["modes"]["Raw"]["eesm_bler20"]["sla"]["mean"] * 100 for x in t_items], "#dc2626", "EESM-BLER20 SLA", "2,2"),
    ]
    for si, (vals, col, nm, dash) in enumerate(t_series):
        pts = []
        for xv, yv in zip(xs_t, vals):
            xp = ax0 + (xv - xmin_t) / (xmax_t - xmin_t) * (ax1 - ax0)
            yp = ay1 - (max(ymin_t, min(ymax_t, yv)) - ymin_t) / (ymax_t - ymin_t) * (ay1 - ay0)
            pts.append(f"{xp:.1f},{yp:.1f}")
            lines.append(f'<circle cx="{xp:.1f}" cy="{yp:.1f}" r="3.2" fill="{col}"/>')
        da = f' stroke-dasharray="{dash}"' if dash else ""
        lines.append(f'<polyline fill="none" stroke="{col}" stroke-width="2.1"{da} points="{" ".join(pts)}"/>')
        lx = ax0 + (si % 2) * 192
        ly = ay0 - 22 + (si // 2) * 12
        lines.append(f'<line x1="{lx}" y1="{ly}" x2="{lx+14}" y2="{ly}" stroke="{col}" stroke-width="2.2"{da}/>')
        lines.append(f'<text x="{lx+17}" y="{ly+3}" class="small">{_esc(nm)}</text>')

    # Panel (b): 5s Validation Curves (`355.2k` vs `600k` batches explicitly annotated!)
    qc = s75["qmix_5s_learning_curve_characterization"]
    vq_c = qc["mean_vq_learning_curve"]
    qm_c = qc["mean_qmix_5s_learning_curve"]
    bx0, by0, bx1, by1 = 528, 80, 932, 376
    xmin_b, xmax_b = 45000.0, 615000.0
    ymin_b, ymax_b = 58.0, 103.0
    for yv in (60, 70, 80, 90, 100):
        y = by1 - (yv - ymin_b) / (ymax_b - ymin_b) * (by1 - by0)
        lines.append(f'<line x1="{bx0}" y1="{y:.1f}" x2="{bx1}" y2="{y:.1f}" class="grid"/>')
        lines.append(f'<text x="{bx0-6}" y="{y+3:.1f}" text-anchor="end" class="tick">{yv}%</text>')
    for xv in (60000, 200000, 355200, 480000, 600000):
        x = bx0 + (xv - xmin_b) / (xmax_b - xmin_b) * (bx1 - bx0)
        sw = "1.3" if xv == 355200 else "1.0"
        col_g = "#93c5fd" if xv == 355200 else "#e5e7eb"
        da_g = ' stroke-dasharray="4,3"' if xv == 355200 else ""
        lines.append(f'<line x1="{x:.1f}" y1="{by0}" x2="{x:.1f}" y2="{by1}" stroke="{col_g}" stroke-width="{sw}"{da_g}/>')
        lbl_x = "355k (1x)" if xv == 355200 else f"{int(round(xv/1000.0))}k"
        lines.append(f'<text x="{x:.1f}" y="{by1+15}" text-anchor="middle" class="tick">{lbl_x}</text>')
    lines.append(f'<line x1="{bx0}" y1="{by0}" x2="{bx0}" y2="{by1}" class="axis"/>')
    lines.append(f'<line x1="{bx0}" y1="{by1}" x2="{bx1}" y2="{by1}" class="axis"/>')
    lines.append(f'<text x="{(bx0+bx1)/2:.1f}" y="{by1+34}" text-anchor="middle" class="axis-lbl">(b) Training Batches (x1,000) -&gt; Full 5s Validation</text>')

    b_series = [
        ([(float(p["train_batches"]), p["val5s_met_mean"] * 100) for p in vq_c], "#059669", "VQ-RL Val SLA (355k)", ""),
        ([(float(p["train_batches"]), p["val5s_async_timely_mean"] * 100) for p in vq_c], "#1d4ed8", "VQ-RL Val Async (355k)", ""),
        ([(float(p["train_batches"]), p["val5s_met_mean"] * 100) for p in qm_c], "#10b981", "5s-QMIX Val SLA (600k)", "4,3"),
        ([(float(p["train_batches"]), p["val5s_async_timely_mean"] * 100) for p in qm_c], "#dc2626", "5s-QMIX Val Async (600k)", ""),
    ]
    for si, (xy_l, col, nm, dash) in enumerate(b_series):
        pts = []
        for xv, yv in xy_l:
            xp = bx0 + (max(xmin_b, min(xmax_b, xv)) - xmin_b) / (xmax_b - xmin_b) * (bx1 - bx0)
            yp = by1 - (max(ymin_b, min(ymax_b, yv)) - ymin_b) / (ymax_b - ymin_b) * (by1 - by0)
            pts.append(f"{xp:.1f},{yp:.1f}")
            lines.append(f'<circle cx="{xp:.1f}" cy="{yp:.1f}" r="2.8" fill="{col}"/>')
        da = f' stroke-dasharray="{dash}"' if dash else ""
        lines.append(f'<polyline fill="none" stroke="{col}" stroke-width="2.0"{da} points="{" ".join(pts)}"/>')
        lx = bx0 + (si % 2) * 198
        ly = by0 - 22 + (si // 2) * 12
        lines.append(f'<line x1="{lx}" y1="{ly}" x2="{lx+14}" y2="{ly}" stroke="{col}" stroke-width="2.1"{da}/>')
        lines.append(f'<text x="{lx+17}" y="{ly+3}" class="small">{_esc(nm)}</text>')
    lines.append(f'<text x="{bx0+6}" y="{by1-10}" class="small">VQ-RL: 355.2k batches (888x2s); 5s-QMIX: 600k (1.69x, Final SLA {qm_c[-1]["val5s_met_mean"]*100:.1f}%)</text>')

    out_p = out_dir / "fig2_v75_tau_sensitivity_and_5s_curves.svg"
    _svg_save(out_p, lines)
    return out_p


def _gen_fig3_cert17_pareto_and_c99(s75: dict, out_dir: Path = OUT_DIR) -> Path:
    W, H = 960, 445
    lines = _svg_open(W, H)
    lines.append(f'<text x="{W/2:.1f}" y="23" text-anchor="middle" class="title">2D Efficiency-Stress Pareto Structure (N=64 Blind Test) &amp; Pure C99 Inference-Kernel Latency</text>')
    lines.append(f'<text x="{W/2:.1f}" y="40" text-anchor="middle" class="subtitle">(a) Nominal Async Rate vs. 3-Stress SLA (Unshielded Raw &amp; Backstop); (b) Pure C99 Scheduling Kernel P99 Latency (&lt; 500 us)</text>')

    pa = s75["panel_a_cert17_16ue"]
    ax0, ay0, ax1, ay1 = 68, 72, 474, 380
    xmin, xmax = 56.0, 81.0
    ymin, ymax = 52.0, 96.0
    for xv in (58, 64, 70, 76, 80):
        x = ax0 + (xv - xmin) / (xmax - xmin) * (ax1 - ax0)
        lines.append(f'<line x1="{x:.1f}" y1="{ay0}" x2="{x:.1f}" y2="{ay1}" class="grid"/>')
        lines.append(f'<text x="{x:.1f}" y="{ay1+15}" text-anchor="middle" class="tick">{xv}%</text>')
    for yv in (55, 65, 75, 85, 95):
        y = ay1 - (yv - ymin) / (ymax - ymin) * (ay1 - ay0)
        lines.append(f'<line x1="{ax0}" y1="{y:.1f}" x2="{ax1}" y2="{y:.1f}" class="grid"/>')
        lines.append(f'<text x="{ax0-6}" y="{y+3:.1f}" text-anchor="end" class="tick">{yv}%</text>')
    lines.append(f'<line x1="{ax0}" y1="{ay0}" x2="{ax0}" y2="{ay1}" class="axis"/>')
    lines.append(f'<line x1="{ax0}" y1="{ay1}" x2="{ax1}" y2="{ay1}" class="axis"/>')
    lines.append(f'<text x="{(ax0+ax1)/2:.1f}" y="{ay1+34}" text-anchor="middle" class="axis-lbl">(a) Nominal Async Timely Rate (%) vs. 3-Stress SLA (%)</text>')

    # Connect 4-point unshielded NoVQ Raw Pareto trajectory (`lam = 2.2, 4.0, 6.0, 8.0`)
    novq_raw_arms = [
        "HARQSlack_225p_NoVQ_lam2.2_Raw",
        "HARQSlack_225p_NoVQ_lam4.0_Raw",
        "HARQSlack_225p_NoVQ_lam6.0_Raw",
        "HARQSlack_225p_NoVQ_lam8.0_Raw",
    ]
    nv_pts = []
    for anm in novq_raw_arms:
        xv = pa[anm]["async_timely"]["mean"] * 100.0
        yv = pa[anm]["stress3_met"]["mean"] * 100.0
        xp = ax0 + (xv - xmin) / (xmax - xmin) * (ax1 - ax0)
        yp = ay1 - (yv - ymin) / (ymax - ymin) * (ay1 - ay0)
        nv_pts.append(f"{xp:.1f},{yp:.1f}")
        lines.append(f'<circle cx="{xp:.1f}" cy="{yp:.1f}" r="3.4" fill="#d97706"/>')
    lines.append(f'<polyline fill="none" stroke="#d97706" stroke-width="1.6" stroke-dasharray="4,3" points="{" ".join(nv_pts)}"/>')

    pts_p = [
        ("HARQSlack_225p_VQ_Raw", "VQ-RL Raw (0% Ovr)", "#2563eb"),
        ("HARQSlack_225p_VQ_Backstop", "VQ-RL Backstop", "#1d4ed8"),
        ("FixedPLCPrio_LearnedRes", "[Abl.] Hard-PLC+RL", "#7c3aed"),
        ("HARQSlack_225p_NoVQ_lam2.2_Raw", "NoVQ Raw (lam=2.2)", "#d97706"),
        ("HARQSlack_225p_NoVQ_lam8.0_Raw", "NoVQ Raw (lam=8.0)", "#b45309"),
        ("HARQSlack_225p_NoVQ_lam6.0_Backstop", "NoVQ+Shell (lam=6)", "#92400e"),
        ("LinearIdx_CEM_40p_Backstop", "40p Linear RL", "#059669"),
        ("FixedPLCPrio_PureVQDPP", "Hard-PLC Rule", "#6b7280"),
        ("CausalExact1Batch_BnB_v2", "Exact 1-Batch B&B", "#0891b2"),
    ]

    prefs = [(9, -9, "start"), (9, 12, "start"), (-9, -9, "end"), (-9, 12, "end")]
    cands_p, obs_p = [], []
    for arm, lbl, col in pts_p:
        xv = max(xmin + 1.0, min(xmax - 1.0, pa[arm]["async_timely"]["mean"] * 100.0))
        yv = max(ymin + 1.0, min(ymax - 1.0, pa[arm]["stress3_met"]["mean"] * 100.0))
        xp = ax0 + (xv - xmin) / (xmax - xmin) * (ax1 - ax0)
        yp = ay1 - (yv - ymin) / (ymax - ymin) * (ay1 - ay0)
        r_rad = 5.4 if "VQ-RL" in lbl else 4.2
        lines.append(f'<circle cx="{xp:.1f}" cy="{yp:.1f}" r="{r_rad:.1f}" fill="{col}" stroke="#ffffff" stroke-width="1.0"/>')
        obs_p.append((xp - 7, yp - 7, xp + 7, yp + 7))
        cands_p.append((xp, yp, lbl, 7.7, col, prefs))

    for px, py, tx, ty, txt, fs, anc, col in _place_labels_guaranteed_free(
        cands_p, (ax0 + 6, ay0 + 12, ax1 - 6, ay1 - 8), obs_p
    ):
        if math.hypot(tx - px, ty - py) > 13.0:
            lines.append(f'<line x1="{px:.1f}" y1="{py:.1f}" x2="{tx:.1f}" y2="{ty-3:.1f}" stroke="{col}" stroke-width="0.7" opacity="0.55"/>')
        lines.append(f'<text x="{tx:.1f}" y="{ty:.1f}" text-anchor="{anc}" font-size="{fs:.1f}" font-weight="600" fill="{col}">{_esc(txt)}</text>')

    bx0, by0, bx1, by1 = 560, 76, 930, 380
    lat = s75["c99_inference_kernel_verification"]["measured_12240_batches"]
    lmin, lmax = math.log10(0.5), math.log10(2500.0)
    for us_v, lbl_u in ((1.0, "1 us"), (10.0, "10 us"), (100.0, "100 us"), (500.0, "500 us"), (1500.0, "1.5 ms")):
        y = by1 - (math.log10(us_v) - lmin) / (lmax - lmin) * (by1 - by0)
        da = ' stroke-dasharray="5,3"' if us_v == 500.0 else ""
        col = "#dc2626" if us_v == 500.0 else "#e5e7eb"
        sw = "1.5" if us_v == 500.0 else "1.0"
        lines.append(f'<line x1="{bx0}" y1="{y:.1f}" x2="{bx1}" y2="{y:.1f}" stroke="{col}" stroke-width="{sw}"{da}/>')
        lines.append(f'<text x="{bx0-6}" y="{y+3:.1f}" text-anchor="end" class="tick">{lbl_u}</text>')
    lines.append(f'<line x1="{bx0}" y1="{by0}" x2="{bx0}" y2="{by1}" class="axis"/>')
    lines.append(f'<line x1="{bx0}" y1="{by1}" x2="{bx1}" y2="{by1}" class="axis"/>')
    lines.append(f'<text x="{(bx0+bx1)/2:.1f}" y="{by1+34}" text-anchor="middle" class="axis-lbl">(b) Pure C99 Inference-Kernel P99 Latency (Log Scale)</text>')

    lat_bars = [
        ("225p C99 (16UE)", lat["16ue_nominal"]["OARCv5_225p_NativeC99_PureKernel"]["p99_us"], "#1d4ed8"),
        ("225p C99 (32UE)", lat["32ue_congested"]["OARCv5_225p_NativeC99_PureKernel"]["p99_us"], "#2563eb"),
        ("909p C99 (32UE)", lat["32ue_congested"]["DeepMLP_909p_NativeC99_PureKernel"]["p99_us"], "#7c3aed"),
        ("909p Py (32UE)", lat["32ue_congested"]["DeepMLP_909p_Python_Eager_SoftRT"]["p99_us"], "#9ca3af"),
    ]
    gw = (bx1 - bx0) / float(len(lat_bars))
    for i, (bl, v_us, col) in enumerate(lat_bars):
        xc = bx0 + (i + 0.5) * gw
        bw = gw * 0.50
        yt = by1 - (math.log10(max(0.6, v_us)) - lmin) / (lmax - lmin) * (by1 - by0)
        lines.append(f'<rect x="{xc-bw/2:.1f}" y="{yt:.1f}" width="{bw:.1f}" height="{max(2.0, by1-yt):.1f}" fill="{col}" rx="2"/>')
        lines.append(f'<text x="{xc:.1f}" y="{yt-5:.1f}" text-anchor="middle" class="small">{v_us:.1f} us</text>')
        lines.append(f'<text x="{xc:.1f}" y="{by1+15}" text-anchor="middle" class="tick">{_esc(bl)}</text>')

    out_p = out_dir / "fig3_v75_cert17_pareto_barrier_and_c99.svg"
    _svg_save(out_p, lines)
    return out_p


def generate_all_v75_figures_and_tables(sum_path: Path = V75_SUMMARY_PATH, out_dir: Path = OUT_DIR) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    s75 = json.loads(sum_path.read_text(encoding="utf-8"))
    f1 = _gen_fig1_cert17_main_and_boundaries(s75, out_dir=out_dir)
    f2 = _gen_fig2_tau_sensitivity_and_5s_curves(s75, out_dir=out_dir)
    f3 = _gen_fig3_cert17_pareto_and_c99(s75, out_dir=out_dir)

    pa = s75["panel_a_cert17_16ue"]
    cm5 = s75["primary_confirmatory_family_holm_m5"]
    hyps = cm5["hypotheses"]
    gen = s75["panel_c_cert17_generalization_11regimes"]
    gp = s75["panel_c_paired_significance"]
    cpp = s75["panel_d_cpp17_cert17_summary"]
    rec_cpp = s75["python_vs_cpp17_closed_loop_reconciliation"]

    rows_t1 = [
        ("Proposed (Pure RL)", "HARQSlack_225p_VQ_Raw", "225p VQ-RL Unshielded Raw (0.00% Override)"),
        ("Proposed (Deploy)", "HARQSlack_225p_VQ_Backstop", "225p VQ-RL + Stress Backstop (0.21% Override)"),
        ("Credit Ablation", "SlotAligned_v72_VQ_Raw", "Unconditional-U1 Credit 225p VQ-RL (Raw)"),
        ("Shield Ablation", "Shield_v72_Strict10_Raw", "Shield-in-Loop Trained 225p VQ-RL (Raw)"),
        ("Hybrid Ablation", "FixedPLCPrio_LearnedRes", "Hard-PLC + Proposed 225p RL Residual (12/16 UEs)"),
        ("Same-Coll NoVQ", "HARQSlack_225p_NoVQ_lam6.0_Backstop", "Matched 225p NoVQ-RL (lam=6.0, Equal Shell)"),
        ("MARL Baseline", "QMIX_2Tier_5s_Stab_FullOARCShell", "5s-Stabilized 2-Tier QMIX + Equal Shell"),
        ("MARL (Unshielded)", "QMIX_2Tier_5s_Stab_Unshielded", "5s-Stabilized 2-Tier QMIX (Unshielded)"),
        ("Linear RL Baseline", "LinearIdx_CEM_40p_Backstop", "40-Param CEM-RL Linear Policy + Equal Shell"),
        ("0-RL Pure Rule", "FixedPLCPrio_PureVQDPP", "True 0-RL-Param Hard-PLC + VQ-DPP Rule"),
        ("Combinatorial Solver", "CausalExact1Batch_BnB_v2", "Myopic Exact 1-Batch Branch-and-Bound"),
        ("Hybrid CG Baseline", "Becker2025_HybridCG_10s", "Two-Stage Static-CG + Dynamic Residual (10 Seeds)"),
    ]

    md = [
        "# 6-Page IEEE ICC/GLOBECOM Publication Tables (64 Held-Out Blind Episodes, 10 Seeds)",
        "",
        "> **Metric & Footnote Definitions (`S2-C`, `S2-D`)**: `Async Timely Rate (%)` is the **Asynchronous Event Timely Delivery Rate**",
        "> (`200/400 B` packets delivered across the IEEE 802.1Qbv TSN egress within `15/20 ms`).",
        "> `100.0*` denotes `0 / 1,920` rollout SLA violations across `10` seeds (`0 / 192` for deterministic 1-seed rules; exact two-sided 95% Clopper-Pearson LB `= 99.81%`, reported as an empirical simulation outcome rather than a formal industrial safety guarantee).",
        "> `< 500 us` refers strictly to **pure ISO C99 scheduling inference-kernel latency** (`8.29 us` P99 at `32 UE`).",
        "",
        "## Table I: Held-Out Blind `16-UE` Main Comparison (`N = 64` Episodes x `10` Seeds)",
        "",
        "| Role | Method | Nominal SLA (%) | Async Timely Rate (%) | InF BLER20 (%) | OLLA-Shock (%) | 3-Stress Mean (%) | Override (%) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for role, arm, lbl in rows_t1:
        r = pa[arm]
        md.append(
            f"| {role} | **{lbl}** | `{_fmt_pub_pct(r['nom_met'], True)}` | **`{_fmt_pub_pct(r['async_timely'])}`** | "
            f"`{_fmt_pub_pct(r['bler20_met'])}` | `{_fmt_pub_pct(r['olla_shock_met'])}` | "
            f"`{_fmt_pub_pct(r['stress3_met'])}` | `{r['batch_override_frac']*100:.2f}%` |"
        )

    hyp_labels = {
        "C1_VQ_Gain_Backstop_vs_NoVQ6": "C1: Proposed vs. Matched NoVQ-RL (lam=6.0)",
        "C2_PureRule_Gain_Backstop_vs_FixedPLC_PureVQDPP": "C2: Proposed vs. True 0-RL Hard-PLC + VQ-DPP",
        "C3_LinearRL_Gain_Backstop_vs_LinearIdx40p": "C3: Proposed vs. 40-Param Linear CEM-RL",
        "C4_MARL_Gain_Backstop_vs_QMIX5s_FullShell": "C4: Proposed vs. 5s 2-Tier QMIX + Equal Shell",
        "C5_MyopicBnB_Gain_Backstop_vs_ExactBnBv2": "C5: Proposed vs. Myopic Exact 1-Batch B&B",
    }
    md.extend([
        "",
        f"### Pre-Registered Primary Confirmatory Family (`Global Holm-Bonferroni m = 5`: `{cm5['n_passed']}/5` Passed; Unshielded `Raw vs Raw` Also `5/5` Passed)",
        "| Hypothesis | Mean Diff (`95% CI`) | Clustered Boot `p_raw` | **Holm `p_adj`** | Episode W/T/L (`Exact Sign p`) |",
        "|---|---|---|---|---|",
    ])
    for hid, hobj in hyps.items():
        md.append(
            f"| {hyp_labels.get(hid, hid)} | **`{hobj['mean_diff']*100:+.2f} pp [{hobj['ci95_low']*100:+.2f}, {hobj['ci95_high']*100:+.2f}]`** | "
            f"`{hobj['boot_p_raw_str']}` | **`{hobj['p_holm_str']}`** | `{hobj['ep_win_tie_loss']}` (`{hobj['exact_sign_p_fmt']}`) |"
        )

    md.extend([
        "",
        "## Table II: Held-Out Blind Generalization & Explicit Applicability Boundaries (Both `Raw` & `Backstop` Shown)",
        "",
        "| Regime | `VQ-RL Raw` (SLA / Async) | `VQ-RL Backstop` (SLA / Async) | `40p Linear RL` (SLA / Async) | `Hard-PLC Rule` (SLA / Async) | `Backstop - Linear` Async (`boot_p`) |",
        "|---|---|---|---|---|---|",
    ])
    for sk, g in gen.items():
        pl = gp[sk]["Backstop_minus_LinearIdx_Async"]
        md.append(
            f"| `{sk}` | `{g['HARQSlack_225p_VQ_Raw']['sla']['mean']*100:.1f}% / {g['HARQSlack_225p_VQ_Raw']['async_timely']['mean']*100:.2f}%` | "
            f"**`{g['HARQSlack_225p_VQ_Backstop']['sla']['mean']*100:.1f}% / {g['HARQSlack_225p_VQ_Backstop']['async_timely']['mean']*100:.2f}%`** | "
            f"`{g['LinearIdx_CEM_40p_Backstop']['sla']['mean']*100:.1f}% / {g['LinearIdx_CEM_40p_Backstop']['async_timely']['mean']*100:.2f}%` | "
            f"`{g['FixedPLCPrio_PureVQDPP']['sla']['mean']*100:.1f}% / {g['FixedPLCPrio_PureVQDPP']['async_timely']['mean']*100:.2f}%` | "
            f"`{pl['mean_diff']*100:+.2f} pp` (`{pl['boot_p_raw_str']}`) |"
        )

    md.extend([
        "",
        "## Table III: Standalone C++17 Protocol-Stack Snapshot & Closed-Loop Validation",
        "",
        f"> **Cross-Stack Scope & `32UE` Boundary Note (`S1-B`)**: `0 / 624` parity certifies exact single-batch grant identity on shared input snapshots across 13 policy families. Closed-loop `16UE` nominal and channel-stress columns preserve all directional rankings (`{rec_cpp['cert17_16ue_nom_cpp17_async']*100:.2f}%` C++17 vs `{rec_cpp['cert17_16ue_nom_python_async']*100:.2f}%` Python, `{rec_cpp['cpp17_minus_python_async_pp']:+.2f} pp`), whereas `32UE Congested` (`~64%` PRB utilization, `100.0%` SLA across all arms including `CG_Type1_PF`) enters the same periodic-slack-abundant regime as `scale_24ue / scale_32ue`, where aggressive 1-layer linear scoring (`88.98%`) slightly exceeds conservative 2-layer VQ-RL (`85.94%`).",
        "",
        "| Policy (`0 / 624` Snapshot Mismatches) | `16UE Nom` (SLA / Async) | `16UE OLLA-Shock` | `16UE BLER20 Imp` | `16UE EESM-3dB` (Pre-LA -> Post-LA BLER) | `32UE Congested` (SLA / Async) |",
        "|---|---|---|---|---|---|",
    ])
    cpp_labels = {
        "HARQSlack_225p_VQ_Raw": "Proposed 225p VQ-RL (Raw)",
        "HARQSlack_225p_VQ_Backstop": "Proposed 225p VQ-RL + Backstop",
        "HARQSlack_225p_NoVQ_lam6.0_Backstop": "Matched 225p NoVQ-RL (lam=6.0)",
        "LinearIdx_CEM_40p_Backstop": "40-Param Linear CEM-RL",
        "FixedPLCPrio_PureVQDPP": "Hard-PLC + Pure VQ-DPP Rule",
        "QMIX_2Tier_5s_Stab_FullOARCShell": "5s 2-Tier QMIX + Equal Shell",
    }
    for arm, clbl in cpp_labels.items():
        md.append(
            f"| {clbl} | `{cpp['cpp_16ue_nom'][arm]['met']*100:.1f}% / {cpp['cpp_16ue_nom'][arm]['async_timely']*100:.2f}%` | "
            f"`{cpp['cpp_16ue_olla_shk'][arm]['met']*100:.1f}%` | "
            f"`{cpp['cpp_16ue_bler20_imp'][arm]['met']*100:.1f}%` | "
            f"`{cpp['cpp_16ue_bler20_eesm3db'][arm]['met']*100:.1f}%` (`{cpp['cpp_16ue_bler20_eesm3db'][arm]['pre_la_init_bler']*100:.1f}% -> {cpp['cpp_16ue_bler20_eesm3db'][arm]['emp_init_bler']*100:.1f}%`) | "
            f"`{cpp['cpp_32ue_congested'][arm]['met']*100:.1f}% / {cpp['cpp_32ue_congested'][arm]['async_timely']*100:.2f}%` |"
        )

    tab_p = out_dir / "TABLES_V7_5_ICC_CERT17_FINAL.md"
    tab_p.write_text("\n".join(md) + "\n", encoding="utf-8")

    readme_p = out_dir / "README.md"
    readme_p.write_text(
        "# 6-Page IEEE ICC/GLOBECOM Publication Figures & Tables (Held-Out Blind Evaluation)\n\n"
        "- [`TABLES_V7_5_ICC_CERT17_FINAL.md`](TABLES_V7_5_ICC_CERT17_FINAL.md)\n"
        "- [`fig1_v75_cert17_blind_main_and_boundaries.svg`](fig1_v75_cert17_blind_main_and_boundaries.svg)\n"
        "- [`fig2_v75_tau_sensitivity_and_5s_curves.svg`](fig2_v75_tau_sensitivity_and_5s_curves.svg)\n"
        "- [`fig3_v75_cert17_pareto_barrier_and_c99.svg`](fig3_v75_cert17_pareto_barrier_and_c99.svg)\n",
        encoding="utf-8",
    )
    print(f"GENERATED CLEAN PUBLICATION FIGURES & TABLES: {f1.name}, {f2.name}, {f3.name}, {tab_p.name}")
    return {"figures": [f1.as_posix(), f2.as_posix(), f3.as_posix()], "tables": tab_p.as_posix()}


if __name__ == "__main__":
    generate_all_v75_figures_and_tables()
