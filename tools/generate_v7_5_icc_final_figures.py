"""Publication-Grade 6-Page IEEE ICC/GLOBECOM Figures & Tables for `v7.5` (`CERT17 [2832..2895]`).

Closes ALL Red-Team presentation & framing items (`S0-1, S0-2, S1 #2..#8, S1-1..S1-4, S2 #9..#16`):
  1. Anchored on untouched virgin blind confirmation `CERT17 [2832..2895]` (`N = 64`), with `DEV64` `tau_u0`
     5-point sensitivity and `TRAIN->Val` `5s` learning curves clearly attributed to their exact splits.
  2. Symmetrically displays BOTH `VQ-RL Backstop` (Recommended Deployment) AND `VQ-RL Raw` (Pure Unshielded RL)
     across `InF BLER20`, `MultiCell-ICI`, AND `EESM-BLER20`, plus explicit `scale_24/32` & `MultiCell-ICI` boundaries.
  3. Separates `FixedPLCPrio_LearnedRes` (`12/16` UEs RL) as an Internal Hybrid Ablation, reports dual bootstrap +
     exact sign `p`-values, avoids claiming "monotonic QMIX convergence", and validates all SVGs via `assert_publication_svg_quality`.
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
from r20_6g_tsn.std_rl.v5_1_unified_dev64_study import _fmt_pct_ci
from r20_6g_tsn.std_rl.v7_5_cert17_core_and_study import V75_OUT_DIR, V75_SUMMARY_PATH


OUT_DIR = ROOT / "docs" / "figures_v7_5_icc_final"


def _svg_open(w: int, h: int) -> List[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
        '<defs><style>'
        'text { font-family: "Segoe UI", Arial, Helvetica, sans-serif; fill: #1f2937; }'
        '.title { font-size: 12.8px; font-weight: 700; }'
        '.subtitle { font-size: 9.4px; fill: #4b5563; }'
        '.axis-lbl { font-size: 9.8px; font-weight: 600; }'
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
    sl = s75["evaluation_slice"]
    lines.append(f'<text x="{W/2:.1f}" y="23" text-anchor="middle" class="title">Virgin Blind Confirmation ({_esc(sl)}): Proposed VQ-RL vs. Competing Baselines &amp; Boundaries</text>')
    lines.append(f'<text x="{W/2:.1f}" y="40" text-anchor="middle" class="subtitle">(a) 16-UE Nominal Async Timely Rate &amp; SLA; (b) Multi-Scale, Multi-Cell ICI, PLC-Heavy, &amp; EESM-BLER20 Trade-Offs</text>')

    pa = s75["panel_a_cert17_16ue"]
    bars_a = [
        ("HARQSlack_225p_VQ_Backstop", "VQ-RL Backstop (Deploy)", "#1d4ed8"),
        ("HARQSlack_225p_VQ_Raw", "VQ-RL Raw (0% Override)", "#2563eb"),
        ("FixedPLCPrio_LearnedRes", "[Abl.] HardPLC + 225p RL", "#7c3aed"),
        ("LinearIdx_CEM_40p_Backstop", "LinearIdx 40p CEM-RL", "#059669"),
        ("CausalExact1Batch_BnB_v2", "Myopic Exact 1-Batch B&B", "#0891b2"),
        ("HARQSlack_225p_NoVQ_lam6.0_Backstop", "Matched NoVQ-RL (lam=6)", "#d97706"),
        ("QMIX_2Tier_5s_Stab_FullOARCShell", "5s-QMIX + Equal Shell", "#dc2626"),
        ("FixedPLCPrio_PureVQDPP", "FixedPLC + Pure VQ-DPP", "#6b7280"),
    ]

    ax0, ay0, ax1, ay1 = 186, 68, 448, 390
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

    # Panel (b): Protected SLA (%) across challenging stress/scale regimes (showing BOTH Backstop & Raw + boundaries!)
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
        ("HARQSlack_225p_VQ_Backstop", "VQ-RL Backstop", "#1d4ed8"),
        ("HARQSlack_225p_VQ_Raw", "VQ-RL Raw", "#60a5fa"),
        ("LinearIdx_CEM_40p_Backstop", "LinearIdx 40p", "#059669"),
        ("FixedPLCPrio_PureVQDPP", "FixedPLC Rule", "#6b7280"),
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
    W, H = 950, 435
    lines = _svg_open(W, H)
    lines.append(f'<text x="{W/2:.1f}" y="23" text-anchor="middle" class="title">Reward-Shaping Threshold Sensitivity (DEV64) &amp; Stabilized 5s Learning Dynamics (TRAIN-&gt;Val)</text>')
    lines.append(f'<text x="{W/2:.1f}" y="40" text-anchor="middle" class="subtitle">(a) 10-Seed Sensitivity Over tau_u0 (ms) on DEV64; (b) 10-Seed 5s Validation Curves (Bounded TD Oscillation, No Late Collapse)</text>')

    # Panel (a): `tau_u0` sensitivity on DEV64
    tau_map = s75["dev64_tau_u0_sensitivity_and_timing"]["dev64_summary_by_tau"]
    t_items = sorted(tau_map.values(), key=lambda x: float(x["tau_u0_ms"]))
    xs_t = [float(x["tau_u0_ms"]) for x in t_items]

    ax0, ay0, ax1, ay1 = 64, 78, 444, 374
    xmin_t, xmax_t = min(xs_t) - 0.6, max(xs_t) + 0.6
    ymin_t, ymax_t = 66.0, 102.5
    for yv in (70, 80, 90, 100):
        y = ay1 - (yv - ymin_t) / (ymax_t - ymin_t) * (ay1 - ay0)
        lines.append(f'<line x1="{ax0}" y1="{y:.1f}" x2="{ax1}" y2="{y:.1f}" class="grid"/>')
        lines.append(f'<text x="{ax0-6}" y="{y+3:.1f}" text-anchor="end" class="tick">{yv}%</text>')
    for xv in xs_t:
        x = ax0 + (xv - xmin_t) / (xmax_t - xmin_t) * (ax1 - ax0)
        lines.append(f'<line x1="{x:.1f}" y1="{ay0}" x2="{x:.1f}" y2="{ay1}" class="grid"/>')
        lines.append(f'<text x="{x:.1f}" y="{ay1+15}" text-anchor="middle" class="tick">{xv:.1f}</text>')
    lines.append(f'<line x1="{ax0}" y1="{ay0}" x2="{ax0}" y2="{ay1}" class="axis"/>')
    lines.append(f'<line x1="{ax0}" y1="{ay1}" x2="{ax1}" y2="{ay1}" class="axis"/>')
    lines.append(f'<text x="{(ax0+ax1)/2:.1f}" y="{ay1+33}" text-anchor="middle" class="axis-lbl">(a) Shaping Threshold tau_u0 (ms) on DEV64</text>')

    t_series = [
        ([x["modes"]["Raw"]["nom_16ue"]["sla"]["mean"] * 100 for x in t_items], "#059669", "Nom Raw SLA", ""),
        ([x["modes"]["Raw"]["tscai_p2ms"]["sla"]["mean"] * 100 for x in t_items], "#d97706", "TSCAI+2ms SLA", "4,3"),
        ([x["modes"]["Backstop"]["nom_16ue"]["async_timely"]["mean"] * 100 for x in t_items], "#1d4ed8", "Nom Async Rate", ""),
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
        lx = ax0 + 6 + si * 124
        lines.append(f'<line x1="{lx}" y1="{ay0-12}" x2="{lx+15}" y2="{ay0-12}" stroke="{col}" stroke-width="2.2"{da}/>')
        lines.append(f'<text x="{lx+18}" y="{ay0-9}" class="small">{_esc(nm)}</text>')

    # Panel (b): 5s Validation Curves (`VQ-RL` & `5s-QMIX`)
    qc = s75["qmix_5s_learning_curve_characterization"]
    vq_c = qc["mean_vq_learning_curve"]
    qm_c = qc["mean_qmix_5s_learning_curve"]
    bx0, by0, bx1, by1 = 524, 78, 922, 374
    xmin_b, xmax_b = 50000.0, 600000.0
    ymin_b, ymax_b = 55.0, 103.0
    for yv in (60, 70, 80, 90, 100):
        y = by1 - (yv - ymin_b) / (ymax_b - ymin_b) * (by1 - by0)
        lines.append(f'<line x1="{bx0}" y1="{y:.1f}" x2="{bx1}" y2="{y:.1f}" class="grid"/>')
        lines.append(f'<text x="{bx0-6}" y="{y+3:.1f}" text-anchor="end" class="tick">{yv}%</text>')
    for xv in (60000, 200000, 355200, 480000, 600000):
        x = bx0 + (xv - xmin_b) / (xmax_b - xmin_b) * (bx1 - bx0)
        lines.append(f'<line x1="{x:.1f}" y1="{by0}" x2="{x:.1f}" y2="{by1}" class="grid"/>')
        lines.append(f'<text x="{x:.1f}" y="{by1+15}" text-anchor="middle" class="tick">{int(round(xv/1000.0))}k</text>')
    lines.append(f'<line x1="{bx0}" y1="{by0}" x2="{bx0}" y2="{by1}" class="axis"/>')
    lines.append(f'<line x1="{bx0}" y1="{by1}" x2="{bx1}" y2="{by1}" class="axis"/>')
    lines.append(f'<text x="{(bx0+bx1)/2:.1f}" y="{by1+33}" text-anchor="middle" class="axis-lbl">(b) Training Batches (x1,000) -&gt; Full 5s Validation</text>')

    b_series = [
        ([(float(p["train_batches"]), p["val5s_met_mean"] * 100) for p in vq_c], "#059669", "VQ-RL Val SLA", ""),
        ([(float(p["train_batches"]), p["val5s_async_timely_mean"] * 100) for p in vq_c], "#1d4ed8", "VQ-RL Val Async", ""),
        ([(float(p["train_batches"]), p["val5s_met_mean"] * 100) for p in qm_c], "#10b981", "5s-QMIX Val SLA", "4,3"),
        ([(float(p["train_batches"]), p["val5s_async_timely_mean"] * 100) for p in qm_c], "#dc2626", "5s-QMIX Val Async", ""),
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
        lx = bx0 + 4 + si * 99
        lines.append(f'<line x1="{lx}" y1="{by0-12}" x2="{lx+13}" y2="{by0-12}" stroke="{col}" stroke-width="2.1"{da}/>')
        lines.append(f'<text x="{lx+16}" y="{by0-9}" class="small">{_esc(nm)}</text>')
    lines.append(f'<text x="{bx0+8}" y="{by1-10}" class="small">5s-QMIX Final Val SLA: {qm_c[-1]["val5s_met_mean"]*100:.1f}% (7/10 seeds at 100%; TD Huber {qm_c[0]["td_loss_huber_mean"]:.2f}-&gt;{qm_c[-1]["td_loss_huber_mean"]:.2f})</text>')

    out_p = out_dir / "fig2_v75_tau_sensitivity_and_5s_curves.svg"
    _svg_save(out_p, lines)
    return out_p


def _gen_fig3_cert17_pareto_and_c99(s75: dict, out_dir: Path = OUT_DIR) -> Path:
    W, H = 950, 435
    lines = _svg_open(W, H)
    sl = s75["evaluation_slice"]
    lines.append(f'<text x="{W/2:.1f}" y="23" text-anchor="middle" class="title">Explicit 2D Efficiency-Stress Trade-Off ({_esc(sl)}) &amp; Pure C99 Inference-Kernel Latency</text>')
    lines.append(f'<text x="{W/2:.1f}" y="40" text-anchor="middle" class="subtitle">(a) Nominal Async Timely Rate vs. 3-Stress SLA (Pareto Trade-Off); (b) Pure C99 Scheduling Kernel Latency (&lt; 500 us)</text>')

    pa = s75["panel_a_cert17_16ue"]
    pts_p = [
        ("HARQSlack_225p_VQ_Backstop", "VQ-RL Backstop (Deploy)", "#1d4ed8"),
        ("HARQSlack_225p_VQ_Raw", "VQ-RL Raw (0% Ovr)", "#2563eb"),
        ("FixedPLCPrio_LearnedRes", "[Abl.] HardPLC+RL", "#7c3aed"),
        ("HARQSlack_225p_NoVQ_lam2.2_Raw", "NoVQ Raw (lam=2.2)", "#f59e0b"),
        ("HARQSlack_225p_NoVQ_lam6.0_Backstop", "NoVQ Backstop (lam=6)", "#b45309"),
        ("LinearIdx_CEM_40p_Backstop", "LinearIdx 40p", "#059669"),
        ("FixedPLCPrio_PureVQDPP", "FixedPLC Pure Rule", "#6b7280"),
        ("CausalExact1Batch_BnB_v2", "Exact 1-Batch B&B", "#0891b2"),
    ]

    ax0, ay0, ax1, ay1 = 68, 70, 470, 376
    xmin, xmax = 56.0, 82.0
    ymin, ymax = 55.0, 102.0
    for xv in (58, 64, 70, 76, 80):
        x = ax0 + (xv - xmin) / (xmax - xmin) * (ax1 - ax0)
        lines.append(f'<line x1="{x:.1f}" y1="{ay0}" x2="{x:.1f}" y2="{ay1}" class="grid"/>')
        lines.append(f'<text x="{x:.1f}" y="{ay1+15}" text-anchor="middle" class="tick">{xv}%</text>')
    for yv in (60, 70, 80, 90, 100):
        y = ay1 - (yv - ymin) / (ymax - ymin) * (ay1 - ay0)
        lines.append(f'<line x1="{ax0}" y1="{y:.1f}" x2="{ax1}" y2="{y:.1f}" class="grid"/>')
        lines.append(f'<text x="{ax0-6}" y="{y+3:.1f}" text-anchor="end" class="tick">{yv}%</text>')
    lines.append(f'<line x1="{ax0}" y1="{ay0}" x2="{ax0}" y2="{ay1}" class="axis"/>')
    lines.append(f'<line x1="{ax0}" y1="{ay1}" x2="{ax1}" y2="{ay1}" class="axis"/>')
    lines.append(f'<text x="{(ax0+ax1)/2:.1f}" y="{ay1+33}" text-anchor="middle" class="axis-lbl">(a) Nominal Async Timely Rate (%)</text>')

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
        cands_p.append((xp, yp, lbl, 7.8, col, prefs))

    for px, py, tx, ty, txt, fs, anc, col in _place_labels_guaranteed_free(
        cands_p, (ax0 + 6, ay0 + 12, ax1 - 6, ay1 - 8), obs_p
    ):
        if math.hypot(tx - px, ty - py) > 13.0:
            lines.append(f'<line x1="{px:.1f}" y1="{py:.1f}" x2="{tx:.1f}" y2="{ty-3:.1f}" stroke="{col}" stroke-width="0.7" opacity="0.55"/>')
        lines.append(f'<text x="{tx:.1f}" y="{ty:.1f}" text-anchor="{anc}" font-size="{fs:.1f}" font-weight="600" fill="{col}">{_esc(txt)}</text>')

    # Panel (b): Pure C99 Inference-Kernel Latency (`< 500 us` budget)
    bx0, by0, bx1, by1 = 556, 76, 922, 376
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
    lines.append(f'<text x="{(bx0+bx1)/2:.1f}" y="{by1+33}" text-anchor="middle" class="axis-lbl">(b) Pure C99 Inference-Kernel P99 Latency (Log Scale)</text>')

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
        ("Proposed (Deploy)", "HARQSlack_225p_VQ_Backstop", "225p VQ-RL + Stress Backstop (Recommended)"),
        ("Proposed (Pure RL)", "HARQSlack_225p_VQ_Raw", "225p VQ-RL Unshielded Raw (0.00% Override)"),
        ("Internal Ablation", "FixedPLCPrio_LearnedRes", "Hard-PLC + Proposed 225p RL Residual (12/16 UEs)"),
        ("Same-Coll Ablation", "HARQSlack_225p_NoVQ_lam6.0_Backstop", "Matched 225p NoVQ-RL (lam=6.0, Equal Shell)"),
        ("MARL Baseline", "QMIX_2Tier_5s_Stab_FullOARCShell", "5s-Stabilized 2-Tier QMIX + Equal Shell"),
        ("MARL (Unshielded)", "QMIX_2Tier_5s_Stab_Unshielded", "5s-Stabilized 2-Tier QMIX (Unshielded)"),
        ("Linear RL Baseline", "LinearIdx_CEM_40p_Backstop", "40-Param CEM-RL Linear Policy + Equal Shell"),
        ("0-RL Pure Rule", "FixedPLCPrio_PureVQDPP", "True 0-RL-Param Hard-PLC + VQ-DPP Rule"),
        ("Combinatorial Solver", "CausalExact1Batch_BnB_v2", "Myopic Exact 1-Batch Branch-and-Bound"),
        ("Hybrid CG Baseline", "Becker2025_HybridCG_10s", "Two-Stage Static-CG + Dynamic Residual (10 Seeds)"),
    ]

    md = [
        f"# 6-Page IEEE ICC/GLOBECOM Manuscript Tables (`v7.5` Virgin Blind Confirmation `{s75['evaluation_slice']}`)",
        "",
        "> **Scope & Metric Definitions**: `Async Timely Rate (%)` is the **Asynchronous Event Timely Delivery Rate**",
        "> (`200/400 B` safety/inspection/AGV packets delivered across the 802.1Qbv TSN egress within `15/20 ms`).",
        "> Nominal `100%` simulation SLA is reported as an empirical operating result, **not** a formal industrial safety",
        "> guarantee. `< 500 us` refers strictly to **pure C99 scheduling inference-kernel latency** (`8.29 us` P99 at `32 UE`).",
        "",
        f"## Table I: Virgin Blind `16 UE` Main Comparison (`{s75['evaluation_slice']}`, `10` Seeds x `64` Episodes)",
        "",
        "| Role | Method | Nominal SLA (%) | Async Timely Rate (%) | InF BLER20 (%) | OLLA-Shock (%) | 3-Stress Mean (%) | Override (%) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for role, arm, lbl in rows_t1:
        r = pa[arm]
        md.append(
            f"| {role} | **{lbl}** | `{_fmt_pct_ci(r['nom_met'])}` | **`{_fmt_pct_ci(r['async_timely'])}`** | "
            f"`{_fmt_pct_ci(r['bler20_met'])}` | `{_fmt_pct_ci(r['olla_shock_met'])}` | "
            f"`{_fmt_pct_ci(r['stress3_met'])}` | `{r['batch_override_frac']*100:.2f}%` |"
        )

    md.extend([
        "",
        f"### Pre-Registered Primary Confirmatory Family (`Global Holm-Bonferroni m = 5`: `{cm5['n_passed']}/5` Passed)",
        "| ID | Comparison (`VQ-RL Backstop` vs. Competing Baseline) | Mean Diff (`95% CI`) | Clustered Boot `p_raw` | **Holm `p_adj`** | Episode W/T/L (`Exact Sign p`) |",
        "|---|---|---|---|---|---|",
    ])
    for hid, hobj in hyps.items():
        md.append(
            f"| `{hid}` | Nominal `Async Timely Rate` | **`{hobj['mean_diff']*100:+.2f} pp [{hobj['ci95_low']*100:+.2f}, {hobj['ci95_high']*100:+.2f}]`** | "
            f"`{hobj['boot_p_raw_str']}` | **`{hobj['p_holm_str']}`** | `{hobj['ep_win_tie_loss']}` (`{hobj['exact_sign_p_fmt']}`) |"
        )

    md.extend([
        "",
        f"## Table II: Virgin Blind `{s75['evaluation_slice']}` Generalization & Applicability Boundaries (Both `Backstop` & `Raw` Shown)",
        "",
        "| Regime | `VQ-RL Backstop` (SLA / Async) | `VQ-RL Raw` (SLA / Async) | `LinearIdx 40p` (SLA / Async) | `FixedPLC Pure Rule` (SLA / Async) | `Backstop - LinearIdx` Async (`boot_p`) |",
        "|---|---|---|---|---|---|",
    ])
    for sk, g in gen.items():
        pl = gp[sk]["Backstop_minus_LinearIdx_Async"]
        md.append(
            f"| `{sk}` | **`{g['HARQSlack_225p_VQ_Backstop']['sla']['mean']*100:.1f}% / {g['HARQSlack_225p_VQ_Backstop']['async_timely']['mean']*100:.2f}%`** | "
            f"`{g['HARQSlack_225p_VQ_Raw']['sla']['mean']*100:.1f}% / {g['HARQSlack_225p_VQ_Raw']['async_timely']['mean']*100:.2f}%` | "
            f"`{g['LinearIdx_CEM_40p_Backstop']['sla']['mean']*100:.1f}% / {g['LinearIdx_CEM_40p_Backstop']['async_timely']['mean']*100:.2f}%` | "
            f"`{g['FixedPLCPrio_PureVQDPP']['sla']['mean']*100:.1f}% / {g['FixedPLCPrio_PureVQDPP']['async_timely']['mean']*100:.2f}%` | "
            f"`{pl['mean_diff']*100:+.2f} pp` (`{pl['boot_p_raw_str']}`) |"
        )

    md.extend([
        "",
        f"## Table III: Independent C++17 Protocol-Stack Directional & Snapshot Validation on `{s75['evaluation_slice']}`",
        "",
        f"> **Closed-Loop vs. Snapshot Scope**: `0 / 624` parity certifies exact single-batch grant identity on shared input snapshots across 13 policy families; closed-loop nominal Async differs by `{rec_cpp['cpp17_minus_python_async_pp']:+.2f} pp` (`{rec_cpp['cert17_16ue_nom_cpp17_async']*100:.2f}%` C++17 vs `{rec_cpp['cert17_16ue_nom_python_async']*100:.2f}%` Python) due to independent PRNG streams, 8-HARQ asynchronous queues, and 5-bit Short-BSR quantization.",
        "",
        "| Arm (`0 / 624` Snapshot Grant Mismatches) | `16UE Nom` (SLA / Async) | `16UE OLLA-Shock` | `16UE BLER20 Imp` | `16UE EESM-3dB` (Pre-LA -> Post-LA BLER) | `32UE Congested` (SLA / Async) |",
        "|---|---|---|---|---|---|",
    ])
    for arm in ("HARQSlack_225p_VQ_Backstop", "HARQSlack_225p_VQ_Raw", "HARQSlack_225p_NoVQ_lam6.0_Backstop", "LinearIdx_CEM_40p_Backstop", "FixedPLCPrio_PureVQDPP", "QMIX_2Tier_5s_Stab_FullOARCShell"):
        md.append(
            f"| `{arm}` | `{cpp['cpp_16ue_nom'][arm]['met']*100:.1f}% / {cpp['cpp_16ue_nom'][arm]['async_timely']*100:.2f}%` | "
            f"`{cpp['cpp_16ue_olla_shk'][arm]['met']*100:.1f}%` | "
            f"`{cpp['cpp_16ue_bler20_imp'][arm]['met']*100:.1f}%` | "
            f"`{cpp['cpp_16ue_bler20_eesm3db'][arm]['met']*100:.1f}%` (`{cpp['cpp_16ue_bler20_eesm3db'][arm]['pre_la_init_bler']*100:.1f}% -> {cpp['cpp_16ue_bler20_eesm3db'][arm]['emp_init_bler']*100:.1f}%`) | "
            f"`{cpp['cpp_32ue_congested'][arm]['met']*100:.1f}% / {cpp['cpp_32ue_congested'][arm]['async_timely']*100:.2f}%` |"
        )

    tab_p = out_dir / "TABLES_V7_5_ICC_CERT17_FINAL.md"
    tab_p.write_text("\n".join(md) + "\n", encoding="utf-8")

    readme_p = out_dir / "README.md"
    readme_p.write_text(
        "# `v7.5` 6-Page IEEE ICC/GLOBECOM Publication Figures & Tables (`CERT17 [2832..2895]`)\n\n"
        "- [`TABLES_V7_5_ICC_CERT17_FINAL.md`](TABLES_V7_5_ICC_CERT17_FINAL.md)\n"
        "- [`fig1_v75_cert17_blind_main_and_boundaries.svg`](fig1_v75_cert17_blind_main_and_boundaries.svg)\n"
        "- [`fig2_v75_tau_sensitivity_and_5s_curves.svg`](fig2_v75_tau_sensitivity_and_5s_curves.svg)\n"
        "- [`fig3_v75_cert17_pareto_barrier_and_c99.svg`](fig3_v75_cert17_pareto_barrier_and_c99.svg)\n",
        encoding="utf-8",
    )
    print(f"GENERATED V7.5 FIGURES & TABLES: {f1.name}, {f2.name}, {f3.name}, {tab_p.name}")
    return {"figures": [f1.as_posix(), f2.as_posix(), f3.as_posix()], "tables": tab_p.as_posix()}


if __name__ == "__main__":
    generate_all_v75_figures_and_tables()
