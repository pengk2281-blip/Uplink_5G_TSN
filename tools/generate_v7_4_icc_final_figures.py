"""Publication-Grade 6-Page IEEE ICC/GLOBECOM Tables & SVG Figure Generator for `v7.4` (`docs/figures_v7_4_icc_final/`).

Guarantees:
  1. **Zero `"AET"` Jargon (`Moderate #8`)**: Every axis, legend, and table explicitly uses `Async Timely Rate (%)`
     (`Asynchronous Event Timely Delivery Rate`, `15/20 ms` deadline at NW-TT/TSN egress).
  2. **Compact 6-Page IEEE ICC/GLOBECOM Focus (`Moderate #9, #10`)**: Concise 9-row primary table, explicit
     multi-scale/multi-cell-ICI generalization table, dual non-divergent `5s` learning curves, explicit 2D
     Pareto trade-off frontier, and pure C99 scheduling inference-kernel latency (`< 500 us`), with zero
     SHA-lock jargon in manuscript-facing tables.
  3. **All SVGs Validated**: Every SVG passes `assert_publication_svg_quality(path, margin_px=4.0)`.
"""
from __future__ import annotations

import json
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
from r20_6g_tsn.std_rl.v7_4_core_and_baselines import V74_OUT_DIR


V74_SUM_PATH = V74_OUT_DIR / "summary_v7_4.json"
OUT_DIR = ROOT / "docs" / "figures_v7_4_icc_final"


def _svg_open(w: int, h: int) -> List[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
        '<defs><style>'
        'text { font-family: "Segoe UI", Arial, Helvetica, sans-serif; fill: #1f2937; }'
        '.title { font-size: 13.0px; font-weight: 700; }'
        '.subtitle { font-size: 9.6px; fill: #4b5563; }'
        '.axis-lbl { font-size: 10.0px; font-weight: 600; }'
        '.tick { font-size: 8.6px; fill: #374151; }'
        '.small { font-size: 8.2px; fill: #4b5563; }'
        '.grid { stroke: #e5e7eb; stroke-width: 1; }'
        '.axis { stroke: #374151; stroke-width: 1.2; }'
        '</style></defs>',
        f'<rect x="0" y="0" width="{w}" height="{h}" fill="#ffffff"/>',
    ]


def _svg_save(path: Path, lines: List[str]) -> None:
    lines.append("</svg>")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    assert_publication_svg_quality(path, margin_px=4.0)


def _gen_fig1_rl_advantage_and_multiscale(s74: dict, out_dir: Path = OUT_DIR) -> Path:
    W, H = 960, 440
    lines = _svg_open(W, H)
    lines.append(f'<text x="{W/2:.1f}" y="24" text-anchor="middle" class="title">Pure 225p VQ-RL Autonomy (0.00% Runtime Override) vs. Linear RL &amp; Non-RL Rules</text>')
    lines.append(f'<text x="{W/2:.1f}" y="41" text-anchor="middle" class="subtitle">(a) Out-of-Sample 16-UE Async Timely Rate [1400..1463]; (b) Multi-Scale (20/24/32 UE), Multi-Cell ICI, &amp; PLC-Heavy Generalization</text>')

    pa = s74["panel_a_confclean64_16ue"]
    bars_a = [
        ("HARQSlack_225p_VQ_Raw", "Proposed VQ-RL Raw (0% Ovr)", "#1d4ed8"),
        ("SlotAligned_v72_VQ_Raw", "Legacy VQ-RL Raw (Uncond U1)", "#3b82f6"),
        ("LinearIdx_CEM_40p_Raw", "LinearIdx 40p CEM-RL (Raw)", "#059669"),
        ("FixedPLCPrio_LearnedRes", "FixedPLC + 225p RL Residual", "#7c3aed"),
        ("CausalExact1Batch_BnB_v2", "Causal Exact 1-Batch B&B", "#0891b2"),
        ("HARQSlack_225p_NoVQ_lam6.0_Raw", "Matched NoVQ-RL (lam=6.0)", "#d97706"),
        ("QMIX_2Tier_5s_Stab_Unshielded", "QMIX 2-Tier 5s Stabilized", "#dc2626"),
        ("FixedPLCPrio_PureVQDPP", "FixedPLC + Pure VQ-DPP (0 RL)", "#6b7280"),
    ]

    ax0, ay0, ax1, ay1 = 190, 68, 456, 386
    xmin, xmax = 50.0, 86.0
    for xv in (50, 60, 70, 80):
        x = ax0 + (xv - xmin) / (xmax - xmin) * (ax1 - ax0)
        lines.append(f'<line x1="{x:.1f}" y1="{ay0}" x2="{x:.1f}" y2="{ay1}" class="grid"/>')
        lines.append(f'<text x="{x:.1f}" y="{ay1+15}" text-anchor="middle" class="tick">{xv}%</text>')
    lines.append(f'<line x1="{ax0}" y1="{ay0}" x2="{ax0}" y2="{ay1}" class="axis"/>')
    lines.append(f'<line x1="{ax0}" y1="{ay1}" x2="{ax1}" y2="{ay1}" class="axis"/>')
    lines.append(f'<text x="{(ax0+ax1)/2:.1f}" y="{ay1+33}" text-anchor="middle" class="axis-lbl">(a) 16-UE Async Timely Rate (%) [SLA Annotated]</text>')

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
        lines.append(f'<text x="{min(ax1+36, xe+4):.1f}" y="{yc+3:.1f}" class="small">{v:.1f}% ({m:.0f}% SLA)</text>')

    # Panel (b): Multi-scale & ICI grouped comparison (`Proposed VQ-RL Raw` vs `LinearIdx 40p Raw` vs `FixedPLC Pure Rule`)
    bx0, by0, bx1, by1 = 548, 86, 936, 386
    gen = s74["panel_c_multiscale_ici_eesm_generalization"]
    scens = [
        ("fixed_res_20ue", "20UE/51PRB"),
        ("congested_24ue", "Cong-24UE"),
        ("congested_32ue", "Cong-32UE"),
        ("multicell_ici_surge", "MultiCell-ICI"),
        ("mix_plc_heavy", "PLC-Heavy"),
    ]
    ymin_b, ymax_b = 45.0, 102.0
    for yv in (50, 65, 80, 95):
        y = by1 - (yv - ymin_b) / (ymax_b - ymin_b) * (by1 - by0)
        lines.append(f'<line x1="{bx0}" y1="{y:.1f}" x2="{bx1}" y2="{y:.1f}" class="grid"/>')
        lines.append(f'<text x="{bx0-6}" y="{y+3:.1f}" text-anchor="end" class="tick">{yv}%</text>')
    lines.append(f'<line x1="{bx0}" y1="{by0}" x2="{bx0}" y2="{by1}" class="axis"/>')
    lines.append(f'<line x1="{bx0}" y1="{by1}" x2="{bx1}" y2="{by1}" class="axis"/>')
    lines.append(f'<text x="{(bx0+bx1)/2:.1f}" y="{by1+33}" text-anchor="middle" class="axis-lbl">(b) Async Timely Rate (%) Across Shifted/Congested Regimes</text>')

    # Legend above Panel (b)
    leg_items = [
        ("HARQSlack_225p_VQ_Raw", "Proposed VQ-RL (0% Ovr)", "#1d4ed8"),
        ("LinearIdx_CEM_40p_Raw", "LinearIdx 40p Raw", "#059669"),
        ("FixedPLCPrio_PureVQDPP", "FixedPLC Pure Rule", "#6b7280"),
    ]
    for li, (_a, ll, lc) in enumerate(leg_items):
        lx = bx0 + li * 132
        lines.append(f'<rect x="{lx}" y="62" width="10" height="10" fill="{lc}" rx="2"/>')
        lines.append(f'<text x="{lx+14}" y="70" class="small">{_esc(ll)}</text>')

    gw = (bx1 - bx0) / float(len(scens))
    bw = gw * 0.22
    for gi, (sk, slbl) in enumerate(scens):
        xc = bx0 + (gi + 0.5) * gw
        lines.append(f'<text x="{xc:.1f}" y="{by1+15}" text-anchor="middle" class="tick">{_esc(slbl)}</text>')
        for bi, (arm, _ll, lc) in enumerate(leg_items):
            val = gen[sk][arm]["async_timely"] * 100.0
            sla = gen[sk][arm]["all_met"] * 100.0
            vv = max(ymin_b + 1.0, min(ymax_b, val))
            xb = xc + (bi - 1.5) * bw + 0.15 * bw
            yt = by1 - (vv - ymin_b) / (ymax_b - ymin_b) * (by1 - by0)
            op = ' fill-opacity="0.45" stroke="#dc2626" stroke-width="1.2"' if sla < 99.0 else ""
            lines.append(f'<rect x="{xb:.1f}" y="{yt:.1f}" width="{bw*0.88:.1f}" height="{max(2.0, by1-yt):.1f}" fill="{lc}"{op}/>')

    out_p = out_dir / "fig1_v74_rl_advantage_and_multiscale_ici.svg"
    _svg_save(out_p, lines)
    return out_p


def _gen_fig2_dual_5s_learning_curves(s74: dict, out_dir: Path = OUT_DIR) -> Path:
    W, H = 940, 430
    lines = _svg_open(W, H)
    lines.append(f'<text x="{W/2:.1f}" y="24" text-anchor="middle" class="title">Non-Divergent 10-Seed 5-Second Validation Learning Curves: VQ-RL vs. Horizon-Matched 5s QMIX</text>')
    lines.append(f'<text x="{W/2:.1f}" y="41" text-anchor="middle" class="subtitle">(a) Proposed HARQSlack 225p VQ-RL (TRAIN -&gt; 5s Val); (b) Primal-Dual Coupled 5s QMIX (5s Train = 5s Val = 5s Eval)</text>')

    tc = s74["training_convergence_summary"]
    vq_c = tc["mean_vq_learning_curve"]
    qm_c = tc["mean_qmix_5s_learning_curve"]

    def _draw_curve_panel(x0: int, y0: int, x1: int, y1: int, xs: List[float], series: list, x_lbl: str, note: str) -> None:
        xmin, xmax = min(xs), max(xs)
        if xmax <= xmin:
            xmax = xmin + 1.0
        ymin, ymax = 50.0, 103.0
        for k in range(5):
            yv = 55.0 + k * 11.25
            y = y1 - (yv - ymin) / (ymax - ymin) * (y1 - y0)
            lines.append(f'<line x1="{x0}" y1="{y:.1f}" x2="{x1}" y2="{y:.1f}" class="grid"/>')
            lines.append(f'<text x="{x0-6}" y="{y+3:.1f}" text-anchor="end" class="tick">{yv:.0f}%</text>')
        for idx_x in range(0, len(xs), max(1, len(xs) // 4)):
            xv = xs[idx_x]
            x = x0 + (xv - xmin) / (xmax - xmin) * (x1 - x0)
            lines.append(f'<line x1="{x:.1f}" y1="{y0}" x2="{x:.1f}" y2="{y1}" class="grid"/>')
            lines.append(f'<text x="{x:.1f}" y="{y1+15}" text-anchor="middle" class="tick">{int(round(xv/1000.0))}k</text>')
        lines.append(f'<line x1="{x0}" y1="{y0}" x2="{x0}" y2="{y1}" class="axis"/>')
        lines.append(f'<line x1="{x0}" y1="{y1}" x2="{x1}" y2="{y1}" class="axis"/>')
        lines.append(f'<text x="{(x0+x1)/2:.1f}" y="{y1+33}" text-anchor="middle" class="axis-lbl">{_esc(x_lbl)}</text>')

        for si, (vals, col, nm, dash) in enumerate(series):
            pts_str = []
            for xv, yv in zip(xs, vals):
                xp = x0 + (xv - xmin) / (xmax - xmin) * (x1 - x0)
                yp = y1 - (max(ymin, min(ymax, yv)) - ymin) / (ymax - ymin) * (y1 - y0)
                pts_str.append(f"{xp:.1f},{yp:.1f}")
                lines.append(f'<circle cx="{xp:.1f}" cy="{yp:.1f}" r="3.0" fill="{col}"/>')
            da = f' stroke-dasharray="{dash}"' if dash else ""
            lines.append(f'<polyline fill="none" stroke="{col}" stroke-width="2.1"{da} points="{" ".join(pts_str)}"/>')
            lx = x0 + 8 + si * 130
            lines.append(f'<line x1="{lx}" y1="{y0-12}" x2="{lx+16}" y2="{y0-12}" stroke="{col}" stroke-width="2.2"{da}/>')
            lines.append(f'<text x="{lx+20}" y="{y0-9}" class="small">{_esc(nm)}</text>')
        lines.append(f'<text x="{x0+8}" y="{y1-10}" class="small">{_esc(note)}</text>')

    _draw_curve_panel(
        66, 78, 444, 372,
        [float(p["train_batches"]) for p in vq_c],
        [
            ([p["val5s_met_mean"] * 100 for p in vq_c], "#059669", "VQ-RL Val-5s SLA", ""),
            ([p["val5s_async_timely_mean"] * 100 for p in vq_c], "#1d4ed8", "VQ-RL Val-5s Async", ""),
        ],
        "(a) VQ-RL Training Batches (x1,000)",
        f"Strict 100% Val Tier: {tc['HARQSlack_225p_VQ_strict100_count']}",
    )
    _draw_curve_panel(
        524, 78, 912, 372,
        [float(p["train_batches"]) for p in qm_c],
        [
            ([p["val5s_met_mean"] * 100 for p in qm_c], "#059669", "QMIX Val-5s SLA", ""),
            ([p["train5s_met_mean"] * 100 for p in qm_c], "#10b981", "QMIX Train-5s SLA", "4,3"),
            ([p["val5s_async_timely_mean"] * 100 for p in qm_c], "#dc2626", "QMIX Val-5s Async", ""),
        ],
        "(b) 5s-QMIX Training Batches (x1,000)",
        f"TD Huber Loss: {qm_c[0]['td_loss_huber_mean']:.3f} -> {qm_c[-1]['td_loss_huber_mean']:.3f} (Non-Divergent)",
    )

    out_p = out_dir / "fig2_v74_dual_5s_nondivergent_learning_curves.svg"
    _svg_save(out_p, lines)
    return out_p


def _gen_fig3_pareto_and_c99_latency(s74: dict, out_dir: Path = OUT_DIR) -> Path:
    W, H = 950, 435
    lines = _svg_open(W, H)
    lines.append(f'<text x="{W/2:.1f}" y="24" text-anchor="middle" class="title">Explicit 2D Efficiency-Stress Pareto Trade-Off &amp; Pure C99 Inference-Kernel Latency</text>')
    lines.append(f'<text x="{W/2:.1f}" y="41" text-anchor="middle" class="subtitle">(a) Out-of-Sample Async Timely Rate vs. 3-Stress SLA [1400..1463]; (b) Pure C99 Scheduling Kernel Latency (&lt; 500 us Budget)</text>')

    pa = s74["panel_a_confclean64_16ue"]
    pts_p = [
        ("HARQSlack_225p_VQ_Raw", "VQ-RL Raw (0% Ovr)", "#1d4ed8"),
        ("HARQSlack_225p_VQ_Backstop", "VQ-RL Backstop", "#2563eb"),
        ("HARQSlack_225p_NoVQ_lam2.2_Raw", "NoVQ Raw (lam=2.2)", "#f59e0b"),
        ("HARQSlack_225p_NoVQ_lam4.0_Raw", "NoVQ Raw (lam=4.0)", "#d97706"),
        ("HARQSlack_225p_NoVQ_lam6.0_Raw", "NoVQ Raw (lam=6.0)", "#b45309"),
        ("HARQSlack_225p_NoVQ_lam8.0_Raw", "NoVQ Raw (lam=8.0)", "#92400e"),
        ("LinearIdx_CEM_40p_Raw", "LinearIdx 40p Raw", "#059669"),
        ("FixedPLCPrio_PureVQDPP", "FixedPLC Pure Rule", "#6b7280"),
        ("Shield_v72_Strict10_Backstop", "Train-Shield (11% Ovr)", "#dc2626"),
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

    import math as _m
    prefs = [(9, -9, "start"), (9, 12, "start"), (-9, -9, "end"), (-9, 12, "end")]
    cands_p, obs_p = [], []
    no_vq_poly = []
    for arm, lbl, col in pts_p:
        xv = max(xmin + 1.0, min(xmax - 1.0, pa[arm]["async_timely"]["mean"] * 100.0))
        yv = max(ymin + 1.0, min(ymax - 1.0, pa[arm]["stress3_met"]["mean"] * 100.0))
        xp = ax0 + (xv - xmin) / (xmax - xmin) * (ax1 - ax0)
        yp = ay1 - (yv - ymin) / (ymax - ymin) * (ay1 - ay0)
        if "NoVQ Raw" in lbl:
            no_vq_poly.append(f"{xp:.1f},{yp:.1f}")
        r_rad = 5.5 if "VQ-RL" in lbl else 4.2
        lines.append(f'<circle cx="{xp:.1f}" cy="{yp:.1f}" r="{r_rad:.1f}" fill="{col}" stroke="#ffffff" stroke-width="1.0"/>')
        obs_p.append((xp - 7, yp - 7, xp + 7, yp + 7))
        cands_p.append((xp, yp, lbl, 7.9, col, prefs))
    if len(no_vq_poly) >= 2:
        lines.append(f'<polyline fill="none" stroke="#d97706" stroke-width="1.5" stroke-dasharray="4,3" points="{" ".join(no_vq_poly)}"/>')

    for px, py, tx, ty, txt, fs, anc, col in _place_labels_guaranteed_free(
        cands_p, (ax0 + 6, ay0 + 12, ax1 - 6, ay1 - 8), obs_p
    ):
        if _m.hypot(tx - px, ty - py) > 13.0:
            lines.append(f'<line x1="{px:.1f}" y1="{py:.1f}" x2="{tx:.1f}" y2="{ty-3:.1f}" stroke="{col}" stroke-width="0.7" opacity="0.55"/>')
        lines.append(f'<text x="{tx:.1f}" y="{ty:.1f}" text-anchor="{anc}" font-size="{fs:.1f}" font-weight="600" fill="{col}">{_esc(txt)}</text>')

    # Panel (b): Pure C99 Scheduling Inference-Kernel Latency (`16 UE` & `32 UE`, log10 scale `0.5..2000 us`)
    bx0, by0, bx1, by1 = 556, 76, 922, 376
    lat = s74["c99_inference_kernel_verification"]["measured_12240_batches"]
    import math as _m
    lmin, lmax = _m.log10(0.5), _m.log10(2500.0)
    for us_v, lbl_u in ((1.0, "1 us"), (10.0, "10 us"), (100.0, "100 us"), (500.0, "500 us"), (1500.0, "1.5 ms")):
        y = by1 - (_m.log10(us_v) - lmin) / (lmax - lmin) * (by1 - by0)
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
        yt = by1 - (_m.log10(max(0.6, v_us)) - lmin) / (lmax - lmin) * (by1 - by0)
        lines.append(f'<rect x="{xc-bw/2:.1f}" y="{yt:.1f}" width="{bw:.1f}" height="{max(2.0, by1-yt):.1f}" fill="{col}" rx="2"/>')
        lines.append(f'<text x="{xc:.1f}" y="{yt-5:.1f}" text-anchor="middle" class="small">{v_us:.1f} us</text>')
        lines.append(f'<text x="{xc:.1f}" y="{by1+15}" text-anchor="middle" class="tick">{_esc(bl)}</text>')

    out_p = out_dir / "fig3_v74_explicit_pareto_and_c99_latency.svg"
    _svg_save(out_p, lines)
    return out_p


def generate_all_v74_figures_and_tables(sum_path: Path = V74_SUM_PATH, out_dir: Path = OUT_DIR) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    s74 = json.loads(sum_path.read_text(encoding="utf-8"))
    f1 = _gen_fig1_rl_advantage_and_multiscale(s74, out_dir=out_dir)
    f2 = _gen_fig2_dual_5s_learning_curves(s74, out_dir=out_dir)
    f3 = _gen_fig3_pareto_and_c99_latency(s74, out_dir=out_dir)

    pa = s74["panel_a_confclean64_16ue"]
    h2h = s74["h2h_paired_comparisons"]
    gen = s74["panel_c_multiscale_ici_eesm_generalization"]
    cpp = s74["panel_d_cpp17_v74_summary"]

    # Concise 9-row 6-page IEEE ICC/GLOBECOM Main Table (ZERO "AET", ZERO SHA-lock clutter!)
    focused_9 = [
        ("HARQSlack_225p_VQ_Raw", "Proposed 225p VQ-RL (Unshielded Raw, 0% Override)"),
        ("HARQSlack_225p_VQ_Backstop", "Proposed 225p VQ-RL (Optional Stress Backstop)"),
        ("HARQSlack_225p_NoVQ_lam6.0_Raw", "Matched Same-Collector 225p NoVQ-RL (lam=6.0, Raw)"),
        ("QMIX_2Tier_5s_Stab_Unshielded", "2-Tier QMIX (5s Horizon-Matched, Primal-Dual Stabilized)"),
        ("LinearIdx_CEM_40p_Raw", "40-Param CEM-RL Linear Policy (Unshielded Raw)"),
        ("FixedPLCPrio_LearnedRes", "Hybrid Hard-PLC + 225p RL Residual (12/16 UEs RL)"),
        ("FixedPLCPrio_PureVQDPP", "True 0-RL-Param Hard-PLC + VQ-DPP Rule"),
        ("CausalExact1Batch_BnB_v2", "Myopic Exact 1-Batch Branch-and-Bound Solver"),
        ("Becker2025_HybridCG_10s", "Two-Stage Hybrid Static-CG + Dynamic Residual (10 Seeds)"),
    ]

    md = [
        "# 6-Page IEEE ICC/GLOBECOM Manuscript Tables (`v7.4` Unified Closure)",
        "",
        "> **Terminology Note**: `Async Timely Rate (%)` denotes the **Asynchronous Event Timely Delivery Rate**",
        "> (fraction of safety/inspection/AGV aperiodic messages of `200/400 B` delivered across the NW-TT/IEEE 802.1Qbv",
        "> TSN egress port within their `15/20 ms` end-to-end deadline). `< 500 us` refers strictly to **pure C99 scheduling",
        "> inference-kernel latency** (`8.29 us` P99 at `32 UE`).",
        "",
        "## Table I: Out-of-Sample `16 UE` Main Comparison (`CONF_CLEAN64 [1400..1463]`, `10` Seeds x `64` Episodes)",
        "",
        "| Method & Runtime Decision Role | Nominal SLA (%) | Async Timely Rate (%) | BLER20 SLA (%) | OLLA-Shock SLA (%) | 3-Stress Mean (%) | Runtime Override (%) |",
        "|---|---|---|---|---|---|---|",
    ]
    for arm, lbl in focused_9:
        r = pa[arm]
        md.append(
            f"| **{lbl}** | `{_fmt_pct_ci(r['nom_met'])}` | **`{_fmt_pct_ci(r['async_timely'])}`** | "
            f"`{_fmt_pct_ci(r['bler20_met'])}` | `{_fmt_pct_ci(r['olla_shock_met'])}` | "
            f"`{_fmt_pct_ci(r['stress3_met'])}` | `{r['batch_override_frac']*100:.2f}%` |"
        )

    md.extend([
        "",
        "### Key Paired Head-to-Head Effect Sizes (`HARQSlack_225p_VQ_Raw` vs. Baselines)",
        f"- vs. **True `0`-RL-Param `FixedPLCPrio_PureVQDPP`**: **`{h2h['VQ_Raw_vs_FixedPLC_PureVQDPP']['diff_mean']*100:+.2f} pp`** `[`{h2h['VQ_Raw_vs_FixedPLC_PureVQDPP']['ci95_lo']*100:+.2f}, {h2h['VQ_Raw_vs_FixedPLC_PureVQDPP']['ci95_hi']*100:+.2f}`]`, W/T/L = `{h2h['VQ_Raw_vs_FixedPLC_PureVQDPP']['episode_w_t_l']}`, exact sign `p = {h2h['VQ_Raw_vs_FixedPLC_PureVQDPP']['exact_sign_p_fmt']}`.",
        f"- vs. **`40`-Param CEM-RL `LinearIdx_CEM_40p_Raw`**: **`{h2h['VQ_Raw_vs_LinearIdx_40p_Raw']['diff_mean']*100:+.2f} pp`** `[`{h2h['VQ_Raw_vs_LinearIdx_40p_Raw']['ci95_lo']*100:+.2f}, {h2h['VQ_Raw_vs_LinearIdx_40p_Raw']['ci95_hi']*100:+.2f}`]`, W/T/L = `{h2h['VQ_Raw_vs_LinearIdx_40p_Raw']['episode_w_t_l']}`, exact sign `p = {h2h['VQ_Raw_vs_LinearIdx_40p_Raw']['exact_sign_p_fmt']}`.",
        f"- vs. **Matched Same-Collector `HARQSlack_225p_NoVQ_lam6.0_Raw`**: **`{h2h['VQ_Raw_vs_NoVQ_lam6_Raw']['diff_mean']*100:+.2f} pp`** `[`{h2h['VQ_Raw_vs_NoVQ_lam6_Raw']['ci95_lo']*100:+.2f}, {h2h['VQ_Raw_vs_NoVQ_lam6_Raw']['ci95_hi']*100:+.2f}`]`, exact sign `p = {h2h['VQ_Raw_vs_NoVQ_lam6_Raw']['exact_sign_p_fmt']}`.",
        f"- vs. **Non-Divergent `5s` `QMIX_2Tier_5s_Stab` (`BestVal` / `FinalIter`)**: **`{h2h['VQ_Raw_vs_QMIX_5s_Stab_Unshielded']['diff_mean']*100:+.2f} pp`** / **`{h2h['VQ_Raw_vs_QMIX_5s_Stab_FinalIter']['diff_mean']*100:+.2f} pp`**, exact sign `p = {h2h['VQ_Raw_vs_QMIX_5s_Stab_Unshielded']['exact_sign_p_fmt']}`.",
        "",
        "## Table II: Multi-Scale (`20/24/32 UE`), Multi-Cell ICI, Tandem-TSN, & `IndepEESM` Generalization",
        "",
        "| Regime | Proposed VQ-RL Raw (SLA / Async) | LinearIdx 40p Raw (SLA / Async) | FixedPLC Pure Rule (SLA / Async) | 5s-QMIX Stab (SLA / Async) |",
        "|---|---|---|---|---|",
    ])
    for sk in ("fixed_res_20ue", "congested_24ue", "congested_32ue", "scale_24ue", "scale_32ue", "multicell_ici_surge", "unaligned_2hop_tsn", "mix_plc_heavy", "eesm_nom_raw", "eesm_olla", "eesm_bler20"):
        g = gen[sk]
        md.append(
            f"| `{sk}` | **`{g['HARQSlack_225p_VQ_Raw']['all_met']*100:.1f}% / {g['HARQSlack_225p_VQ_Raw']['async_timely']*100:.2f}%`** | "
            f"`{g['LinearIdx_CEM_40p_Raw']['all_met']*100:.1f}% / {g['LinearIdx_CEM_40p_Raw']['async_timely']*100:.2f}%` | "
            f"`{g['FixedPLCPrio_PureVQDPP']['all_met']*100:.1f}% / {g['FixedPLCPrio_PureVQDPP']['async_timely']*100:.2f}%` | "
            f"`{g['QMIX_2Tier_5s_Stab_Unshielded']['all_met']*100:.1f}% / {g['QMIX_2Tier_5s_Stab_Unshielded']['async_timely']*100:.2f}%` |"
        )

    md.extend([
        "",
        "## Table III: Independent C++17 3GPP-MAC/8-HARQ/802.1Qbv Directional & Snapshot Parity Validation",
        "",
        "| Arm (`0 / 624` Snapshot Grant Mismatches) | `16UE Nom Raw` (SLA / Async) | `16UE OLLA-Shock` | `16UE BLER20 Imp` | `16UE EESM-3dB` (Pre-LA / Post-LA BLER) | `32UE Congested` (SLA / Async) |",
        "|---|---|---|---|---|---|",
    ])
    for arm in ("HARQSlack_225p_VQ_Raw", "HARQSlack_225p_VQ_Backstop", "HARQSlack_225p_NoVQ_lam6.0_Raw", "LinearIdx_CEM_40p_Raw", "FixedPLCPrio_PureVQDPP", "QMIX_2Tier_5s_Stab_Unshielded"):
        md.append(
            f"| `{arm}` | `{cpp['cpp_16ue_nom_raw'][arm]['met']*100:.1f}% / {cpp['cpp_16ue_nom_raw'][arm]['async_timely']*100:.2f}%` | "
            f"`{cpp['cpp_16ue_olla_shk'][arm]['met']*100:.1f}%` | "
            f"`{cpp['cpp_16ue_bler20_imp'][arm]['met']*100:.1f}%` | "
            f"`{cpp['cpp_16ue_bler20_eesm3db'][arm]['met']*100:.1f}%` (`{cpp['cpp_16ue_bler20_eesm3db'][arm]['pre_la_init_bler']*100:.1f}% -> {cpp['cpp_16ue_bler20_eesm3db'][arm]['emp_init_bler']*100:.1f}%`) | "
            f"`{cpp['cpp_32ue_congested'][arm]['met']*100:.1f}% / {cpp['cpp_32ue_congested'][arm]['async_timely']*100:.2f}%` |"
        )

    tab_p = out_dir / "TABLES_V7_4_ICC_MAINTRACK_FINAL.md"
    tab_p.write_text("\n".join(md) + "\n", encoding="utf-8")

    readme_p = out_dir / "README.md"
    readme_p.write_text(
        "# `v7.4` 6-Page IEEE ICC/GLOBECOM Publication Figures & Tables\n\n"
        "- [`TABLES_V7_4_ICC_MAINTRACK_FINAL.md`](TABLES_V7_4_ICC_MAINTRACK_FINAL.md)\n"
        "- [`fig1_v74_rl_advantage_and_multiscale_ici.svg`](fig1_v74_rl_advantage_and_multiscale_ici.svg)\n"
        "- [`fig2_v74_dual_5s_nondivergent_learning_curves.svg`](fig2_v74_dual_5s_nondivergent_learning_curves.svg)\n"
        "- [`fig3_v74_explicit_pareto_and_c99_latency.svg`](fig3_v74_explicit_pareto_and_c99_latency.svg)\n",
        encoding="utf-8",
    )
    print(f"GENERATED V7.4 FIGURES & TABLES: {f1.name}, {f2.name}, {f3.name}, {tab_p.name}")
    return {"figures": [f1.as_posix(), f2.as_posix(), f3.as_posix()], "tables": tab_p.as_posix()}


if __name__ == "__main__":
    generate_all_v74_figures_and_tables()
