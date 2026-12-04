"""Publication-Grade Vector SVG Figure & Master Table Generator for Frozen `v7 (OARC-v5) CERT16 [2768..2831]`.

Strictly read-only on frozen `r20_6g_tsn/artifacts/v7_cert16_final_20261203/summary_v7_cert.json`.
Zero third-party dependencies (pure Python 3.12 stdlib). Enforces `assert_publication_svg_quality()`
on EVERY SVG (zero margin overflow, zero pairwise text overlap, zero banned internal version tokens).

Outputs to `docs/figures_v7_cert16/`:
  1. `fig1_v7_pareto_aet_stress3.svg`         — Main-arm AET vs 3-Stress landscape (honest frontier & trade-offs)
  2. `fig2_v7_vq_frontier_and_shield_2x2.svg` — (a) 5-pt NoVQ Pareto + 909p DeepMLP VQ replication; (b) 2x2 Shield x Select
  3. `fig3_v7_clean_phy_ldpc_and_tscai.svg`   — (a) Audit-Closed PHY & Abstract LDPC; (b) CausalTSCAI & NoisySR
  4. `fig4_v7_envelope_and_latency.svg`       — (a) Load Sweep + Decoupled Scaling & mix_plc_heavy; (b) Online us Latency vs 500 us budget
  5. `fig5_v7_global_holm_m12_forest.svg`     — Single Study-Wide Global Holm-Bonferroni (m=12, FWER<=0.05) Forest Plot
  6. `table1_v7_cert16_main_arms.csv` & `.md` — Complete 27-arm frozen blind confirmation table
  7. `README.md`                              — Figure guide & honest framing boundaries
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path
import sys
from typing import Dict, List, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from r20_6g_tsn.std_rl.generate_p2_paper_figures import (
    _place_labels_guaranteed_free,
    assert_publication_svg_quality,
)
from r20_6g_tsn.std_rl.generate_v46_figures import _esc


CERT_DIR = ROOT / "r20_6g_tsn" / "artifacts" / "v7_cert16_final_20261203"
SUMMARY_PATH = CERT_DIR / "summary_v7_cert.json"
OUT_DIR = ROOT / "docs" / "figures_v7_cert16"


def _svg_open(w: int, h: int) -> List[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
        '<defs><style>'
        'text { font-family: "Segoe UI", Arial, Helvetica, sans-serif; fill: #1f2937; }'
        '.title { font-size: 14px; font-weight: 700; }'
        '.subtitle { font-size: 10.5px; fill: #4b5563; }'
        '.axis-lbl { font-size: 11px; font-weight: 600; }'
        '.tick { font-size: 9.5px; fill: #374151; }'
        '.lbl { font-size: 9.5px; font-weight: 600; }'
        '.small { font-size: 8.8px; fill: #4b5563; }'
        '.grid { stroke: #e5e7eb; stroke-width: 1; }'
        '.axis { stroke: #374151; stroke-width: 1.2; }'
        '</style></defs>',
        f'<rect x="0" y="0" width="{w}" height="{h}" fill="#ffffff"/>',
    ]


def _svg_write(path: Path, lines: List[str]) -> None:
    lines.append("</svg>")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    assert_publication_svg_quality(path, margin_px=4.0)


def _gen_fig1_pareto(s: dict) -> Path:
    W, H = 900, 520
    px0, py0, px1, py1 = 80, 68, 860, 445
    xmin, xmax = 50.0, 81.0
    ymin, ymax = 76.0, 96.0

    def sx(v: float) -> float:
        return px0 + (v - xmin) / (xmax - xmin) * (px1 - px0)

    def sy(v: float) -> float:
        return py1 - (v - ymin) / (ymax - ymin) * (py1 - py0)

    lines = _svg_open(W, H)
    lines.append(f'<text x="{W/2:.1f}" y="26" text-anchor="middle" class="title">Efficiency vs. 3-Stress Reliability Landscape (Blind N=64, 10 Seeds)</text>')
    lines.append(f'<text x="{W/2:.1f}" y="44" text-anchor="middle" class="subtitle">All deployable arms on shared causal frontend; trade-offs shown transparently without claiming universal dominance</text>')

    for xv in range(52, 81, 4):
        x = sx(float(xv))
        lines.append(f'<line x1="{x:.1f}" y1="{py0}" x2="{x:.1f}" y2="{py1}" class="grid"/>')
        lines.append(f'<text x="{x:.1f}" y="{py1+16}" text-anchor="middle" class="tick">{xv}%</text>')
    for yv in range(78, 97, 3):
        y = sy(float(yv))
        lines.append(f'<line x1="{px0}" y1="{y:.1f}" x2="{px1}" y2="{y:.1f}" class="grid"/>')
        lines.append(f'<text x="{px0-10}" y="{y+3.5:.1f}" text-anchor="end" class="tick">{yv}%</text>')

    lines.append(f'<rect x="{px0}" y="{py0}" width="{px1-px0}" height="{py1-py0}" fill="none" class="axis"/>')
    lines.append(f'<text x="{(px0+px1)/2:.1f}" y="{py1+42}" text-anchor="middle" class="axis-lbl">In-Distribution Async Event Timely Rate (AET, %)</text>')
    lines.append(f'<text x="24" y="{(py0+py1)/2:.1f}" text-anchor="middle" class="axis-lbl" transform="rotate(-90 24 {(py0+py1)/2:.1f})">Mean 3-Stress All-Protected-SLA Met (%)</text>')

    # Highlight NoVQ Pareto curve (lam=2.2, 6.0, 8.0)
    novq_pts = []
    for k in ("NoVQ_lam8.0_FullNoVQ", "NoVQ_lam6.0_FullNoVQ", "NoVQ_lam2.2_FullNoVQ"):
        aet = s["ind_agg"][k]["async_event_rate_mean"] * 100.0
        st3 = s["main_ci"][k]["stress3_ci"]["mean"] * 100.0
        novq_pts.append((sx(aet), sy(st3)))
    pts_str = " ".join(f"{x:.1f},{y:.1f}" for x, y in novq_pts)
    lines.append(f'<polyline points="{pts_str}" fill="none" stroke="#9ca3af" stroke-width="2" stroke-dasharray="6,4"/>')

    # Points: (key, short_label, color, shape, r)
    specs = [
        ("SlotAligned_v7_Adapt", "Flagship Adapt (0.21% ovr)", "#1d4ed8", "star", 7.0),
        ("SlotAligned_v7_FixedR5", "Fixed-r5 (7.37% ovr)", "#2563eb", "circle", 5.0),
        ("SlotAligned_v7_FixedR3", "Fixed-r3", "#60a5fa", "circle", 4.5),
        ("FixedPLCPrio_LearnedRes", "FixedPLC+Res", "#0f766e", "square", 5.0),
        ("RD_v7_Adapt", "RD-Credit", "#059669", "circle", 4.8),
        ("External_DeepMLP_LagPPO_VQ", "Ext. DeepMLP-VQ (909p)", "#7c3aed", "diamond", 5.5),
        ("External_DeepMLP_LagPPO_NoVQ60", "Ext. DeepMLP-NoVQ6", "#a78bfa", "diamond", 4.5),
        ("NoVQ_lam8.0_FullNoVQ", "NoVQ lam=8", "#6b7280", "triangle", 5.0),
        ("NoVQ_lam6.0_FullNoVQ", "NoVQ lam=6", "#6b7280", "triangle", 5.0),
        ("NoVQ_lam2.2_FullNoVQ", "NoVQ lam=2.2 (Raw 73.9%)", "#9ca3af", "triangle", 5.0),
        ("CausalExact1Batch_BnB_v2", "Exact-1B BnB", "#d97706", "square", 5.2),
        ("LinearIdx_v7_Adapt", "LinearIdx", "#ea580c", "square", 4.8),
        ("HybridSlack_v7_Adapt", "HybridSlack", "#f59e0b", "square", 4.8),
        ("VQDPP_v7_Tuned", "VQ-DPP", "#b45309", "square", 4.5),
        ("MLWDF_v7_Tuned", "M-LWDF", "#92400e", "square", 4.5),
        ("CG_Type1_PF", "CG Type-1 PF", "#4b5563", "square", 4.8),
        ("Asym_v7_Adapt", "Legacy Asym (4.7% ovr)", "#dc2626", "circle", 4.8),
        ("Shield_RawSel_v7_Adapt", "Shield-Train (22% ovr)", "#ef4444", "circle", 4.8),
    ]

    cands = []
    obstacles = []
    for key, lbl, col, shp, rad in specs:
        aet = s["ind_agg"][key]["async_event_rate_mean"] * 100.0
        st3 = s["main_ci"][key]["stress3_ci"]["mean"] * 100.0
        cx, cy = sx(aet), sy(st3)
        if shp == "star":
            lines.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{rad+2:.1f}" fill="#dbeafe" stroke="{col}" stroke-width="2"/>')
            lines.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="4.0" fill="{col}"/>')
        elif shp == "square":
            lines.append(f'<rect x="{cx-rad:.1f}" y="{cy-rad:.1f}" width="{2*rad:.1f}" height="{2*rad:.1f}" fill="{col}" stroke="#ffffff" stroke-width="1"/>')
        elif shp == "diamond":
            lines.append(f'<polygon points="{cx:.1f},{cy-rad-1:.1f} {cx+rad+1:.1f},{cy:.1f} {cx:.1f},{cy+rad+1:.1f} {cx-rad-1:.1f},{cy:.1f}" fill="{col}" stroke="#ffffff" stroke-width="1"/>')
        elif shp == "triangle":
            lines.append(f'<polygon points="{cx:.1f},{cy-rad-1:.1f} {cx+rad+1:.1f},{cy+rad:.1f} {cx-rad-1:.1f},{cy+rad:.1f}" fill="{col}" stroke="#ffffff" stroke-width="1"/>')
        else:
            lines.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{rad:.1f}" fill="{col}" stroke="#ffffff" stroke-width="1"/>')
        obstacles.append((cx - rad - 3, cy - rad - 3, cx + rad + 3, cy + rad + 3))
        prefs = [(10, -10, "start"), (10, 12, "start"), (-10, -10, "end"), (-10, 12, "end")]
        cands.append((cx, cy, f"{lbl}", 9.2, col, prefs))

    placed = _place_labels_guaranteed_free(cands, (px0 + 6, py0 + 8, px1 - 6, py1 - 6), obstacles)
    for px, py, tx, ty, txt, fs, anc, col in placed:
        if math.hypot(tx - px, ty - py) > 16.0:
            lines.append(f'<line x1="{px:.1f}" y1="{py:.1f}" x2="{tx:.1f}" y2="{ty-3:.1f}" stroke="#cbd5e1" stroke-width="0.9"/>')
        lines.append(f'<text x="{tx:.1f}" y="{ty:.1f}" text-anchor="{anc}" font-size="{fs:.1f}" font-weight="600" fill="{col}">{_esc(txt)}</text>')

    out = OUT_DIR / "fig1_v7_pareto_aet_stress3.svg"
    _svg_write(out, lines)
    return out


def _gen_fig2_vq_and_shield(s: dict) -> Path:
    W, H = 960, 440
    lines = _svg_open(W, H)
    lines.append(f'<text x="{W/2:.1f}" y="24" text-anchor="middle" class="title">(a) Lyapunov VQ Frontier Shift (225p &amp; Ext. 909p DeepMLP)  |  (b) 2x2 Train-Shield x Val-Select</text>')

    # Panel (a): Grouped horizontal / vertical bars for AET & Raw Met
    ax0, ay0, ax1, ay1 = 72, 66, 470, 365
    ymin, ymax = 55.0, 102.0

    def sya(v: float) -> float:
        return ay1 - (v - ymin) / (ymax - ymin) * (ay1 - ay0)

    lines.append(f'<text x="{(ax0+ax1)/2:.1f}" y="48" text-anchor="middle" class="axis-lbl">(a) AET (%) &amp; Raw No-Barrier Met (%) Across VQ vs. NoVQ</text>')
    for yv in (60, 70, 80, 90, 100):
        y = sya(float(yv))
        lines.append(f'<line x1="{ax0}" y1="{y:.1f}" x2="{ax1}" y2="{y:.1f}" class="grid"/>')
        lines.append(f'<text x="{ax0-8}" y="{y+3.5:.1f}" text-anchor="end" class="tick">{yv}%</text>')
    lines.append(f'<rect x="{ax0}" y="{ay0}" width="{ax1-ax0}" height="{ay1-ay0}" fill="none" class="axis"/>')

    items_a = [
        ("Flagship\nVQ", s["ind_agg"]["SlotAligned_v7_Adapt"]["async_event_rate_mean"] * 100, s["raw_agg"]["SlotAligned_v7_Raw"]["all_slas_met_frac"] * 100, "#1d4ed8"),
        ("NoVQ\nlam2.2", s["ind_agg"]["NoVQ_lam2.2_FullNoVQ"]["async_event_rate_mean"] * 100, s["raw_agg"]["NoVQ_lam2.2_Raw"]["all_slas_met_frac"] * 100, "#9ca3af"),
        ("NoVQ\nlam6.0", s["ind_agg"]["NoVQ_lam6.0_FullNoVQ"]["async_event_rate_mean"] * 100, s["raw_agg"]["NoVQ_lam6.0_Raw"]["all_slas_met_frac"] * 100, "#6b7280"),
        ("NoVQ\nlam8.0", s["ind_agg"]["NoVQ_lam8.0_FullNoVQ"]["async_event_rate_mean"] * 100, s["raw_agg"]["NoVQ_lam8.0_Raw"]["all_slas_met_frac"] * 100, "#4b5563"),
        ("DeepMLP\nVQ", s["ind_agg"]["External_DeepMLP_LagPPO_VQ"]["async_event_rate_mean"] * 100, s["raw_agg"]["External_DeepMLP_LagPPO_VQ_Raw"]["all_slas_met_frac"] * 100, "#7c3aed"),
        ("DeepMLP\nNoVQ6", s["ind_agg"]["External_DeepMLP_LagPPO_NoVQ60"]["async_event_rate_mean"] * 100, s["raw_agg"]["External_DeepMLP_LagPPO_NoVQ60_Raw"]["all_slas_met_frac"] * 100, "#a78bfa"),
    ]
    step_a = (ax1 - ax0) / len(items_a)
    for i, (lbl, aet, rawm, col) in enumerate(items_a):
        xc = ax0 + (i + 0.5) * step_a
        bw = 18.0
        # Bar 1: AET
        ya = sya(aet)
        lines.append(f'<rect x="{xc-bw-2:.1f}" y="{ya:.1f}" width="{bw:.1f}" height="{ay1-ya:.1f}" fill="{col}"/>')
        lines.append(f'<text x="{xc-bw/2-2:.1f}" y="{ya-5:.1f}" text-anchor="middle" font-size="8.5" font-weight="700" fill="{col}">{aet:.1f}</text>')
        # Bar 2: Raw Met
        yr = sya(rawm)
        lines.append(f'<rect x="{xc+2:.1f}" y="{yr:.1f}" width="{bw:.1f}" height="{ay1-yr:.1f}" fill="#10b981" fill-opacity="0.82"/>')
        lines.append(f'<text x="{xc+bw/2+2:.1f}" y="{yr-5:.1f}" text-anchor="middle" font-size="8.5" font-weight="700" fill="#047857">{rawm:.1f}</text>')
        p1, p2 = lbl.split("\n")
        lines.append(f'<text x="{xc:.1f}" y="{ay1+15}" text-anchor="middle" class="tick">{_esc(p1)}</text>')
        lines.append(f'<text x="{xc:.1f}" y="{ay1+27}" text-anchor="middle" class="tick">{_esc(p2)}</text>')

    # Legend (a)
    lines.append(f'<rect x="{ax0+10}" y="{ay1+42}" width="11" height="11" fill="#1d4ed8"/>')
    lines.append(f'<text x="{ax0+26}" y="{ay1+51}" class="small">Left bar: In-Dist AET (%) (+4.51 pp vs NoVQ6; +8.87 pp in DeepMLP)</text>')
    lines.append(f'<rect x="{ax0+10}" y="{ay1+57}" width="11" height="11" fill="#10b981"/>')
    lines.append(f'<text x="{ax0+26}" y="{ay1+66}" class="small">Right bar: Unshielded Raw All-Met (%)</text>')

    # Panel (b): Clean 2x2 Train-Shield x Val-Select + FixedR5 Override contrast
    bx0, by0, bx1, by1 = 545, 66, 930, 365
    lines.append(f'<text x="{(bx0+bx1)/2:.1f}" y="48" text-anchor="middle" class="axis-lbl">(b) 2x2 Shield x Select: Raw Met (%) &amp; Batch Override (%)</text>')

    def syb(v: float) -> float:
        return by1 - (v / 105.0) * (by1 - by0)

    for yv in (0, 25, 50, 75, 100):
        y = syb(float(yv))
        lines.append(f'<line x1="{bx0}" y1="{y:.1f}" x2="{bx1}" y2="{y:.1f}" class="grid"/>')
        lines.append(f'<text x="{bx0-8}" y="{y+3.5:.1f}" text-anchor="end" class="tick">{yv}%</text>')
    lines.append(f'<rect x="{bx0}" y="{by0}" width="{bx1-bx0}" height="{by1-by0}" fill="none" class="axis"/>')

    items_b = [
        ("NoSh x\nRawSel", s["raw_agg"]["SlotAligned_v7_Raw"]["all_slas_met_frac"] * 100, s["cf_agg"]["SlotAligned_v7_Adapt"]["cbf_true_override_frac"] * 100),
        ("NoSh x\nShSel", s["raw_agg"]["NoShield_ShieldSel_v7_Raw"]["all_slas_met_frac"] * 100, None),
        ("FixedR5\n(NoSh)", s["raw_agg"]["SlotAligned_v7_Raw"]["all_slas_met_frac"] * 100, s["cf_agg"]["SlotAligned_v7_FixedR5"]["cbf_true_override_frac"] * 100),
        ("Shield x\nRawSel", s["raw_agg"]["Shield_RawSel_v7_Raw"]["all_slas_met_frac"] * 100, s["cf_agg"]["Shield_RawSel_v7_Adapt"]["cbf_true_override_frac"] * 100),
        ("Shield x\nShSel", s["raw_agg"]["Shield_ShieldSel_v7_Raw"]["all_slas_met_frac"] * 100, s["cf_agg"]["Shield_ShieldSel_v7_Adapt"]["cbf_true_override_frac"] * 100),
    ]
    step_b = (bx1 - bx0) / len(items_b)
    for i, (lbl, rawm, ovr) in enumerate(items_b):
        xc = bx0 + (i + 0.5) * step_b
        bw = 20.0
        yr = syb(rawm)
        lines.append(f'<rect x="{xc-bw-2:.1f}" y="{yr:.1f}" width="{bw:.1f}" height="{by1-yr:.1f}" fill="#2563eb"/>')
        lines.append(f'<text x="{xc-bw/2-2:.1f}" y="{yr-5:.1f}" text-anchor="middle" font-size="8.5" font-weight="700" fill="#1d4ed8">{rawm:.1f}</text>')
        if ovr is not None:
            yo = syb(ovr)
            lines.append(f'<rect x="{xc+2:.1f}" y="{yo:.1f}" width="{bw:.1f}" height="{max(2.0, by1-yo):.1f}" fill="#ef4444"/>')
            lines.append(f'<text x="{xc+bw/2+2:.1f}" y="{yo-5:.1f}" text-anchor="middle" font-size="8.5" font-weight="700" fill="#dc2626">{ovr:.2f}</text>')
        p1, p2 = lbl.split("\n")
        lines.append(f'<text x="{xc:.1f}" y="{by1+15}" text-anchor="middle" class="tick">{_esc(p1)}</text>')
        lines.append(f'<text x="{xc:.1f}" y="{by1+27}" text-anchor="middle" class="tick">{_esc(p2)}</text>')

    lines.append(f'<rect x="{bx0+8}" y="{by1+42}" width="11" height="11" fill="#2563eb"/>')
    lines.append(f'<text x="{bx0+24}" y="{by1+51}" class="small">Blue: Raw Met (%) | Train-Shield: -2.66 pp (Holm=0.004)</text>')
    lines.append(f'<rect x="{bx0+8}" y="{by1+57}" width="11" height="11" fill="#ef4444"/>')
    lines.append(f'<text x="{bx0+24}" y="{by1+66}" class="small">Red: Batch Ovr (%) | Adapt 0.21% vs FixedR5 7.37%</text>')

    out = OUT_DIR / "fig2_v7_vq_frontier_and_shield_2x2.svg"
    _svg_write(out, lines)
    return out


def _gen_fig3_phy_and_tscai(s: dict) -> Path:
    W, H = 960, 440
    lines = _svg_open(W, H)
    lines.append(f'<text x="{W/2:.1f}" y="24" text-anchor="middle" class="title">(a) Audit-Closed Continuous PHY &amp; Abstract LDPC  |  (b) CausalTSCAI Drift &amp; NoisySR</text>')

    # Panel (a)
    ax0, ay0, ax1, ay1 = 68, 66, 485, 355
    lines.append(f'<text x="{(ax0+ax1)/2:.1f}" y="48" text-anchor="middle" class="axis-lbl">(a) Clean PHY / TS 38.214 T5.1.3.1-1 LDPC All-Met (%)</text>')

    def sya(v: float) -> float:
        return ay1 - (v / 106.0) * (ay1 - ay0)

    for yv in (0, 25, 50, 75, 100):
        y = sya(float(yv))
        lines.append(f'<line x1="{ax0}" y1="{y:.1f}" x2="{ax1}" y2="{y:.1f}" class="grid"/>')
        lines.append(f'<text x="{ax0-8}" y="{y+3.5:.1f}" text-anchor="end" class="tick">{yv}%</text>')
    lines.append(f'<rect x="{ax0}" y="{ay0}" width="{ax1-ax0}" height="{ay1-ay0}" fill="none" class="axis"/>')

    phy_groups = [
        ("m0 SINR\nNom", "phy_m0_sinr_nom"),
        ("m0 SINR\nOLLA", "phy_m0_sinr_olla"),
        ("LDPC\nNom", "abstract_ldpc_nom"),
        ("LDPC\nOLLA", "abstract_ldpc_olla_shock"),
    ]
    phy_series = [
        ("SlotAligned_v7_Adapt", "Flagship Adapt", "#1d4ed8"),
        ("External_DeepMLP_LagPPO_VQ", "Ext. DeepMLP-VQ", "#7c3aed"),
        ("CausalExact1Batch_BnB_v2", "Exact-1B BnB", "#d97706"),
        ("SlotAligned_v7_NoLAVQ", "No LA-VQ", "#6b7280"),
        ("CG_URLLC_OLLA3%", "CG URLLC-3%", "#ef4444"),
    ]
    gw = (ax1 - ax0) / len(phy_groups)
    bw = 14.0
    for gi, (glbl, sc) in enumerate(phy_groups):
        gx = ax0 + (gi + 0.5) * gw
        start_x = gx - (len(phy_series) * bw + (len(phy_series) - 1) * 2) / 2.0
        for si, (arm, _nm, col) in enumerate(phy_series):
            val = s["phy_agg"][sc][arm]["met"] * 100.0
            bx = start_x + si * (bw + 2)
            by = sya(val)
            lines.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw:.1f}" height="{ay1-by:.1f}" fill="{col}"/>')
            if si == 0:
                lines.append(f'<text x="{bx+bw/2:.1f}" y="{by-5:.1f}" text-anchor="middle" font-size="8.2" font-weight="700" fill="{col}">{val:.1f}</text>')
        p1, p2 = glbl.split("\n")
        lines.append(f'<text x="{gx:.1f}" y="{ay1+15}" text-anchor="middle" class="tick">{_esc(p1)}</text>')
        lines.append(f'<text x="{gx:.1f}" y="{ay1+27}" text-anchor="middle" class="tick">{_esc(p2)}</text>')

    # Legend (a)
    lx = ax0
    for idx_s, (_a, nm, col) in enumerate(phy_series):
        row = idx_s // 3
        col_i = idx_s % 3
        x_l = lx + col_i * 140
        y_l = ay1 + 46 + row * 16
        lines.append(f'<rect x="{x_l}" y="{y_l-9}" width="10" height="10" fill="{col}"/>')
        lines.append(f'<text x="{x_l+14}" y="{y_l}" class="small">{_esc(nm)}</text>')

    # Panel (b): TSCAI & NoisySR
    bx0, by0, bx1, by1 = 545, 66, 935, 355
    lines.append(f'<text x="{(bx0+bx1)/2:.1f}" y="48" text-anchor="middle" class="axis-lbl">(b) Non-BLER TSCAI Drift &amp; 15% SR-Drop All-Met (%)</text>')
    for yv in (0, 25, 50, 75, 100):
        y = sya(float(yv))
        lines.append(f'<line x1="{bx0}" y1="{y:.1f}" x2="{bx1}" y2="{y:.1f}" class="grid"/>')
        lines.append(f'<text x="{bx0-8}" y="{y+3.5:.1f}" text-anchor="end" class="tick">{yv}%</text>')
    lines.append(f'<rect x="{bx0}" y="{by0}" width="{bx1-bx0}" height="{by1-by0}" fill="none" class="axis"/>')

    ts_groups = [
        ("+4.15ms", s["tc_agg"]["nonbler_periodic_tscai_drift"]),
        ("+6.0ms", s["tc_agg"]["tscai_pos_6ms"]),
        ("JitterRec", s["tc_agg"]["tscai_jitter_recover"]),
        ("+4.15\nNoisySR", s["tn_agg"]["tscai_415_noisySR"]),
        ("+6.0\nNoisySR", s["tn_agg"]["tscai_600_noisySR"]),
    ]
    ts_series = [
        ("SlotAligned_v7_Adapt", "Flagship Adapt", "#1d4ed8"),
        ("LinearIdx_v7_Adapt", "LinearIdx", "#ea580c"),
        ("SlotAligned_v7_NoTrack", "No-Tracker", "#9ca3af"),
        ("CG_Type1_PF", "CG Type-1 PF", "#ef4444"),
    ]
    gw2 = (bx1 - bx0) / len(ts_groups)
    bw2 = 13.5
    for gi, (glbl, dmap) in enumerate(ts_groups):
        gx = bx0 + (gi + 0.5) * gw2
        start_x = gx - (len(ts_series) * bw2 + (len(ts_series) - 1) * 2) / 2.0
        for si, (arm, _nm, col) in enumerate(ts_series):
            val = dmap[arm]["met"] * 100.0
            bx = start_x + si * (bw2 + 2)
            by = sya(val)
            lines.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw2:.1f}" height="{max(1.5, by1-by):.1f}" fill="{col}"/>')
            if si == 0:
                lines.append(f'<text x="{bx+bw2/2:.1f}" y="{by-5:.1f}" text-anchor="middle" font-size="8.2" font-weight="700" fill="{col}">{val:.1f}</text>')
        parts = glbl.split("\n")
        lines.append(f'<text x="{gx:.1f}" y="{by1+15}" text-anchor="middle" class="tick">{_esc(parts[0])}</text>')
        if len(parts) > 1:
            lines.append(f'<text x="{gx:.1f}" y="{by1+27}" text-anchor="middle" class="tick">{_esc(parts[1])}</text>')

    lines.append(f'<text x="{bx0}" y="{by1+48}" class="small">Strict 0 false triggers: Nominal, Burst, -2ms, +2ms.</text>')
    lines.append(f'<text x="{bx0}" y="{by1+64}" class="small">Blue: Flagship | Orange: LinearIdx | Gray: NoTrack | Red: CG</text>')

    out = OUT_DIR / "fig3_v7_clean_phy_ldpc_and_tscai.svg"
    _svg_write(out, lines)
    return out


def _gen_fig4_envelope_and_latency(s: dict) -> Path:
    W, H = 960, 440
    lines = _svg_open(W, H)
    lines.append(f'<text x="{W/2:.1f}" y="24" text-anchor="middle" class="title">(a) Load Sweep vs. Non-Causal Oracle  |  (b) Online Per-Batch Inference Latency vs. 500 us Budget</text>')

    # Panel (a): Load Sweep 0.50x..1.50x AET curves
    ax0, ay0, ax1, ay1 = 72, 66, 470, 355
    lines.append(f'<text x="{(ax0+ax1)/2:.1f}" y="48" text-anchor="middle" class="axis-lbl">(a) Async Event Timely Rate Across 0.50x-1.50x Load</text>')
    loads = ["load_0.50x", "load_0.75x", "load_1.00x", "load_1.25x", "load_1.50x"]
    load_x = [0.50, 0.75, 1.00, 1.25, 1.50]

    def sxa(v: float) -> float:
        return ax0 + (v - 0.45) / (1.55 - 0.45) * (ax1 - ax0)

    def sya(v: float) -> float:
        return ay1 - (v - 40.0) / (100.0 - 40.0) * (ay1 - ay0)

    for xv in load_x:
        x = sxa(xv)
        lines.append(f'<line x1="{x:.1f}" y1="{ay0}" x2="{x:.1f}" y2="{ay1}" class="grid"/>')
        lines.append(f'<text x="{x:.1f}" y="{ay1+16}" text-anchor="middle" class="tick">{xv:.2f}x</text>')
    for yv in (45, 55, 65, 75, 85, 95):
        y = sya(float(yv))
        lines.append(f'<line x1="{ax0}" y1="{y:.1f}" x2="{ax1}" y2="{y:.1f}" class="grid"/>')
        lines.append(f'<text x="{ax0-8}" y="{y+3.5:.1f}" text-anchor="end" class="tick">{yv}%</text>')
    lines.append(f'<rect x="{ax0}" y="{ay0}" width="{ax1-ax0}" height="{ay1-ay0}" fill="none" class="axis"/>')

    curves = [
        ("NonCausal_SLAFeasible_Oracle_BnB", "Non-Causal SLA Oracle", "#111827", "5,4"),
        ("SlotAligned_v7_Adapt", "Flagship Adapt (100% Met)", "#1d4ed8", ""),
        ("CausalExact1Batch_BnB_v2", "Exact-1B BnB (100% Met)", "#d97706", ""),
        ("LinearIdx_v7_Adapt", "LinearIdx", "#ea580c", "3,3"),
        ("CG_Type1_PF", "CG Type-1 PF", "#ef4444", ""),
    ]
    for arm, nm, col, dash in curves:
        pts = [(sxa(lx), sya(s["pl_agg"][sc][arm]["async"] * 100.0)) for lx, sc in zip(load_x, loads)]
        pstr = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
        da = f' stroke-dasharray="{dash}"' if dash else ""
        sw = "2.6" if arm == "SlotAligned_v7_Adapt" else "1.8"
        lines.append(f'<polyline points="{pstr}" fill="none" stroke="{col}" stroke-width="{sw}"{da}/>')
        for x, y in pts:
            lines.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.2" fill="{col}"/>')

    for idx_c, (_a, nm, col, _d) in enumerate(curves):
        row = idx_c // 2
        col_i = idx_c % 2
        xl = ax0 + col_i * 205
        yl = ay1 + 38 + row * 15
        lines.append(f'<line x1="{xl}" y1="{yl-3}" x2="{xl+14}" y2="{yl-3}" stroke="{col}" stroke-width="2.4"/>')
        lines.append(f'<text x="{xl+19}" y="{yl}" class="small">{_esc(nm)}</text>')

    # Panel (b): 32-UE Congested Online Per-Batch Inference Latency (mean & p99 vs 500 us PDCCH budget)
    bx0, by0, bx1, by1 = 550, 66, 935, 355
    lines.append(f'<text x="{(bx0+bx1)/2:.1f}" y="48" text-anchor="middle" class="axis-lbl">(b) 32-UE Congested Latency (us) &amp; &gt;500 us Deadline Rate</text>')
    lat32 = s["theory_and_latency"]["latency"]["32ue_congested"]
    lat_arms = [
        ("SlotAligned_v7_Adapt", "Flagship (225p)", "#1d4ed8"),
        ("External_DeepMLP_LagPPO_VQ", "DeepMLP (909p)", "#7c3aed"),
        ("FixedPLCPrio_LearnedRes", "FixedPLC+Res", "#0f766e"),
        ("CausalExact1Batch_BnB_v2", "Exact-1B BnB", "#d97706"),
        ("LinearIdx_v7_Adapt", "LinearIdx", "#ea580c"),
        ("CG_Type1_PF", "CG Type-1 PF", "#6b7280"),
    ]
    xmax_us = 1080.0

    def sxb(v: float) -> float:
        return bx0 + (v / xmax_us) * (bx1 - bx0)

    for xv in (0, 250, 500, 750, 1000):
        x = sxb(float(xv))
        lines.append(f'<line x1="{x:.1f}" y1="{by0}" x2="{x:.1f}" y2="{by1}" class="grid"/>')
        lines.append(f'<text x="{x:.1f}" y="{by1+16}" text-anchor="middle" class="tick">{xv} us</text>')
    # 500 us PDCCH budget dashed red line
    x500 = sxb(500.0)
    lines.append(f'<line x1="{x500:.1f}" y1="{by0}" x2="{x500:.1f}" y2="{by1}" stroke="#dc2626" stroke-width="1.8" stroke-dasharray="5,4"/>')
    lines.append(f'<text x="{x500+4:.1f}" y="{by0+14}" font-size="9.0" font-weight="700" fill="#dc2626">500 us PDCCH budget</text>')
    lines.append(f'<rect x="{bx0}" y="{by0}" width="{bx1-bx0}" height="{by1-by0}" fill="none" class="axis"/>')

    row_h = (by1 - by0 - 20) / len(lat_arms)
    for i, (arm, nm, col) in enumerate(lat_arms):
        d = lat32[arm]
        yc = by0 + 22 + (i + 0.5) * row_h
        xm = sxb(d["mean_us"])
        x99 = sxb(min(xmax_us - 10, d["p99_us"]))
        lines.append(f'<rect x="{bx0}" y="{yc-8:.1f}" width="{xm-bx0:.1f}" height="16" fill="{col}" fill-opacity="0.82"/>')
        lines.append(f'<line x1="{xm:.1f}" y1="{yc:.1f}" x2="{x99:.1f}" y2="{yc:.1f}" stroke="{col}" stroke-width="2"/>')
        lines.append(f'<line x1="{x99:.1f}" y1="{yc-5:.1f}" x2="{x99:.1f}" y2="{yc+5:.1f}" stroke="{col}" stroke-width="2"/>')
        lines.append(f'<text x="{bx0-6}" y="{yc+3.5:.1f}" text-anchor="end" font-size="9.0" font-weight="600">{_esc(nm)}</text>')
        ovr_txt = f"{d['mean_us']:.0f}us ({d['over_500us_frac']*100:.1f}% >500)"
        tx = min(bx1 - 6, x99 + 6)
        anc = "start" if x99 < bx1 - 120 else "end"
        ty = yc + 3.5 if anc == "start" else yc - 10.5
        lines.append(f'<text x="{tx:.1f}" y="{ty:.1f}" text-anchor="{anc}" font-size="8.4" font-weight="600" fill="{col}">{_esc(ovr_txt)}</text>')

    lines.append(f'<text x="{bx0}" y="{by1+38}" class="small">Bar = mean us; whisker = p99 us (Python 3.12, Intel Core CPU).</text>')
    lines.append(f'<text x="{bx0}" y="{by1+54}" class="small">225p Flagship: 4.7% &gt;500 us vs. 909p DeepMLP: 75.0% &gt;500 us.</text>')

    out = OUT_DIR / "fig4_v7_envelope_and_latency.svg"
    _svg_write(out, lines)
    return out


def _gen_fig5_global_holm_forest(s: dict) -> Path:
    W, H = 940, 490
    px0, py0, px1, py1 = 275, 68, 695, 435
    gc = s["global_confirmatory_holm_m12"]

    labels = {
        "C01_AET_vs_CausalExactBnBv2": "C01: AET vs. Exact-1B BnB",
        "C02_AET_vs_LinearIdx": "C02: AET vs. LinearIdx",
        "C03_AET_vs_HybridSlack": "C03: AET vs. HybridSlack",
        "C04_AET_vs_VQDPP": "C04: AET vs. VQ-DPP",
        "C05_AET_vs_MLWDF": "C05: AET vs. M-LWDF",
        "C06_AET_vs_CG": "C06: AET vs. CG Type-1 PF",
        "C07_OvrCut_FixedR5_minus_Adapt": "C07: Override Cut (FixedR5 - Adapt)",
        "C08_Stress3_Adapt_vs_FixedR3": "C08: 3-Stress (Adapt - FixedR3)",
        "C09_RawMet_NoShield_vs_Shield_SameRawSel": "C09: Raw Met (NoShield - Shield)",
        "C10_Pareto_AET_vs_NoVQ_lam6": "C10: AET vs. NoVQ (lam=6)",
        "C11_PHY_CleanOLLA_Met_vs_NoLAVQ": "C11: Clean PHY OLLA vs. NoLA-VQ",
        "C12_PHY_CleanLDPC_OLLA_Met_vs_CG3": "C12: Clean LDPC OLLA vs. CG-3%",
    }

    lines = _svg_open(W, H)
    lines.append(f'<text x="{W/2:.1f}" y="25" text-anchor="middle" class="title">Single Study-Wide Global Holm-Bonferroni Confirmatory Family (m = 12, FWER &lt;= 0.05)</text>')
    lines.append(f'<text x="{W/2:.1f}" y="43" text-anchor="middle" class="subtitle">Blind N=64 confirmation: 12/12 positive, 11/12 raw p&lt;0.05, 10/12 Global Holm p&lt;=0.05 (4/4 operational floors PASS)</text>')

    # Use symlog-like mapping so both +1..+10 pp and +38..+71 pp are crystal clear!
    def xmap(pp: float) -> float:
        sgn = 1.0 if pp >= 0.0 else -1.0
        val = sgn * math.log1p(abs(pp) / 4.0)
        vmin = -math.log1p(3.0 / 4.0)
        vmax = math.log1p(85.0 / 4.0)
        return px0 + (val - vmin) / (vmax - vmin) * (px1 - px0)

    for tv in (-2, 0, 2, 5, 10, 20, 40, 80):
        x = xmap(float(tv))
        cls = 'stroke="#dc2626" stroke-width="1.3" stroke-dasharray="4,3"' if tv == 0 else 'class="grid"'
        lines.append(f'<line x1="{x:.1f}" y1="{py0}" x2="{x:.1f}" y2="{py1}" {cls}/>')
        lines.append(f'<text x="{x:.1f}" y="{py1+16}" text-anchor="middle" class="tick">{tv:+d} pp</text>')
    lines.append(f'<rect x="{px0}" y="{py0}" width="{px1-px0}" height="{py1-py0}" fill="none" class="axis"/>')
    lines.append(f'<text x="{(px0+px1)/2:.1f}" y="{py1+38}" text-anchor="middle" class="axis-lbl">Paired Clustered Effect Size (pp, compressive log scale)</text>')
    lines.append(f'<text x="710" y="{py0-8}" font-size="10.0" font-weight="700">Effect [95% CI] | Holm p</text>')

    keys = list(labels.keys())
    rh = (py1 - py0) / len(keys)
    for i, k in enumerate(keys):
        v = gc[k]
        yc = py0 + (i + 0.5) * rh
        md = v["mean_diff"] * 100.0
        lo = v["ci95_low"] * 100.0
        hi = v["ci95_high"] * 100.0
        ok = bool(v["mean_diff"] > 0 and v["sig_holm_005"])
        col = "#15803d" if ok else "#b45309"
        if i % 2 == 1:
            lines.append(f'<rect x="{px0}" y="{yc-rh/2:.1f}" width="{px1-px0}" height="{rh:.1f}" fill="#f9fafb"/>')
        x_lo, x_md, x_hi = xmap(lo), xmap(md), xmap(hi)
        lines.append(f'<line x1="{x_lo:.1f}" y1="{yc:.1f}" x2="{x_hi:.1f}" y2="{yc:.1f}" stroke="{col}" stroke-width="2.2"/>')
        lines.append(f'<circle cx="{x_md:.1f}" cy="{yc:.1f}" r="4.2" fill="{col}"/>')
        lines.append(f'<text x="{px0-10}" y="{yc+3.5:.1f}" text-anchor="end" font-size="9.5" font-weight="600">{_esc(labels[k])}</text>')
        stat_s = f"{md:+.2f} [{lo:+.2f}, {hi:+.2f}] | {v['p_holm_str']}"
        lines.append(f'<text x="710" y="{yc+3.5:.1f}" font-size="9.0" font-weight="600" fill="{col}">{_esc(stat_s)}</text>')

    out = OUT_DIR / "fig5_v7_global_holm_m12_forest.svg"
    _svg_write(out, lines)
    return out


def _write_tables_and_readme(s: dict) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    arms = list(s["ind_agg"].keys())
    csv_path = OUT_DIR / "table1_v7_cert16_main_arms.csv"
    md_path = OUT_DIR / "table1_v7_cert16_main_arms.md"

    headers = [
        "Arm", "InDist_Met_Pct", "Slips", "AET_Pct", "WUE_Pct",
        "Stress3_Pct", "BLER20_Pct", "OLLA_Pct", "Raw_Met_Pct", "CF_Batch_Ovr_Pct",
    ]
    rows_md = [
        "# Master Table — Frozen `v7 (OARC-v5) CERT16 [2768..2831]` (`N = 64`, `10` Seeds)",
        "",
        "| Arm | In-Dist Met | Slips | AET | W-UE | 3-Stress | BLER20 | OLLA-Shock | Raw Met | Batch Ovr |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(headers)
        for a in arms:
            ia = s["ind_agg"][a]
            mc = s["main_ci"][a]
            ps = mc["per_stress_ci"]
            s3 = f"{mc['stress3_ci']['mean']*100:.2f}%" if mc["stress3_ci"] else "—"
            b20 = f"{ps['imp_high_bler_20pct']['mean']*100:.2f}%" if ps else "—"
            oll = f"{ps['phy_olla_inspired_shock']['mean']*100:.2f}%" if ps else "—"
            r_arm = a.replace("_Adapt", "_Raw").replace("_FixedR5", "_Raw").replace("_FixedR3", "_Raw").replace("_FullNoVQ", "_Raw")
            if a in ("External_DeepMLP_LagPPO_VQ", "External_DeepMLP_LagPPO_NoVQ22", "External_DeepMLP_LagPPO_NoVQ60"):
                r_arm = a + "_Raw"
            rm = f"{s['raw_agg'][r_arm]['all_slas_met_frac']*100:.2f}%" if r_arm in s["raw_agg"] else "—"
            ovr = f"{s['cf_agg'][a]['cbf_true_override_frac']*100:.2f}%" if a in s["cf_agg"] else "—"
            slp = f"{mc['indist_slips']['slips']}/{mc['indist_slips']['total']}"
            row = [
                a,
                f"{ia['all_slas_met_frac_mean']*100:.2f}%",
                slp,
                f"{ia['async_event_rate_mean']*100:.2f}%",
                f"{ia['async_worst_ue_mean']*100:.2f}%",
                s3, b20, oll, rm, ovr,
            ]
            w.writerow(row)
            rows_md.append("| " + " | ".join([f"`{row[0]}`"] + row[1:]) + " |")
    md_path.write_text("\n".join(rows_md) + "\n", encoding="utf-8")

    readme = [
        "# v7 (`OARC-v5`) CERT16 出版与外审图表包",
        "",
        "本目录完全由**已冻结的单次盲测 `v7 CERT16 [2768..2831]` 证据**自动生成（纯 Python 标准库，零重跑、零修改冻结数据）。",
        "- 数据源：`r20_6g_tsn/artifacts/v7_cert16_final_20261203/summary_v7_cert.json`",
        "- 生成脚本：`python tools/generate_v7_cert16_figures.py`（全部 SVG 通过零溢出、零文本重叠与无内部代号校验）",
        "- 只读审计脚本：`python tools/audit_v7_cert16.py`（校验 `19/19` SHA-256 锁 + 协议 + 回执，并从原始逐回合面板重算 15 项核心指标）",
        "",
        "## 文件清单",
        "",
        "| 文件 | 内容与评审用途 |",
        "|---|---|",
        "| `fig1_v7_pareto_aet_stress3.svg` | 全主臂 AET vs 3-Stress 前沿分布（含 `RD`、`FixedPLC+Res`、`909p DeepMLP`、`BnB v2` 与 `NoVQ` 帕累托曲线） |",
        "| `fig2_v7_vq_frontier_and_shield_2x2.svg` | (a) VQ 前沿外移（含 909p 外部 DeepMLP 独立复现 `+8.87 pp`）；(b) 10 种子无混杂 `2×2 Train-Shield × Val-Select` 与改写率对比 |",
        "| `fig3_v7_clean_phy_ldpc_and_tscai.svg` | (a) 审计项 01/09 清零后的连续 PHY 与 TS 38.214 T5.1.3.1-1 LDPC 抽象；(b) `CausalTSCAI v2` & `15%` 丢包 `NoisySR` |",
        "| `fig4_v7_envelope_and_latency.svg` | (a) `0.50x–1.50x` 负载扫描 vs 100%-SLA 非因果 Oracle；(b) `32 UE` 拥塞在线微秒延迟与 `500 µs` PDCCH 预算违约率 |",
        "| `fig5_v7_global_holm_m12_forest.svg` | 全研究单一 `Global Holm-Bonferroni (m = 12, FWER <= 0.05)` 森林图（如实展示 `10/12` 显著及 `C02/C08` 边界） |",
        "| `table1_v7_cert16_main_arms.{csv,md}` | 27 臂冻结盲测完整总表（供外审直接核对与论文制表） |",
    ]
    (OUT_DIR / "README.md").write_text("\n".join(readme) + "\n", encoding="utf-8")


def main() -> int:
    s = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    _write_tables_and_readme(s)
    outs = [
        _gen_fig1_pareto(s),
        _gen_fig2_vq_and_shield(s),
        _gen_fig3_phy_and_tscai(s),
        _gen_fig4_envelope_and_latency(s),
        _gen_fig5_global_holm_forest(s),
    ]
    for p in outs:
        print(f"OK (clean layout + zero overlap + hygiene): {p.relative_to(ROOT)}")
    print(f"Generated {len(outs)} vector SVGs + CSV/MD master table in {OUT_DIR.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
