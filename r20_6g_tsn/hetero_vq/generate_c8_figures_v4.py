"""Generate Final Camera-Ready Figures 15 & 16 for Stage C8 (`v4` Final Freeze) with HARD Zero-Overflow AND Zero-Overlap Verification:
- Fig. 15: (a) Complete Unified 2D Protection x Efficiency Pareto Space (NoVQ anchor curve `r=3,5` + VQ-Static `r=2..5`
  + VQ-DynV `r=2..5` + 3GPP CG-T1 + JWR-PF + 120-ep Tuned Buf-VQDPP & Buf-MLWDF);
  (b) Complete `VQ x DynV` 2x2 Factorial at BOTH `r=3` (Efficiency-First) & `r=5` (Safety-First Default) + `NoVQ_NoCBF`.
- Fig. 16: (a) 120-Ep `TRAIN` Grid Sensitivity Spectrum (16 VQ-DPP + 16 M-LWDF points vs OARC-DynV `r=3`/`r=5`);
  (b) Complete 14-Method `16 UE` & `32 UE` P99 Online Latency vs 500 us PDCCH Slot (incl. ALL 4 Safe-RL + Exact B&B).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import List, Tuple
import xml.etree.ElementTree as ET
from xml.sax.saxutils import escape as xml_esc

from r20_6g_tsn.hetero_vq.stage_c5_oarc_dynv_closure_v4 import C5_STRESS_3
from r20_6g_tsn.hetero_vq.stage_c8_v4_freeze_v4 import C8_OUT_DIR, C8_TRAIN120_RULES


def assert_svg_clean_layout(svg_path: Path, margin_px: float = 4.0) -> None:
    """Hard layout verification: valid XML + ZERO canvas overflow + ZERO pairwise text-label overlap!"""
    root = ET.fromstring(svg_path.read_text(encoding="utf-8"))
    assert root.tag.endswith("svg"), f"Invalid SVG root in {svg_path}"
    vb = [float(x) for x in root.attrib["viewBox"].split()]
    w_box, h_box = vb[2], vb[3]
    font_px_map = {"title": 13.5, "lbl": 9.2, "tick": 9.2, "note": 8.6}
    boxes: List[Tuple[str, float, float, float, float]] = []

    for el in root.iter():
        if not el.tag.endswith("text"):
            continue
        txt = (el.text or "").strip()
        if not txt or "x" not in el.attrib:
            continue
        x = float(el.attrib["x"])
        y = float(el.attrib.get("y", "0"))
        cls = el.attrib.get("class", "note")
        fpx = font_px_map.get(cls, 9.0)
        est_w = len(txt) * fpx * 0.56
        anchor = el.attrib.get("text-anchor", "start")
        tf = el.attrib.get("transform", "")
        if "rotate(-90" in tf or "rotate(90" in tf:
            top, bot = y - 0.5 * est_w, y + 0.5 * est_w
            if top < -margin_px or bot > h_box + margin_px or x < -margin_px or x > w_box + margin_px:
                raise AssertionError(f"Rotated SVG overflow in {svg_path.name}: {txt!r}")
            continue
        if anchor == "start":
            left, right = x, x + est_w
        elif anchor == "end":
            left, right = x - est_w, x
        else:
            left, right = x - 0.5 * est_w, x + 0.5 * est_w
        top, bot = y - fpx, y + 1.0
        if left < -margin_px or right > w_box + margin_px or top < -margin_px or bot > h_box + margin_px:
            raise AssertionError(
                f"SVG boundary overflow in {svg_path.name}: {txt!r} box=[{left:.1f},{top:.1f},{right:.1f},{bot:.1f}] vs [{w_box},{h_box}]"
            )
        boxes.append((txt, left, top, right, bot))

    overlaps = []
    for i in range(len(boxes)):
        t1, a0, b0, a1, b1 = boxes[i]
        for j in range(i + 1, len(boxes)):
            t2, c0, d0, c1, d1 = boxes[j]
            if a0 < c1 and c0 < a1 and b0 < d1 and d0 < b1:
                overlaps.append((t1, t2))
    if overlaps:
        raise AssertionError(f"SVG text-label overlap in {svg_path.name}: {overlaps}")


def generate_c8_figures(phase: str = "cert11", out_dir: Path = C8_OUT_DIR) -> Tuple[Path, Path]:
    s = json.loads((out_dir / f"summary_{phase}.json").read_text(encoding="utf-8"))
    r120 = json.loads(C8_TRAIN120_RULES.read_text(encoding="utf-8"))
    ind = s["indist_3reg"]
    sh = s["shifts"]
    n_eps = s["n_episodes"]
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    W, H = 1400, 580

    # =========================================================================
    # Figure 15: (a) Unified Complete 2D Pareto Space | (b) VQ x DynV 2x2 Factorial
    # =========================================================================
    svg: List[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        "<style>",
        "  text { font-family: 'Segoe UI', Arial, sans-serif; fill: #1e293b; }",
        "  .title { font-size: 13.5px; font-weight: 700; }",
        "  .axis { stroke: #475569; stroke-width: 1.2; }",
        "  .grid { stroke: #e2e8f0; stroke-width: 0.9; stroke-dasharray: 3,3; }",
        "  .tick { font-size: 9.2px; fill: #475569; }",
        "  .lbl { font-size: 9.2px; font-weight: 600; }",
        "  .note { font-size: 8.6px; fill: #475569; }",
        "</style>",
        f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
        f'<text x="24" y="28" class="title">{xml_esc(f"(a) Complete 2D Pareto Frontier: VQ Efficiency vs Protection ({phase.upper()}, N={n_eps})")}</text>',
    ]
    px0, px1, py0, py1 = 74.0, 670.0, 56.0, 474.0
    x_min, x_max = 46.0, 74.0
    y_min, y_max = 58.0, 100.0

    def mx(v: float) -> float:
        return px0 + (max(x_min, min(x_max, v)) - x_min) / (x_max - x_min) * (px1 - px0)

    def my(v: float) -> float:
        return py1 - (max(y_min, min(y_max, v)) - y_min) / (y_max - y_min) * (py1 - py0)

    for xv in (48, 52, 56, 60, 64, 68, 72):
        xx = mx(float(xv))
        svg.append(f'<line x1="{xx:.1f}" y1="{py0}" x2="{xx:.1f}" y2="{py1}" class="grid"/>')
        svg.append(f'<text x="{xx:.1f}" y="{py1 + 16}" text-anchor="middle" class="tick">{xv}%</text>')
    for yv in (60, 70, 80, 90, 100):
        yy = my(float(yv))
        svg.append(f'<line x1="{px0}" y1="{yy:.1f}" x2="{px1}" y2="{yy:.1f}" class="grid"/>')
        svg.append(f'<text x="{px0 - 8:.1f}" y="{yy + 3.5:.1f}" text-anchor="end" class="tick">{yv}%</text>')
    svg.append(f'<line x1="{px0}" y1="{py0}" x2="{px0}" y2="{py1}" class="axis"/>')
    svg.append(f'<line x1="{px0}" y1="{py1}" x2="{px1}" y2="{py1}" class="axis"/>')
    svg.append(f'<text x="{(px0+px1)/2:.1f}" y="{py1 + 36}" text-anchor="middle" class="lbl">In-Distribution Async Timely Rate (%)</text>')
    svg.append(f'<text x="20" y="{(py0+py1)/2:.1f}" text-anchor="middle" transform="rotate(-90 20 {(py0+py1)/2:.1f})" class="lbl">Non-Saturated 3-Stress Mean All-Met (%)</text>')

    def pt(arm: str) -> Tuple[float, float]:
        return ind[arm]["async_event_rate_mean"] * 100.0, sum(sh[rg][arm]["all_slas_met_frac_mean"] for rg in C5_STRESS_3) / 3.0 * 100.0

    # Curves: VQ_Static r2..r5 (slate dashed), VQ_DynV r2..r5 (red solid), NoVQ r3..r5 (teal solid)
    st_pts = [pt(a) for a in ("VQ_Static_r2", "VQ_Static_r3", "VQ_Static_r4", "VQ_Static_r5")]
    od_pts = [pt(a) for a in ("VQ_DynV_r2", "VQ_DynV_r3", "VQ_DynV_r4", "VQ_DynV_r5")]
    nv_pts = [pt(a) for a in ("NoVQ_DynV_r3", "NoVQ_DynV_r5")]
    svg.append('<polyline fill="none" stroke="#64748b" stroke-width="2.0" stroke-dasharray="5,3" points="' + " ".join(f"{mx(x):.1f},{my(y):.1f}" for x, y in st_pts) + '"/>')
    svg.append('<polyline fill="none" stroke="#dc2626" stroke-width="2.8" points="' + " ".join(f"{mx(x):.1f},{my(y):.1f}" for x, y in od_pts) + '"/>')
    svg.append('<polyline fill="none" stroke="#0d9488" stroke-width="2.2" points="' + " ".join(f"{mx(x):.1f},{my(y):.1f}" for x, y in nv_pts) + '"/>')

    # Carefully staggered non-overlapping annotations for all points
    callouts = [
        ("VQ_DynV_r5", "DynV-r5 (Safe Default)", "#dc2626", "circle", 5.5, -10, -10, "end"),
        ("VQ_DynV_r4", "DynV-r4", "#dc2626", "circle", 5.0, -10, -12, "end"),
        ("VQ_DynV_r3", "DynV-r3 (Eff)", "#dc2626", "circle", 5.5, 8, -14, "start"),
        ("VQ_DynV_r2", "DynV-r2", "#dc2626", "circle", 4.5, 10, 12, "start"),
        ("VQ_Static_r5", "Static-r5", "#64748b", "circle", 4.5, -10, 14, "end"),
        ("VQ_Static_r4", "Static-r4", "#64748b", "circle", 4.0, -8, 16, "end"),
        ("VQ_Static_r3", "Static-r3", "#64748b", "circle", 4.5, 10, 14, "start"),
        ("VQ_Static_r2", "Static-r2", "#64748b", "circle", 4.0, 10, 26, "start"),
        ("NoVQ_DynV_r5", "NoVQ-r5 (High-Prot)", "#0d9488", "circle", 5.0, 10, -8, "start"),
        ("NoVQ_DynV_r3", "NoVQ-r3", "#0d9488", "circle", 4.5, -10, 12, "end"),
        ("CG_Type1_PF", "3GPP CG-T1", "#7c3aed", "rect", 4.2, 8, -10, "start"),
        ("jwr_pf_fair", "JWR-PF", "#475569", "rect", 4.0, 8, 12, "start"),
        ("Tuned120_Buf_VQDPP_r3", "120ep Buf-VQDPP", "#2563eb", "rect", 4.2, -10, 12, "end"),
        ("Tuned120_Buf_MLWDF_r3", "120ep Buf-MLWDF", "#d97706", "rect", 4.2, 8, 14, "start"),
    ]
    for arm, lbl, col, shp, rad, dx, dy, anc in callouts:
        x, y = pt(arm)
        xx, yy = mx(x), my(y)
        if shp == "circle":
            svg.append(f'<circle cx="{xx:.1f}" cy="{yy:.1f}" r="{rad}" fill="{col}"/>')
        else:
            svg.append(f'<rect x="{xx - rad:.1f}" y="{yy - rad:.1f}" width="{2*rad:.1f}" height="{2*rad:.1f}" fill="{col}"/>')
        cls = "lbl" if arm in ("VQ_DynV_r5", "VQ_DynV_r3", "NoVQ_DynV_r5") else "note"
        svg.append(f'<text x="{xx + dx:.1f}" y="{yy + dy:.1f}" text-anchor="{anc}" class="{cls}">{xml_esc(lbl)}</text>')

    # Panel (b): Complete VQ x DynV 2x2 Factorial at r=3 & r=5 + NoVQ_NoCBF
    svg.append(f'<text x="725" y="28" class="title">{xml_esc(f"(b) Complete VQ x DynV 2x2 Factorial (r=3 & r=5) + NoVQ Control ({phase.upper()})")}</text>')
    bx0, bx1 = 875.0, 1300.0
    for xv in (0, 20, 40, 60, 80, 100):
        xx = bx0 + (xv / 100.0) * (bx1 - bx0)
        svg.append(f'<line x1="{xx:.1f}" y1="{py0}" x2="{xx:.1f}" y2="{py1}" class="grid"/>')
        svg.append(f'<text x="{xx:.1f}" y="{py1 + 16}" text-anchor="middle" class="tick">{xv}%</text>')
    svg.append(f'<line x1="{bx0}" y1="{py0}" x2="{bx0}" y2="{py1}" class="axis"/>')
    svg.append(f'<line x1="{bx0}" y1="{py1}" x2="{bx1}" y2="{py1}" class="axis"/>')

    f_rows = [
        ("VQ_DynV_r5", "VQ + DynV (r=5 Safe)"),
        ("VQ_Static_r5", "VQ + Static (r=5)"),
        ("NoVQ_DynV_r5", "NoVQ + DynV (r=5)"),
        ("NoVQ_Static_r5", "NoVQ + Static (r=5)"),
        ("VQ_DynV_r3", "VQ + DynV (r=3 Eff)"),
        ("VQ_Static_r3", "VQ + Static (r=3)"),
        ("NoVQ_DynV_r3", "NoVQ + DynV (r=3)"),
        ("NoVQ_Static_r3", "NoVQ + Static (r=3)"),
        ("NoVQ_NoCBF", "NoVQ (No Lex-CBF)"),
    ]
    rh = (py1 - py0) / float(len(f_rows))
    for i, (arm, lbl) in enumerate(f_rows):
        yc = py0 + (i + 0.5) * rh
        asy, s3 = pt(arm)
        met = ind[arm]["all_slas_met_frac_mean"] * 100.0
        svg.append(f'<text x="{bx0 - 8:.1f}" y="{yc + 3.5:.1f}" text-anchor="end" class="lbl">{xml_esc(lbl)}</text>')
        for dy, val, col in ((-13, asy, "#2563eb"), (-1, s3, "#0d9488"), (11, met, "#7c3aed")):
            bw = (min(100.0, val) / 100.0) * (bx1 - bx0)
            svg.append(f'<rect x="{bx0:.1f}" y="{yc + dy:.1f}" width="{bw:.1f}" height="9" fill="{col}" opacity="0.88"/>')
            svg.append(f'<text x="{bx0 + bw + 5:.1f}" y="{yc + dy + 8.0:.1f}" class="note">{val:.1f}%</text>')

    svg.append('<rect x="74" y="532" width="12" height="9" fill="#dc2626"/><text x="90" y="541" class="tick">VQ + DynV (r=2..5)</text>')
    svg.append('<rect x="225" y="532" width="12" height="9" fill="#64748b"/><text x="241" y="541" class="tick">VQ + Static (r=2..5)</text>')
    svg.append('<rect x="380" y="532" width="12" height="9" fill="#0d9488"/><text x="396" y="541" class="tick">NoVQ High-Prot Anchor</text>')
    svg.append('<rect x="875" y="532" width="12" height="9" fill="#2563eb"/><text x="891" y="541" class="tick">In-Dist Async%</text>')
    svg.append('<rect x="1005" y="532" width="12" height="9" fill="#0d9488"/><text x="1021" y="541" class="tick">3-Stress Met%</text>')
    svg.append('<rect x="1130" y="532" width="12" height="9" fill="#7c3aed"/><text x="1146" y="541" class="tick">In-Dist All-Met%</text>')
    svg.append("</svg>")

    p15 = fig_dir / f"fig15_stage_c8_complete_pareto_and_vq_dynv_factorial_{phase}.svg"
    p15.write_text("\n".join(svg), encoding="utf-8")
    assert_svg_clean_layout(p15)

    # =========================================================================
    # Figure 16: (a) 120-Ep TRAIN Rule Grid Sensitivity | (b) Complete 14-Method 16/32-UE P99 Latency
    # =========================================================================
    svg2: List[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        "<style>",
        "  text { font-family: 'Segoe UI', Arial, sans-serif; fill: #1e293b; }",
        "  .title { font-size: 13.5px; font-weight: 700; }",
        "  .axis { stroke: #475569; stroke-width: 1.2; }",
        "  .grid { stroke: #e2e8f0; stroke-width: 0.9; stroke-dasharray: 3,3; }",
        "  .tick { font-size: 9.2px; fill: #475569; }",
        "  .lbl { font-size: 9.2px; font-weight: 600; }",
        "  .note { font-size: 8.6px; fill: #475569; }",
        "</style>",
        f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
        '<text x="24" y="28" class="title">(a) 120-Episode TRAIN Grid Sensitivity (16 Buf-VQDPP + 16 Buf-MLWDF Configs)</text>',
    ]
    gx0, gx1 = 74.0, 620.0
    for xv in (56, 60, 64, 68, 72):
        xx = gx0 + ((xv - 54.0) / 20.0) * (gx1 - gx0)
        svg2.append(f'<line x1="{xx:.1f}" y1="{py0}" x2="{xx:.1f}" y2="{py1}" class="grid"/>')
        svg2.append(f'<text x="{xx:.1f}" y="{py1 + 16}" text-anchor="middle" class="tick">{xv}%</text>')
    for yv in (85, 90, 95, 100):
        yy = py1 - ((yv - 84.0) / 17.0) * (py1 - py0)
        svg2.append(f'<line x1="{gx0}" y1="{yy:.1f}" x2="{gx1}" y2="{yy:.1f}" class="grid"/>')
        svg2.append(f'<text x="{gx0 - 8:.1f}" y="{yy + 3.5:.1f}" text-anchor="end" class="tick">{yv}%</text>')
    svg2.append(f'<line x1="{gx0}" y1="{py0}" x2="{gx0}" y2="{py1}" class="axis"/>')
    svg2.append(f'<line x1="{gx0}" y1="{py1}" x2="{gx1}" y2="{py1}" class="axis"/>')
    svg2.append(f'<text x="{(gx0+gx1)/2:.1f}" y="{py1 + 36}" text-anchor="middle" class="lbl">120-Ep TRAIN In-Dist Async Timely Rate (%)</text>')
    svg2.append(f'<text x="20" y="{(py0+py1)/2:.1f}" text-anchor="middle" transform="rotate(-90 20 {(py0+py1)/2:.1f})" class="lbl">120-Ep TRAIN All-Protected-SLAs Met (%)</text>')

    def gmx(a_pct: float) -> float:
        return gx0 + (max(54.0, min(74.0, a_pct)) - 54.0) / 20.0 * (gx1 - gx0)

    def gmy(m_pct: float) -> float:
        return py1 - (max(84.0, min(101.0, m_pct)) - 84.0) / 17.0 * (py1 - py0)

    for rec in r120["vqdpp_grid_16"]:
        svg2.append(f'<circle cx="{gmx(rec["train_async"]*100):.1f}" cy="{gmy(rec["train_all_met"]*100):.1f}" r="4.0" fill="#2563eb" opacity="0.72"/>')
    for rec in r120["mlwdf_grid_16"]:
        svg2.append(f'<rect x="{gmx(rec["train_async"]*100)-3.5:.1f}" y="{gmy(rec["train_all_met"]*100)-3.5:.1f}" width="7" height="7" fill="#d97706" opacity="0.72"/>')
    # Highlight blind reference operating zone of OARC_DynV_r5 & r3 (dashed vertical lines)
    a_r5 = ind["VQ_DynV_r5"]["async_event_rate_mean"] * 100.0
    a_r3 = ind["VQ_DynV_r3"]["async_event_rate_mean"] * 100.0
    svg2.append(f'<line x1="{gmx(a_r5):.1f}" y1="{py0}" x2="{gmx(a_r5):.1f}" y2="{py1}" stroke="#15803d" stroke-width="1.8" stroke-dasharray="4,3"/>')
    svg2.append(f'<text x="{gmx(a_r5) - 5:.1f}" y="{py0 + 28:.1f}" text-anchor="end" class="lbl">OARC r=5 ({a_r5:.1f}%)</text>')
    svg2.append(f'<line x1="{gmx(a_r3):.1f}" y1="{py0}" x2="{gmx(a_r3):.1f}" y2="{py1}" stroke="#dc2626" stroke-width="1.8" stroke-dasharray="4,3"/>')
    svg2.append(f'<text x="{gmx(a_r3) - 5:.1f}" y="{py0 + 48:.1f}" text-anchor="end" class="lbl">OARC r=3 ({a_r3:.1f}%)</text>')

    # Panel (b): Complete 14-Method 16-UE & 32-UE P99 Online Latency vs 500 us PDCCH Budget
    svg2.append(f'<text x="680" y="28" class="title">(b) Complete 14-Method Python Kernel P99 Latency: 16 UE vs 32 UE (Budget = 500 us)</text>')
    lx0, lx1 = 878.0, 1305.0
    max_lat = 900.0
    for lv in (0, 250, 500, 750):
        xx = lx0 + (lv / max_lat) * (lx1 - lx0)
        cls_l = "axis" if lv == 500 else "grid"
        col_s = ' stroke="#dc2626" stroke-width="1.6" stroke-dasharray="4,3"' if lv == 500 else ""
        if lv == 500:
            svg2.append(f'<line x1="{xx:.1f}" y1="{py0}" x2="{xx:.1f}" y2="{py1}"{col_s}/>')
        else:
            svg2.append(f'<line x1="{xx:.1f}" y1="{py0}" x2="{xx:.1f}" y2="{py1}" class="{cls_l}"/>')
        svg2.append(f'<text x="{xx:.1f}" y="{py1 + 16}" text-anchor="middle" class="tick">{lv} us</text>')
    svg2.append(f'<line x1="{lx0}" y1="{py0}" x2="{lx0}" y2="{py1}" class="axis"/>')
    svg2.append(f'<line x1="{lx0}" y1="{py1}" x2="{lx1}" y2="{py1}" class="axis"/>')

    short_names = [
        ("OARC_DynV_r5 (CEM-ES, Safety-First)", "OARC-DynV r5 (Safe)"),
        ("OARC_DynV_r3 (CEM-ES, Eff-First)", "OARC-DynV r3 (Eff)"),
        ("Static_r5 (CEM-ES)", "Static r5 (CEM-ES)"),
        ("Static_r3 (CEM-ES)", "Static r3 (CEM-ES)"),
        ("NoVQ_DynV_r3 (CEM-ES, High-Prot)", "NoVQ-DynV r3"),
        ("Exact_BnB_OARC_DynV_r3 (Same Front)", "Exact B&B (Same Front)"),
        ("PPO_3x + OARC_DynV_r3", "PPO-3x + DynV"),
        ("Wide_PPO_H24 + OARC_DynV_r3", "Wide-PPO H24 + DynV"),
        ("RCPO_Aligned + OARC_DynV_r3", "RCPO + DynV"),
        ("OffPol_DualCritic_AC_Lag + DynV", "OffPol DualCritic AC"),
        ("Tuned120_Buf_VQDPP_r3", "120ep Buf-VQDPP"),
        ("Tuned120_Buf_MLWDF_r3", "120ep Buf-MLWDF"),
        ("CG_Type1_PF (3GPP Rel-16/18)", "3GPP CG Type-1 + PF"),
        ("jwr_pf_fair (TSCAI Fair)", "Fair JWR-PF"),
    ]
    c14 = s["complete_14method_cost"]
    lrh = (py1 - py0) / float(len(short_names))
    for i, (key_c, slbl) in enumerate(short_names):
        yc = py0 + (i + 0.5) * lrh
        p16 = c14[key_c]["lat_16ue"]["p99_us"]
        p32 = c14[key_c]["lat_32ue"]["p99_us"]
        w16 = (min(max_lat, p16) / max_lat) * (lx1 - lx0)
        w32 = (min(max_lat, p32) / max_lat) * (lx1 - lx0)
        svg2.append(f'<text x="{lx0 - 8:.1f}" y="{yc + 3.5:.1f}" text-anchor="end" class="lbl">{xml_esc(slbl)}</text>')
        svg2.append(f'<rect x="{lx0:.1f}" y="{yc - 9.5:.1f}" width="{w16:.1f}" height="8.5" fill="#2563eb" opacity="0.88"/>')
        svg2.append(f'<rect x="{lx0:.1f}" y="{yc + 0.5:.1f}" width="{w32:.1f}" height="8.5" fill="#dc2626" opacity="0.78"/>')
        xmax_b = max(w16, w32)
        svg2.append(f'<text x="{lx0 + xmax_b + 5:.1f}" y="{yc + 3.5:.1f}" class="note">{p16:.0f} / {p32:.0f} us</text>')

    svg2.append('<circle cx="80" cy="536" r="4.5" fill="#2563eb"/><text x="90" y="540" class="tick">16 Buf-VQDPP Grid Points</text>')
    svg2.append('<rect x="275" y="532" width="8" height="8" fill="#d97706"/><text x="288" y="540" class="tick">16 Buf-MLWDF Grid Points</text>')
    svg2.append('<rect x="878" y="532" width="12" height="9" fill="#2563eb"/><text x="894" y="541" class="tick">16-UE P99 (us)</text>')
    svg2.append('<rect x="1010" y="532" width="12" height="9" fill="#dc2626"/><text x="1026" y="541" class="tick">32-UE P99 (us)</text>')
    svg2.append('<line x1="1145" y1="536" x2="1170" y2="536" stroke="#dc2626" stroke-width="1.6" stroke-dasharray="4,3"/><text x="1176" y="541" class="tick">500 us PDCCH Slot</text>')
    svg2.append("</svg>")

    p16 = fig_dir / f"fig16_stage_c8_train120_sensitivity_and_14method_cost_{phase}.svg"
    p16.write_text("\n".join(svg2), encoding="utf-8")
    assert_svg_clean_layout(p16)
    return p15, p16


if __name__ == "__main__":
    ph = "cert11" if (C8_OUT_DIR / "summary_cert11.json").exists() else "dev"
    p15, p16 = generate_c8_figures(ph)
    print("Generated & zero-overflow + zero-overlap verified:", p15, p16)
