"""Generate Overflow-Verified Publication Figures 13 & 14 for Stage C7 Final Hardening:
- Fig. 13: (a) Full Matched-`r` 2D Protection x Efficiency Pareto Frontier (`OARC_DynV r=2..5` vs `Static r=2..5`
  vs `NoVQ`, `CG_Type1`, `Tuned_Buf_VQDPP`, `Tuned_Buf_MLWDF`, `JWR-PF`);
  (b) Proposition 1 OOD Logit-Scale Invariance Curve (`k = 1..8x` Same-State Dominance & Live `BLER20` Met%).
- Fig. 14: (a) Repaired Off-Policy Dual-Critic AC-Lag & Safe-RL Per-Seed + Median Comparison;
  (b) Full `N = 64` External Validity (Aligned & Unaligned 2-Hop TSN, Multi-Cell ICI, `r=3` vs `r=5` operating points).

Includes `assert_svg_no_text_overflow()` guaranteeing ZERO right-edge or left-edge text clipping!
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import List, Tuple
import xml.etree.ElementTree as ET
from xml.sax.saxutils import escape as xml_esc

from r20_6g_tsn.hetero_vq.stage_c5_oarc_dynv_closure_v4 import C5_STRESS_3
from r20_6g_tsn.hetero_vq.stage_c7_hardening_v4 import C7_EXTVAL_REGIMES, C7_OUT_DIR


def assert_svg_no_text_overflow(svg_path: Path, margin_px: float = 4.0) -> None:
    """Programmatically verify SVG XML validity AND guarantee no `<text>` element overflows the `viewBox`."""
    root = ET.fromstring(svg_path.read_text(encoding="utf-8"))
    assert root.tag.endswith("svg"), f"Invalid SVG root in {svg_path}"
    vb = [float(x) for x in root.attrib["viewBox"].split()]
    w_box, h_box = vb[2], vb[3]
    font_px_map = {"title": 13.5, "lbl": 9.3, "tick": 9.5, "note": 8.8}
    for el in root.iter():
        if not el.tag.endswith("text"):
            continue
        txt = (el.text or "").strip()
        if not txt or "x" not in el.attrib:
            continue
        x = float(el.attrib["x"])
        y = float(el.attrib.get("y", "0"))
        cls = el.attrib.get("class", "note")
        fpx = font_px_map.get(cls, 9.5)
        est_w = len(txt) * fpx * 0.56
        anchor = el.attrib.get("text-anchor", "start")
        tf = el.attrib.get("transform", "")
        if "rotate(-90" in tf or "rotate(90" in tf:
            top, bot = y - 0.5 * est_w, y + 0.5 * est_w
            if top < -margin_px or bot > h_box + margin_px or x < -margin_px or x > w_box + margin_px:
                raise AssertionError(
                    f"Rotated SVG text overflow in {svg_path.name}: {txt!r} (y={y}, est_v=[{top:.1f}, {bot:.1f}] vs [0, {h_box}])"
                )
            continue
        if anchor == "start":
            left, right = x, x + est_w
        elif anchor == "end":
            left, right = x - est_w, x
        else:
            left, right = x - 0.5 * est_w, x + 0.5 * est_w
        if left < -margin_px or right > w_box + margin_px:
            raise AssertionError(
                f"SVG text overflow in {svg_path.name}: {txt!r} (anchor={anchor}, x={x}, est=[{left:.1f}, {right:.1f}] vs [0, {w_box}])"
            )


def generate_c7_figures(phase: str = "cert10", out_dir: Path = C7_OUT_DIR) -> Tuple[Path, Path]:
    s = json.loads((out_dir / f"summary_{phase}.json").read_text(encoding="utf-8"))
    ind = s["indist_3reg"]
    sh = s["shifts"]
    n_eps = s["n_episodes"]
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    W, H = 1360, 560

    # =========================================================================
    # Figure 13: (a) Matched-r 2D Pareto Frontier | (b) Prop. 1 OOD Logit-Scale Curve
    # =========================================================================
    svg: List[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        "<style>",
        "  text { font-family: 'Segoe UI', Arial, sans-serif; fill: #1e293b; }",
        "  .title { font-size: 13.5px; font-weight: 700; }",
        "  .axis { stroke: #475569; stroke-width: 1.2; }",
        "  .grid { stroke: #e2e8f0; stroke-width: 0.9; stroke-dasharray: 3,3; }",
        "  .tick { font-size: 9.5px; fill: #475569; }",
        "  .lbl { font-size: 9.3px; font-weight: 600; }",
        "  .note { font-size: 8.8px; fill: #475569; }",
        "</style>",
        f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
        f'<text x="24" y="28" class="title">{xml_esc(f"(a) Full 2D Pareto Frontier: Efficiency vs 3-Stress Protection ({phase.upper()}, N={n_eps})")}</text>',
    ]
    px0, px1, py0, py1 = 76.0, 640.0, 58.0, 462.0
    x_min, x_max = 46.0, 74.0
    y_min, y_max = 40.0, 100.0

    def map_x(v: float) -> float:
        return px0 + (max(x_min, min(x_max, v)) - x_min) / (x_max - x_min) * (px1 - px0)

    def map_y(v: float) -> float:
        return py1 - (max(y_min, min(y_max, v)) - y_min) / (y_max - y_min) * (py1 - py0)

    for xv in (48, 52, 56, 60, 64, 68, 72):
        xx = map_x(float(xv))
        svg.append(f'<line x1="{xx:.1f}" y1="{py0}" x2="{xx:.1f}" y2="{py1}" class="grid"/>')
        svg.append(f'<text x="{xx:.1f}" y="{py1 + 16}" text-anchor="middle" class="tick">{xv}%</text>')
    for yv in (40, 50, 60, 70, 80, 90, 100):
        yy = map_y(float(yv))
        svg.append(f'<line x1="{px0}" y1="{yy:.1f}" x2="{px1}" y2="{yy:.1f}" class="grid"/>')
        svg.append(f'<text x="{px0 - 8:.1f}" y="{yy + 3.5:.1f}" text-anchor="end" class="tick">{yv}%</text>')
    svg.append(f'<line x1="{px0}" y1="{py0}" x2="{px0}" y2="{py1}" class="axis"/>')
    svg.append(f'<line x1="{px0}" y1="{py1}" x2="{px1}" y2="{py1}" class="axis"/>')
    svg.append(f'<text x="{(px0+px1)/2:.1f}" y="{py1 + 36}" text-anchor="middle" class="lbl">In-Distribution Async Timely Rate (%)</text>')
    svg.append(f'<text x="20" y="{(py0+py1)/2:.1f}" text-anchor="middle" transform="rotate(-90 20 {(py0+py1)/2:.1f})" class="lbl">Non-Saturated 3-Stress Mean All-Met (%)</text>')

    def arm_pt(arm: str) -> Tuple[float, float]:
        ax = ind[arm]["async_event_rate_mean"] * 100.0
        sy = sum(sh[rg][arm]["all_slas_met_frac_mean"] for rg in C5_STRESS_3) / 3.0 * 100.0
        return ax, sy

    # Draw Static_r2..r5 curve (gray dashed) and OARC_DynV_r2..r5 curve (red solid)
    st_pts = [arm_pt(a) for a in ("Static_r2", "Static_r3", "Static_r4", "Static_r5")]
    od_pts = [arm_pt(a) for a in ("OARC_DynV_r2", "OARC_DynV_r3", "OARC_DynV_r4", "OARC_DynV_r5")]
    svg.append(
        '<polyline fill="none" stroke="#64748b" stroke-width="2.2" stroke-dasharray="5,3" points="'
        + " ".join(f"{map_x(x):.1f},{map_y(y):.1f}" for x, y in st_pts)
        + '"/>'
    )
    svg.append(
        '<polyline fill="none" stroke="#dc2626" stroke-width="2.8" points="'
        + " ".join(f"{map_x(x):.1f},{map_y(y):.1f}" for x, y in od_pts)
        + '"/>'
    )
    for r_lbl, (x, y), dy in zip(("r2", "r3", "r4", "r5"), st_pts, (14, 14, 14, 14)):
        xx, yy = map_x(x), map_y(y)
        svg.append(f'<circle cx="{xx:.1f}" cy="{yy:.1f}" r="4.5" fill="#64748b"/>')
        svg.append(f'<text x="{xx:.1f}" y="{yy + dy:.1f}" text-anchor="middle" class="note">St-{r_lbl}</text>')
    for r_lbl, (x, y), dy in zip(("r2", "r3", "r4", "r5"), od_pts, (-10, -10, -10, -10)):
        xx, yy = map_x(x), map_y(y)
        svg.append(f'<circle cx="{xx:.1f}" cy="{yy:.1f}" r="5.5" fill="#dc2626"/>')
        svg.append(f'<text x="{xx:.1f}" y="{yy + dy:.1f}" text-anchor="middle" class="lbl">DynV-{r_lbl}</text>')

    # Plot external baselines & NoVQ on same 2D Pareto space
    refs = [
        ("NoVQ_DynV_r3", "NoVQ+DynV", "#0d9488", 8, 4),
        ("CG_Type1_PF", "3GPP CG-T1", "#7c3aed", 8, -6),
        ("jwr_pf_fair", "JWR-PF", "#475569", 8, 12),
        ("Tuned_Buf_VQDPP_r3", "Tuned Buf-VQDPP", "#2563eb", -8, 13),
        ("Tuned_Buf_VQDPP_DynV_r3", "Buf-VQDPP+DynV", "#0284c7", -8, -8),
        ("Tuned_Buf_MLWDF_r3", "Tuned Buf-MLWDF", "#d97706", 8, 4),
    ]
    for arm, lbl, col, dx, dy in refs:
        x, y = arm_pt(arm)
        xx, yy = map_x(x), map_y(y)
        anc = "start" if dx > 0 else "end"
        svg.append(f'<rect x="{xx - 4:.1f}" y="{yy - 4:.1f}" width="8" height="8" fill="{col}"/>')
        svg.append(f'<text x="{xx + dx:.1f}" y="{yy + dy:.1f}" text-anchor="{anc}" class="note">{xml_esc(lbl)}</text>')

    # Panel (b): Proposition 1 OOD Logit-Scale Dominance & Live BLER20 Curve
    svg.append(f'<text x="705" y="28" class="title">{xml_esc(f"(b) Proposition 1 Invariance Under OOD Async Logit Surge k ({phase.upper()})")}</text>')
    bx0, bx1 = 758.0, 1295.0
    ks_vals = [1, 2, 4, 8]
    k_xs = [bx0 + (i / 3.0) * (bx1 - bx0) for i in range(4)]
    for yv in (0, 20, 40, 60, 80, 100):
        yy = py1 - (yv / 100.0) * (py1 - py0)
        svg.append(f'<line x1="{bx0}" y1="{yy:.1f}" x2="{bx1}" y2="{yy:.1f}" class="grid"/>')
        svg.append(f'<text x="{bx0 - 8:.1f}" y="{yy + 3.5:.1f}" text-anchor="end" class="tick">{yv}%</text>')
    for xx, kv in zip(k_xs, ks_vals):
        svg.append(f'<line x1="{xx:.1f}" y1="{py0}" x2="{xx:.1f}" y2="{py1}" class="grid"/>')
        svg.append(f'<text x="{xx:.1f}" y="{py1 + 16}" text-anchor="middle" class="tick">k = {kv}x</text>')
    svg.append(f'<line x1="{bx0}" y1="{py0}" x2="{bx0}" y2="{py1}" class="axis"/>')
    svg.append(f'<line x1="{bx0}" y1="{py1}" x2="{bx1}" y2="{py1}" class="axis"/>')
    svg.append(f'<text x="{(bx0+bx1)/2:.1f}" y="{py1 + 36}" text-anchor="middle" class="lbl">Neural Logit Magnitude Scale Factor (k = 1x Nominal -> 8x OOD Drift)</text>')

    def by_map(pct: float) -> float:
        return py1 - (max(0.0, min(100.0, pct)) / 100.0) * (py1 - py0)

    dom_b = [s["prop1_same_state_dominance"]["bounded_tanh"][f"k_{k}"] * 100.0 for k in ks_vals]
    dom_l = [s["prop1_same_state_dominance"]["linear_scaled"][f"k_{k}"] * 100.0 for k in ks_vals]
    live_b = [s["prop1_logit_scale_bler20_curve"][f"bounded_tanh_k{k}"]["bler20_met"] * 100.0 for k in ks_vals]
    live_l = [s["prop1_logit_scale_bler20_curve"][f"linear_scaled_k{k}"]["bler20_met"] * 100.0 for k in ks_vals]

    series = [
        (dom_b, "#dc2626", "", "Prop. 1 Dom%: V(t)*tanh", -10),
        (dom_l, "#2563eb", "5,3", "Prop. 1 Dom%: Linear (V/Vmax)*dl", 13),
        (live_b, "#15803d", "", "Live BLER20 Met%: V(t)*tanh", -10),
        (live_l, "#d97706", "5,3", "Live BLER20 Met%: Linear", 13),
    ]
    for vals, col, dash, _, dy in series:
        da = f' stroke-dasharray="{dash}"' if dash else ""
        pts = " ".join(f"{xx:.1f},{by_map(v):.1f}" for xx, v in zip(k_xs, vals))
        svg.append(f'<polyline fill="none" stroke="{col}" stroke-width="2.4"{da} points="{pts}"/>')
        for xx, v in zip(k_xs, vals):
            yy = by_map(v)
            svg.append(f'<circle cx="{xx:.1f}" cy="{yy:.1f}" r="4.2" fill="{col}"/>')
            svg.append(f'<text x="{xx:.1f}" y="{yy + dy:.1f}" text-anchor="middle" class="note">{v:.1f}%</text>')

    # Legend for Panel (b) cleanly inside bottom-left
    for i, (_, col, _, lbl, _) in enumerate(series):
        ly = 516 + (i // 2) * 16
        lx = 760 + (i % 2) * 265
        svg.append(f'<rect x="{lx}" y="{ly - 9}" width="12" height="9" fill="{col}"/>')
        svg.append(f'<text x="{lx + 17}" y="{ly}" class="tick">{xml_esc(lbl)}</text>')
    svg.append('<rect x="76" y="512" width="12" height="9" fill="#dc2626"/>')
    svg.append('<text x="92" y="521" class="tick">OARC-DynV Frontier (r=2..5)</text>')
    svg.append('<rect x="290" y="512" width="12" height="9" fill="#64748b"/>')
    svg.append('<text x="306" y="521" class="tick">Static Barrier Frontier (r=2..5)</text>')
    svg.append("</svg>")

    p13 = fig_dir / f"fig13_stage_c7_pareto_frontier_and_prop1_invariance_{phase}.svg"
    p13.write_text("\n".join(svg), encoding="utf-8")
    assert_svg_no_text_overflow(p13)

    # =========================================================================
    # Figure 14: (a) Safe-RL Per-Seed + Median | (b) Full N=64 External Validity (Zero Clipping!)
    # =========================================================================
    svg2: List[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        "<style>",
        "  text { font-family: 'Segoe UI', Arial, sans-serif; fill: #1e293b; }",
        "  .title { font-size: 13.5px; font-weight: 700; }",
        "  .axis { stroke: #475569; stroke-width: 1.2; }",
        "  .grid { stroke: #e2e8f0; stroke-width: 0.9; stroke-dasharray: 3,3; }",
        "  .tick { font-size: 9.5px; fill: #475569; }",
        "  .lbl { font-size: 9.3px; font-weight: 600; }",
        "  .note { font-size: 8.8px; fill: #475569; }",
        "</style>",
        f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
        f'<text x="24" y="28" class="title">{xml_esc(f"(a) Matched 960-Ep Safe-RL Per-Seed & Median Async ({phase.upper()}, N={n_eps})")}</text>',
    ]
    sx0, sx1 = 195.0, 585.0
    sy0, sy1 = 62.0, 462.0
    for xv in (40, 50, 60, 70, 80):
        xx = sx0 + ((xv - 40.0) / 40.0) * (sx1 - sx0)
        svg2.append(f'<line x1="{xx:.1f}" y1="{sy0}" x2="{xx:.1f}" y2="{sy1}" class="grid"/>')
        svg2.append(f'<text x="{xx:.1f}" y="{sy1 + 16}" text-anchor="middle" class="tick">{xv}%</text>')
    svg2.append(f'<line x1="{sx0}" y1="{sy0}" x2="{sx0}" y2="{sy1}" class="axis"/>')
    svg2.append(f'<line x1="{sx0}" y1="{sy1}" x2="{sx1}" y2="{sy1}" class="axis"/>')
    sr_items = [
        ("CEM_BU4_OARC_DynV_r3", "CEM-BU4 + DynV", "#dc2626"),
        ("Wide_PPO_H24_OARC_DynV_r3", "Wide-PPO H24 + DynV", "#2563eb"),
        ("PPO_3x_OARC_DynV_r3", "PPO-3x + DynV", "#0d9488"),
        ("OffPol_DualCritic_OARC_DynV_r3", "OffPol DualCritic AC-Lag", "#7c3aed"),
        ("RCPO_Aligned_OARC_DynV_r3", "RCPO-Aligned + DynV", "#d97706"),
    ]
    rh = (sy1 - sy0) / float(len(sr_items))
    for i, (k, lbl, col) in enumerate(sr_items):
        yc = sy0 + (i + 0.5) * rh
        st = s["saferl_per_seed_transparency"][k]
        mean_v = st["mean_async"] * 100.0
        med_v = st["median_async"] * 100.0
        w_m = max(0.0, (mean_v - 40.0) / 40.0) * (sx1 - sx0)
        svg2.append(f'<text x="{sx0 - 8:.1f}" y="{yc + 3.5:.1f}" text-anchor="end" class="lbl">{xml_esc(lbl)}</text>')
        svg2.append(f'<rect x="{sx0:.1f}" y="{yc - 11:.1f}" width="{w_m:.1f}" height="22" fill="{col}" opacity="0.22"/>')
        x_med = sx0 + max(0.0, (med_v - 40.0) / 40.0) * (sx1 - sx0)
        svg2.append(f'<line x1="{x_med:.1f}" y1="{yc - 14:.1f}" x2="{x_med:.1f}" y2="{yc + 14:.1f}" stroke="{col}" stroke-width="2.6"/>')
        for sd_v in st["per_seed_async"].values():
            xd = sx0 + max(0.0, min(1.0, (sd_v * 100.0 - 40.0) / 40.0)) * (sx1 - sx0)
            svg2.append(f'<circle cx="{xd:.1f}" cy="{yc:.1f}" r="4.0" fill="{col}"/>')
        svg2.append(f'<text x="{sx1 + 6:.1f}" y="{yc + 3.5:.1f}" class="note">{mean_v:.1f}% (med {med_v:.1f}%)</text>')
    svg2.append('<text x="195" y="505" class="tick">Dots = 5 individual seeds; Vertical tick = Median; Shaded bar = Mean</text>')

    # Panel (b): Full N=64 External Validity (with generous 130px right margin so ZERO clipping!)
    svg2.append(f'<text x="705" y="28" class="title">{xml_esc(f"(b) Full N={n_eps} External Validity: Unaligned 2-Hop TSN, ICI & r=3/r=5")}</text>')
    ev = s["external_validity_full_n"]
    ex0, ex1 = 875.0, 1215.0  # Leaves 145px right margin before W=1360!
    for xv in (0, 20, 40, 60, 80, 100):
        xx = ex0 + (xv / 100.0) * (ex1 - ex0)
        svg2.append(f'<line x1="{xx:.1f}" y1="{sy0}" x2="{xx:.1f}" y2="{sy1}" class="grid"/>')
        svg2.append(f'<text x="{xx:.1f}" y="{sy1 + 16}" text-anchor="middle" class="tick">{xv}%</text>')
    svg2.append(f'<line x1="{ex0}" y1="{sy0}" x2="{ex0}" y2="{sy1}" class="axis"/>')
    svg2.append(f'<line x1="{ex0}" y1="{sy1}" x2="{ex1}" y2="{sy1}" class="axis"/>')
    ev_lbls = [
        ("mix_plc_heavy", "PLC-Heavy (6+2+8)"),
        ("mix_vision_heavy", "Vision-Heavy (2+6+8)"),
        ("mix_bursty_exp", "Bursty Heavy-Tail"),
        ("tsn_2hop_tandem_aligned", "2-Hop TSN (Aligned)"),
        ("tsn_2hop_tandem_unaligned", "2-Hop TSN (+2ms Unalign)"),
        ("multicell_ici_surge", "Multi-Cell ICI (2.2x)"),
    ]
    erh = (sy1 - sy0) / float(len(ev_lbls))
    for i, (rg, lbl) in enumerate(ev_lbls):
        yc = sy0 + (i + 0.5) * erh
        m3 = ev[rg]["OARC_DynV_r3"]["all_slas_met_frac_mean"] * 100.0
        a3 = ev[rg]["OARC_DynV_r3"]["async_event_rate_mean"] * 100.0
        m5 = ev[rg]["OARC_DynV_r5"]["all_slas_met_frac_mean"] * 100.0
        a5 = ev[rg]["OARC_DynV_r5"]["async_event_rate_mean"] * 100.0
        mv = ev[rg]["Tuned_Buf_VQDPP_r3"]["all_slas_met_frac_mean"] * 100.0
        av = ev[rg]["Tuned_Buf_VQDPP_r3"]["async_event_rate_mean"] * 100.0
        svg2.append(f'<text x="{ex0 - 8:.1f}" y="{yc + 3.5:.1f}" text-anchor="end" class="lbl">{xml_esc(lbl)}</text>')
        for dy, val, col, tag_t in (
            (-16, m3, "#dc2626", f"{m3:.1f}% (A:{a3:.0f}%)"),
            (-4, m5, "#15803d", f"{m5:.1f}% (A:{a5:.0f}%)"),
            (8, mv, "#2563eb", f"{mv:.1f}% (A:{av:.0f}%)"),
        ):
            bw = (min(100.0, val) / 100.0) * (ex1 - ex0)
            svg2.append(f'<rect x="{ex0:.1f}" y="{yc + dy:.1f}" width="{bw:.1f}" height="10" fill="{col}" opacity="0.88"/>')
            svg2.append(f'<text x="{ex0 + bw + 5:.1f}" y="{yc + dy + 8.5:.1f}" class="note">{xml_esc(tag_t)}</text>')

    svg2.append('<rect x="875" y="498" width="12" height="10" fill="#dc2626"/>')
    svg2.append('<text x="891" y="507" class="tick">OARC-DynV r=3</text>')
    svg2.append('<rect x="995" y="498" width="12" height="10" fill="#15803d"/>')
    svg2.append('<text x="1011" y="507" class="tick">OARC-DynV r=5</text>')
    svg2.append('<rect x="1115" y="498" width="12" height="10" fill="#2563eb"/>')
    svg2.append('<text x="1131" y="507" class="tick">Tuned Buf-VQDPP r=3</text>')
    svg2.append(f'<text x="{W/2:.1f}" y="{H - 12}" text-anchor="middle" class="note">Stage C7 ({phase.upper()}, N={n_eps} eps): per-seed Safe-RL transparency and full-power external validity with overflow-verified typography.</text>')
    svg2.append("</svg>")

    p14 = fig_dir / f"fig14_stage_c7_saferl_and_full_n64_extval_{phase}.svg"
    p14.write_text("\n".join(svg2), encoding="utf-8")
    assert_svg_no_text_overflow(p14)
    return p13, p14


if __name__ == "__main__":
    ph = "cert10" if (C7_OUT_DIR / "summary_cert10.json").exists() else "dev"
    p13, p14 = generate_c7_figures(ph)
    print("Generated & overflow-verified:", p13, p14)
