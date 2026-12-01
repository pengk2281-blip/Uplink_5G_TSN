"""Generate Camera-Ready Figures 17 & 18 for Stage `v4.5-StdRL` with HARD Zero-Overflow AND Zero-Overlap Verification:
- Fig. 17: (a) Complete Unified 2D Pareto Frontier (Pure Standard Safe-RL `CPPO_DynV` r=2..5 vs `CPPO_Static` r=2..5
  vs `CPPO_NoVQ` anchor vs Frozen `v4` `CEM-ES` r=3,5 vs `OffPol_4Step_TR` vs Native 120-ep Rules vs `CG_Type1_PF`);
  (b) Standard Safe-RL `VQ x DynV` 2x2 Factorial (`r=5` & `r=3`) + `NoVQ_NoCBF`.
- Fig. 18: (a) `OARC-DynV` Hyperparameter Sensitivity (`gamma_v` & `v_min` on `CPPO_DynV_r5`, same split!);
  (b) Standard Safe-RL Bit-Exact Counterfactual Activation (`Nominal` vs `BLER20` vs `Recov28%` vs `Tighten`) + Unaligned 2-Hop TSN.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import List, Tuple
from xml.sax.saxutils import escape as xml_esc

from r20_6g_tsn.hetero_vq.generate_c8_figures_v4 import assert_svg_clean_layout
from r20_6g_tsn.hetero_vq.stage_c5_oarc_dynv_closure_v4 import C5_STRESS_3
from r20_6g_tsn.std_rl.stage_v45_stdrl_successor import V45_OUT_DIR


def generate_v45_figures(phase: str = "cert12", out_dir: Path = V45_OUT_DIR) -> Tuple[Path, Path]:
    s = json.loads((out_dir / f"summary_{phase}.json").read_text(encoding="utf-8"))
    ind = s["indist_3reg"]
    sh = s["shifts"]
    n_eps = s["n_episodes"]
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    W, H = 1420, 590
    py0, py1 = 56.0, 480.0

    # =========================================================================
    # Figure 17: (a) Standard Safe-RL vs CEM-ES & Rules 2D Pareto | (b) VQ x DynV 2x2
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
        f'<text x="24" y="28" class="title">{xml_esc(f"(a) Standard Safe-RL (CPPO-PID) vs Frozen CEM-ES & Native Rules ({phase.upper()}, N={n_eps})")}</text>',
    ]
    px0, px1 = 74.0, 680.0
    x_min, x_max = 46.0, 81.0
    y_min, y_max = 42.0, 100.0

    def mx(v: float) -> float:
        return px0 + (max(x_min, min(x_max, v)) - x_min) / (x_max - x_min) * (px1 - px0)

    def my(v: float) -> float:
        return py1 - (max(y_min, min(y_max, v)) - y_min) / (y_max - y_min) * (py1 - py0)

    for xv in (50, 56, 62, 68, 74, 80):
        xx = mx(float(xv))
        svg.append(f'<line x1="{xx:.1f}" y1="{py0}" x2="{xx:.1f}" y2="{py1}" class="grid"/>')
        svg.append(f'<text x="{xx:.1f}" y="{py1 + 16}" text-anchor="middle" class="tick">{xv}%</text>')
    for yv in (50, 60, 70, 80, 90, 100):
        yy = my(float(yv))
        svg.append(f'<line x1="{px0}" y1="{yy:.1f}" x2="{px1}" y2="{yy:.1f}" class="grid"/>')
        svg.append(f'<text x="{px0 - 8:.1f}" y="{yy + 3.5:.1f}" text-anchor="end" class="tick">{yv}%</text>')
    svg.append(f'<line x1="{px0}" y1="{py0}" x2="{px0}" y2="{py1}" class="axis"/>')
    svg.append(f'<line x1="{px0}" y1="{py1}" x2="{px1}" y2="{py1}" class="axis"/>')
    svg.append(f'<text x="{(px0+px1)/2:.1f}" y="{py1 + 36}" text-anchor="middle" class="lbl">In-Distribution Async Timely Rate (%)</text>')
    svg.append(f'<text x="20" y="{(py0+py1)/2:.1f}" text-anchor="middle" transform="rotate(-90 20 {(py0+py1)/2:.1f})" class="lbl">Non-Saturated 3-Stress Mean All-Met (%)</text>')

    def pt(arm: str) -> Tuple[float, float]:
        return ind[arm]["async_event_rate_mean"] * 100.0, sum(sh[rg][arm]["all_slas_met_frac_mean"] for rg in C5_STRESS_3) / 3.0 * 100.0

    st_pts = [pt(a) for a in ("CPPO_Static_r2", "CPPO_Static_r3", "CPPO_Static_r4", "CPPO_Static_r5")]
    od_pts = [pt(a) for a in ("CPPO_DynV_r2", "CPPO_DynV_r3", "CPPO_DynV_r4", "CPPO_DynV_r5")]
    nv_pts = [pt(a) for a in ("CPPO_NoVQ_DynV_r3", "CPPO_NoVQ_DynV_r5")]
    cem_pts = [pt(a) for a in ("CEM_Frozen_DynV_r3", "CEM_Frozen_DynV_r5")]

    svg.append('<polyline fill="none" stroke="#64748b" stroke-width="2.0" stroke-dasharray="5,3" points="' + " ".join(f"{mx(x):.1f},{my(y):.1f}" for x, y in st_pts) + '"/>')
    svg.append('<polyline fill="none" stroke="#dc2626" stroke-width="2.8" points="' + " ".join(f"{mx(x):.1f},{my(y):.1f}" for x, y in od_pts) + '"/>')
    svg.append('<polyline fill="none" stroke="#0d9488" stroke-width="2.2" points="' + " ".join(f"{mx(x):.1f},{my(y):.1f}" for x, y in nv_pts) + '"/>')
    svg.append('<polyline fill="none" stroke="#9333ea" stroke-width="2.0" stroke-dasharray="3,2" points="' + " ".join(f"{mx(x):.1f},{my(y):.1f}" for x, y in cem_pts) + '"/>')

    # Generously staggered non-overlapping annotations (`>= 15 px` clearance across DEV & CERT shifts)
    callouts = [
        ("CPPO_DynV_r5", "CPPO-DynV r5 (Default)", "#dc2626", "circle", 5.5, 8, -14, "start"),
        ("CPPO_DynV_r4", "CPPO r4", "#dc2626", "circle", 4.5, 10, -8, "start"),
        ("CPPO_DynV_r3", "CPPO-DynV r3 (Eff)", "#dc2626", "circle", 5.5, -10, -24, "end"),
        ("CPPO_DynV_r2", "CPPO r2", "#dc2626", "circle", 4.2, 8, 12, "start"),
        ("CPPO_Static_r5", "CPPO Static-r5", "#64748b", "circle", 4.2, 10, 4, "start"),
        ("CPPO_Static_r3", "CPPO Static-r3", "#64748b", "circle", 4.2, -10, 22, "end"),
        ("CPPO_NoVQ_DynV_r5", "CPPO-NoVQ r5", "#0d9488", "circle", 4.8, -10, -8, "end"),
        ("CEM_Frozen_DynV_r5", "v4 CEM r5", "#9333ea", "rect", 4.5, -10, -8, "end"),
        ("CEM_Frozen_DynV_r3", "v4 CEM r3", "#9333ea", "rect", 4.5, 10, 18, "start"),
        ("OffPol_4Step_TR_r5", "OffPol-4Step r5", "#0284c7", "rect", 4.2, -10, 14, "end"),
        ("Tuned120_VQDPP_r5_native", "Native VQDPP r5", "#2563eb", "rect", 4.2, -10, -8, "end"),
        ("Tuned120_MLWDF_r5_native", "Native MLWDF r5", "#d97706", "rect", 4.2, 10, 14, "start"),
        ("CG_Type1_PF", "3GPP CG-T1", "#7c3aed", "rect", 4.2, 8, -10, "start"),
        ("jwr_pf_fair", "JWR-PF", "#475569", "rect", 4.0, 8, 14, "start"),
    ]
    for arm, lbl, col, shp, rad, dx, dy, anc in callouts:
        x, y = pt(arm)
        xx, yy = mx(x), my(y)
        if shp == "circle":
            svg.append(f'<circle cx="{xx:.1f}" cy="{yy:.1f}" r="{rad}" fill="{col}"/>')
        else:
            svg.append(f'<rect x="{xx - rad:.1f}" y="{yy - rad:.1f}" width="{2*rad:.1f}" height="{2*rad:.1f}" fill="{col}"/>')
        cls = "lbl" if arm in ("CPPO_DynV_r5", "CPPO_DynV_r3", "CEM_Frozen_DynV_r5") else "note"
        svg.append(f'<text x="{xx + dx:.1f}" y="{yy + dy:.1f}" text-anchor="{anc}" class="{cls}">{xml_esc(lbl)}</text>')

    # Panel (b): Standard Safe-RL VQ x DynV 2x2 Factorial + Frozen CEM Reference
    svg.append(f'<text x="735" y="28" class="title">{xml_esc(f"(b) Standard Safe-RL VQ x DynV 2x2 Factorial & CEM-ES Comparison ({phase.upper()})")}</text>')
    bx0, bx1 = 895.0, 1320.0
    for xv in (0, 20, 40, 60, 80, 100):
        xx = bx0 + (xv / 100.0) * (bx1 - bx0)
        svg.append(f'<line x1="{xx:.1f}" y1="{py0}" x2="{xx:.1f}" y2="{py1}" class="grid"/>')
        svg.append(f'<text x="{xx:.1f}" y="{py1 + 16}" text-anchor="middle" class="tick">{xv}%</text>')
    svg.append(f'<line x1="{bx0}" y1="{py0}" x2="{bx0}" y2="{py1}" class="axis"/>')
    svg.append(f'<line x1="{bx0}" y1="{py1}" x2="{bx1}" y2="{py1}" class="axis"/>')

    f_rows = [
        ("CPPO_DynV_r5", "CPPO + DynV (r=5 Default)"),
        ("CPPO_Static_r5", "CPPO + Static (r=5)"),
        ("CPPO_NoVQ_DynV_r5", "CPPO NoVQ + DynV (r=5)"),
        ("CEM_Frozen_DynV_r5", "v4 CEM-ES + DynV (r=5)"),
        ("CPPO_DynV_r3", "CPPO + DynV (r=3 Eff)"),
        ("CPPO_Static_r3", "CPPO + Static (r=3)"),
        ("CPPO_NoVQ_DynV_r3", "CPPO NoVQ + DynV (r=3)"),
        ("CPPO_NoVQ_NoCBF", "CPPO NoVQ (No CBF)"),
        ("CEM_Frozen_DynV_r3", "v4 CEM-ES + DynV (r=3)"),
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

    svg.append('<rect x="74" y="542" width="12" height="9" fill="#dc2626"/><text x="90" y="551" class="tick">CPPO-PID + DynV (r=2..5)</text>')
    svg.append('<rect x="245" y="542" width="12" height="9" fill="#64748b"/><text x="261" y="551" class="tick">CPPO Static</text>')
    svg.append('<rect x="355" y="542" width="12" height="9" fill="#9333ea"/><text x="371" y="551" class="tick">Frozen v4 CEM-ES</text>')
    svg.append('<rect x="500" y="542" width="12" height="9" fill="#0d9488"/><text x="516" y="551" class="tick">CPPO NoVQ Anchor</text>')
    svg.append('<rect x="895" y="542" width="12" height="9" fill="#2563eb"/><text x="911" y="551" class="tick">In-Dist Async%</text>')
    svg.append('<rect x="1025" y="542" width="12" height="9" fill="#0d9488"/><text x="1041" y="551" class="tick">3-Stress Met%</text>')
    svg.append('<rect x="1150" y="542" width="12" height="9" fill="#7c3aed"/><text x="1166" y="551" class="tick">In-Dist All-Met%</text>')
    svg.append("</svg>")

    p17 = fig_dir / f"fig17_v45_stdrl_pareto_and_vq_dynv_factorial_{phase}.svg"
    p17.write_text("\n".join(svg), encoding="utf-8")
    assert_svg_clean_layout(p17)

    # =========================================================================
    # Figure 18: (a) OARC-DynV Hyperparameter Sensitivity | (b) Counterfactual Audit & ExtVal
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
        f'<text x="24" y="28" class="title">{xml_esc(f"(a) OARC-DynV Hyperparameter Sensitivity on CPPO_DynV_r5 ({phase.upper()}, 5 Seeds)")}</text>',
    ]
    sx0, sx1 = 175.0, 625.0
    for xv in (0, 20, 40, 60, 80, 100):
        xx = sx0 + (xv / 100.0) * (sx1 - sx0)
        svg2.append(f'<line x1="{xx:.1f}" y1="{py0}" x2="{xx:.1f}" y2="{py1}" class="grid"/>')
        svg2.append(f'<text x="{xx:.1f}" y="{py1 + 16}" text-anchor="middle" class="tick">{xv}%</text>')
    svg2.append(f'<line x1="{sx0}" y1="{py0}" x2="{sx0}" y2="{py1}" class="axis"/>')
    svg2.append(f'<line x1="{sx0}" y1="{py1}" x2="{sx1}" y2="{py1}" class="axis"/>')

    sens = s["oarc_dynv_sensitivity_r5"]
    sens_order = [
        ("gv1.0_vm0.35", "gamma_v=1.0, v_min=0.35"),
        ("gv2.0_vm0.35", "gamma_v=2.0, v_min=0.35"),
        ("gv4.0_vm0.35_default", "gamma_v=4.0, v_min=0.35*"),
        ("gv8.0_vm0.35", "gamma_v=8.0, v_min=0.35"),
        ("gv4.0_vm0.15", "gamma_v=4.0, v_min=0.15"),
        ("gv4.0_vm0.70", "gamma_v=4.0, v_min=0.70"),
        ("gv4.0_vm1.20", "gamma_v=4.0, v_min=1.20"),
    ]
    srh = (py1 - py0) / float(len(sens_order))
    for i, (k_s, slbl) in enumerate(sens_order):
        yc = py0 + (i + 0.5) * srh
        rec = sens[k_s]
        svg2.append(f'<text x="{sx0 - 8:.1f}" y="{yc + 3.5:.1f}" text-anchor="end" class="lbl">{xml_esc(slbl)}</text>')
        for dy, val, col in ((-12, rec["async"] * 100.0, "#2563eb"), (0, rec["stress3"] * 100.0, "#0d9488"), (12, rec["met"] * 100.0, "#7c3aed")):
            bw = (min(100.0, val) / 100.0) * (sx1 - sx0)
            svg2.append(f'<rect x="{sx0:.1f}" y="{yc + dy:.1f}" width="{bw:.1f}" height="9" fill="{col}" opacity="0.88"/>')
            svg2.append(f'<text x="{sx0 + bw + 5:.1f}" y="{yc + dy + 8.0:.1f}" class="note">{val:.1f}%</text>')

    # Panel (b): Counterfactual Dual-Channel Activation on CPPO_DynV_r3 (Top) + Unaligned 2-Hop TSN Async (Bottom)
    svg2.append(f'<text x="720" y="28" class="title">{xml_esc(f"(b) Standard Safe-RL Counterfactual Activation & Unaligned 2-Hop TSN ({phase.upper()})")}</text>')
    cx0, cx1 = 915.0, 1340.0
    for xv in (0, 20, 40, 60, 80, 100):
        xx = cx0 + (xv / 100.0) * (cx1 - cx0)
        svg2.append(f'<line x1="{xx:.1f}" y1="{py0}" x2="{xx:.1f}" y2="{py1}" class="grid"/>')
        svg2.append(f'<text x="{xx:.1f}" y="{py1 + 16}" text-anchor="middle" class="tick">{xv}%</text>')
    svg2.append(f'<line x1="{cx0}" y1="{py0}" x2="{cx0}" y2="{py1}" class="axis"/>')
    svg2.append(f'<line x1="{cx0}" y1="{py1}" x2="{cx1}" y2="{py1}" class="axis"/>')

    cf3 = s["counterfactual_audit"]["CPPO_DynV_r3"]
    ev2h = s["external_validity"]["tsn_2hop_tandem_unaligned"]
    b_rows = [
        ("CF Nominal (CBF / DynV)", cf3["nominal_inf"]["cbf_true_override_frac"] * 100.0, cf3["nominal_inf"]["dynv_action_change_frac"] * 100.0, "#d97706", "#dc2626"),
        ("CF BLER20 (CBF / DynV)", cf3["imp_high_bler_20pct"]["cbf_true_override_frac"] * 100.0, cf3["imp_high_bler_20pct"]["dynv_action_change_frac"] * 100.0, "#d97706", "#dc2626"),
        ("CF Recov28% (CBF / DynV)", cf3["ns_bler_recover_28pct_10s"]["cbf_true_override_frac"] * 100.0, cf3["ns_bler_recover_28pct_10s"]["dynv_action_change_frac"] * 100.0, "#d97706", "#dc2626"),
        ("CF Tighten (CBF / DynV)", cf3["ood_sla_tighten_pure"]["cbf_true_override_frac"] * 100.0, cf3["ood_sla_tighten_pure"]["dynv_action_change_frac"] * 100.0, "#d97706", "#dc2626"),
        ("2-Hop Unalign: CPPO r5", ev2h["CPPO_DynV_r5"]["async_event_rate_mean"] * 100.0, ev2h["CPPO_DynV_r5"]["all_slas_met_frac_mean"] * 100.0, "#2563eb", "#0d9488"),
        ("2-Hop Unalign: CEM r5", ev2h["CEM_Frozen_DynV_r5"]["async_event_rate_mean"] * 100.0, ev2h["CEM_Frozen_DynV_r5"]["all_slas_met_frac_mean"] * 100.0, "#2563eb", "#0d9488"),
        ("2-Hop Unalign: VQDPP r5", ev2h["Tuned120_VQDPP_r5_native"]["async_event_rate_mean"] * 100.0, ev2h["Tuned120_VQDPP_r5_native"]["all_slas_met_frac_mean"] * 100.0, "#2563eb", "#0d9488"),
        ("2-Hop Unalign: CG-T1", ev2h["CG_Type1_PF"]["async_event_rate_mean"] * 100.0, ev2h["CG_Type1_PF"]["all_slas_met_frac_mean"] * 100.0, "#2563eb", "#0d9488"),
    ]
    brh = (py1 - py0) / float(len(b_rows))
    for i, (blbl, v1, v2, c1, c2) in enumerate(b_rows):
        yc = py0 + (i + 0.5) * brh
        svg2.append(f'<text x="{cx0 - 8:.1f}" y="{yc + 3.5:.1f}" text-anchor="end" class="lbl">{xml_esc(blbl)}</text>')
        w1 = (min(100.0, v1) / 100.0) * (cx1 - cx0)
        w2 = (min(100.0, v2) / 100.0) * (cx1 - cx0)
        svg2.append(f'<rect x="{cx0:.1f}" y="{yc - 10.5:.1f}" width="{w1:.1f}" height="9" fill="{c1}" opacity="0.88"/>')
        svg2.append(f'<text x="{cx0 + w1 + 5:.1f}" y="{yc - 2.5:.1f}" class="note">{v1:.1f}%</text>')
        svg2.append(f'<rect x="{cx0:.1f}" y="{yc + 1.5:.1f}" width="{w2:.1f}" height="9" fill="{c2}" opacity="0.88"/>')
        svg2.append(f'<text x="{cx0 + w2 + 5:.1f}" y="{yc + 9.5:.1f}" class="note">{v2:.1f}%</text>')

    svg2.append('<rect x="175" y="542" width="12" height="9" fill="#2563eb"/><text x="191" y="551" class="tick">In-Dist Async%</text>')
    svg2.append('<rect x="305" y="542" width="12" height="9" fill="#0d9488"/><text x="321" y="551" class="tick">3-Stress Met%</text>')
    svg2.append('<rect x="430" y="542" width="12" height="9" fill="#7c3aed"/><text x="446" y="551" class="tick">In-Dist All-Met%</text>')
    svg2.append('<rect x="915" y="542" width="12" height="9" fill="#d97706"/><text x="931" y="551" class="tick">CBF Override%</text>')
    svg2.append('<rect x="1040" y="542" width="12" height="9" fill="#dc2626"/><text x="1056" y="551" class="tick">DynV Action-Change%</text>')
    svg2.append('<rect x="1205" y="542" width="12" height="9" fill="#2563eb"/><text x="1221" y="551" class="tick">2-Hop Async / Met%</text>')
    svg2.append("</svg>")

    p18 = fig_dir / f"fig18_v45_stdrl_sensitivity_and_counterfactual_extval_{phase}.svg"
    p18.write_text("\n".join(svg2), encoding="utf-8")
    assert_svg_clean_layout(p18)
    return p17, p18


if __name__ == "__main__":
    ph = "cert12" if (V45_OUT_DIR / "summary_cert12.json").exists() else "dev"
    p17, p18 = generate_v45_figures(ph)
    print("Generated & zero-overflow + zero-overlap verified:", p17, p18)
