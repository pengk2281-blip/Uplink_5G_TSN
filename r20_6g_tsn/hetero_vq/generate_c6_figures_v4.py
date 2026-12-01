"""Generate Publication-Grade Figures 11 & 12 for Stage C6 (IEEE ICC / GLOBECOM Gap-Closure):
- Fig. 11: Unified Leave-One-Out Component Ablation + External Wireless-TSN Baselines & 4 Aligned Safe-RL Optimizers.
- Fig. 12: Counterfactual Mechanism Activation Profile (Nominal Dormancy vs Stress Wake-Up) + External Validity
  & Causal Failure Envelope (Shifted Mixes, 2-Hop TSN, Multi-Cell ICI, 188 us Vision-Prio Fix, Extreme BLER 30%).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import List, Tuple
from xml.sax.saxutils import escape as xml_esc

from r20_6g_tsn.hetero_vq.stage_c5_oarc_dynv_closure_v4 import C5_STRESS_3
from r20_6g_tsn.hetero_vq.stage_c6_icc_globecom_v4 import C6_OUT_DIR


def generate_c6_figures(phase: str = "cert9", out_dir: Path = C6_OUT_DIR) -> Tuple[Path, Path]:
    s = json.loads((out_dir / f"summary_{phase}.json").read_text(encoding="utf-8"))
    ind = s["indist_3reg"]
    sh = s["shifts"]
    n_eps = s["n_episodes"]
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    # =========================================================================
    # Figure 11: Panel (a) Leave-One-Out Ablation | Panel (b) External Baselines + 4 Safe-RL
    # =========================================================================
    W, H = 1280, 560
    svg: List[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        "<style>",
        "  text { font-family: 'Segoe UI', Arial, sans-serif; fill: #1e293b; }",
        "  .title { font-size: 14px; font-weight: 700; }",
        "  .sub { font-size: 10.8px; font-weight: 600; fill: #334155; }",
        "  .axis { stroke: #475569; stroke-width: 1.2; }",
        "  .grid { stroke: #e2e8f0; stroke-width: 0.9; stroke-dasharray: 3,3; }",
        "  .tick { font-size: 9.8px; fill: #475569; }",
        "  .lbl { font-size: 9.4px; font-weight: 600; }",
        "  .note { font-size: 9px; fill: #475569; }",
        "</style>",
        f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
    ]

    # Panel (a): Leave-One-Out horizontal grouped bars (In-Dist Async% vs 3-Stress All-Met%)
    svg.append(f'<text x="24" y="28" class="title">{xml_esc(f"(a) Full Leave-One-Out Component Ablation ({phase.upper()}, N={n_eps})")}</text>')
    loo_items = [
        ("OARC_DynV_r3", "Full OARC-DynV (r=3)"),
        ("LOO_no_CRC", "-CRC (Prop. 3)"),
        ("LOO_no_CBF", "-CBF (No Hard Barrier)"),
        ("LOO_no_DynV", "-DynV (Static r=3)"),
        ("LOO_no_BoundedUtil", "-BoundedUtil (Prop. 1)"),
        ("LOO_no_VQ", "-VQ (NoVQ + DynV)"),
        ("LOO_no_430ms", "-4.30ms Feasibility"),
        ("LOO_no_RL", "-RL (Symmetric Rule)"),
    ]
    x0, x1 = 178.0, 610.0
    y0, y1 = 56.0, 470.0
    for xv in (0, 20, 40, 60, 80, 100):
        xx = x0 + (xv / 100.0) * (x1 - x0)
        svg.append(f'<line x1="{xx:.1f}" y1="{y0}" x2="{xx:.1f}" y2="{y1}" class="grid"/>')
        svg.append(f'<text x="{xx:.1f}" y="{y1 + 15}" text-anchor="middle" class="tick">{xv}%</text>')
    svg.append(f'<line x1="{x0}" y1="{y0}" x2="{x0}" y2="{y1}" class="axis"/>')
    svg.append(f'<line x1="{x0}" y1="{y1}" x2="{x1}" y2="{y1}" class="axis"/>')
    row_h = (y1 - y0) / float(len(loo_items))
    has_tighten = "ood_sla_tighten_pure" in sh
    for i, (arm, lbl) in enumerate(loo_items):
        yc = y0 + (i + 0.5) * row_h
        asy = ind[arm]["async_event_rate_mean"] * 100.0
        s3 = sum(sh[rg][arm]["all_slas_met_frac_mean"] for rg in C5_STRESS_3) / 3.0 * 100.0
        tig = sh["ood_sla_tighten_pure"][arm]["all_slas_met_frac_mean"] * 100.0 if has_tighten else 0.0
        w_a = (asy / 100.0) * (x1 - x0)
        w_s = (s3 / 100.0) * (x1 - x0)
        w_t = (tig / 100.0) * (x1 - x0)
        col_a = "#b91c1c" if i == 0 else "#2563eb"
        col_s = "#15803d" if i == 0 else "#0d9488"
        col_t = "#6d28d9" if i == 0 else "#9333ea"
        svg.append(f'<text x="{x0 - 8:.1f}" y="{yc + 3.5:.1f}" text-anchor="end" class="lbl">{xml_esc(lbl)}</text>')
        if has_tighten:
            svg.append(f'<rect x="{x0:.1f}" y="{yc - 16:.1f}" width="{w_a:.1f}" height="10" fill="{col_a}" opacity="0.88"/>')
            svg.append(f'<text x="{x0 + w_a + 4:.1f}" y="{yc - 7.5:.1f}" class="note">{asy:.1f}%</text>')
            svg.append(f'<rect x="{x0:.1f}" y="{yc - 4.5:.1f}" width="{w_s:.1f}" height="10" fill="{col_s}" opacity="0.88"/>')
            svg.append(f'<text x="{x0 + w_s + 4:.1f}" y="{yc + 4.0:.1f}" class="note">{s3:.1f}%</text>')
            svg.append(f'<rect x="{x0:.1f}" y="{yc + 7:.1f}" width="{w_t:.1f}" height="10" fill="{col_t}" opacity="0.88"/>')
            svg.append(f'<text x="{x0 + w_t + 4:.1f}" y="{yc + 15.5:.1f}" class="note">{tig:.1f}%</text>')
        else:
            svg.append(f'<rect x="{x0:.1f}" y="{yc - 14:.1f}" width="{w_a:.1f}" height="12" fill="{col_a}" opacity="0.88"/>')
            svg.append(f'<text x="{x0 + w_a + 4:.1f}" y="{yc - 4.5:.1f}" class="note">{asy:.1f}%</text>')
            svg.append(f'<rect x="{x0:.1f}" y="{yc + 1:.1f}" width="{w_s:.1f}" height="12" fill="{col_s}" opacity="0.88"/>')
            svg.append(f'<text x="{x0 + w_s + 4:.1f}" y="{yc + 10.5:.1f}" class="note">{s3:.1f}%</text>')
    svg.append('<rect x="148" y="498" width="12" height="10" fill="#2563eb"/>')
    svg.append('<text x="164" y="507" class="tick">In-Dist Async%</text>')
    svg.append('<rect x="275" y="498" width="12" height="10" fill="#0d9488"/>')
    svg.append('<text x="291" y="507" class="tick">3-Stress Met%</text>')
    if has_tighten:
        svg.append('<rect x="395" y="498" width="12" height="10" fill="#9333ea"/>')
        svg.append('<text x="411" y="507" class="tick">Pure SLA Tighten Met%</text>')

    # Panel (b): External Baselines & 4 Aligned Safe-RL Optimizers (In-Dist Async% vs 2-Stress Met%)
    svg.append(f'<text x="665" y="28" class="title">{xml_esc(f"(b) External Baselines & 4 Aligned Safe-RL Optimizers ({phase.upper()}, N={n_eps})")}</text>')
    ext_items = [
        ("OARC_DynV_r3", "CEM-BU4 + OARC-DynV"),
        ("Wide_PPO_H24_OARC_DynV_r3", "Wide-PPO H24 + DynV"),
        ("PPO_3x_OARC_DynV_r3", "PPO-3x + DynV"),
        ("SAC_Lag_Aligned_OARC_DynV_r3", "SAC-Lag (Off-Pol) + DynV"),
        ("RCPO_Aligned_OARC_DynV_r3", "RCPO + DynV"),
        ("Static_r5", "Static Barrier r=5"),
        ("VQDPP_EDFLex_r3", "Std VQ-DPP + EDF-Lex"),
        ("MLWDF_EDFLex_r3", "M-LWDF + EDF-Lex"),
        ("CG_Type1_PF", "3GPP CG Type-1 + PF"),
        ("jwr_pf_fair", "Fair JWR-PF (TSCAI)"),
    ]
    bx0, bx1 = 838.0, 1245.0
    for xv in (0, 20, 40, 60, 80, 100):
        xx = bx0 + (xv / 100.0) * (bx1 - bx0)
        svg.append(f'<line x1="{xx:.1f}" y1="{y0}" x2="{xx:.1f}" y2="{y1}" class="grid"/>')
        svg.append(f'<text x="{xx:.1f}" y="{y1 + 15}" text-anchor="middle" class="tick">{xv}%</text>')
    svg.append(f'<line x1="{bx0}" y1="{y0}" x2="{bx0}" y2="{y1}" class="axis"/>')
    svg.append(f'<line x1="{bx0}" y1="{y1}" x2="{bx1}" y2="{y1}" class="axis"/>')
    brow_h = (y1 - y0) / float(len(ext_items))
    for i, (arm, lbl) in enumerate(ext_items):
        yc = y0 + (i + 0.5) * brow_h
        asy = ind[arm]["async_event_rate_mean"] * 100.0
        s2 = 0.5 * (sh["imp_high_bler_20pct"][arm]["all_slas_met_frac_mean"] + sh["phy_olla_inspired_shock"][arm]["all_slas_met_frac_mean"]) * 100.0
        w_a = (asy / 100.0) * (bx1 - bx0)
        w_s = (s2 / 100.0) * (bx1 - bx0)
        col_a = "#b91c1c" if i == 0 else "#4f46e5"
        col_s = "#15803d" if i == 0 else "#d97706"
        svg.append(f'<text x="{bx0 - 8:.1f}" y="{yc + 3.5:.1f}" text-anchor="end" class="lbl">{xml_esc(lbl)}</text>')
        svg.append(f'<rect x="{bx0:.1f}" y="{yc - 11.5:.1f}" width="{w_a:.1f}" height="10" fill="{col_a}" opacity="0.88"/>')
        svg.append(f'<text x="{bx0 + w_a + 4:.1f}" y="{yc - 3.0:.1f}" class="note">{asy:.1f}%</text>')
        svg.append(f'<rect x="{bx0:.1f}" y="{yc + 0.5:.1f}" width="{w_s:.1f}" height="10" fill="{col_s}" opacity="0.88"/>')
        svg.append(f'<text x="{bx0 + w_s + 4:.1f}" y="{yc + 9.0:.1f}" class="note">{s2:.1f}%</text>')
    svg.append('<rect x="838" y="498" width="12" height="10" fill="#4f46e5"/>')
    svg.append('<text x="854" y="507" class="tick">In-Dist Async%</text>')
    svg.append('<rect x="978" y="498" width="12" height="10" fill="#d97706"/>')
    svg.append('<text x="994" y="507" class="tick">2-Stress (BLER20+OLLA) Met%</text>')
    svg.append(f'<text x="{W/2:.1f}" y="{H - 12}" text-anchor="middle" class="note">Stage C6 ({phase.upper()}, N={n_eps} eps): unified leave-one-out ablation, external standard/classic wireless-TSN baselines, and matched 960-ep on-/off-policy Safe-RL.</text>')
    svg.append("</svg>")
    p11 = fig_dir / f"fig11_stage_c6_ablation_and_external_baselines_{phase}.svg"
    p11.write_text("\n".join(svg), encoding="utf-8")

    # =========================================================================
    # Figure 12: Panel (a) Counterfactual Mechanism Activation | Panel (b) External Validity & Causal Cliff
    # =========================================================================
    svg2: List[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        "<style>",
        "  text { font-family: 'Segoe UI', Arial, sans-serif; fill: #1e293b; }",
        "  .title { font-size: 14px; font-weight: 700; }",
        "  .axis { stroke: #475569; stroke-width: 1.2; }",
        "  .grid { stroke: #e2e8f0; stroke-width: 0.9; stroke-dasharray: 3,3; }",
        "  .tick { font-size: 9.8px; fill: #475569; }",
        "  .lbl { font-size: 9.4px; font-weight: 600; }",
        "  .note { font-size: 8.9px; fill: #475569; }",
        "</style>",
        f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
    ]

    mech = s["mechanism_audit"]
    n_sub = s["n_sub_episodes"]
    svg2.append(f'<text x="24" y="28" class="title">{xml_esc(f"(a) Counterfactual Mechanism Dormancy vs Wake-Up ({phase.upper()}, N={n_sub})")}</text>')
    m_rows = [
        ("in_dist_3reg_mean", "In-Dist (Nominal)"),
        ("ood_async_storm_2x", "Async Storm 2x"),
        ("ood_sla_tighten_pure", "Pure SLA Tighten"),
        ("ns_bler_recover_28pct_10s", "10s BLER28% Recov"),
        ("phy_olla_inspired_shock", "OLLA Shock"),
        ("imp_high_bler_20pct", "High BLER 20%"),
    ]
    mx0, mx1 = 165.0, 610.0
    for xv in (0, 20, 40, 60, 80, 100):
        xx = mx0 + (xv / 100.0) * (mx1 - mx0)
        svg2.append(f'<line x1="{xx:.1f}" y1="{y0}" x2="{xx:.1f}" y2="{y1}" class="grid"/>')
        svg2.append(f'<text x="{xx:.1f}" y="{y1 + 15}" text-anchor="middle" class="tick">{xv}%</text>')
    svg2.append(f'<line x1="{mx0}" y1="{y0}" x2="{mx0}" y2="{y1}" class="axis"/>')
    svg2.append(f'<line x1="{mx0}" y1="{y1}" x2="{mx1}" y2="{y1}" class="axis"/>')
    mrh = (y1 - y0) / float(len(m_rows))
    for i, (rg, lbl) in enumerate(m_rows):
        yc = y0 + (i + 0.5) * mrh
        m = mech[rg]
        da = m["dynv_active_frac"] * 100.0
        dc = m["dynv_action_change_frac"] * 100.0
        co = m["cbf_true_override_frac"] * 100.0
        svg2.append(f'<text x="{mx0 - 8:.1f}" y="{yc + 3:.1f}" text-anchor="end" class="lbl">{xml_esc(lbl)}</text>')
        for dy, val, col in ((-15, da, "#2563eb"), (-3, dc, "#0d9488"), (9, co, "#dc2626")):
            bw = (min(100.0, val) / 100.0) * (mx1 - mx0)
            svg2.append(f'<rect x="{mx0:.1f}" y="{yc + dy:.1f}" width="{bw:.1f}" height="10" fill="{col}" opacity="0.88"/>')
            svg2.append(f'<text x="{mx0 + bw + 4:.1f}" y="{yc + dy + 8.5:.1f}" class="note">{val:.1f}%</text>')
    svg2.append('<rect x="165" y="498" width="12" height="10" fill="#2563eb"/>')
    svg2.append('<text x="181" y="507" class="tick">DynV Active (V&lt;3.95)</text>')
    svg2.append('<rect x="315" y="498" width="12" height="10" fill="#0d9488"/>')
    svg2.append('<text x="331" y="507" class="tick">DynV Action-Change%</text>')
    svg2.append('<rect x="470" y="498" width="12" height="10" fill="#dc2626"/>')
    svg2.append('<text x="486" y="507" class="tick">CBF True Override%</text>')

    # Panel (b): External Validity & Causal Failure Envelope
    ev = s["external_validity"]
    svg2.append(f'<text x="665" y="28" class="title">{xml_esc(f"(b) External Validity, 2-Hop TSN, ICI & Causal Cliff ({phase.upper()}, N={n_sub})")}</text>')
    ev_rows = [
        ("mix_plc_heavy", "PLC-Heavy (6+2+8)"),
        ("mix_vision_heavy", "Vision-Heavy (2+6+8)"),
        ("mix_bursty_exp", "Bursty Heavy-Tail Exp"),
        ("tsn_2hop_tandem_gptp", "2-Hop Tandem TSN"),
        ("multicell_ici_surge", "Multi-Cell ICI Surge"),
        ("tsn_xt_188us_vision_prio", "188us TSN (Vis>Asy Fix)"),
        ("imp_extreme_bler_30pct", "Extreme BLER 30% (Break)"),
    ]
    ex0, ex1 = 838.0, 1245.0
    for xv in (0, 20, 40, 60, 80, 100):
        xx = ex0 + (xv / 100.0) * (ex1 - ex0)
        svg2.append(f'<line x1="{xx:.1f}" y1="{y0}" x2="{xx:.1f}" y2="{y1}" class="grid"/>')
        svg2.append(f'<text x="{xx:.1f}" y="{y1 + 15}" text-anchor="middle" class="tick">{xv}%</text>')
    svg2.append(f'<line x1="{ex0}" y1="{y0}" x2="{ex0}" y2="{y1}" class="axis"/>')
    svg2.append(f'<line x1="{ex0}" y1="{y1}" x2="{ex1}" y2="{y1}" class="axis"/>')
    erh = (y1 - y0) / float(len(ev_rows))
    for i, (rg, lbl) in enumerate(ev_rows):
        yc = y0 + (i + 0.5) * erh
        m_odv = ev[rg]["OARC_DynV_r3"]["all_slas_met_frac_mean"] * 100.0
        m_sr3 = ev[rg]["LOO_no_DynV"]["all_slas_met_frac_mean"] * 100.0
        m_cg = ev[rg]["CG_Type1_PF"]["all_slas_met_frac_mean"] * 100.0
        a_odv = ev[rg]["OARC_DynV_r3"]["async_event_rate_mean"] * 100.0
        a_cg = ev[rg]["CG_Type1_PF"]["async_event_rate_mean"] * 100.0
        svg2.append(f'<text x="{ex0 - 8:.1f}" y="{yc + 3:.1f}" text-anchor="end" class="lbl">{xml_esc(lbl)}</text>')
        for dy, val, col, extra in (
            (-14, m_odv, "#dc2626", f"{m_odv:.1f}% (A:{a_odv:.0f}%)"),
            (-2, m_sr3, "#475569", f"{m_sr3:.1f}%"),
            (10, m_cg, "#7c3aed", f"{m_cg:.1f}% (A:{a_cg:.0f}%)"),
        ):
            bw = (min(100.0, val) / 100.0) * (ex1 - ex0)
            svg2.append(f'<rect x="{ex0:.1f}" y="{yc + dy:.1f}" width="{bw:.1f}" height="10" fill="{col}" opacity="0.88"/>')
            svg2.append(f'<text x="{ex0 + bw + 4:.1f}" y="{yc + dy + 8.5:.1f}" class="note">{xml_esc(extra)}</text>')
    svg2.append('<rect x="838" y="498" width="12" height="10" fill="#dc2626"/>')
    svg2.append('<text x="854" y="507" class="tick">OARC-DynV Met% (Async%)</text>')
    svg2.append('<rect x="1025" y="498" width="12" height="10" fill="#475569"/>')
    svg2.append('<text x="1041" y="507" class="tick">Static r=3</text>')
    svg2.append('<rect x="1115" y="498" width="12" height="10" fill="#7c3aed"/>')
    svg2.append('<text x="1131" y="507" class="tick">CG-Type1+PF</text>')
    svg2.append(f'<text x="{W/2:.1f}" y="{H - 12}" text-anchor="middle" class="note">Stage C6 ({phase.upper()}, N={n_sub} eps): exact same-state counterfactual mechanism audit and zero-retraining external validity envelope.</text>')
    svg2.append("</svg>")
    p12 = fig_dir / f"fig12_stage_c6_mechanism_and_external_validity_{phase}.svg"
    p12.write_text("\n".join(svg2), encoding="utf-8")
    return p11, p12


if __name__ == "__main__":
    ph = "cert9" if (C6_OUT_DIR / "summary_cert9.json").exists() else "dev"
    p11, p12 = generate_c6_figures(ph)
    print("Generated:", p11, p12)
