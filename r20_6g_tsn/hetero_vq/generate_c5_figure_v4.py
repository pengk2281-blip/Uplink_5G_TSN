"""Generate Publication-Grade Figure 10 (Stage C5 Minimal `OARC-DynV` Closure):
- Panel (a): Symmetric 10-Seed Equal-Operating-Point 2D Pareto Frontier (In-Dist 3-Regime Async% vs
  Non-Saturated 3-Stress Composite All-Met%) comparing swept Static NoVQ, swept Static Always430 (r=2..5),
  Minimal `OARC-DynV (r=3)`, `OARC-DynV (r=2)`, `OARC-DynV-noCRC`, Fair `JWR-PF`, and `OARC-DynV-Rule`.
- Panel (b): Own `OARC-DynV (r=3)` 10-Second Bidirectional Recovery Trajectories (`r_hard = 3` constant,
  zero `PredCBF`): `V(t)`, `b_hat`, `b_thresh`, `obs_rtt`, and `Async%` on non-saturated 28% BLER shock
  `[2..5 s]` and RTT shock `[2..4 s]`.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import List, Tuple
from xml.sax.saxutils import escape as xml_esc

from r20_6g_tsn.hetero_vq.stage_c5_oarc_dynv_closure_v4 import C5_OUT_DIR, C5_STRESS_3


def _poly(pts: List[Tuple[float, float]]) -> str:
    return " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)


def generate_c5_figure(phase: str = "cert8", out_dir: Path = C5_OUT_DIR) -> Path:
    s = json.loads((out_dir / f"summary_{phase}.json").read_text(encoding="utf-8"))
    ind = s["indist_3reg"]
    sh = s["shifts"]
    pb = s["primary_bootstrap_holm"]
    tr_bler = s["traces_avg"]["OARC_DynV_r3"]["ns_bler_recover_28pct_10s"]
    tr_rtt = s["traces_avg"]["OARC_DynV_r3"]["ns_rtt_recover_long"]

    def _pt(arm: str) -> Tuple[float, float]:
        x = ind[arm]["async_event_rate_mean"] * 100.0
        y = sum(sh[rg][arm]["all_slas_met_frac_mean"] for rg in C5_STRESS_3) / 3.0 * 100.0
        return x, y

    W, H = 1260, 570
    svg: List[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        "<style>",
        "  text { font-family: 'Segoe UI', Arial, sans-serif; fill: #1e293b; }",
        "  .title { font-size: 14.5px; font-weight: 700; }",
        "  .subtitle { font-size: 11px; font-weight: 600; fill: #334155; }",
        "  .axis { stroke: #475569; stroke-width: 1.2; }",
        "  .grid { stroke: #e2e8f0; stroke-width: 0.9; stroke-dasharray: 3,3; }",
        "  .tick { font-size: 10px; fill: #475569; }",
        "  .lbl { font-size: 9.8px; font-weight: 600; }",
        "  .note { font-size: 9.2px; fill: #475569; }",
        "</style>",
        f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
    ]

    # =========================================================================
    # Panel (a): Symmetric 10-Seed 2D Pareto Frontier (left half)
    # =========================================================================
    n_eps = s["n_episodes"]
    t_a = f"(a) Symmetric 10-Seed 2D Pareto Frontier ({phase.upper()}, N={n_eps} Eps)"
    svg.append(f'<text x="28" y="28" class="title">{xml_esc(t_a)}</text>')
    x0, x1 = 68.0, 605.0
    y0, y1 = 56.0, 460.0
    xmin, xmax = 45.0, 73.0
    ymin, ymax = 10.0, 100.0

    def mx(v: float) -> float:
        return x0 + (max(xmin, min(xmax, v)) - xmin) / (xmax - xmin) * (x1 - x0)

    def my(v: float) -> float:
        return y1 - (max(ymin, min(ymax, v)) - ymin) / (ymax - ymin) * (y1 - y0)

    for xv in (45, 50, 55, 60, 65, 70):
        xx = mx(xv)
        svg.append(f'<line x1="{xx:.1f}" y1="{y0}" x2="{xx:.1f}" y2="{y1}" class="grid"/>')
        svg.append(f'<text x="{xx:.1f}" y="{y1 + 15}" text-anchor="middle" class="tick">{xv}%</text>')
    for yv in (20, 40, 60, 80, 100):
        yy = my(yv)
        svg.append(f'<line x1="{x0}" y1="{yy:.1f}" x2="{x1}" y2="{yy:.1f}" class="grid"/>')
        svg.append(f'<text x="{x0 - 6}" y="{yy + 3.5:.1f}" text-anchor="end" class="tick">{yv}%</text>')
    svg.append(f'<line x1="{x0}" y1="{y0}" x2="{x0}" y2="{y1}" class="axis"/>')
    svg.append(f'<line x1="{x0}" y1="{y1}" x2="{x1}" y2="{y1}" class="axis"/>')
    svg.append(f'<text x="{(x0 + x1) / 2:.1f}" y="{y1 + 34}" text-anchor="middle" class="subtitle">In-Distribution 3-Regime Async Timely Rate (%) -> Higher is Better</text>')
    svg.append(f'<text x="18" y="{(y0 + y1) / 2:.1f}" text-anchor="middle" transform="rotate(-90 18 {(y0 + y1) / 2:.1f})" class="subtitle">Non-Saturated 3-Stress Mean All-Met (%) -> Higher is Better</text>')

    # Swept Static NoVQ (all 10 seeds)
    novq_pts = [_pt(a) for a in ("NoVQ_b_12", "NoVQ_b_05", "NoVQ_b0_0")]
    svg.append(f'<polyline points="{_poly([(mx(x), my(y)) for x, y in novq_pts])}" fill="none" stroke="#ea580c" stroke-width="2.0" stroke-dasharray="5,3"/>')
    for lbl, (x, y) in zip(("NoVQ b=-1.2", "NoVQ b=-0.5", "NoVQ b=0"), novq_pts):
        cx, cy = mx(x), my(y)
        svg.append(f'<polygon points="{cx:.1f},{cy - 5.5:.1f} {cx - 5:.1f},{cy + 4.5:.1f} {cx + 5:.1f},{cy + 4.5:.1f}" fill="#ea580c"/>')
        dy = -9 if "b=0" in lbl else 13
        svg.append(f'<text x="{cx + 5:.1f}" y="{cy + dy:.1f}" class="note" fill="#c2410c">{xml_esc(lbl)} ({x:.1f}%, {y:.1f}%)</text>')

    # Swept Static Always430 r=2..5 (all 10 seeds)
    sa_pts = [_pt(a) for a in ("M_base_r2", "Static_r3", "Static_r4", "Static_r5")]
    svg.append(f'<polyline points="{_poly([(mx(x), my(y)) for x, y in sa_pts])}" fill="none" stroke="#475569" stroke-width="2.2"/>')
    for lbl, (x, y) in zip(("Base r=2", "Static r=3", "Static r=4", "Static r=5"), sa_pts):
        cx, cy = mx(x), my(y)
        svg.append(f'<rect x="{cx - 4:.1f}" y="{cy - 4:.1f}" width="8" height="8" fill="#475569"/>')
        dx, dy = (-56, 15) if "r=2" in lbl else ((-74, -4) if "r=5" in lbl else (-58, 4))
        svg.append(f'<text x="{cx + dx:.1f}" y="{cy + dy:.1f}" class="note">{xml_esc(lbl)}</text>')

    # Deterministic Reference Baselines
    for arm, lbl, col in (
        ("protected_first_witness", "PF-Wit (ref)", "#64748b"),
        ("jwr_pf_fair", "Fair JWR-PF", "#7c3aed"),
        ("oarc_dynv_rule", "OARC-DynV Rule", "#0d9488"),
    ):
        x, y = _pt(arm)
        cx, cy = mx(x), my(y)
        svg.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="4.8" fill="{col}"/>')
        svg.append(f'<text x="{cx + 6:.1f}" y="{cy + 3.5:.1f}" class="note" fill="{col}">{xml_esc(lbl)} ({x:.1f}%, {y:.1f}%)</text>')

    # Ablation `OARC_DynV_noCRC_r3` & `OARC_DynV_r2`
    xnc, ync = _pt("OARC_DynV_noCRC_r3")
    cncx, cncy = mx(xnc), my(ync)
    svg.append(f'<polygon points="{cncx:.1f},{cncy - 5:.1f} {cncx + 5:.1f},{cncy:.1f} {cncx:.1f},{cncy + 5:.1f} {cncx - 5:.1f},{cncy:.1f}" fill="#0284c7"/>')
    svg.append(f'<text x="{cncx - 142:.1f}" y="{cncy + 27:.1f}" class="note" fill="#0369a1">{xml_esc(f"DynV noCRC ({xnc:.1f}%, {ync:.1f}%)")}</text>')

    xr2, yr2 = _pt("OARC_DynV_r2")
    cr2x, cr2y = mx(xr2), my(yr2)
    svg.append(f'<circle cx="{cr2x:.1f}" cy="{cr2y:.1f}" r="5.2" fill="#2563eb"/>')
    svg.append(f'<text x="{cr2x - 134:.1f}" y="{cr2y + 14:.1f}" class="note" fill="#1d4ed8">{xml_esc(f"DynV r=2 ({xr2:.1f}%, {yr2:.1f}%)")}</text>')

    # Primary Minimal Architecture `OARC_DynV_r3`
    x3, y3 = _pt("OARC_DynV_r3")
    c3x, c3y = mx(x3), my(y3)
    svg.append(f'<circle cx="{c3x:.1f}" cy="{c3y:.1f}" r="7.2" fill="#dc2626" stroke="#ffffff" stroke-width="1.6"/>')
    svg.append(f'<text x="{c3x - 156:.1f}" y="{c3y - 16:.1f}" class="lbl" fill="#b91c1c">{xml_esc(f"OARC-DynV r=3 ({x3:.1f}%, {y3:.1f}%)")}</text>')

    # Callout box with pre-registered Holm-adjusted primary tests
    b_h1a = pb["H1a_ind_DynV_r3_vs_Static_r5_async"]
    b_h2a = pb["H2a_stress3_DynV_r3_vs_Static_r3_met"]
    b_h3 = pb["H3_olla_DynV_r3_vs_Static_r5_met"]
    b_h4 = pb["H4_ind_DynV_r3_vs_JWR_PF_async"]
    l1 = f"H1a vs Static r=5 In-Dist Async: {b_h1a['mean_diff']*100:+.2f} pp (p_Holm {b_h1a['p_holm_str']})"
    l2 = f"H2a vs Same Static r=3 3-Stress: {b_h2a['mean_diff']*100:+.2f} pp (p_Holm {b_h2a['p_holm_str']})"
    l3 = f"H3  vs Static r=5 OLLA Met:      {b_h3['mean_diff']*100:+.2f} pp (p_Holm {b_h3['p_holm_str']})"
    l4 = f"H4  vs Fair JWR-PF In-Dist Async:{b_h4['mean_diff']*100:+.2f} pp (p_Holm {b_h4['p_holm_str']})"
    svg.append('<rect x="78" y="348" width="348" height="96" rx="5" fill="#f8fafc" stroke="#cbd5e1"/>')
    svg.append('<text x="88" y="366" class="lbl">Pre-Registered Primary Holm Tests (10 Seeds, N=64):</text>')
    svg.append(f'<text x="88" y="383" class="note">{xml_esc(l1)}</text>')
    svg.append(f'<text x="88" y="399" class="note">{xml_esc(l2)}</text>')
    svg.append(f'<text x="88" y="415" class="note">{xml_esc(l3)}</text>')
    svg.append(f'<text x="88" y="431" class="note">{xml_esc(l4)}</text>')

    # =========================================================================
    # Panel (b): Own `OARC_DynV_r3` 10-Second Recovery Trajectories (right half)
    # =========================================================================
    svg.append(
        f'<text x="660" y="28" class="title">{xml_esc(f"(b) Own OARC-DynV (r=3) 10 s Bidirectional Recovery ({phase.upper()})")}</text>'
    )

    def draw_10s(y_top: float, h_box: float, tr: List[dict], title: str, shk_end_s: float, is_rtt: bool) -> None:
        rx0, rx1 = 695.0, 1205.0
        ry0, ry1 = y_top, y_top + h_box
        svg.append(f'<text x="{rx0}" y="{ry0 - 8}" class="subtitle">{xml_esc(title)}</text>')
        xs0 = rx0 + (2.0 / 10.0) * (rx1 - rx0)
        xs1 = rx0 + (shk_end_s / 10.0) * (rx1 - rx0)
        svg.append(f'<rect x="{xs0:.1f}" y="{ry0:.1f}" width="{xs1 - xs0:.1f}" height="{h_box:.1f}" fill="#fee2e2" opacity="0.55"/>')
        shk_lbl = f"Shock [2-{int(shk_end_s)}s]"
        rec_lbl = f"{int(10 - shk_end_s)} s Recovery [{int(shk_end_s)}-10 s]"
        svg.append(f'<text x="{(xs0 + xs1) / 2:.1f}" y="{ry0 + 13:.1f}" text-anchor="middle" class="note" fill="#b91c1c">{xml_esc(shk_lbl)}</text>')
        svg.append(f'<text x="{(xs1 + rx1) / 2:.1f}" y="{ry0 + 13:.1f}" text-anchor="middle" class="note" fill="#15803d">{xml_esc(rec_lbl)}</text>')
        for vt in (0, 1, 2, 3, 4):
            yy = ry1 - (vt / 4.5) * h_box
            svg.append(f'<line x1="{rx0}" y1="{yy:.1f}" x2="{rx1}" y2="{yy:.1f}" class="grid"/>')
            svg.append(f'<text x="{rx0 - 6}" y="{yy + 3.5:.1f}" text-anchor="end" class="tick">{vt}</text>')
        svg.append(f'<line x1="{rx0}" y1="{ry0}" x2="{rx0}" y2="{ry1}" class="axis"/>')
        svg.append(f'<line x1="{rx1}" y1="{ry0}" x2="{rx1}" y2="{ry1}" class="axis"/>')
        svg.append(f'<line x1="{rx0}" y1="{ry1}" x2="{rx1}" y2="{ry1}" class="axis"/>')
        for ts in (0, 2, 4, 6, 8, 10):
            xx = rx0 + (ts / 10.0) * (rx1 - rx0)
            svg.append(f'<text x="{xx:.1f}" y="{ry1 + 14}" text-anchor="middle" class="tick">{ts}s</text>')
        for pct in (0, 50, 100):
            yy = ry1 - (pct / 100.0) * h_box
            svg.append(f'<text x="{rx1 + 5}" y="{yy + 3.5:.1f}" class="tick">{pct}%</text>')

        pts_v = [(rx0 + (r["t_end_s"] / 10.0) * (rx1 - rx0), ry1 - (min(4.4, r["v_t"]) / 4.5) * h_box) for r in tr]
        pts_a = [(rx0 + (r["t_end_s"] / 10.0) * (rx1 - rx0), ry1 - r["async_event_rate"] * h_box) for r in tr]
        svg.append(f'<polyline points="{_poly(pts_v)}" fill="none" stroke="#1d4ed8" stroke-width="2.4"/>')
        svg.append(f'<polyline points="{_poly(pts_a)}" fill="none" stroke="#0f766e" stroke-width="2.0"/>')
        if is_rtt:
            pts_o = [(rx0 + (r["t_end_s"] / 10.0) * (rx1 - rx0), ry1 - (min(6.9, r["obs_rtt_ms"]) / 7.0) * h_box) for r in tr]
            svg.append(f'<polyline points="{_poly(pts_o)}" fill="none" stroke="#9333ea" stroke-width="1.9" stroke-dasharray="3,2"/>')
        else:
            pts_b = [(rx0 + (r["t_end_s"] / 10.0) * (rx1 - rx0), ry1 - min(1.0, r["b_hat"] * 2.5) * h_box) for r in tr]
            pts_bt = [(rx0 + (r["t_end_s"] / 10.0) * (rx1 - rx0), ry1 - min(1.0, r["b_thresh"] * 2.5) * h_box) for r in tr]
            svg.append(f'<polyline points="{_poly(pts_b)}" fill="none" stroke="#dc2626" stroke-width="1.9" stroke-dasharray="5,3"/>')
            svg.append(f'<polyline points="{_poly(pts_bt)}" fill="none" stroke="#f59e0b" stroke-width="1.6" stroke-dasharray="2,2"/>')

    draw_10s(62.0, 178.0, tr_bler, "Non-Saturated BLER 10% -> 28% [2-5s] -> 10% [5-10s]: V(t), Async%, b_hat vs b_thresh", 5.0, is_rtt=False)
    draw_10s(292.0, 178.0, tr_rtt, "HARQ RTT 0.5 -> 5.5 [2-4s] -> 0.5 ms [4-10s]: V(t), Async%, Sliding-Window RTT", 4.0, is_rtt=True)

    ly = 515
    for lx, col, da, txt in (
        (670, "#1d4ed8", "", "Dynamic V(t)"),
        (775, "#0f766e", "", "Async Timely%"),
        (890, "#dc2626", ' stroke-dasharray="5,3"', "2.5x b_hat (top)"),
        (1015, "#f59e0b", ' stroke-dasharray="2,2"', "2.5x b_thresh"),
        (1125, "#9333ea", ' stroke-dasharray="3,2"', "Obs RTT (bot)"),
    ):
        svg.append(f'<line x1="{lx}" y1="{ly}" x2="{lx + 18}" y2="{ly}" stroke="{col}" stroke-width="2.2"{da}/>')
        svg.append(f'<text x="{lx + 22}" y="{ly + 3.5}" class="tick">{xml_esc(txt)}</text>')

    foot = f"Stage C5 ({phase.upper()}, N={n_eps} eps): minimal OARC-DynV (r=3, Propositions 1-3 only, zero PredCBF/adapt_kappa/harq_u0), 10-seed symmetric frontier, Holm-Bonferroni FWER <= 0.05."
    svg.append(f'<text x="{W / 2:.1f}" y="{H - 12}" text-anchor="middle" class="note">{xml_esc(foot)}</text>')
    svg.append("</svg>")

    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    out_p = fig_dir / f"fig10_stage_c5_oarc_dynv_pareto_and_recovery_{phase}.svg"
    out_p.write_text("\n".join(svg), encoding="utf-8")
    return out_p


if __name__ == "__main__":
    p = generate_c5_figure("cert8") if (C5_OUT_DIR / "summary_cert8.json").exists() else generate_c5_figure("dev")
    print("Generated:", p)
