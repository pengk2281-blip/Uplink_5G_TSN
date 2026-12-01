"""Generate Publication-Grade Figure 8 (Stage C3):
- Panel (a): Bidirectional Shock-and-Recovery Dynamics (`ns_bler_recover` & `ns_rtt_recover`:
  online tightening at t = 1.5 s AND causal release after t = 3.5 s).
- Panel (b): Fairly Validation-Aligned Safe-RL Comparison (matched 960–968 eps, identical
  TRAIN[900..911] 3-regime lexicographic selection, 5 seeds) + Literature-Style JointWindowReserve.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import List, Tuple
from xml.sax.saxutils import escape as xml_esc

from r20_6g_tsn.hetero_vq.stage_c3_rigor_v4 import C3_OUT_DIR


def _polyline(pts: List[Tuple[float, float]]) -> str:
    return " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)


def generate_c3_figure(phase: str = "cert6", out_dir: Path = C3_OUT_DIR) -> Path:
    s = json.loads((out_dir / f"summary_{phase}.json").read_text(encoding="utf-8"))
    tr_bler = s["traces_avg"]["M5_oarc_v3_exact"]["ns_bler_recover"]
    tr_rtt = s["traces_avg"]["M5_oarc_v3_exact"]["ns_rtt_recover"]
    srl = s["saferl_aligned_study"]
    ind = s["indist_3reg"]
    sh = s["shifts"]

    W, H = 1240, 560
    svg: List[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        "<style>",
        "  text { font-family: 'Segoe UI', Arial, sans-serif; fill: #1e293b; }",
        "  .title { font-size: 15px; font-weight: 700; }",
        "  .subtitle { font-size: 11.5px; font-weight: 600; fill: #334155; }",
        "  .axis { stroke: #475569; stroke-width: 1.2; }",
        "  .grid { stroke: #e2e8f0; stroke-width: 0.9; stroke-dasharray: 3,3; }",
        "  .tick { font-size: 10px; fill: #475569; }",
        "  .lbl { font-size: 10.5px; font-weight: 600; }",
        "  .note { font-size: 9.8px; fill: #475569; }",
        "</style>",
        f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
    ]

    # =========================================================================
    # Panel (a): Two stacked bidirectional recovery time-series (left half)
    # =========================================================================
    svg.append(
        f'<text x="30" y="28" class="title">(a) Bidirectional Online Shock &amp; Recovery ({phase.upper()}, 10-Seed Avg)</text>'
    )

    def draw_ts_subpanel(
        y_top: float,
        h_box: float,
        tr: List[dict],
        sub_title: str,
        is_rtt: bool,
    ) -> None:
        x0, x1 = 62.0, 575.0
        y0, y1 = y_top, y_top + h_box
        svg.append(f'<text x="{x0}" y="{y0 - 8}" class="subtitle">{xml_esc(sub_title)}</text>')
        # Shock shaded band [1.5s, 3.5s]
        xs0 = x0 + (1.5 / 5.0) * (x1 - x0)
        xs1 = x0 + (3.5 / 5.0) * (x1 - x0)
        svg.append(f'<rect x="{xs0:.1f}" y="{y0:.1f}" width="{xs1 - xs0:.1f}" height="{h_box:.1f}" fill="#fee2e2" opacity="0.55"/>')
        svg.append(f'<text x="{(xs0+xs1)/2:.1f}" y="{y0 + 13:.1f}" text-anchor="middle" class="note" fill="#b91c1c">Shock [1.5–3.5 s]</text>')
        svg.append(f'<text x="{x0 + 42:.1f}" y="{y0 + 13:.1f}" text-anchor="middle" class="note">Nominal</text>')
        svg.append(f'<text x="{(xs1 + x1)/2:.1f}" y="{y0 + 13:.1f}" text-anchor="middle" class="note" fill="#15803d">Recovery</text>')

        # Grid & axes (left axis: V(t) in [0, 4.5], right axis: Async% [0, 100] or RTT [0, 7ms])
        for v_tick in (0.0, 1.0, 2.0, 3.0, 4.0):
            yy = y1 - (v_tick / 4.5) * h_box
            svg.append(f'<line x1="{x0}" y1="{yy:.1f}" x2="{x1}" y2="{yy:.1f}" class="grid"/>')
            svg.append(f'<text x="{x0 - 6}" y="{yy + 3.5:.1f}" text-anchor="end" class="tick">{v_tick:.0f}</text>')
        svg.append(f'<line x1="{x0}" y1="{y0}" x2="{x0}" y2="{y1}" class="axis"/>')
        svg.append(f'<line x1="{x1}" y1="{y0}" x2="{x1}" y2="{y1}" class="axis"/>')
        svg.append(f'<line x1="{x0}" y1="{y1}" x2="{x1}" y2="{y1}" class="axis"/>')
        svg.append(f'<text x="16" y="{(y0+y1)/2:.1f}" text-anchor="middle" transform="rotate(-90 16 {(y0+y1)/2:.1f})" class="tick" fill="#1d4ed8">V(t) &amp; r_hard</text>')

        if not is_rtt:
            for pct in (0, 25, 50, 75, 100):
                yy = y1 - (pct / 100.0) * h_box
                svg.append(f'<text x="{x1 + 6}" y="{yy + 3.5:.1f}" class="tick">{pct}%</text>')
            svg.append(f'<text x="{x1 + 42}" y="{(y0+y1)/2:.1f}" text-anchor="middle" transform="rotate(-90 {x1+42} {(y0+y1)/2:.1f})" class="tick" fill="#0f766e">Async% / BLER×4</text>')
        else:
            for r_tick in (0, 2, 4, 6):
                yy = y1 - (r_tick / 7.0) * h_box
                svg.append(f'<text x="{x1 + 6}" y="{yy + 3.5:.1f}" class="tick">{r_tick} ms</text>')
            svg.append(f'<text x="{x1 + 44}" y="{(y0+y1)/2:.1f}" text-anchor="middle" transform="rotate(-90 {x1+44} {(y0+y1)/2:.1f})" class="tick" fill="#9333ea">Obs RTT (ms)</text>')

        for t_s in (0, 1, 2, 3, 4, 5):
            xx = x0 + (t_s / 5.0) * (x1 - x0)
            svg.append(f'<line x1="{xx:.1f}" y1="{y1}" x2="{xx:.1f}" y2="{y1 + 4}" class="axis"/>')
            svg.append(f'<text x="{xx:.1f}" y="{y1 + 15}" text-anchor="middle" class="tick">{t_s}s</text>')

        # Curves
        pts_v, pts_r, pts_aux = [], [], []
        for row in tr:
            t_s = row["t_end_s"]
            xx = x0 + (t_s / 5.0) * (x1 - x0)
            pts_v.append((xx, y1 - (min(4.4, row["v_t"]) / 4.5) * h_box))
            # Scale r_hard (2..5) onto 0..4.5 axis using 0.8 * r_hard so 5 -> 4.0
            pts_r.append((xx, y1 - (min(4.4, row["r_hard_plc"] * 0.8) / 4.5) * h_box))
            if not is_rtt:
                pts_aux.append((xx, y1 - (row["async_event_rate"]) * h_box))
            else:
                pts_aux.append((xx, y1 - (min(6.9, row["obs_rtt_ms"]) / 7.0) * h_box))

        svg.append(f'<polyline points="{_polyline(pts_v)}" fill="none" stroke="#1d4ed8" stroke-width="2.4"/>')
        svg.append(f'<polyline points="{_polyline(pts_r)}" fill="none" stroke="#dc2626" stroke-width="2.0" stroke-dasharray="5,3"/>')
        aux_col = "#0f766e" if not is_rtt else "#9333ea"
        svg.append(f'<polyline points="{_polyline(pts_aux)}" fill="none" stroke="{aux_col}" stroke-width="2.1"/>')

        if not is_rtt:
            # Also plot b_hat (scaled x4 on 0..100%)
            pts_b = [(x0 + (r["t_end_s"] / 5.0) * (x1 - x0), y1 - min(0.98, r["b_hat"] * 4.0) * h_box) for r in tr]
            svg.append(f'<polyline points="{_polyline(pts_b)}" fill="none" stroke="#d97706" stroke-width="1.8" stroke-dasharray="2,2"/>')

    draw_ts_subpanel(
        60.0,
        175.0,
        tr_bler,
        "BLER Shock & Recovery (10% → 25% → 10%): V(t), 0.8×r_hard, Async%, 4×b_hat",
        is_rtt=False,
    )
    draw_ts_subpanel(
        292.0,
        175.0,
        tr_rtt,
        "HARQ Feedback RTT Shock & Recovery (0.5 → 5.5 → 0.5 ms): V(t), 0.8×r_hard, Obs RTT",
        is_rtt=True,
    )

    # Panel (a) legend
    ly = 505
    leg_a = [
        ("#1d4ed8", "solid", "Dynamic V(t)"),
        ("#dc2626", "5,3", "0.8 × r_hard_plc(t)"),
        ("#0f766e", "solid", "Async% (top)"),
        ("#d97706", "2,2", "4 × b_hat (top)"),
        ("#9333ea", "solid", "Obs RTT ms (bottom)"),
    ]
    lx = 48
    for col, dash, txt in leg_a:
        da = "" if dash == "solid" else f' stroke-dasharray="{dash}"'
        svg.append(f'<line x1="{lx}" y1="{ly}" x2="{lx + 20}" y2="{ly}" stroke="{col}" stroke-width="2.3"{da}/>')
        svg.append(f'<text x="{lx + 25}" y="{ly + 3.5}" class="tick">{txt}</text>')
        lx += 116 if "Obs" not in txt else 130

    # =========================================================================
    # Panel (b): Validation-Aligned Safe-RL & JointWindowReserve Comparison (right half)
    # =========================================================================
    svg.append(
        f'<text x="660" y="28" class="title">(b) Fairly Aligned Safe-RL (~960–968 Eps, Identical 3-Reg Lex Val)</text>'
    )
    bx0, bx1 = 685.0, 1210.0
    by0, by1 = 62.0, 445.0
    bh = by1 - by0

    for pct in (0, 20, 40, 60, 80, 100):
        yy = by1 - (pct / 100.0) * bh
        svg.append(f'<line x1="{bx0}" y1="{yy:.1f}" x2="{bx1}" y2="{yy:.1f}" class="grid"/>')
        svg.append(f'<text x="{bx0 - 6}" y="{yy + 3.5:.1f}" text-anchor="end" class="tick">{pct}%</text>')
    svg.append(f'<line x1="{bx0}" y1="{by0}" x2="{bx0}" y2="{by1}" class="axis"/>')
    svg.append(f'<line x1="{bx0}" y1="{by1}" x2="{bx1}" y2="{by1}" class="axis"/>')

    # Gather 6 arms for Panel (b)
    bars_spec = [
        (
            "CEM-BU4\n(225p, 968e)",
            srl["indist_3reg"]["cem_bu4_ref_5sd"]["async_event_rate_mean"] * 100.0,
            srl["indist_3reg"]["cem_bu4_ref_5sd"]["async_worst_ue_mean"] * 100.0,
            srl["ood"]["ood_sla_tighten_pure"]["cem_bu4_ref_5sd"]["all_slas_met_frac_mean"] * 100.0,
            "",
        ),
        (
            "Wide-PPO\n(533p, 960e)",
            srl["indist_3reg"]["ppo_bu4_wide_h24_aligned"]["async_event_rate_mean"] * 100.0,
            srl["indist_3reg"]["ppo_bu4_wide_h24_aligned"]["async_worst_ue_mean"] * 100.0,
            srl["ood"]["ood_sla_tighten_pure"]["ppo_bu4_wide_h24_aligned"]["all_slas_met_frac_mean"] * 100.0,
            f"p={srl['bootstrap_4000']['cem_vs_ppo_bu4_wide_h24_aligned_ind_async']['boot_p_str']}",
        ),
        (
            "PPO 3x\n(225p, 960e)",
            srl["indist_3reg"]["ppo_bu4_3x_aligned"]["async_event_rate_mean"] * 100.0,
            srl["indist_3reg"]["ppo_bu4_3x_aligned"]["async_worst_ue_mean"] * 100.0,
            srl["ood"]["ood_sla_tighten_pure"]["ppo_bu4_3x_aligned"]["all_slas_met_frac_mean"] * 100.0,
            f"p={srl['bootstrap_4000']['cem_vs_ppo_bu4_3x_aligned_ind_async']['boot_p_str']}",
        ),
        (
            "RCPO Dual\n(225p, 960e)",
            srl["indist_3reg"]["rcpo_bu4_dual_aligned"]["async_event_rate_mean"] * 100.0,
            srl["indist_3reg"]["rcpo_bu4_dual_aligned"]["async_worst_ue_mean"] * 100.0,
            srl["ood"]["ood_sla_tighten_pure"]["rcpo_bu4_dual_aligned"]["all_slas_met_frac_mean"] * 100.0,
            f"p={srl['bootstrap_4000']['cem_vs_rcpo_bu4_dual_aligned_ind_async']['boot_p_str']}",
        ),
        (
            "OARC-v3 Rule\n(det)",
            ind["oarc_v3_rule"]["async_event_rate_mean"] * 100.0,
            ind["oarc_v3_rule"]["async_worst_ue_mean"] * 100.0,
            sh["ood_sla_tighten_pure"]["oarc_v3_rule"]["all_slas_met_frac_mean"] * 100.0,
            f"p={s['bootstrap_4000']['ind_oarc3_vs_rule_async']['boot_p_str']}",
        ),
        (
            "JointWinRes\n(det, TSCAI)",
            ind["joint_window_reserve"]["async_event_rate_mean"] * 100.0,
            ind["joint_window_reserve"]["async_worst_ue_mean"] * 100.0,
            sh["ood_sla_tighten_pure"]["joint_window_reserve"]["all_slas_met_frac_mean"] * 100.0,
            f"p={s['bootstrap_4000']['ind_oarc3_vs_jwr_async']['boot_p_str']}",
        ),
    ]

    grp_w = (bx1 - bx0) / len(bars_spec)
    bw = 20.0
    cols = ("#2563eb", "#0ea5e9", "#10b981")
    for idx, (label, v_asy, v_wue, v_tp, p_note) in enumerate(bars_spec):
        cx = bx0 + (idx + 0.5) * grp_w
        vals = (v_asy, v_wue, v_tp)
        for j, (val, col) in enumerate(zip(vals, cols)):
            x_bar = cx + (j - 1.5) * (bw + 2.0) + 1.0
            h_bar = max(1.0, (val / 100.0) * bh)
            y_bar = by1 - h_bar
            svg.append(f'<rect x="{x_bar:.1f}" y="{y_bar:.1f}" width="{bw:.1f}" height="{h_bar:.1f}" rx="2" fill="{col}"/>')
            svg.append(f'<text x="{x_bar + bw/2:.1f}" y="{y_bar - 4:.1f}" text-anchor="middle" class="tick" style="font-size:8.8px">{val:.1f}</text>')
        lines_lbl = label.split("\n")
        svg.append(f'<text x="{cx:.1f}" y="{by1 + 15}" text-anchor="middle" class="lbl" style="font-size:9.8px">{lines_lbl[0]}</text>')
        svg.append(f'<text x="{cx:.1f}" y="{by1 + 28}" text-anchor="middle" class="note" style="font-size:9px">{lines_lbl[1]}</text>')
        if p_note:
            svg.append(f'<text x="{cx:.1f}" y="{by1 + 40}" text-anchor="middle" class="note" style="font-size:8.5px;fill:#b91c1c">{xml_esc(p_note)}</text>')

    # Panel (b) legend
    leg_b = [
        ("#2563eb", "In-Dist Async%"),
        ("#0ea5e9", "In-Dist Worst-UE Async%"),
        ("#10b981", "Pure SLA Tighten (0 dB) All-Met%"),
    ]
    lx = 695
    for col, txt in leg_b:
        svg.append(f'<rect x="{lx}" y="{ly - 9}" width="13" height="10" rx="2" fill="{col}"/>')
        svg.append(f'<text x="{lx + 18}" y="{ly}" class="tick">{txt}</text>')
        lx += 162 if "Pure" not in txt else 190

    svg.append(
        f'<text x="{W/2:.1f}" y="{H - 12}" text-anchor="middle" class="note">Stage C3 ({phase.upper()}, {s["n_episodes"]} eps): exact quadratic Freedman root, geometric-series EWMA, sliding-window RTT recovery, and aligned 3-regime lexicographic Safe-RL validation.</text>'
    )
    svg.append("</svg>")

    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    out_path = fig_dir / f"fig8_stage_c3_bidirectional_and_fair_saferl_{phase}.svg"
    out_path.write_text("\n".join(svg), encoding="utf-8")
    return out_path


if __name__ == "__main__":
    p = generate_c3_figure("cert6") if (C3_OUT_DIR / "summary_cert6.json").exists() else generate_c3_figure("dev")
    print("Generated:", p)
