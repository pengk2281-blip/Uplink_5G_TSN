"""Zero-Dependency IEEE Publication-Grade Vector SVG Figure Generator (100% Data-Driven).

Reads ONLY frozen JSON artifacts from:
- `r20_6g_tsn/artifacts/hetero_vq_v4_stage_e4_1_cert2_20261125/summary.json`
- `r20_6g_tsn/artifacts/hetero_vq_v4_b_tier_closeout_20261126/summary.json`
- `r20_6g_tsn/artifacts/hetero_vq_v4_stage_e5_sci_20261126/summary.json`

Emits 5 crisp, resolution-independent vector SVG figures ready for LaTeX / IEEEtran / Word / Inkscape:
  1. `fig1_protection_async_frontier.svg`
  2. `fig2_2x2x2_attribution_and_override.svg`
  3. `fig3_ppo_vs_cem_and_ood.svg`
  4. `fig4_multiscale_and_impairments.svg`
  5. `fig5_vmax_tradeoff_and_optimality_gap.svg`
"""
from __future__ import annotations

import html
import json
from pathlib import Path
from typing import List, Sequence, Tuple


E41_SUM = Path("r20_6g_tsn/artifacts/hetero_vq_v4_stage_e4_1_cert2_20261125/summary.json")
CLOSE_SUM = Path("r20_6g_tsn/artifacts/hetero_vq_v4_b_tier_closeout_20261126/summary.json")
E5_SUM = Path("r20_6g_tsn/artifacts/hetero_vq_v4_stage_e5_sci_20261126/summary.json")
FIG_DIR = Path("r20_6g_tsn/artifacts/hetero_vq_v4_stage_e5_sci_20261126/figures")

# Okabe-Ito colorblind-safe IEEE palette
C_BLUE = "#0072B2"
C_ORANGE = "#D55E00"
C_GREEN = "#009E73"
C_PURPLE = "#CC79A7"
C_AMBER = "#E69F00"
C_SKY = "#56B4E9"
C_GRAY = "#5C646C"
C_DARK = "#1E242B"
C_GRID = "#E3E7EC"
C_BG = "#FFFFFF"


def _esc(s: str) -> str:
    return html.escape(s, quote=True)


def _svg_open(w: int, h: int, title: str) -> List[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
        f"<title>{_esc(title)}</title>",
        "<style>",
        "  text { font-family: 'Segoe UI', 'Helvetica Neue', Arial, sans-serif; fill: #1E242B; }",
        "  .title { font-size: 14px; font-weight: 700; }",
        "  .subtitle { font-size: 11px; font-weight: 600; fill: #333C45; }",
        "  .axis { font-size: 11px; font-weight: 600; }",
        "  .tick { font-size: 10px; fill: #444E58; }",
        "  .val { font-size: 9.5px; font-weight: 600; }",
        "  .leg { font-size: 10px; }",
        "  .note { font-size: 9.5px; fill: #55606B; }",
        "</style>",
        f'<rect width="{w}" height="{h}" fill="{C_BG}"/>',
    ]


def _draw_axes_grid(
    el: List[str],
    x0: float, y0: float, pw: float, ph: float,
    ymin: float, ymax: float, yticks: Sequence[float],
    ylabel: str, yfmt: str = "{:.0f}%",
) -> None:
    for yt in yticks:
        frac = (yt - ymin) / max(1e-9, ymax - ymin)
        y = y0 + ph - frac * ph
        el.append(f'<line x1="{x0:.1f}" y1="{y:.1f}" x2="{x0+pw:.1f}" y2="{y:.1f}" stroke="{C_GRID}" stroke-width="1"/>')
        el.append(f'<text x="{x0-7:.1f}" y="{y+3.5:.1f}" text-anchor="end" class="tick">{_esc(yfmt.format(yt))}</text>')
    el.append(f'<rect x="{x0:.1f}" y="{y0:.1f}" width="{pw:.1f}" height="{ph:.1f}" fill="none" stroke="#8C96A0" stroke-width="1.1"/>')
    el.append(f'<text x="{x0-42:.1f}" y="{y0+ph/2:.1f}" text-anchor="middle" class="axis" transform="rotate(-90 {x0-42:.1f} {y0+ph/2:.1f})">{_esc(ylabel)}</text>')


def _grouped_bars(
    el: List[str],
    x0: float, y0: float, pw: float, ph: float,
    categories: Sequence[str],
    series: Sequence[Tuple[str, str, Sequence[float]]],
    ymin: float, ymax: float, yticks: Sequence[float],
    ylabel: str, title: str, yfmt: str = "{:.0f}%", show_vals: bool = True,
) -> None:
    el.append(f'<text x="{x0+pw/2:.1f}" y="{y0-12:.1f}" text-anchor="middle" class="subtitle">{_esc(title)}</text>')
    _draw_axes_grid(el, x0, y0, pw, ph, ymin, ymax, yticks, ylabel, yfmt)
    n_cat = len(categories)
    n_ser = len(series)
    grp_w = pw / max(1, n_cat)
    bar_w = min(28.0, (grp_w * 0.78) / max(1, n_ser))
    total_bw = bar_w * n_ser

    for ci, cat in enumerate(categories):
        cx = x0 + (ci + 0.5) * grp_w
        start_x = cx - total_bw / 2.0
        for si, (_, col, vals) in enumerate(series):
            v = vals[ci]
            h_frac = max(0.0, min(1.0, (v - ymin) / max(1e-9, ymax - ymin)))
            bh = h_frac * ph
            bx = start_x + si * bar_w
            by = y0 + ph - bh
            el.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w-1.5:.1f}" height="{bh:.1f}" fill="{col}" rx="1.5"/>')
            if show_vals and bh > 4:
                lbl = f"{v:.1f}" if abs(v) < 100 else f"{v:.0f}"
                el.append(f'<text x="{bx+(bar_w-1.5)/2:.1f}" y="{by-3:.1f}" text-anchor="middle" class="val">{lbl}</text>')
        el.append(f'<text x="{cx:.1f}" y="{y0+ph+14:.1f}" text-anchor="middle" class="tick">{_esc(cat)}</text>')

    # Compact top legend inside/below panel
    lx = x0 + 6
    ly = y0 + ph + 32
    for name, col, _ in series:
        el.append(f'<rect x="{lx:.1f}" y="{ly-8:.1f}" width="10" height="10" fill="{col}" rx="1.5"/>')
        el.append(f'<text x="{lx+14:.1f}" y="{ly+0.5:.1f}" class="leg">{_esc(name)}</text>')
        lx += 18 + len(name) * 6.0


def build_fig1_frontier(e41: dict, out_path: Path) -> None:
    """Fig 1: Protection (All-Met%) vs Async Timely Rate & W-UE Fairness on blind CERT [2032..2063]."""
    w, h = 920, 420
    el = _svg_open(w, h, "Fig 1: Protection-Async Feasible Frontier (Blind CERT [2032..2063])")
    el.append(f'<text x="{w/2:.1f}" y="24" text-anchor="middle" class="title">Fig. 1. Protection-Async Feasible Frontier &amp; Worst-UE Fairness (Blind CERT [2032..2063], 960 Paired Episodes)</text>')

    a = e41["arm_summary_3reg"]
    x0, y0, pw, ph = 72, 60, 440, 290
    xmin, xmax = 45.0, 90.0
    ymin, ymax = 0.0, 105.0
    el.append(f'<text x="{x0+pw/2:.1f}" y="{y0-12:.1f}" text-anchor="middle" class="subtitle">(a) Episode All-SLAs-Met% vs. Async Timely Rate%</text>')
    _draw_axes_grid(el, x0, y0, pw, ph, ymin, ymax, (0, 20, 40, 60, 80, 100), "All-Protected-SLAs-Met (%)")
    for xt in (50, 60, 70, 80, 90):
        xx = x0 + (xt - xmin) / (xmax - xmin) * pw
        el.append(f'<line x1="{xx:.1f}" y1="{y0:.1f}" x2="{xx:.1f}" y2="{y0+ph:.1f}" stroke="{C_GRID}" stroke-width="1"/>')
        el.append(f'<text x="{xx:.1f}" y="{y0+ph+14:.1f}" text-anchor="middle" class="tick">{xt}%</text>')
    el.append(f'<text x="{x0+pw/2:.1f}" y="{y0+ph+32:.1f}" text-anchor="middle" class="axis">Async Event Timely Rate (%)</text>')

    # 90% strict protection threshold band
    y90 = y0 + ph - (90.0 - ymin) / (ymax - ymin) * ph
    el.append(f'<line x1="{x0:.1f}" y1="{y90:.1f}" x2="{x0+pw:.1f}" y2="{y90:.1f}" stroke="{C_GREEN}" stroke-width="1.2" stroke-dasharray="5,3"/>')
    el.append(f'<text x="{x0+4:.1f}" y="{y90-4:.1f}" class="note" fill="{C_GREEN}">Strict Gate >= 90% All-Met</text>')

    # Unconstrained EDF vertical ceiling
    edf_x = x0 + (a["edf"]["async_event_rate_mean"] * 100 - xmin) / (xmax - xmin) * pw
    el.append(f'<line x1="{edf_x:.1f}" y1="{y0:.1f}" x2="{edf_x:.1f}" y2="{y0+ph:.1f}" stroke="{C_GRAY}" stroke-width="1.1" stroke-dasharray="4,3"/>')

    pts = [
        ("protected_first_witness", "PF-Witness", C_GRAY, -4, 16),
        ("bu4_rl_no_vq_buf_edf_lex", "No-VQ+EDFLex", C_SKY, -8, 18),
        ("gate_vq_g4", "gate_vq_g4", C_AMBER, -10, 16),
        ("edflex_gvq_g1_h", "edflex_gvq", C_PURPLE, -4, -10),
        ("edflex_la_l3_h", "2-Step LA (L3)", C_PURPLE, 6, 15),
        ("edflex_la_l1_h", "2-Step LA (L1)", C_ORANGE, 6, 14),
        ("bu4_hlg_edf_lex_vq_rl", "Ours (BU4+EDFLex)", C_BLUE, -8, -11),
        ("e3_3_plus_cbf_shield", "Prior E4 Shield", C_GREEN, 6, 15),
        ("edf", "EDF (Unconstr.)", C_GRAY, -68, -8),
    ]
    for nm, lbl, col, dx, dy in pts:
        vx = a[nm]["async_event_rate_mean"] * 100.0
        vy = a[nm]["all_slas_met_frac_mean"] * 100.0
        px = x0 + (vx - xmin) / (xmax - xmin) * pw
        py = y0 + ph - (vy - ymin) / (ymax - ymin) * ph
        rad = 6.5 if nm == "bu4_hlg_edf_lex_vq_rl" else 4.5
        el.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="{rad}" fill="{col}" stroke="#FFFFFF" stroke-width="1.2"/>')
        el.append(f'<text x="{px+dx:.1f}" y="{py+dy:.1f}" class="val" fill="{col}">{_esc(lbl)} ({vx:.1f}%)</text>')

    # Panel (b): Async Rate vs Worst-UE Fairness bars for strict-protection contenders
    cats = ["PF-Wit", "NoVQ+Lex", "Pack-P3", "EDFLex-Rule", "LA-L3", "Ours(BU4)"]
    nms = ["protected_first_witness", "bu4_rl_no_vq_buf_edf_lex", "gate_vq_pack_p3", "edflex_gvq_g1_h", "edflex_la_l3_h", "bu4_hlg_edf_lex_vq_rl"]
    _grouped_bars(
        el, 580, 60, 315, 290,
        cats,
        [
            ("Async Timely%", C_BLUE, [a[n]["async_event_rate_mean"] * 100.0 for n in nms]),
            ("Worst-UE%", C_ORANGE, [a[n]["async_worst_ue_mean"] * 100.0 for n in nms]),
        ],
        0.0, 80.0, (0, 20, 40, 60, 80), "Timely Rate (%)", "(b) Async Throughput & Worst-UE Fairness (All-Met >= 93%)",
    )
    el.append("</svg>")
    out_path.write_text("\n".join(el) + "\n", encoding="utf-8")


def build_fig2_attribution_override(e41: dict, closeout: dict, out_path: Path) -> None:
    """Fig 2: Complete 2x2x2 Attribution + EDF-Lex-CBF Critical Activation vs True Override Rate."""
    w, h = 940, 420
    el = _svg_open(w, h, "Fig 2: 2x2x2 Factorial Attribution and EDF-Lex-CBF Override Audit")
    el.append(f'<text x="{w/2:.1f}" y="24" text-anchor="middle" class="title">Fig. 2. Complete 2x2x2 Mechanism Attribution &amp; EDF-Lex-CBF Action-Override Transparency (Blind CERT2)</text>')

    a = e41["arm_summary_3reg"]
    cats_a = ["PF-Wit\n(R,NoVQ)", "bgvq\n(R,VQ)", "edflex_gvq\n(R,VQ+Lex)", "RL NoVQ\n(No-CBF)", "RL NoVQ\n(+Lex)", "Pure-VQ\n(RL,NoCBF)", "Primary\n(VQ+Lex)"]
    nms_a = ["protected_first_witness", "bgvq_g1_h", "edflex_gvq_g1_h", "bu4_rl_no_vq_buf_train", "bu4_rl_no_vq_buf_edf_lex", "bu4_hlg_buf_vq_rl", "bu4_hlg_edf_lex_vq_rl"]
    _grouped_bars(
        el, 62, 60, 400, 285,
        ["PF", "bgvq", "edflex", "RL-NV", "RL-NV+L", "Pure-VQ", "Primary"],
        [
            ("Async%", C_BLUE, [a[n]["async_event_rate_mean"] * 100.0 for n in nms_a]),
            ("W-UE%", C_GREEN, [a[n]["async_worst_ue_mean"] * 100.0 for n in nms_a]),
        ],
        40.0, 76.0, (40, 50, 60, 70), "Rate (%)", "(a) 2x2x2 Factorial Decomposition (All-Met >= 99.8%)",
    )

    aud = closeout["edf_lex_override_audit"]["cert"]["bu4_hlg_edf_lex_vq_rl"]
    rgs = ("in_dist_3reg_combined", "ood_severe_fade", "ood_async_storm_2x", "ood_sla_relax", "ood_sla_tighten")
    rlbl = ["In-Dist", "Fade", "Storm2x", "Relax", "Tighten"]
    _grouped_bars(
        el, 530, 60, 385, 285,
        rlbl,
        [
            ("Crit-Active%", C_AMBER, [aud[r]["crit_active_batch_rate"] * 100.0 for r in rgs]),
            ("True Override%", C_ORANGE, [aud[r]["batch_any_override_rate_nonempty"] * 100.0 for r in rgs]),
            ("RL-Unchanged%", C_BLUE, [aud[r]["rl_unchanged_grant_rate"] * 100.0 for r in rgs]),
        ],
        0.0, 105.0, (0, 20, 40, 60, 80, 100), "Share (%)", "(b) EDF-Lex-CBF Critical Active vs. True Override Rate",
    )
    el.append("</svg>")
    out_path.write_text("\n".join(el) + "\n", encoding="utf-8")


def build_fig3_ppo_and_ood(e5: dict, out_path: Path) -> None:
    """Fig 3: Optimizer-Agnostic PPO-Lag vs CEM-BU4-HLG & 4-Regime OOD on Blind CERT3 [2064..2095]."""
    w, h = 940, 420
    el = _svg_open(w, h, "Fig 3: Modern Safe RL Comparison and 4-Regime OOD (Blind CERT3)")
    el.append(f'<text x="{w/2:.1f}" y="24" text-anchor="middle" class="title">Fig. 3. On-Policy Safe RL (PPO-Lagrangian) vs. BU4-HLG + EDF-Lex-CBF (Unseen CERT3 [2064..2095])</text>')

    e1 = e5["e5_1_ppo_vs_cem_cert3"]
    ind = e1["indist_3reg"]
    ood = e1["ood"]
    arms_a = ["edflex_gvq_g1_h", "ppo_lag_raw", "ppo_lag_raw_edf_lex", "ppo_bu4_hlg_edf_lex", "cem_bu4_hlg_edf_lex"]
    lbls_a = ["EDFLex-Rule", "PPO-Raw", "PPO-Raw+L", "PPO-BU4+L", "CEM-BU4+L"]
    _grouped_bars(
        el, 62, 60, 410, 285,
        lbls_a,
        [
            ("In-Dist Met%", C_GREEN, [ind[n]["all_slas_met_frac_mean"] * 100.0 for n in arms_a]),
            ("In-Dist Async%", C_BLUE, [ind[n]["async_event_rate_mean"] * 100.0 for n in arms_a]),
            ("Tighten Met%", C_ORANGE, [ood["ood_sla_tighten"][n]["all_slas_met_frac_mean"] * 100.0 for n in arms_a]),
        ],
        0.0, 108.0, (0, 20, 40, 60, 80, 100), "Rate (%)", "(a) Optimizer-Agnostic Safe RL Comparison (10 Seeds)",
    )

    rgs = ("ood_severe_fade", "ood_sla_tighten", "ood_sla_relax", "ood_async_storm_2x")
    rlbl = ["Fade (-3.5dB)", "Tighten(99/95)", "Relax(95/85)", "Storm (2x)"]
    _grouped_bars(
        el, 535, 60, 385, 285,
        rlbl,
        [
            ("CEM-BU4+L", C_BLUE, [ood[r]["cem_bu4_hlg_edf_lex"]["async_event_rate_mean"] * 100.0 for r in rgs]),
            ("PPO-BU4+L", C_GREEN, [ood[r]["ppo_bu4_hlg_edf_lex"]["async_event_rate_mean"] * 100.0 for r in rgs]),
            ("NoVQ+Lex", C_SKY, [ood[r]["cem_bu4_novq_edf_lex"]["async_event_rate_mean"] * 100.0 for r in rgs]),
            ("EDFLex-Rule", C_GRAY, [ood[r]["edflex_gvq_g1_h"]["async_event_rate_mean"] * 100.0 for r in rgs]),
        ],
        25.0, 85.0, (30, 45, 60, 75), "OOD Async Timely (%)", "(b) Zero-Retraining OOD Async Performance (CERT3)",
    )
    el.append("</svg>")
    out_path.write_text("\n".join(el) + "\n", encoding="utf-8")


def build_fig4_scaling_impairments(e5: dict, out_path: Path) -> None:
    """Fig 4: Zero-Retraining Multi-Scale (12..32 UEs) & TSN/Physical Impairment Robustness."""
    w, h = 950, 420
    el = _svg_open(w, h, "Fig 4: Zero-Retraining Cross-Scale Generalization and Physical Impairments")
    el.append(f'<text x="{w/2:.1f}" y="24" text-anchor="middle" class="title">Fig. 4. Zero-Retraining Multi-Scale Generalization (12-32 UEs) &amp; Non-Ideal Physical Robustness (CERT3)</text>')

    sc_map = e5["e5_2_scaling_cert3"]["by_scale"]
    scs = ("load_12ue", "nominal_16ue", "load_18ue", "load_20ue", "bw30_24ue", "bw40_32ue")
    slbl = ["12UE", "16UE", "18UE", "20UE", "24UE/30M", "32UE/40M"]
    _grouped_bars(
        el, 62, 60, 415, 285,
        slbl,
        [
            ("CEM-BU4+L", C_BLUE, [sc_map[s]["cem_bu4_hlg_edf_lex"]["async_event_rate_mean"] * 100.0 for s in scs]),
            ("PPO-BU4+L", C_GREEN, [sc_map[s]["ppo_bu4_hlg_edf_lex"]["async_event_rate_mean"] * 100.0 for s in scs]),
            ("EDFLex-Rule", C_ORANGE, [sc_map[s]["edflex_gvq_scale"]["async_event_rate_mean"] * 100.0 for s in scs]),
        ],
        45.0, 102.0, (50, 60, 70, 80, 90, 100), "Async Timely (%)", "(a) Zero-Retraining Cross-Scale Transfer (16-UE Weights)",
    )

    tsn = e5["e5_3_tsn_and_impairments_cert3"]["tsn_geometry"]
    imp = e5["e5_3_tsn_and_impairments_cert3"]["impairments"]
    comb = [
        ("OpenTSN", tsn["tsn_open_port"]),
        ("Tight200", tsn["tsn_tight_200us"]),
        ("Shift350", tsn["tsn_shifted_350us"]),
        ("CQINoise", imp["imp_cqi_noise_30pct"]),
        ("CQILag2", imp["imp_cqi_lag_2batch"]),
        ("BLER20%", imp["imp_high_bler_20pct"]),
    ]
    _grouped_bars(
        el, 540, 60, 390, 285,
        [k for k, _ in comb],
        [
            ("CEM-BU4+L", C_BLUE, [m["cem_bu4_hlg_edf_lex"]["async_event_rate_mean"] * 100.0 for _, m in comb]),
            ("NoVQ+Lex", C_SKY, [m["cem_bu4_novq_edf_lex"]["async_event_rate_mean"] * 100.0 for _, m in comb]),
            ("EDFLex-Rule", C_GRAY, [m["edflex_gvq_g1_h"]["async_event_rate_mean"] * 100.0 for _, m in comb]),
        ],
        35.0, 95.0, (40, 50, 60, 70, 80, 90), "Async Timely (%)", "(b) TSN Gate Geometry & Non-Ideal Radio Impairments",
    )
    el.append("</svg>")
    out_path.write_text("\n".join(el) + "\n", encoding="utf-8")


def build_fig5_vmax_and_optgap(e5: dict, out_path: Path) -> None:
    """Fig 5: Unconfounded V_max Trade-Off Curve + Optimality Gap Ladder."""
    w, h = 940, 420
    el = _svg_open(w, h, "Fig 5: V_max Stability-Throughput Curve and Optimality Gap")
    el.append(f'<text x="{w/2:.1f}" y="24" text-anchor="middle" class="title">Fig. 5. Bounded-Utility V_max Sensitivity &amp; Combinatorial / Oracle Optimality Gap</text>')

    m5 = e5["e5_5_mechanism_dev_5seed"]
    vns = ("vmax_1_0", "vmax_2_0", "vmax_4_0_e37", "vmax_8_0", "vq_sla_only_v4")
    vlbl = ["V=1.0", "V=2.0", "V=4.0*", "V=8.0", "NoStarv"]
    _grouped_bars(
        el, 62, 60, 405, 285,
        vlbl,
        [
            ("Async%", C_BLUE, [m5["indist_3reg"][v]["async_event_rate_mean"] * 100.0 for v in vns]),
            ("Tighten Met%", C_GREEN, [m5["ood_tighten"][v]["all_slas_met_frac_mean"] * 100.0 for v in vns]),
            ("VQ Causal%", C_ORANGE, [m5["causal_dev"][v]["vq_unfilt_mean"] * 100.0 for v in vns]),
        ],
        50.0, 105.0, (50, 60, 70, 80, 90, 100), "Metric (%)", "(a) Unconfounded V_max Curve & vq_starvation Ablation (DEV)",
    )

    e4 = e5["e5_4_optimality_gap_cert3"]["arms"]
    onms = ("protected_first_witness", "edflex_gvq_g1_h", "edflex_la_l3_h", "cem_bu4_greedy", "exact_bnb_bu4_edflex", "non_causal_1batch_oracle_ref", "edf")
    olbl = ["PF-Wit", "Rule", "LA-L3", "Greedy*", "ExactBnB", "Oracle*", "EDF"]
    _grouped_bars(
        el, 530, 60, 390, 285,
        olbl,
        [
            ("Async%", C_BLUE, [e4[n]["async_event_rate_mean"] * 100.0 for n in onms]),
            ("All-Met%", C_GREEN, [e4[n]["all_slas_met_frac_mean"] * 100.0 for n in onms]),
        ],
        0.0, 108.0, (0, 20, 40, 60, 80, 100), "Rate (%)", "(b) Optimality Gap: Greedy vs. Exact B&B vs. Non-Causal Oracle",
    )
    el.append("</svg>")
    out_path.write_text("\n".join(el) + "\n", encoding="utf-8")


def generate_all_figures() -> List[Path]:
    e41 = json.loads(E41_SUM.read_text(encoding="utf-8"))
    closeout = json.loads(CLOSE_SUM.read_text(encoding="utf-8"))
    e5 = json.loads(E5_SUM.read_text(encoding="utf-8"))
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    outs = [
        FIG_DIR / "fig1_protection_async_frontier.svg",
        FIG_DIR / "fig2_2x2x2_attribution_and_override.svg",
        FIG_DIR / "fig3_ppo_vs_cem_and_ood.svg",
        FIG_DIR / "fig4_multiscale_and_impairments.svg",
        FIG_DIR / "fig5_vmax_tradeoff_and_optimality_gap.svg",
    ]
    build_fig1_frontier(e41, outs[0])
    build_fig2_attribution_override(e41, closeout, outs[1])
    build_fig3_ppo_and_ood(e5, outs[2])
    build_fig4_scaling_impairments(e5, outs[3])
    build_fig5_vmax_and_optgap(e5, outs[4])
    print(f"[Figures] Generated {len(outs)} crisp vector SVG figures in {FIG_DIR}", flush=True)
    return outs


if __name__ == "__main__":
    generate_all_figures()
