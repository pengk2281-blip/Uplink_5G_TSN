"""Zero-Dependency IEEE Publication-Grade Vector SVG Figure Generator for Stage C1 (OARC-BU-DPP).

Reads frozen `r20_6g_tsn/artifacts/hetero_vq_v4_stage_c1_oarc_20261126/summary_cert4.json` and runs
ONE deterministic trace rollout on `cert 2096` (`ns_bler_shock_25pct`, frozen seed 11) solely to
plot the real-time online adaptation trajectory of `b_hat(t)`, `V(t)`, and `r_hard_plc(t)`.

Emits:
  `r20_6g_tsn/artifacts/hetero_vq_v4_stage_c1_oarc_20261126/figures/fig6_stage_c1_oarc_nonstationary.svg`
"""
from __future__ import annotations

import html
import json
from pathlib import Path
from typing import List, Sequence, Tuple
import xml.etree.ElementTree as ET

from r20_6g_tsn.hetero_vq.config import SeedSplitConfig
from r20_6g_tsn.hetero_vq.env import run_episode
from r20_6g_tsn.hetero_vq.generate_paper_figures_v4 import (
    C_AMBER,
    C_BG,
    C_BLUE,
    C_DARK,
    C_GRAY,
    C_GREEN,
    C_GRID,
    C_ORANGE,
    C_PURPLE,
    C_SKY,
    _grouped_bars,
    _svg_open,
)
from r20_6g_tsn.hetero_vq.oarc_bu_dpp_v4 import OARCBUHLGPolicy, OARCConfig, build_nonstationary_scenario
from r20_6g_tsn.hetero_vq.stage_e3_7_v4 import E3_7_OUT_DIR


C1_DIR = Path("r20_6g_tsn/artifacts/hetero_vq_v4_stage_c1_oarc_20261126")
C1_SUM = C1_DIR / "summary_cert4.json"
FIG_OUT = C1_DIR / "figures/fig6_stage_c1_oarc_nonstationary.svg"


def _esc(s: str) -> str:
    return html.escape(s, quote=True)


def _polyline(pts: Sequence[Tuple[float, float]], color: str, width: float = 1.8, dash: str = "") -> str:
    s = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
    da = f' stroke-dasharray="{dash}"' if dash else ""
    return f'<polyline fill="none" stroke="{color}" stroke-width="{width}"{da} points="{s}"/>'


def build_fig6_stage_c1() -> Path:
    s = json.loads(C1_SUM.read_text(encoding="utf-8"))
    ind = s["indist_3reg"]
    sh = s["shifts"]

    # Deterministic live trace of online causal adaptation on cert 2096 (`ns_bler_shock_25pct`, seed 11)
    th11 = json.loads((E3_7_OUT_DIR / "e3_7_checkpoints.json").read_text(encoding="utf-8"))["checkpoints"]["bu4_hlg_buf_vq_rl"]["11"]
    cfg, msgs, ch = build_nonstationary_scenario("ns_bler_shock_25pct", "cert", 2096)
    pol = OARCBUHLGPolicy(th11, True, "trace_oarc", "full", OARCConfig())
    ep_res = run_episode("cert", 2096, cfg, pol, SeedSplitConfig(), allow_cert=True, custom_messages=msgs, custom_channel=ch)
    b_tr = pol.calibrator.trace_b_hat[:1000]
    v_tr = pol.calibrator.trace_v_t[:1000]
    r_tr = pol.calibrator.trace_r_hard_plc_max[:1000]

    w, h = 1040, 445
    el = _svg_open(w, h, "Fig. 6: Stage C1 OARC-BU-DPP Blind CERT4 Rescue and Online Non-Stationary Adaptation")
    el.append(
        f'<text x="{w/2:.1f}" y="22" text-anchor="middle" class="title">'
        "Fig. 6. Stage C1 OARC-BU-DPP: Blind CERT4 [2096..2127] Rescue (Zero Retraining) &amp; Real-Time Online Adaptation"
        "</text>"
    )

    # Panel (a): Left — Grouped Bar Chart of All-Met% across In-Dist + 5 Stress/Non-Stationary Regimes
    cats = ["In-Dist", "BLER 20%", "RTT +5ms", "Shock 25%", "BLER+Fade", "Fade+Storm"]
    rgs = [None, "imp_high_bler_20pct", "imp_harq_fb_delay_5ms", "ns_bler_shock_25pct", "ns_bler_fade_combo", "ns_fade_storm_combo"]

    def _vals(arm: str) -> List[float]:
        out = []
        for rg in rgs:
            src = ind[arm] if rg is None else sh[rg][arm]
            out.append(src["all_slas_met_frac_mean"] * 100.0)
        return out

    series = [
        ("Static E4.1", C_GRAY, _vals("static_bu4_edflex_e41")),
        ("OARC-Rule", C_AMBER, _vals("oarc_edflex_rule")),
        ("PF-Wit", C_SKY, _vals("protected_first_witness")),
        ("OARC-BU-DPP", C_BLUE, _vals("oarc_bu_dpp")),
    ]
    _grouped_bars(
        el,
        x0=58, y0=60, pw=465, ph=285,
        categories=cats,
        series=series,
        ymin=0.0, ymax=108.0,
        yticks=(0, 20, 40, 60, 80, 100),
        ylabel="Episode All-Protected-SLA Met (%)",
        title="(a) Blind CERT4 Protection Rescue (10 Seeds, 32 Eps; +30 to +58 pp)",
        yfmt="{:.0f}%",
        show_vals=True,
    )
    el.append(
        '<text x="290" y="422" text-anchor="middle" class="note">'
        "Nominal Async: OARC 70.84% vs Static 70.86% (-0.02 pp, p=0.62); beats OARC-Rule (+6.7 to +13.9 pp) on all regimes."
        "</text>"
    )

    # Panel (b): Right — Stacked Real-Time Online Adaptation Trajectory on cert 2096 (`ns_bler_shock_25pct`)
    rx0, rpw = 588.0, 422.0
    # Top sub-panel: Causal EWMA BLER b_hat(t) vs 99th-pct deadband threshold 0.148
    ty0, tph = 60.0, 128.0
    el.append(
        f'<text x="{rx0+rpw/2:.1f}" y="{ty0-12:.1f}" text-anchor="middle" class="subtitle">'
        "(b) Online Causal Adaptation on Mid-Episode BLER Shock (cert 2096, t = 2.5 s)"
        "</text>"
    )
    for yt in (0.05, 0.10, 0.15, 0.20, 0.25, 0.30):
        fy = (yt - 0.04) / (0.31 - 0.04)
        y = ty0 + tph - fy * tph
        el.append(f'<line x1="{rx0:.1f}" y1="{y:.1f}" x2="{rx0+rpw:.1f}" y2="{y:.1f}" stroke="{C_GRID}" stroke-width="1"/>')
        el.append(f'<text x="{rx0-6:.1f}" y="{y+3.5:.1f}" text-anchor="end" class="tick">{yt:.2f}</text>')
    el.append(f'<rect x="{rx0:.1f}" y="{ty0:.1f}" width="{rpw:.1f}" height="{tph:.1f}" fill="none" stroke="#8C96A0" stroke-width="1.1"/>')
    el.append(f'<text x="{rx0-38:.1f}" y="{ty0+tph/2:.1f}" text-anchor="middle" class="axis" transform="rotate(-90 {rx0-38:.1f} {ty0+tph/2:.1f})">Causal BLER</text>')

    # Shaded post-shock zone (t >= 2.5 s -> batch >= 500)
    x_shock = rx0 + 0.5 * rpw
    el.append(f'<rect x="{x_shock:.1f}" y="{ty0:.1f}" width="{rpw*0.5:.1f}" height="{tph:.1f}" fill="#D55E00" fill-opacity="0.06"/>')
    el.append(f'<line x1="{x_shock:.1f}" y1="{ty0:.1f}" x2="{x_shock:.1f}" y2="{ty0+tph:.1f}" stroke="{C_ORANGE}" stroke-width="1.3" stroke-dasharray="4,3"/>')
    el.append(f'<text x="{x_shock+5:.1f}" y="{ty0+13:.1f}" class="val" fill="{C_ORANGE}">Shock: BLER 0.10 -&gt; 0.25</text>')

    # Deadband threshold y = 0.148
    y_db = ty0 + tph - ((0.148 - 0.04) / (0.31 - 0.04)) * tph
    el.append(f'<line x1="{rx0:.1f}" y1="{y_db:.1f}" x2="{rx0+rpw:.1f}" y2="{y_db:.1f}" stroke="{C_GRAY}" stroke-width="1.1" stroke-dasharray="3,3"/>')
    el.append(f'<text x="{rx0+5:.1f}" y="{y_db-4:.1f}" class="note">99%-ile deadband (0.148)</text>')

    # Plot b_hat(t) sampled every 4 batches (250 points)
    pts_b = [
        (rx0 + (i / 999.0) * rpw, ty0 + tph - max(0.0, min(1.0, (b_tr[i] - 0.04) / (0.31 - 0.04))) * tph)
        for i in range(0, len(b_tr), 4)
    ]
    el.append(_polyline(pts_b, C_ORANGE, width=1.8))

    # Bottom sub-panel: Dynamic V(t) (left y: 1..4.2) & Predictive Barrier r_hard_plc(t) (right y: 1..5.5)
    by0, bph = 212.0, 133.0
    for yt in (1.0, 2.0, 3.0, 4.0):
        fy = (yt - 0.8) / (4.4 - 0.8)
        y = by0 + bph - fy * bph
        el.append(f'<line x1="{rx0:.1f}" y1="{y:.1f}" x2="{rx0+rpw:.1f}" y2="{y:.1f}" stroke="{C_GRID}" stroke-width="1"/>')
        el.append(f'<text x="{rx0-6:.1f}" y="{y+3.5:.1f}" text-anchor="end" class="tick">{yt:.1f}</text>')
    # Right ticks for r_hard (2..5)
    for rt in (2, 3, 4, 5):
        fy = (rt - 1.5) / (5.4 - 1.5)
        y = by0 + bph - fy * bph
        el.append(f'<text x="{rx0+rpw+6:.1f}" y="{y+3.5:.1f}" text-anchor="start" class="tick" fill="{C_GREEN}">{rt}</text>')
    el.append(f'<rect x="{rx0:.1f}" y="{by0:.1f}" width="{rpw:.1f}" height="{bph:.1f}" fill="none" stroke="#8C96A0" stroke-width="1.1"/>')
    el.append(f'<rect x="{x_shock:.1f}" y="{by0:.1f}" width="{rpw*0.5:.1f}" height="{bph:.1f}" fill="#D55E00" fill-opacity="0.06"/>')
    el.append(f'<line x1="{x_shock:.1f}" y1="{by0:.1f}" x2="{x_shock:.1f}" y2="{by0+bph:.1f}" stroke="{C_ORANGE}" stroke-width="1.3" stroke-dasharray="4,3"/>')
    el.append(f'<text x="{rx0-38:.1f}" y="{by0+bph/2:.1f}" text-anchor="middle" class="axis" transform="rotate(-90 {rx0-38:.1f} {by0+bph/2:.1f})">V(t) Envelope</text>')
    el.append(f'<text x="{rx0+rpw+24:.1f}" y="{by0+bph/2:.1f}" text-anchor="middle" class="axis" fill="{C_GREEN}" transform="rotate(90 {rx0+rpw+24:.1f} {by0+bph/2:.1f})">r_hard (PLC)</text>')

    pts_v = [
        (rx0 + (i / 999.0) * rpw, by0 + bph - max(0.0, min(1.0, (v_tr[i] - 0.8) / (4.4 - 0.8))) * bph)
        for i in range(0, len(v_tr), 4)
    ]
    pts_r = [
        (rx0 + (i / 999.0) * rpw, by0 + bph - max(0.0, min(1.0, (r_tr[i] - 1.5) / (5.4 - 1.5))) * bph)
        for i in range(0, len(r_tr), 4)
    ]
    el.append(_polyline(pts_r, C_GREEN, width=1.9, dash="5,2"))
    el.append(_polyline(pts_v, C_BLUE, width=2.0))

    # X-axis ticks (0s .. 5s)
    for sec in (0, 1, 2, 2.5, 3, 4, 5):
        tx = rx0 + (sec / 5.0) * rpw
        el.append(f'<line x1="{tx:.1f}" y1="{by0+bph:.1f}" x2="{tx:.1f}" y2="{by0+bph+4:.1f}" stroke="#8C96A0" stroke-width="1"/>')
        lbl = f"{sec:.1f}s" if sec == 2.5 else f"{sec}s"
        el.append(f'<text x="{tx:.1f}" y="{by0+bph+16:.1f}" text-anchor="middle" class="tick">{lbl}</text>')
    el.append(f'<text x="{rx0+rpw/2:.1f}" y="{by0+bph+32:.1f}" text-anchor="middle" class="axis">Episode Time t (s)</text>')

    # Compact legend for Panel (b)
    ly = 398.0
    for dx, col, lbl, dash in [
        (0, C_ORANGE, "Causal BLER b_hat(t)", ""),
        (145, C_BLUE, "Dynamic V(t) [Thm 2]", ""),
        (285, C_GREEN, "Pred. r_hard(t) [Thm 3]", "5,2"),
    ]:
        el.append(f'<line x1="{rx0+dx:.1f}" y1="{ly-3:.1f}" x2="{rx0+dx+16:.1f}" y2="{ly-3:.1f}" stroke="{col}" stroke-width="2.1"{" stroke-dasharray=\"" + dash + "\"" if dash else ""}/>')
        el.append(f'<text x="{rx0+dx+20:.1f}" y="{ly:.1f}" class="leg">{_esc(lbl)}</text>')

    plc_pct = ep_res.class_timely_rate["motion_plc"] * 100.0
    vis_pct = ep_res.class_timely_rate["vision_sensor"] * 100.0
    asy_pct = ep_res.class_timely_rate["async_event"] * 100.0
    el.append(
        f'<text x="{rx0+rpw/2:.1f}" y="422" text-anchor="middle" class="note">'
        f"Trace cert 2096 outcome: All-Met={ep_res.all_protected_slas_met} (PLC {plc_pct:.1f}%, Vision {vis_pct:.1f}%, Async {asy_pct:.1f}%)"
        "</text>"
    )

    el.append("</svg>")
    FIG_OUT.parent.mkdir(parents=True, exist_ok=True)
    FIG_OUT.write_text("\n".join(el) + "\n", encoding="utf-8")
    # Strict XML parse check
    ET.fromstring(FIG_OUT.read_text(encoding="utf-8"))
    print(f"[FIG6] Generated & XML-validated: {FIG_OUT} ({FIG_OUT.stat().st_size} bytes)", flush=True)
    return FIG_OUT


if __name__ == "__main__":
    build_fig6_stage_c1()
