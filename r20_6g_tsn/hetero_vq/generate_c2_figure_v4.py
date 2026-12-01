"""Zero-Dependency IEEE Publication-Grade Vector SVG Figure Generator for Stage C2 Remediation.

Reads frozen `r20_6g_tsn/artifacts/hetero_vq_v4_stage_c2_remediation_20261126/summary_cert5.json`.

Emits:
  `r20_6g_tsn/artifacts/hetero_vq_v4_stage_c2_remediation_20261126/figures/fig7_stage_c2_ablation_and_saferl.svg`
  - Panel (a): 6-Step Additive Attribution Ladder (`M0 -> M5` + `M_always430` + `OARC-v2 Rule` + `PF-Wit`) on blind `CERT5`
  - Panel (b): Safe-RL 3x-Budget, Wide `H=24` (533p), & `RCPO` vs `CEM-BU4` (225p) on blind `CERT5`
"""
from __future__ import annotations

import json
from pathlib import Path
import xml.etree.ElementTree as ET

from r20_6g_tsn.hetero_vq.generate_paper_figures_v4 import (
    C_AMBER,
    C_BLUE,
    C_GRAY,
    C_GREEN,
    C_ORANGE,
    C_PURPLE,
    C_SKY,
    _grouped_bars,
    _svg_open,
)


C2_DIR = Path("r20_6g_tsn/artifacts/hetero_vq_v4_stage_c2_remediation_20261126")
C2_SUM = C2_DIR / "summary_cert5.json"
FIG_OUT = C2_DIR / "figures/fig7_stage_c2_ablation_and_saferl.svg"
STRESS5 = ("imp_high_bler_20pct", "imp_harq_fb_delay_5ms", "ns_bler_shock_25pct", "ns_bler_fade_combo", "ns_fade_storm_combo")


def build_fig7_stage_c2() -> Path:
    s = json.loads(C2_SUM.read_text(encoding="utf-8"))
    sh = s["shifts"]
    srl = s["saferl_capacity_study"]

    w, h = 1040, 430
    el = _svg_open(w, h, "Fig. 7: Stage C2 6-Step Additive Attribution Ladder and Safe-RL Capacity/Budget Study on Blind CERT5")
    el.append(
        f'<text x="{w/2:.1f}" y="22" text-anchor="middle" class="title">'
        "Fig. 7. Blind CERT5 [2128..2159] Remediation: 6-Step Additive Attribution &amp; Safe-RL 3x-Budget / Capacity Study"
        "</text>"
    )

    # Panel (a): 6-Step Additive Attribution Ladder on Blind CERT5
    arms_a = [
        ("M0 Static", "M0_static_e41"),
        ("Always430", "M_always430"),
        ("M2+U0", "M2_plus_harq_u0"),
        ("M3+CRC", "M3_plus_crc_kappa"),
        ("M4+DynV", "M4_plus_dyn_v"),
        ("M5 OARCv2", "M5_oarc_v2_exact"),
        ("O2-Rule", "oarc_v2_rule"),
    ]
    cats_a = [lbl for lbl, _ in arms_a]
    s5_vals = [sum(sh[rg][k]["all_slas_met_frac_mean"] for rg in STRESS5) / 5.0 * 100.0 for _, k in arms_a]
    bler_vals = [sh["imp_high_bler_20pct"][k]["all_slas_met_frac_mean"] * 100.0 for _, k in arms_a]
    tight_vals = [sh["ood_sla_tighten"][k]["all_slas_met_frac_mean"] * 100.0 for _, k in arms_a]

    _grouped_bars(
        el,
        x0=56, y0=60, pw=520, ph=275,
        categories=cats_a,
        series=[
            ("5-Stress Mean Met%", C_BLUE, s5_vals),
            ("BLER 20% Met%", C_ORANGE, bler_vals),
            ("SLA Tighten Met%", C_GREEN, tight_vals),
        ],
        ymin=0.0, ymax=106.0,
        yticks=(0, 20, 40, 60, 80, 100),
        ylabel="Episode All-Protected-SLA Met (%)",
        title="(a) 6-Step Additive Attribution Ladder (10 Seeds, 32 Blind Eps)",
        yfmt="{:.0f}%",
        show_vals=True,
    )
    el.append(
        '<text x="316" y="410" text-anchor="middle" class="note">'
        "M0->M1/Always430: +29 pp retry feasibility; M2->M5: +4.8 pp mean (+10.6 pp BLER20%, +5.6 pp RTT); tighten +9.1 pp."
        "</text>"
    )

    # Panel (b): Safe-RL 3x-Budget, Wide H=24 (533p), & RCPO vs CEM-BU4 (225p) on Blind CERT5
    arms_b = [
        ("CEM-BU4\n(225p/400)", "cem_bu4_ref_5sd"),
        ("3x-PPO\n(225p/972)", "ppo_bu4_3x_budget"),
        ("Wide-PPO\n(533p/660)", "ppo_bu4_wide_h24"),
        ("RCPO\n(225p/660)", "rcpo_bu4_dual"),
    ]
    cats_b = ["CEM (225p)", "3x-PPO (225p)", "Wide-PPO (533p)", "RCPO (225p)"]
    asy_b = [srl["indist_3reg"][k]["async_event_rate_mean"] * 100.0 for _, k in arms_b]
    wue_b = [srl["indist_3reg"][k]["async_worst_ue_mean"] * 100.0 for _, k in arms_b]
    tig_b = [srl["ood"]["ood_sla_tighten"][k]["all_slas_met_frac_mean"] * 100.0 for _, k in arms_b]

    _grouped_bars(
        el,
        x0=634, y0=60, pw=380, ph=275,
        categories=cats_b,
        series=[
            ("In-Dist Async%", C_BLUE, asy_b),
            ("Worst-UE Async%", C_PURPLE, wue_b),
            ("Tighten Met%", C_AMBER, tig_b),
        ],
        ymin=40.0, ymax=102.0,
        yticks=(40, 50, 60, 70, 80, 90, 100),
        ylabel="Timely / SLA Met Rate (%)",
        title="(b) Safe-RL 3x-Budget & Capacity Study (5 Seeds, Blind CERT5)",
        yfmt="{:.0f}%",
        show_vals=True,
    )
    el.append(
        '<text x="824" y="410" text-anchor="middle" class="note">'
        "Even 3x-budget / 2.4x-wide PPO &amp; RCPO trail CEM-BU4 by 5.6-7.2 pp Async &amp; 8.0-12.1 pp W-UE."
        "</text>"
    )

    el.append("</svg>")
    FIG_OUT.parent.mkdir(parents=True, exist_ok=True)
    FIG_OUT.write_text("\n".join(el) + "\n", encoding="utf-8")
    ET.fromstring(FIG_OUT.read_text(encoding="utf-8"))
    print(f"[FIG7] Generated & XML-validated: {FIG_OUT} ({FIG_OUT.stat().st_size} bytes)", flush=True)
    return FIG_OUT


if __name__ == "__main__":
    build_fig7_stage_c2()
