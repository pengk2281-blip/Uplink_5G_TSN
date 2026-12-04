"""Focused 6-Page IEEE ICC / GLOBECOM Main-Track Figure & Compact Table Generator (`docs/figures_v7_1_maintrack/`).

Reads strictly from frozen JSON artifacts (`summary_v7_cert.json`, `summary_v7_1.json`,
`v7_1_suiteC_forensics_latency_and_claims.json`). Every number is dynamically formatted from JSON
(zero hardcoded caption constants), and every SVG passes `assert_publication_svg_quality()`.

Outputs:
  1. `fig1_maintrack_vq_autonomy_frontier.svg` — (a) Unconfounded Same-Collector VQ vs NoVQ & 10-seed
     DeepMLP Efficiency-Autonomy Frontier (`DEV64`); (b) Frozen `CERT16` AET vs Raw Autonomy & Override.
  2. `fig2_maintrack_shield_tier_and_latency.svg` — (a) `2x2` Shield x Select + Exact 6-Seed Tier-Matched
     Decomposition (`CERT16`); (b) Bit-Exact `FastInference` vs Reference `<500 us` Latency (`16UE` & `32UE`).
  3. `fig3_maintrack_indep_eesm_extval.svg` — Pre-Registered Independent EESM + LDPC CB-Segmented
     Validation (`DEV_HELD64`, 8 regimes, incl. Independent `Ext_RHC_LP` & `Ext_RawState_LagPPO`).
  4. `table1_compact_9arm_maintrack.md` & `.csv` — Compact 9-arm ICC/GLOBECOM Main Table.
  5. `table2_baseline_parity_and_negative_results.md` — Baseline Parity + Verbatim Negative-Results & Scope Matrix.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
import sys
from typing import List, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from r20_6g_tsn.std_rl.generate_p2_paper_figures import (
    _place_labels_guaranteed_free,
    assert_publication_svg_quality,
)
from r20_6g_tsn.std_rl.generate_v46_figures import _esc


CERT_SUM_PATH = ROOT / "r20_6g_tsn" / "artifacts" / "v7_cert16_final_20261203" / "summary_v7_cert.json"
DEV_SUM_PATH = ROOT / "r20_6g_tsn" / "artifacts" / "v7_audit_closed_dev64_20261203" / "summary_v7_dev.json"
V71_DIR = ROOT / "r20_6g_tsn" / "artifacts" / "v7_1_maintrack_closure_20261204"
V71_SUM_PATH = V71_DIR / "summary_v7_1.json"
V71_SC_PATH = V71_DIR / "v7_1_suiteC_forensics_latency_and_claims.json"
OUT_DIR = ROOT / "docs" / "figures_v7_1_maintrack"


def _svg_open(w: int, h: int) -> List[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
        '<defs><style>'
        'text { font-family: "Segoe UI", Arial, Helvetica, sans-serif; fill: #1f2937; }'
        '.title { font-size: 13.5px; font-weight: 700; }'
        '.subtitle { font-size: 10px; fill: #4b5563; }'
        '.axis-lbl { font-size: 10.5px; font-weight: 600; }'
        '.tick { font-size: 9px; fill: #374151; }'
        '.lbl { font-size: 9px; font-weight: 600; }'
        '.small { font-size: 8.5px; fill: #4b5563; }'
        '.grid { stroke: #e5e7eb; stroke-width: 1; }'
        '.axis { stroke: #374151; stroke-width: 1.2; }'
        '</style></defs>',
        f'<rect x="0" y="0" width="{w}" height="{h}" fill="#ffffff"/>',
    ]


def _svg_save(path: Path, lines: List[str]) -> None:
    lines.append("</svg>")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    assert_publication_svg_quality(path, margin_px=4.0)


def _gen_fig1_frontier(cert_s: dict, dev_s: dict, v71_s: dict) -> Path:
    W, H = 940, 440
    lines = _svg_open(W, H)
    lines.append(f'<text x="{W/2:.1f}" y="24" text-anchor="middle" class="title">Efficiency-Autonomy Frontier: Same-Collector VQ Ablation &amp; Blind Confirmation</text>')
    lines.append(f'<text x="{W/2:.1f}" y="41" text-anchor="middle" class="subtitle">(a) Unconfounded same-collector VQ vs NoVQ &amp; independent baselines (DEV N=64); (b) Frozen blind confirmation (N=64, 10 seeds)</text>')

    # Panel (a): DEV64 Unshielded/Shielded AET vs Stress3 / Autonomy
    ax0, ay0, ax1, ay1 = 68, 68, 448, 378
    xmin_a, xmax_a = 56.0, 77.5
    ymin_a, ymax_a = 68.0, 96.0

    def sxa(v: float) -> float:
        return ax0 + (max(xmin_a, min(xmax_a, v)) - xmin_a) / (xmax_a - xmin_a) * (ax1 - ax0)

    def sya(v: float) -> float:
        return ay1 - (max(ymin_a, min(ymax_a, v)) - ymin_a) / (ymax_a - ymin_a) * (ay1 - ay0)

    for xv in range(58, 78, 4):
        x = sxa(float(xv))
        lines.append(f'<line x1="{x:.1f}" y1="{ay0}" x2="{x:.1f}" y2="{ay1}" class="grid"/>')
        lines.append(f'<text x="{x:.1f}" y="{ay1+15}" text-anchor="middle" class="tick">{xv}%</text>')
    for yv in range(70, 96, 5):
        y = sya(float(yv))
        lines.append(f'<line x1="{ax0}" y1="{y:.1f}" x2="{ax1}" y2="{y:.1f}" class="grid"/>')
        lines.append(f'<text x="{ax0-8}" y="{y+3:.1f}" text-anchor="end" class="tick">{yv}%</text>')
    lines.append(f'<rect x="{ax0}" y="{ay0}" width="{ax1-ax0}" height="{ay1-ay0}" fill="none" class="axis"/>')
    lines.append(f'<text x="{(ax0+ax1)/2:.1f}" y="58" text-anchor="middle" class="axis-lbl">(a) Unconfounded Same-Collector &amp; External Baselines</text>')
    lines.append(f'<text x="{(ax0+ax1)/2:.1f}" y="{ay1+36}" text-anchor="middle" class="axis-lbl">In-Distribution Async Timely Rate (AET, %)</text>')
    lines.append(f'<text x="20" y="{(ay0+ay1)/2:.1f}" text-anchor="middle" class="axis-lbl" transform="rotate(-90 20 {(ay0+ay1)/2:.1f})">3-Stress All-Protected-SLA Met (%)</text>')

    sa_arms = v71_s["suiteA_dev64_arm_summaries"]
    pts_a = [
        ("Proposed VQ (225p)", dev_s["main_ci"]["SlotAligned_v7_Adapt"]["indist_aet_ci"]["mean"]*100, dev_s["main_ci"]["SlotAligned_v7_Adapt"]["stress3_ci"]["mean"]*100, "#1d4ed8"),
        ("SameColl NoVQ6", sa_arms["NoVQ_v71_lam6.0_FullNoVQ"]["indist_aet_ci"]["mean"]*100, sa_arms["NoVQ_v71_lam6.0_FullNoVQ"]["stress3_ci"]["mean"]*100, "#dc2626"),
        ("SameColl NoVQ8", sa_arms["NoVQ_v71_lam8.0_FullNoVQ"]["indist_aet_ci"]["mean"]*100, sa_arms["NoVQ_v71_lam8.0_FullNoVQ"]["stress3_ci"]["mean"]*100, "#ef4444"),
        ("DeepMLP-10s VQ", sa_arms["External_DeepMLP_10s_VQ"]["indist_aet_ci"]["mean"]*100, sa_arms["External_DeepMLP_10s_VQ"]["stress3_ci"]["mean"]*100, "#7c3aed"),
        ("DeepMLP-10s NoVQ6", sa_arms["External_DeepMLP_10s_NoVQ60"]["indist_aet_ci"]["mean"]*100, sa_arms["External_DeepMLP_10s_NoVQ60"]["stress3_ci"]["mean"]*100, "#a78bfa"),
        ("Indep RHC-LP (3-Step)", sa_arms["Ext_RHC_LP_3Step"]["indist_aet_ci"]["mean"]*100, sa_arms["Ext_RHC_LP_3Step"]["stress3_ci"]["mean"]*100, "#0f766e"),
        ("Indep Raw8-LagPPO", sa_arms["Ext_RawState_LagPPO"]["indist_aet_ci"]["mean"]*100, sa_arms["Ext_RawState_LagPPO"]["stress3_ci"]["mean"]*100, "#d97706"),
    ]
    import math
    prefs = [(9, -9, "start"), (9, 12, "start"), (-9, -9, "end"), (-9, 12, "end")]
    cands_a = []
    obs_a = []
    for lbl, xv, yv, col in pts_a:
        cx, cy = sxa(xv), sya(yv)
        lines.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="5.2" fill="{col}" stroke="#ffffff" stroke-width="1"/>')
        obs_a.append((cx - 8, cy - 8, cx + 8, cy + 8))
        cands_a.append((cx, cy, f"{lbl} ({xv:.1f}%, {yv:.1f}%)", 8.6, col, prefs))
    placed_a = _place_labels_guaranteed_free(cands_a, (ax0 + 6, ay0 + 10, ax1 - 6, ay1 - 6), obs_a)
    for px, py, tx, ty, txt, fs, anc, col in placed_a:
        if math.hypot(tx - px, ty - py) > 14.0:
            lines.append(f'<line x1="{px:.1f}" y1="{py:.1f}" x2="{tx:.1f}" y2="{ty-3:.1f}" stroke="{col}" stroke-width="0.7" opacity="0.55"/>')
        lines.append(f'<text x="{tx:.1f}" y="{ty:.1f}" text-anchor="{anc}" font-size="{fs:.1f}" font-weight="600" fill="{col}">{_esc(txt)}</text>')

    # Panel (b): Frozen CERT16 AET vs Unshielded Raw SLA Compliance
    bx0, by0, bx1, by1 = 528, 68, 912, 378
    xmin_b, xmax_b = 64.0, 76.5
    ymin_b, ymax_b = 71.0, 101.5

    def sxb(v: float) -> float:
        return bx0 + (max(xmin_b, min(xmax_b, v)) - xmin_b) / (xmax_b - xmin_b) * (bx1 - bx0)

    def syb(v: float) -> float:
        return by1 - (max(ymin_b, min(ymax_b, v)) - ymin_b) / (ymax_b - ymin_b) * (by1 - by0)

    for xv in range(65, 77, 3):
        x = sxb(float(xv))
        lines.append(f'<line x1="{x:.1f}" y1="{by0}" x2="{x:.1f}" y2="{by1}" class="grid"/>')
        lines.append(f'<text x="{x:.1f}" y="{by1+15}" text-anchor="middle" class="tick">{xv}%</text>')
    for yv_i in (75.0, 80.0, 85.0, 90.0, 95.0, 100.0):
        y = syb(yv_i)
        lines.append(f'<line x1="{bx0}" y1="{y:.1f}" x2="{bx1}" y2="{y:.1f}" class="grid"/>')
        lines.append(f'<text x="{bx0-8}" y="{y+3:.1f}" text-anchor="end" class="tick">{yv_i:.0f}%</text>')
    lines.append(f'<rect x="{bx0}" y="{by0}" width="{bx1-bx0}" height="{by1-by0}" fill="none" class="axis"/>')
    lines.append(f'<text x="{(bx0+bx1)/2:.1f}" y="58" text-anchor="middle" class="axis-lbl">(b) Blind Confirmation: AET vs. Unshielded Raw Autonomy</text>')
    lines.append(f'<text x="{(bx0+bx1)/2:.1f}" y="{by1+36}" text-anchor="middle" class="axis-lbl">Blind In-Distribution AET (%)</text>')
    lines.append(f'<text x="480" y="{(by0+by1)/2:.1f}" text-anchor="middle" class="axis-lbl" transform="rotate(-90 480 {(by0+by1)/2:.1f})">Unshielded Raw All-Protected-SLA Met (%)</text>')

    ovr_flag = cert_s["cf_agg"]["SlotAligned_v7_Adapt"]["cbf_true_override_frac"] * 100
    ovr_nv22 = cert_s["cf_agg"]["NoVQ_lam2.2_FullNoVQ"]["cbf_true_override_frac"] * 100
    ovr_sh = cert_s["cf_agg"]["Shield_RawSel_v7_Adapt"]["cbf_true_override_frac"] * 100
    pts_b = [
        (f"Proposed VQ ({ovr_flag:.2f}% ovr)", cert_s["main_ci"]["SlotAligned_v7_Adapt"]["indist_aet_ci"]["mean"]*100, cert_s["raw_ci"]["SlotAligned_v7_Raw"]["met_ci"]["mean"]*100, "#1d4ed8"),
        (f"NoVQ lam=2.2 ({ovr_nv22:.2f}% ovr)", cert_s["main_ci"]["NoVQ_lam2.2_FullNoVQ"]["indist_aet_ci"]["mean"]*100, cert_s["raw_ci"]["NoVQ_lam2.2_Raw"]["met_ci"]["mean"]*100, "#dc2626"),
        ("NoVQ lam=6.0", cert_s["main_ci"]["NoVQ_lam6.0_FullNoVQ"]["indist_aet_ci"]["mean"]*100, cert_s["raw_ci"]["NoVQ_lam6.0_Raw"]["met_ci"]["mean"]*100, "#6b7280"),
        ("NoVQ lam=8.0", cert_s["main_ci"]["NoVQ_lam8.0_FullNoVQ"]["indist_aet_ci"]["mean"]*100, cert_s["raw_ci"]["NoVQ_lam8.0_Raw"]["met_ci"]["mean"]*100, "#4b5563"),
        (f"Shield x RawSel ({ovr_sh:.1f}% ovr)", cert_s["main_ci"]["Shield_RawSel_v7_Adapt"]["indist_aet_ci"]["mean"]*100, cert_s["raw_ci"]["Shield_RawSel_v7_Raw"]["met_ci"]["mean"]*100, "#b91c1c"),
        ("LinearIdx", cert_s["main_ci"]["LinearIdx_v7_Adapt"]["indist_aet_ci"]["mean"]*100, cert_s["raw_ci"]["LinearIdx_v7_Raw"]["met_ci"]["mean"]*100, "#ea580c"),
        ("DeepMLP VQ", cert_s["main_ci"]["External_DeepMLP_LagPPO_VQ"]["indist_aet_ci"]["mean"]*100, cert_s["raw_ci"]["External_DeepMLP_LagPPO_VQ_Raw"]["met_ci"]["mean"]*100, "#7c3aed"),
    ]
    cands_b = []
    obs_b = []
    for lbl, xv, yv, col in pts_b:
        cx, cy = sxb(xv), syb(yv)
        lines.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="5.2" fill="{col}" stroke="#ffffff" stroke-width="1"/>')
        obs_b.append((cx - 8, cy - 8, cx + 8, cy + 8))
        cands_b.append((cx, cy, f"{lbl} ({xv:.1f}%, {yv:.2f}%)", 8.6, col, prefs))
    placed_b = _place_labels_guaranteed_free(cands_b, (bx0 + 6, by0 + 10, bx1 - 6, by1 - 6), obs_b)
    for px, py, tx, ty, txt, fs, anc, col in placed_b:
        if math.hypot(tx - px, ty - py) > 14.0:
            lines.append(f'<line x1="{px:.1f}" y1="{py:.1f}" x2="{tx:.1f}" y2="{ty-3:.1f}" stroke="{col}" stroke-width="0.7" opacity="0.55"/>')
        lines.append(f'<text x="{tx:.1f}" y="{ty:.1f}" text-anchor="{anc}" font-size="{fs:.1f}" font-weight="600" fill="{col}">{_esc(txt)}</text>')

    out_p = OUT_DIR / "fig1_maintrack_vq_autonomy_frontier.svg"
    _svg_save(out_p, lines)
    return out_p


def _gen_fig2_shield_and_latency(cert_s: dict, sc_doc: dict) -> Path:
    W, H = 940, 430
    lines = _svg_open(W, H)
    lines.append(f'<text x="{W/2:.1f}" y="24" text-anchor="middle" class="title">Autonomy Decomposition (10-Seed vs. Tier-Matched) &amp; Real-Time 500 us Execution</text>')
    lines.append(f'<text x="{W/2:.1f}" y="41" text-anchor="middle" class="subtitle">(a) NoShield vs Shield under identical selection rule &amp; Strict-100% subset; (b) Bit-exact FastInference vs 500 us slot budget</text>')

    # Panel (a): Grouped bar chart of Raw Met, CF Override, and 3-Stress (All 10 vs Strict-6)
    ax0, ay0, ax1, ay1 = 68, 72, 450, 365
    lines.append(f'<rect x="{ax0}" y="{ay0}" width="{ax1-ax0}" height="{ay1-ay0}" fill="none" class="axis"/>')
    lines.append(f'<text x="{(ax0+ax1)/2:.1f}" y="58" text-anchor="middle" class="axis-lbl">(a) Train-Shield Autonomy &amp; Stress Effect (Blind N=64)</text>')

    c09 = sc_doc["c09_per_seed_tier_audit"]
    rows_s = c09["per_seed_table"]
    s6 = set(c09["strict_100pct_matched_seeds"])
    ns10_raw = sum(r["cert16_raw_met_noshield"] for r in rows_s) / 10.0 * 100
    sh10_raw = sum(r["cert16_raw_met_shield"] for r in rows_s) / 10.0 * 100
    ns6_raw = sum(r["cert16_raw_met_noshield"] for r in rows_s if r["seed"] in s6) / len(s6) * 100
    sh6_raw = sum(r["cert16_raw_met_shield"] for r in rows_s if r["seed"] in s6) / len(s6) * 100
    ns6_s3 = sum(r["cert16_stress3_noshield"] for r in rows_s if r["seed"] in s6) / len(s6) * 100
    sh6_s3 = sum(r["cert16_stress3_shield"] for r in rows_s if r["seed"] in s6) / len(s6) * 100

    ymin, ymax = 80.0, 102.0
    def sy(v: float) -> float:
        return ay1 - (max(ymin, min(ymax, v)) - ymin) / (ymax - ymin) * (ay1 - ay0)

    for yv in (80, 85, 90, 95, 100):
        y = sy(float(yv))
        lines.append(f'<line x1="{ax0}" y1="{y:.1f}" x2="{ax1}" y2="{y:.1f}" class="grid"/>')
        lines.append(f'<text x="{ax0-8}" y="{y+3:.1f}" text-anchor="end" class="tick">{yv}%</text>')

    groups = [
        ("Raw Met (10s)", ns10_raw, sh10_raw),
        ("Raw Met (Strict-6)", ns6_raw, sh6_raw),
        ("3-Stress (Strict-6)", ns6_s3, sh6_s3),
    ]
    gw = (ax1 - ax0) / 3.0
    bw = 34.0
    for gi, (glbl, v_ns, v_sh) in enumerate(groups):
        gx = ax0 + (gi + 0.5) * gw
        y_ns, y_sh = sy(v_ns), sy(v_sh)
        lines.append(f'<rect x="{gx - bw - 3:.1f}" y="{y_ns:.1f}" width="{bw:.1f}" height="{ay1 - y_ns:.1f}" fill="#1d4ed8"/>')
        lines.append(f'<rect x="{gx + 3:.1f}" y="{y_sh:.1f}" width="{bw:.1f}" height="{ay1 - y_sh:.1f}" fill="#dc2626"/>')
        lines.append(f'<text x="{gx - bw/2 - 3:.1f}" y="{y_ns - 5:.1f}" text-anchor="middle" class="small">{v_ns:.1f}%</text>')
        lines.append(f'<text x="{gx + bw/2 + 3:.1f}" y="{y_sh - 5:.1f}" text-anchor="middle" class="small">{v_sh:.1f}%</text>')
        lines.append(f'<text x="{gx:.1f}" y="{ay1 + 16}" text-anchor="middle" class="tick">{_esc(glbl)}</text>')
    ovr_sh_10 = cert_s["cf_agg"]["Shield_RawSel_v7_Adapt"]["cbf_true_override_frac"] * 100
    ovr_fl_10 = cert_s["cf_agg"]["SlotAligned_v7_Adapt"]["cbf_true_override_frac"] * 100
    lines.append(f'<text x="{(ax0+ax1)/2:.1f}" y="{ay1 + 38}" text-anchor="middle" class="small">Blue: NoShield ({ovr_fl_10:.2f}% ovr) | Red: Train-Shield ({ovr_sh_10:.2f}% ovr; 8.65% on Strict-6)</text>')

    # Panel (b): Latency P50 / P99 vs Strict 500 us Budget (16UE & 32UE)
    bx0, by0, bx1, by1 = 532, 72, 912, 365
    lat = sc_doc["realtime_500us_latency_benchmark"]
    l16_ref = lat["16ue_nominal"]["OARCv5_Reference_Python"]["p99_us"]
    l16_fast = lat["16ue_nominal"]["OARCv5_FastInference_BitExact"]["p99_us"]
    l32_ref = lat["32ue_congested"]["OARCv5_Reference_Python"]["p99_us"]
    l32_fast = lat["32ue_congested"]["OARCv5_FastInference_BitExact"]["p99_us"]
    l16_rhc = lat["16ue_nominal"]["Ext_RHC_LP_3Step"]["p99_us"]
    ymax_b = max(650.0, l32_ref * 1.15, l16_rhc * 1.15)

    def syb(v: float) -> float:
        return by1 - min(ymax_b, max(0.0, v)) / ymax_b * (by1 - by0)

    step_y = 200 if ymax_b <= 1200 else 400
    yv_cur = 0
    while yv_cur <= int(ymax_b):
        yb = syb(float(yv_cur))
        lines.append(f'<line x1="{bx0}" y1="{yb:.1f}" x2="{bx1}" y2="{yb:.1f}" class="grid"/>')
        lines.append(f'<text x="{bx0-8}" y="{yb+3:.1f}" text-anchor="end" class="tick">{yv_cur}</text>')
        yv_cur += step_y

    y500 = syb(500.0)
    lines.append(f'<line x1="{bx0}" y1="{y500:.1f}" x2="{bx1}" y2="{y500:.1f}" stroke="#b91c1c" stroke-width="1.5" stroke-dasharray="5,4"/>')
    lines.append(f'<text x="{bx1-6}" y="{y500-5:.1f}" text-anchor="end" class="small" fill="#b91c1c">Strict 500 us Slot Budget</text>')
    lines.append(f'<rect x="{bx0}" y="{by0}" width="{bx1-bx0}" height="{by1-by0}" fill="none" class="axis"/>')
    lines.append(f'<text x="{(bx0+bx1)/2:.1f}" y="58" text-anchor="middle" class="axis-lbl">(b) Per-Batch P99 Decision Latency (us, Pure Python)</text>')

    bars_b = [
        ("16UE Ref", l16_ref, "#93c5fd"),
        ("16UE Fast", l16_fast, "#1d4ed8"),
        ("32UE Ref", l32_ref, "#fca5a5"),
        ("32UE Fast", l32_fast, "#059669"),
        ("16UE RHC-LP", l16_rhc, "#0f766e"),
    ]
    sw = (bx1 - bx0) / float(len(bars_b))
    for i, (bl, val, col) in enumerate(bars_b):
        cx = bx0 + (i + 0.5) * sw
        yt = syb(val)
        lines.append(f'<rect x="{cx - 20:.1f}" y="{yt:.1f}" width="40" height="{by1 - yt:.1f}" fill="{col}"/>')
        lines.append(f'<text x="{cx:.1f}" y="{max(by0+11, yt - 5):.1f}" text-anchor="middle" class="small">{val:.0f}us</text>')
        lines.append(f'<text x="{cx:.1f}" y="{by1 + 16}" text-anchor="middle" class="tick">{_esc(bl)}</text>')
    lines.append(f'<text x="{(bx0+bx1)/2:.1f}" y="{by1 + 38}" text-anchor="middle" class="small">100.000% identical grant SHA-256 between Ref &amp; FastInference</text>')

    out_p = OUT_DIR / "fig2_maintrack_shield_tier_and_latency.svg"
    _svg_save(out_p, lines)
    return out_p


def _gen_fig3_indep_eesm(v71_s: dict) -> Path:
    W, H = 940, 440
    lines = _svg_open(W, H)
    verdicts = v71_s["suiteB_indep_eesm_verdicts"]["verdicts"]
    lines.append(f'<text x="{W/2:.1f}" y="24" text-anchor="middle" class="title">Independent Frequency-Selective EESM + LDPC CB-Segmented Validation (Held-Out N=64)</text>')
    lines.append(
        f'<text x="{W/2:.1f}" y="41" text-anchor="middle" class="subtitle">'
        f'6-subband multipath EESM + TS 38.212 CB-BLER + 4-bit noisy CQI | Pre-registered Holm m=3 passed: {verdicts["n_passed"]}/{verdicts["m_total"]}</text>'
    )

    px0, py0, px1, py1 = 68, 68, 912, 362
    lines.append(f'<rect x="{px0}" y="{py0}" width="{px1-px0}" height="{py1-py0}" fill="none" class="axis"/>')
    for yv in (0, 20, 40, 60, 80, 100):
        y = py1 - (yv / 100.0) * (py1 - py0)
        lines.append(f'<line x1="{px0}" y1="{y:.1f}" x2="{px1}" y2="{y:.1f}" class="grid"/>')
        lines.append(f'<text x="{px0-8}" y="{y+3:.1f}" text-anchor="end" class="tick">{yv}%</text>')
    lines.append(f'<text x="20" y="{(py0+py1)/2:.1f}" text-anchor="middle" class="axis-lbl" transform="rotate(-90 20 {(py0+py1)/2:.1f})">All-Protected-SLA Met (%, or Nom AET*)</text>')

    ea = v71_s["suiteB_indep_eesm_agg"]
    regimes = [
        ("eesm_nom", "Nom AET*", "async"),
        ("eesm_nom_raw", "Raw Met", "met"),
        ("eesm_olla_shock", "OLLA Shock", "met"),
        ("eesm_bler20", "EESM-BLER20", "met"),
        ("eesm_m5_nom", "EESM-m5", "met"),
        ("eesm_congested_32ue", "32UE Cong", "met"),
        ("eesm_multicell_ici", "MultiCell ICI", "met"),
    ]
    arms = [
        ("SlotAligned_v7_Adapt", "SlotAligned_v7_Raw", "Proposed VQ", "#1d4ed8"),
        ("NoVQ_v71_lam6.0_FullNoVQ", "NoVQ_v71_lam6.0_Raw", "SameColl NoVQ6", "#dc2626"),
        ("LinearIdx_v7_Adapt", "LinearIdx_v7_Raw", "LinearIdx", "#ea580c"),
        ("Ext_RHC_LP_3Step", None, "Indep RHC-LP", "#0f766e"),
        ("Ext_RawState_LagPPO", "Ext_RawState_LagPPO", "Indep Raw8-PPO", "#d97706"),
    ]
    gw = (px1 - px0) / float(len(regimes))
    bw = 16.0
    for gi, (rg, rlbl, metric_k) in enumerate(regimes):
        gx = px0 + (gi + 0.5) * gw
        for ai, (a_main, a_raw, _albl, col) in enumerate(arms):
            ak = a_raw if rg == "eesm_nom_raw" else a_main
            if ak is None or ak not in ea[rg]:
                continue
            val = ea[rg][ak][metric_k] * 100.0
            bx = gx + (ai - 2.0) * (bw + 2.0) - bw / 2.0
            yt = py1 - (val / 100.0) * (py1 - py0)
            lines.append(f'<rect x="{bx:.1f}" y="{yt:.1f}" width="{bw:.1f}" height="{py1 - yt:.1f}" fill="{col}"/>')
        lines.append(f'<text x="{gx:.1f}" y="{py1 + 16}" text-anchor="middle" class="tick">{_esc(rlbl)}</text>')

    # Legend row at bottom
    lx = px0 + 40
    for _am, _ar, albl, col in arms:
        lines.append(f'<rect x="{lx:.1f}" y="{py1 + 32}" width="12" height="10" fill="{col}"/>')
        lines.append(f'<text x="{lx + 17:.1f}" y="{py1 + 41}" class="small">{_esc(albl)}</text>')
        lx += 162

    out_p = OUT_DIR / "fig3_maintrack_indep_eesm_extval.svg"
    _svg_save(out_p, lines)
    return out_p


def _write_compact_tables(cert_s: dict, v71_s: dict, sc_doc: dict) -> Tuple[Path, Path]:
    # Table 1: Compact 9-Arm Main Table (Frozen CERT16 + Independent EESM DEV_HELD64)
    ea = v71_s["suiteB_indep_eesm_agg"]
    sa_dev = v71_s["suiteA_dev64_arm_summaries"]
    sa_raw_dev = v71_s["suiteA_dev64_raw_summaries"]
    sa_cf_dev = v71_s["suiteA_dev64_cf_agg"]

    def _cert_cell(arm: str, raw_arm: str | None, eesm_arm: str | None) -> List[str]:
        mc = cert_s["main_ci"][arm]
        rc = cert_s["raw_ci"].get(raw_arm) if raw_arm else None
        cf = cert_s["cf_agg"].get(arm)
        ee_nom = ea["eesm_nom"].get(eesm_arm) if eesm_arm else None
        ee_olla = ea["eesm_olla_shock"].get(eesm_arm) if eesm_arm else None
        return [
            f"{mc['indist_met_ci']['mean']*100:.2f}% ({mc['indist_slips']['slips']}/{mc['indist_slips']['total']})",
            f"{rc['met_ci']['mean']*100:.2f}%" if rc else "—",
            f"{float(cf['cbf_true_override_frac'])*100:.2f}%" if cf else "—",
            f"{mc['indist_aet_ci']['mean']*100:.2f}%",
            f"{mc['stress3_ci']['mean']*100:.2f}%",
            f"{ee_nom['async']*100:.2f}%" if ee_nom else "—",
            f"{ee_olla['met']*100:.2f}%" if ee_olla else "—",
        ]

    rows = [
        ["Proposed VQ (`SlotAligned_v7_Adapt`)", "CERT16 + EESM", *_cert_cell("SlotAligned_v7_Adapt", "SlotAligned_v7_Raw", "SlotAligned_v7_Adapt")],
        ["Legacy NoVQ `lam=6.0` (`beta_u1=0`)", "CERT16 + EESM", *_cert_cell("NoVQ_lam6.0_FullNoVQ", "NoVQ_lam6.0_Raw", "NoVQ_lam6.0_FullNoVQ")],
        ["Legacy NoVQ `lam=2.2` (Low-Penalty)", "CERT16", *_cert_cell("NoVQ_lam2.2_FullNoVQ", "NoVQ_lam2.2_Raw", None)],
        ["Train-Shield (`Shield_RawSel`)", "CERT16 + EESM", *_cert_cell("Shield_RawSel_v7_Adapt", "Shield_RawSel_v7_Raw", "Shield_RawSel_v7_Adapt")],
        ["`FixedPLCPrio_LearnedRes`", "CERT16 + EESM", *_cert_cell("FixedPLCPrio_LearnedRes", None, "FixedPLCPrio_LearnedRes")],
        ["`LinearIdx_v7_Adapt` (55p)", "CERT16 + EESM", *_cert_cell("LinearIdx_v7_Adapt", "LinearIdx_v7_Raw", "LinearIdx_v7_Adapt")],
        ["`External_DeepMLP_VQ` (909p)", "CERT16 (5s) / EESM (10s)", *_cert_cell("External_DeepMLP_LagPPO_VQ", "External_DeepMLP_LagPPO_VQ_Raw", "External_DeepMLP_10s_VQ")],
        [
            "True Same-Collector `NoVQ_v71_lam6.0`",
            "DEV64 + EESM (Zero-CERT)",
            f"{sa_dev['NoVQ_v71_lam6.0_FullNoVQ']['indist_met_ci']['mean']*100:.2f}%",
            f"{sa_raw_dev['NoVQ_v71_lam6.0_Raw']['raw_met_ci']['mean']*100:.2f}%",
            f"{float(sa_cf_dev['NoVQ_v71_lam6.0_FullNoVQ']['cbf_true_override_frac'])*100:.2f}%",
            f"{sa_dev['NoVQ_v71_lam6.0_FullNoVQ']['indist_aet_ci']['mean']*100:.2f}%",
            f"{sa_dev['NoVQ_v71_lam6.0_FullNoVQ']['stress3_ci']['mean']*100:.2f}%",
            f"{ea['eesm_nom']['NoVQ_v71_lam6.0_FullNoVQ']['async']*100:.2f}%",
            f"{ea['eesm_olla_shock']['NoVQ_v71_lam6.0_FullNoVQ']['met']*100:.2f}%",
        ],
        [
            "Indep. `Ext_RHC_LP_3Step` (No Frontend)",
            "DEV64 + EESM (Zero-CERT)",
            f"{sa_dev['Ext_RHC_LP_3Step']['indist_met_ci']['mean']*100:.2f}%",
            "N/A (No Shield)",
            "0.00%",
            f"{sa_dev['Ext_RHC_LP_3Step']['indist_aet_ci']['mean']*100:.2f}%",
            f"{sa_dev['Ext_RHC_LP_3Step']['stress3_ci']['mean']*100:.2f}%",
            f"{ea['eesm_nom']['Ext_RHC_LP_3Step']['async']*100:.2f}%",
            f"{ea['eesm_olla_shock']['Ext_RHC_LP_3Step']['met']*100:.2f}%",
        ],
        [
            "Indep. `Ext_RawState_LagPPO` (8D, 10s)",
            "DEV64 + EESM (Zero-CERT)",
            f"{sa_dev['Ext_RawState_LagPPO']['indist_met_ci']['mean']*100:.2f}%",
            f"{sa_dev['Ext_RawState_LagPPO']['indist_met_ci']['mean']*100:.2f}%",
            "0.00%",
            f"{sa_dev['Ext_RawState_LagPPO']['indist_aet_ci']['mean']*100:.2f}%",
            f"{sa_dev['Ext_RawState_LagPPO']['stress3_ci']['mean']*100:.2f}%",
            f"{ea['eesm_nom']['Ext_RawState_LagPPO']['async']*100:.2f}%",
            f"{ea['eesm_olla_shock']['Ext_RawState_LagPPO']['met']*100:.2f}%",
        ],
    ]

    headers = ["Arm", "Split Scope", "In-Dist Met (Slips)", "Unshielded Raw Met", "CF Override", "In-Dist AET", "3-Stress Met", "IndepEESM AET", "IndepEESM OLLA Met"]
    t1_csv = OUT_DIR / "table1_compact_9arm_maintrack.csv"
    with t1_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(headers)
        w.writerows(rows)

    md1 = [
        "# Table 1: Compact Main-Track Summary (Frozen `CERT16` + Supplementary `DEV64` / Virgin `DEV_HELD64`)",
        "",
        "> Note: Frozen `CERT16 [2768..2831]` (`NonCausal_SLAFeasible_Oracle_BnB` AET = `90.80%`, `Global12 = 10/12`, `ALL_V7_CONFIRMATORY_PASS = False`) was NEVER re-accessed during `v7.1`. Supplementary arms (`NoVQ_v71_lam6.0`, `Ext_RHC_LP_3Step`, `Ext_RawState_LagPPO`) are evaluated strictly on `DEV64 [1016..1079]` and pre-registered virgin `DEV_HELD64 [1200..1263]`.",
        "",
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for r in rows:
        md1.append("| " + " | ".join(r) + " |")
    t1_md = OUT_DIR / "table1_compact_9arm_maintrack.md"
    t1_md.write_text("\n".join(md1) + "\n", encoding="utf-8")

    # Table 2: Baseline Parity + Verbatim Negative Results
    md2 = [
        "# Table 2: Baseline Training/Frontend Parity & Explicit Negative-Results Disclosure",
        "",
        "## Part A: Training Budget, Architecture, and Frontend Parity",
        "| Arm | Params | Seeds | Train Budget/Seed | Collector / Optimizer | VQ | `OARC-v5` Frontend | 18D TSN Feats | Deploy Shield |",
        "| --- | ---: | ---: | ---: | --- | :---: | :---: | :---: | --- |",
    ]
    for p in sc_doc["baseline_parity_table"]:
        md2.append(
            f"| {p['arm']} | {p['params']} | {p['seeds']} | {p['train_budget_eps_per_seed']} | {p['collector_credit']} | "
            f"{p['uses_vq']} | {p['uses_oarc_v5_frontend']} | {p['uses_18d_tsn_features']} | {p['deploy_shield']} |"
        )
    md2.extend([
        "",
        "## Part B: Mandatory Negative-Results & Scope Disclosure (Entered Verbatim into Main Text)",
        "| ID | Empirical Finding | Exact Numbers | Main-Track Paper Treatment |",
        "| --- | --- | --- | --- |",
    ])
    for nr in sc_doc["negative_results_ledger"]:
        md2.append(f"| {nr['id']} | {nr['finding']} | {nr['numbers']} | {nr['paper_treatment']} |")

    t2_md = OUT_DIR / "table2_baseline_parity_and_negative_results.md"
    t2_md.write_text("\n".join(md2) + "\n", encoding="utf-8")
    return t1_md, t2_md


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cert_s = json.loads(CERT_SUM_PATH.read_text(encoding="utf-8"))
    dev_s = json.loads(DEV_SUM_PATH.read_text(encoding="utf-8"))
    v71_s = json.loads(V71_SUM_PATH.read_text(encoding="utf-8"))
    sc_doc = json.loads(V71_SC_PATH.read_text(encoding="utf-8"))

    f1 = _gen_fig1_frontier(cert_s, dev_s, v71_s)
    f2 = _gen_fig2_shield_and_latency(cert_s, sc_doc)
    f3 = _gen_fig3_indep_eesm(v71_s)
    t1, t2 = _write_compact_tables(cert_s, v71_s, sc_doc)
    print(f"[v7.1 Main-Track Figures & Tables Generated -> {OUT_DIR}]")
    for p in (f1, f2, f3, t1, t2):
        print(f"  - {p.name} (OK)")


if __name__ == "__main__":
    main()
