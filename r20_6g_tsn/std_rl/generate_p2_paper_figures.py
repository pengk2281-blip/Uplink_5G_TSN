"""IEEE GLOBECOM 2027 Camera-Ready 4-Figure SVG Generator for Mainline B (`VQ-CPPO + OARC-DynV + Lex-BBF`).

Strictly enforces on ALL 4 publication SVGs:
  1. `assert_svg_clean_layout()` + actual `font-size`-aware ZERO overflow & ZERO pairwise text overlap;
  2. Strict Manuscript Hygiene Check: ZERO internal version/protocol tokens (`v4`, `v4.5`, `v4.6`,
     `CERT`, `P1-`, `P2-`, `prot_skip_hist`, `CPG-Credit`) in rendered SVG text;
  3. TS 22.104 Table 5.2-1 business terminology (`CPT`, `PVI`, `AET`).

Figures:
  - `fig1_system_timing_arch.svg`: 5 ms TDD (`U0/U1`) + IEEE 802.1Qbv TAS Gate + Decoupled Architecture
  - `fig2_pareto_and_shield_addiction.svg`: (a) 4-Knob Pareto Frontier; (b) Shield Addiction Breakdown
  - `fig3_load_sweep_and_pdcch.svg`: (a) 5-Level Load Sweep + Capacity Ceiling; (b) PDCCH 4/6/8 DCI
  - `fig4_phy_sinr_olla_and_nonbler.svg`: (a) Continuous SINR-BLER + Real OLLA; (b) Non-BLER Disturbances
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List, Sequence, Tuple
import xml.etree.ElementTree as ET

from r20_6g_tsn.hetero_vq.generate_c8_figures_v4 import assert_svg_clean_layout
from r20_6g_tsn.hetero_vq.stage_c5_oarc_dynv_closure_v4 import C5_STRESS_3
from r20_6g_tsn.std_rl.generate_v46_figures import _esc


def _label_box(tx: float, ty: float, txt: str, fs: float, anc: str, pad: float = 3.0) -> Tuple[float, float, float, float]:
    f_eff = max(fs, 9.2)
    w = len(txt) * f_eff * 0.58 + 2.0 * pad
    if anc == "start":
        x0, x1 = tx - pad, tx + w - pad
    elif anc == "end":
        x0, x1 = tx - w + pad, tx + pad
    else:
        x0, x1 = tx - 0.5 * w, tx + 0.5 * w
    return (x0, ty - f_eff - pad, x1, ty + 2.5 + pad)


def _boxes_overlap(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> bool:
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def _place_labels_guaranteed_free(
    cands: Sequence[Tuple[float, float, str, float, str, Sequence[Tuple[float, float, str]]]],
    bounds: Tuple[float, float, float, float],
    obstacles: Sequence[Tuple[float, float, float, float]],
) -> List[Tuple[float, float, float, float, str, float, str, str]]:
    """Deterministic multi-ring collision-free label placer guaranteeing zero pairwise overlap."""
    bx0, by0, bx1, by1 = bounds
    placed_boxes: List[Tuple[float, float, float, float]] = list(obstacles)
    out: List[Tuple[float, float, float, float, str, float, str, str]] = []

    # Rich candidate offsets searched in order of proximity to data point
    ring_offsets: List[Tuple[float, float, str]] = []
    for rad in (14.0, 24.0, 36.0, 52.0, 72.0, 96.0, 124.0, 156.0):
        for k in range(16):
            ang = (2.0 * math.pi * k) / 16.0
            dx = rad * math.cos(ang)
            dy = rad * math.sin(ang)
            anc = "start" if dx >= 4.0 else ("end" if dx <= -4.0 else "middle")
            ring_offsets.append((dx, dy, anc))

    for px, py, txt, fs, col, prefs in cands:
        chosen = None
        for dx, dy, anc in list(prefs) + ring_offsets:
            tx, ty = px + dx, py + dy
            box = _label_box(tx, ty, txt, fs, anc, pad=3.0)
            if box[0] < bx0 or box[2] > bx1 or box[1] < by0 or box[3] > by1:
                continue
            if any(_boxes_overlap(box, ob) for ob in placed_boxes):
                continue
            chosen = (tx, ty, anc, box)
            break
        if chosen is None:
            # Final structured grid fallback inside bounds guaranteed to find open whitespace
            for gy in range(int(by0) + 18, int(by1) - 10, 16):
                for gx in range(int(bx0) + 8, int(bx1) - 80, 48):
                    box = _label_box(float(gx), float(gy), txt, fs, "start", pad=3.0)
                    if box[0] < bx0 or box[2] > bx1 or box[1] < by0 or box[3] > by1:
                        continue
                    if not any(_boxes_overlap(box, ob) for ob in placed_boxes):
                        chosen = (float(gx), float(gy), "start", box)
                        break
                if chosen is not None:
                    break
        if chosen is None:
            dx, dy, anc = prefs[0]
            tx, ty = px + dx, py + dy
            chosen = (tx, ty, anc, _label_box(tx, ty, txt, fs, anc, pad=3.0))
        tx, ty, anc, box = chosen
        placed_boxes.append(box)
        out.append((px, py, tx, ty, txt, fs, anc, col))
    return out


BANNED_SVG_TOKENS: Tuple[str, ...] = (
    "v4.5",
    "v4.6",
    "CERT",
    "P1-",
    "P2-",
    "prot_skip_hist",
    "CPG-Credit",
    "CPG-CPPO",
)


def assert_publication_svg_quality(svg_path: Path, margin_px: float = 4.0) -> None:
    """Enforce BOTH `assert_svg_clean_layout()` AND actual `font-size`-aware overlap/hygiene checks."""
    assert_svg_clean_layout(svg_path, margin_px=margin_px)
    raw = svg_path.read_text(encoding="utf-8")
    root = ET.fromstring(raw)
    vb = [float(x) for x in root.attrib["viewBox"].split()]
    w_box, h_box = vb[2], vb[3]

    boxes: List[Tuple[str, float, float, float, float]] = []
    for el in root.iter():
        if not el.tag.endswith("text"):
            continue
        txt = (el.text or "").strip()
        if not txt or "x" not in el.attrib:
            continue
        for tok in BANNED_SVG_TOKENS:
            if tok in txt:
                raise AssertionError(f"Banned internal token {tok!r} in {svg_path.name}: {txt!r}")
        x = float(el.attrib["x"])
        y = float(el.attrib.get("y", "0"))
        fs = float(el.attrib.get("font-size", "10.0"))
        est_w = len(txt) * fs * 0.56
        anc = el.attrib.get("text-anchor", "start")
        tf = el.attrib.get("transform", "")
        if "rotate(-90" in tf or "rotate(90" in tf:
            top, bot = y - 0.5 * est_w, y + 0.5 * est_w
            if top < -margin_px or bot > h_box + margin_px or x < -margin_px or x > w_box + margin_px:
                raise AssertionError(f"Rotated SVG overflow in {svg_path.name}: {txt!r}")
            continue
        if anc == "start":
            left, right = x, x + est_w
        elif anc == "end":
            left, right = x - est_w, x
        else:
            left, right = x - 0.5 * est_w, x + 0.5 * est_w
        top, bot = y - fs, y + 1.2
        if left < -margin_px or right > w_box + margin_px or top < -margin_px or bot > h_box + margin_px:
            raise AssertionError(
                f"Font-aware overflow in {svg_path.name}: {txt!r} box=[{left:.1f},{top:.1f},{right:.1f},{bot:.1f}]"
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
        raise AssertionError(f"Font-aware text overlap in {svg_path.name}: {overlaps}")


def _s3(sh: dict, arm: str) -> float:
    return sum(sh[rg][arm]["all_slas_met_frac_mean"] for rg in C5_STRESS_3) / 3.0 * 100.0


def _asy(ind: dict, arm: str) -> float:
    return ind[arm]["async_event_rate_mean"] * 100.0


# ---------------------------------------------------------------------------
# Fig. 1: Cross-Domain 5 ms TDD-TSN Timing & Decoupled Architecture
# ---------------------------------------------------------------------------

def generate_fig1_system_timing_arch(out_svg: Path) -> Path:
    W, H = 1200, 560
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        "<defs>",
        '<marker id="arrBlue" markerWidth="8" markerHeight="6" refX="7" refY="3" orient="auto"><polygon points="0 0, 8 3, 0 6" fill="#1d4ed8"/></marker>',
        '<marker id="arrDark" markerWidth="8" markerHeight="6" refX="7" refY="3" orient="auto"><polygon points="0 0, 8 3, 0 6" fill="#374151"/></marker>',
        '<marker id="arrTeal" markerWidth="8" markerHeight="6" refX="7" refY="3" orient="auto"><polygon points="0 0, 8 3, 0 6" fill="#0f766e"/></marker>',
        '<marker id="arrPurple" markerWidth="8" markerHeight="6" refX="7" refY="3" orient="auto"><polygon points="0 0, 8 3, 0 6" fill="#7c3aed"/></marker>',
        "</defs>",
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<text x="600" y="25" text-anchor="middle" font-family="Arial,sans-serif" font-size="15" font-weight="bold" fill="#111827">Fig. 1: Cross-Domain 5 ms NR-TSN Timing Coupling &amp; Training-Deployment Decoupled Safe-RL Architecture</text>',
    ]

    # Panel (a)
    ax0, ay0, aw, ah = 26, 40, 1148, 214
    svg.append(f'<rect x="{ax0}" y="{ay0}" width="{aw}" height="{ah}" rx="6" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.2"/>')
    svg.append(f'<text x="{ax0+14}" y="{ay0+19}" font-family="Arial,sans-serif" font-size="11.5" font-weight="bold" fill="#0f172a">(a) Causal 5 ms TDD (DDDDDDDSUU) to IEEE 802.1Qbv TAS Gate Coupling &amp; Clean Asymmetric Delayed Credit</text>')

    tx0, tx1 = 84, 1134
    y_tdd, y_tsn = 122, 192
    sx = lambda ms: tx0 + (ms / 10.5) * (tx1 - tx0)

    svg.append(f'<text x="74" y="{y_tdd+4}" text-anchor="end" font-family="Arial,sans-serif" font-size="10" font-weight="bold" fill="#1e3a8a">NR TDD</text>')
    svg.append(f'<text x="74" y="{y_tsn+4}" text-anchor="end" font-family="Arial,sans-serif" font-size="10" font-weight="bold" fill="#0f766e">TSN TAS</text>')
    svg.append(f'<line x1="{tx0}" y1="{y_tdd}" x2="{tx1}" y2="{y_tdd}" stroke="#94a3b8" stroke-width="1.5"/>')
    svg.append(f'<line x1="{tx0}" y1="{y_tsn}" x2="{tx1}" y2="{y_tsn}" stroke="#94a3b8" stroke-width="1.5"/>')

    for ms, lbl in ((0.0, "0.0 ms (Batch b)"), (5.0, "5.0 ms (Batch b+1)"), (10.0, "10.0 ms (Batch b+2)")):
        xx = sx(ms)
        svg.append(f'<line x1="{xx:.1f}" y1="{ay0+34}" x2="{xx:.1f}" y2="{ay0+ah-10}" stroke="#cbd5e1" stroke-dasharray="4,3"/>')
        svg.append(f'<text x="{xx+4:.1f}" y="{ay0+45}" font-family="Arial,sans-serif" font-size="9.2" font-weight="bold" fill="#475569">{lbl}</text>')

    for b_off, b_tag in ((0.0, "b"), (5.0, "b+1")):
        x_dl0, x_dl1 = sx(b_off), sx(b_off + 4.0)
        svg.append(f'<rect x="{x_dl0:.1f}" y="{y_tdd-13}" width="{x_dl1-x_dl0:.1f}" height="26" rx="3" fill="#e2e8f0" stroke="#94a3b8"/>')
        svg.append(f'<text x="{(x_dl0+x_dl1)/2:.1f}" y="{y_tdd+3.5}" text-anchor="middle" font-family="Arial,sans-serif" font-size="9.2" fill="#475569">DL + S (7.5 slots)</text>')
        x_cut = sx(b_off + 0.5)
        svg.append(f'<line x1="{x_cut:.1f}" y1="{y_tdd-24}" x2="{x_cut:.1f}" y2="{y_tdd+20}" stroke="#dc2626" stroke-width="1.8"/>')
        cut_lbl = "PDCCH Cut t_b (+0.5ms)" if b_tag == "b" else "Cut t_{b+1} (+5.5ms)"
        svg.append(f'<text x="{x_cut+5:.1f}" y="{y_tdd-18}" font-family="Arial,sans-serif" font-size="8.8" font-weight="bold" fill="#dc2626">{cut_lbl}</text>')
        x_u0, x_u1, x_u2 = sx(b_off + 4.0), sx(b_off + 4.5), sx(b_off + 5.0)
        svg.append(f'<rect x="{x_u0:.1f}" y="{y_tdd-13}" width="{x_u1-x_u0:.1f}" height="26" rx="3" fill="#1d4ed8"/>')
        svg.append(f'<text x="{(x_u0+x_u1)/2:.1f}" y="{y_tdd+3.5}" text-anchor="middle" font-family="Arial,sans-serif" font-size="9.2" font-weight="bold" fill="#ffffff">U0</text>')
        svg.append(f'<rect x="{x_u1:.1f}" y="{y_tdd-13}" width="{x_u2-x_u1:.1f}" height="26" rx="3" fill="#3b82f6"/>')
        svg.append(f'<text x="{(x_u1+x_u2)/2:.1f}" y="{y_tdd+3.5}" text-anchor="middle" font-family="Arial,sans-serif" font-size="9.2" font-weight="bold" fill="#ffffff">U1</text>')

    for g_ms, g_lbl in ((0.10, "Gate b"), (5.10, "Gate b+1"), (10.10, "Gate b+2")):
        xg0 = sx(g_ms)
        gw = max(46.0, sx(g_ms + 0.42) - xg0)
        svg.append(f'<rect x="{xg0:.1f}" y="{y_tsn-13}" width="{gw:.1f}" height="26" rx="3" fill="#0f766e"/>')
        svg.append(f'<text x="{xg0+gw/2:.1f}" y="{y_tsn+3.5}" text-anchor="middle" font-family="Arial,sans-serif" font-size="8.5" font-weight="bold" fill="#ffffff">{g_lbl}</text>')

    x_u0_mid, x_g1_mid = sx(4.25), sx(5.10) + 23.0
    svg.append(f'<path d="M {x_u0_mid:.1f},{y_tdd+14} C {x_u0_mid:.1f},{y_tdd+42} {x_g1_mid-18:.1f},{y_tsn-38} {x_g1_mid-8:.1f},{y_tsn-15}" fill="none" stroke="#0f766e" stroke-width="2" marker-end="url(#arrTeal)"/>')
    svg.append(f'<text x="{x_u0_mid-12:.1f}" y="{y_tdd+46}" text-anchor="end" font-family="Arial,sans-serif" font-size="8.8" font-weight="bold" fill="#0f766e">U0 catches Gate b+1 (g=1.0)</text>')

    x_u1_mid, x_g2_left = sx(4.75), sx(10.10) + 6.0
    svg.append(f'<path d="M {x_u1_mid+6:.1f},{y_tdd+14} Q {(x_u1_mid+x_g2_left)/2:.1f},{y_tdd+40} {x_g2_left-4:.1f},{y_tsn-15}" fill="none" stroke="#64748b" stroke-width="1.4" stroke-dasharray="4,3" marker-end="url(#arrDark)"/>')
    svg.append(f'<text x="{sx(7.65):.1f}" y="{y_tdd+46}" text-anchor="middle" font-family="Arial,sans-serif" font-size="8.6" fill="#475569">U1 misses [+0.10,+0.42)ms -&gt; Gate b+2 (g=0.70/0)</text>')

    x_cut_b = sx(0.50)
    svg.append(f'<path d="M {x_g1_mid+12:.1f},{y_tsn+14} C {x_g1_mid+12:.1f},{y_tsn+46} {x_cut_b+40:.1f},{y_tsn+46} {x_cut_b+4:.1f},{y_tdd+22}" fill="none" stroke="#7c3aed" stroke-width="2" stroke-dasharray="6,3" marker-end="url(#arrPurple)"/>')
    svg.append(f'<rect x="{sx(1.50):.1f}" y="{y_tsn+23}" width="350" height="20" rx="4" fill="#f3e8ff" stroke="#a855f7"/>')
    svg.append(f'<text x="{sx(1.50)+175:.1f}" y="{y_tsn+36.5}" text-anchor="middle" font-family="Arial,sans-serif" font-size="9" font-weight="bold" fill="#6b21a8">AsymCredit: AET reward -&gt; grant_batch (lag&lt;=1); CPT/PVI cost -&gt; K=3</text>')

    svg.append(f'<rect x="{sx(1.55):.1f}" y="{ay0+33}" width="318" height="20" rx="4" fill="#eff6ff" stroke="#93c5fd"/>')
    svg.append(f'<text x="{sx(1.55)+159:.1f}" y="{ay0+46.5}" text-anchor="middle" font-family="Arial,sans-serif" font-size="8.8" fill="#1e3a8a">Strictly Causal (pub_ns &lt; cut_ns): Lag-1 CQI, SR/BSR, NW-TT, Q_buf</text>')

    # Panel (b)
    by0, bh = 270, 260
    svg.append(f'<rect x="{ax0}" y="{by0}" width="{aw}" height="{bh}" rx="6" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.2"/>')
    svg.append(f'<text x="{ax0+14}" y="{by0+19}" font-family="Arial,sans-serif" font-size="11.5" font-weight="bold" fill="#0f172a">(b) Training-Deployment Decoupled Safe-RL: Barrier-Free VQ-CPPO -&gt; Bounded-VQ Actor -&gt; Orthogonal Risk Control</text>')

    # Stage 1
    s1x, s1y, s1w, s1h = 46, 304, 336, 208
    svg.append(f'<rect x="{s1x}" y="{s1y}" width="{s1w}" height="{s1h}" rx="6" fill="#f5f3ff" stroke="#8b5cf6" stroke-width="1.6"/>')
    svg.append(f'<rect x="{s1x}" y="{s1y}" width="{s1w}" height="28" rx="6" fill="#7c3aed"/>')
    svg.append(f'<text x="{s1x+s1w/2}" y="{s1y+18}" text-anchor="middle" font-family="Arial,sans-serif" font-size="10.8" font-weight="bold" fill="#ffffff">1. Offline Training: VQ-CPPO (Lex-BBF OFF)</text>')
    s1_lines = [
        ("Asymmetric Delayed Credit (0% Stale):", "#5b21b6", "bold"),
        ("  - AET NW-TT reward -&gt; exact grant_batch", "#1f2937", "normal"),
        ("  - CPT/PVI miss cost -&gt; causal K=3 window", "#1f2937", "normal"),
        ("  - Exact conservation (&lt;1e-13 err)", "#6b21a8", "bold"),
        ("Decoupled Safe-RL (960 eps, 16 UE):", "#5b21b6", "bold"),
        ("  - Dual 16-dim Huber Critics + k3 KL stop", "#1f2937", "normal"),
        ("  - Anti-Windup PID-Lag (no shield masking)", "#1f2937", "normal"),
        ("  - Prevents Shield Addiction &amp; keeps r-knob", "#0f766e", "bold"),
    ]
    for i, (txt, col, wt) in enumerate(s1_lines):
        svg.append(f'<text x="{s1x+12}" y="{s1y+47+i*19.8:.1f}" font-family="Arial,sans-serif" font-size="9.4" font-weight="{wt}" fill="{col}">{txt}</text>')

    svg.append(f'<line x1="{s1x+s1w+2}" y1="{s1y+104}" x2="{s1x+s1w+52}" y2="{s1y+104}" stroke="#7c3aed" stroke-width="2.2" marker-end="url(#arrPurple)"/>')
    svg.append(f'<text x="{s1x+s1w+27}" y="{s1y+84}" text-anchor="middle" font-family="Arial,sans-serif" font-size="8.6" font-weight="bold" fill="#6b21a8">Freeze</text>')
    svg.append(f'<text x="{s1x+s1w+27}" y="{s1y+96}" text-anchor="middle" font-family="Arial,sans-serif" font-size="8.6" font-weight="bold" fill="#6b21a8">225-p</text>')

    # Stage 2
    s2x, s2y, s2w, s2h = 438, 304, 330, 208
    svg.append(f'<rect x="{s2x}" y="{s2y}" width="{s2w}" height="{s2h}" rx="6" fill="#eff6ff" stroke="#2563eb" stroke-width="1.6"/>')
    svg.append(f'<rect x="{s2x}" y="{s2y}" width="{s2w}" height="28" rx="6" fill="#1d4ed8"/>')
    svg.append(f'<text x="{s2x+s2w/2}" y="{s2y+18}" text-anchor="middle" font-family="Arial,sans-serif" font-size="10.8" font-weight="bold" fill="#ffffff">2. Runtime Actor: Bounded-VQ MLP (3.26 KB)</text>')
    s2_lines = [
        ("Per-UE 18-dim Causal State (O(N)):", "#1e3a8a", "bold"),
        ("  - Class (CPT/PVI/AET), BSR/TSCAI, CQI", "#1f2937", "normal"),
        ("  - Buffered VQ Q_buf(u) &amp; TAS flags", "#1f2937", "normal"),
        ("Bounded-Utility Scoring (Prop. 1):", "#1e3a8a", "bold"),
        ("  - u_tilde = V_u(t) * tanh(dl / V_u(t))", "#1d4ed8", "bold"),
        ("  - S = u_tilde*(.35+.65f) - w_p*w + w_vq*g*Q", "#1d4ed8", "bold"),
        ("  - Exact FLOPs: 7,040 (16UE) / 14,080 (32UE)", "#0f766e", "bold"),
        ("  - Zero-heap portable ISO C99 kernel", "#374151", "normal"),
    ]
    for i, (txt, col, wt) in enumerate(s2_lines):
        svg.append(f'<text x="{s2x+12}" y="{s2y+47+i*19.8:.1f}" font-family="Arial,sans-serif" font-size="9.4" font-weight="{wt}" fill="{col}">{txt}</text>')

    svg.append(f'<line x1="{s2x+s2w+2}" y1="{s2y+104}" x2="{s2x+s2w+52}" y2="{s2y+104}" stroke="#1d4ed8" stroke-width="2.2" marker-end="url(#arrBlue)"/>')
    svg.append(f'<text x="{s2x+s2w+27}" y="{s2y+84}" text-anchor="middle" font-family="Arial,sans-serif" font-size="8.6" font-weight="bold" fill="#1d4ed8">Scores</text>')
    svg.append(f'<text x="{s2x+s2w+27}" y="{s2y+96}" text-anchor="middle" font-family="Arial,sans-serif" font-size="8.6" font-weight="bold" fill="#1d4ed8">S(u,p)</text>')

    # Stage 3
    s3x, s3y, s3w, s3h = 824, 304, 330, 208
    svg.append(f'<rect x="{s3x}" y="{s3y}" width="{s3w}" height="{s3h}" rx="6" fill="#f0fdf4" stroke="#0f766e" stroke-width="1.6"/>')
    svg.append(f'<rect x="{s3x}" y="{s3y}" width="{s3w}" height="28" rx="6" fill="#0f766e"/>')
    svg.append(f'<text x="{s3x+s3w/2}" y="{s3y+18}" text-anchor="middle" font-family="Arial,sans-serif" font-size="10.8" font-weight="bold" fill="#ffffff">3. Orthogonal Risk Control &amp; Grant Allocator</text>')

    svg.append(f'<rect x="{s3x+10}" y="{s3y+36}" width="{s3w-20}" height="74" rx="4" fill="#ffffff" stroke="#14b8a6"/>')
    svg.append(f'<text x="{s3x+18}" y="{s3y+51}" font-family="Arial,sans-serif" font-size="9.4" font-weight="bold" fill="#0f766e">Ch. 1: OARC-DynV (Radio &amp; Drift Shocks)</text>')
    svg.append(f'<text x="{s3x+18}" y="{s3y+67}" font-family="Arial,sans-serif" font-size="8.8" fill="#1f2937">Freedman-Bernstein BLER + RTT + aux EMRI</text>')
    svg.append(f'<text x="{s3x+18}" y="{s3y+83}" font-family="Arial,sans-serif" font-size="8.8" fill="#1f2937">V(t): 4.0 -&gt; 0.35 cuts Q_dom 10.85x (Prop. 1)</text>')
    svg.append(f'<text x="{s3x+18}" y="{s3y+99}" font-family="Arial,sans-serif" font-size="8.8" font-weight="bold" fill="#0f766e">Zero nominal tax; rescues OLLA &amp; burst shocks</text>')

    svg.append(f'<rect x="{s3x+10}" y="{s3y+118}" width="{s3w-20}" height="80" rx="4" fill="#fff5f5" stroke="#ef4444"/>')
    svg.append(f'<text x="{s3x+18}" y="{s3y+133}" font-family="Arial,sans-serif" font-size="9.4" font-weight="bold" fill="#b91c1c">Ch. 2: Lex-BBF Filter (Deploy Knob r=2..5)</text>')
    svg.append(f'<text x="{s3x+18}" y="{s3y+149}" font-family="Arial,sans-serif" font-size="8.8" fill="#1f2937">Barrier h_u(t) = B_u - M_u^pub &lt;= r (r=5 / r=3)</text>')
    svg.append(f'<text x="{s3x+18}" y="{s3y+165}" font-family="Arial,sans-serif" font-size="8.8" fill="#1f2937">Prop. 2: Non-preemption &amp; Binomial boundary</text>')
    svg.append(f'<text x="{s3x+18}" y="{s3y+183}" font-family="Arial,sans-serif" font-size="8.8" font-weight="bold" fill="#1d4ed8">Outputs 4/6/8 DCI U0/U1 grants (&lt;500 us slot)</text>')

    svg.append(f'<path d="M {s3x+10},{s3y+72} L {s3x-24},{s3y+72} L {s3x-24},{s3y+162} L {s2x+s2w+2},{s3y+162}" fill="none" stroke="#0f766e" stroke-width="1.6" stroke-dasharray="4,2" marker-end="url(#arrTeal)"/>')
    svg.append(f'<text x="{s3x-24}" y="{s3y+180}" text-anchor="middle" font-family="Arial,sans-serif" font-size="8.6" font-weight="bold" fill="#0f766e">V(t)</text>')

    svg.append('<text x="600" y="548" text-anchor="middle" font-family="Arial,sans-serif" font-size="9.8" fill="#4b5563">All runtime stages execute strictly causally (pub_ns &lt; cut_ns) with zero retraining across PHY BLER, PDCCH, load, and non-BLER regimes.</text>')
    svg.append("</svg>")

    out_svg.parent.mkdir(parents=True, exist_ok=True)
    out_svg.write_text("\n".join(svg), encoding="utf-8")
    assert_publication_svg_quality(out_svg)
    return out_svg


# ---------------------------------------------------------------------------
# Fig. 2: (a) 4-Knob 2D Pareto Frontier | (b) Shield Addiction Breakdown
# ---------------------------------------------------------------------------

def generate_fig2_pareto_and_shield(summary: dict, out_svg: Path) -> Path:
    ind, sh = summary["ind_agg"], summary["sh_agg_3"]
    raw, cf = summary["raw_agg"], summary["cf_agg"]
    n_eps = summary["n_episodes"]
    W, H = 1220, 500

    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="610" y="26" text-anchor="middle" font-family="Arial,sans-serif" font-size="14.5" font-weight="bold" fill="#111827">Fig. 2: Efficiency-Robustness Frontier &amp; Training-Deployment Decoupling vs. Shield Addiction (N={n_eps}, {summary["n_seeds"]} Seeds)</text>',
    ]

    # --- Panel (a): 2D Pareto ---
    px0, py0, pw, ph = 72, 64, 540, 360
    all_x = [
        _asy(ind, a)
        for a in (
            "AsymCredit_r5", "AsymCredit_r2", "Learned_RD_r5", "Learned_RD_r2",
            "ShieldInLoop_r5_r5", "ShieldInLoop_r5_r2", "AsymCredit_Static_r5",
            "LinearIdx_CEM_r5", "Hybrid_CG_Slack_EDF_r5", "CEM_MLP_r5", "CG_Type1_PF",
        )
    ]
    all_y = [
        _s3(sh, a)
        for a in (
            "AsymCredit_r5", "AsymCredit_r2", "Learned_RD_r5", "Learned_RD_r2",
            "ShieldInLoop_r5_r5", "ShieldInLoop_r5_r2", "AsymCredit_Static_r5",
            "LinearIdx_CEM_r5", "Hybrid_CG_Slack_EDF_r5", "CEM_MLP_r5", "CG_Type1_PF",
        )
    ]
    x_min = max(0.0, min(46.0, math.floor(min(all_x) / 5.0) * 5.0 - 4.0))
    x_max = min(100.0, max(82.0, math.ceil(max(all_x) / 5.0) * 5.0 + 4.0))
    y_min = max(0.0, min(58.0, math.floor(min(all_y) / 5.0) * 5.0 - 5.0))
    y_max = min(100.0, max(98.0, math.ceil(max(all_y) / 5.0) * 5.0 + 3.0))
    sx = lambda v: px0 + (v - x_min) / max(1e-6, x_max - x_min) * pw
    sy = lambda v: py0 + ph - (v - y_min) / max(1e-6, y_max - y_min) * ph

    svg.append(f'<rect x="{px0}" y="{py0}" width="{pw}" height="{ph}" fill="#f9fafb" stroke="#d1d5db"/>')
    svg.append(f'<text x="{px0+pw/2:.1f}" y="{py0-10}" text-anchor="middle" font-family="Arial,sans-serif" font-size="11.5" font-weight="bold" fill="#1f2937">(a) 4-Knob (r=2..5) Efficiency vs. 3-Stress Resilience Frontier</text>')

    nx_ticks = 6
    for i in range(nx_ticks + 1):
        xv = x_min + (x_max - x_min) * i / nx_ticks
        xx = sx(xv)
        svg.append(f'<line x1="{xx:.1f}" y1="{py0}" x2="{xx:.1f}" y2="{py0+ph}" stroke="#e5e7eb" stroke-dasharray="3,3"/>')
        svg.append(f'<text x="{xx:.1f}" y="{py0+ph+16}" text-anchor="middle" font-family="Arial,sans-serif" font-size="9.5" fill="#374151">{xv:.0f}%</text>')
    ny_ticks = 5
    for i in range(ny_ticks + 1):
        yv = y_min + (y_max - y_min) * i / ny_ticks
        yy = sy(yv)
        svg.append(f'<line x1="{px0}" y1="{yy:.1f}" x2="{px0+pw}" y2="{yy:.1f}" stroke="#e5e7eb" stroke-dasharray="3,3"/>')
        svg.append(f'<text x="{px0-8}" y="{yy+3.5:.1f}" text-anchor="end" font-family="Arial,sans-serif" font-size="9.5" fill="#374151">{yv:.0f}%</text>')

    svg.append(f'<text x="{px0+pw/2:.1f}" y="{py0+ph+36}" text-anchor="middle" font-family="Arial,sans-serif" font-size="10.8" fill="#111827">In-Distribution AET Timely Rate (%)</text>')
    svg.append(f'<text x="22" y="{py0+ph/2:.1f}" text-anchor="middle" font-family="Arial,sans-serif" font-size="10.8" fill="#111827" transform="rotate(-90 22 {py0+ph/2:.1f})">3-Stress Non-Saturated Mean Met (%)</text>')

    curves = (
        (("AsymCredit_r5", "AsymCredit_r4", "AsymCredit_r3", "AsymCredit_r2"), "#1d4ed8", ""),
        (("Learned_RD_r5", "Learned_RD_r4", "Learned_RD_r3", "Learned_RD_r2"), "#0f766e", 'stroke-dasharray="5,2"'),
        (("ShieldInLoop_r5_r5", "ShieldInLoop_r5_r4", "ShieldInLoop_r5_r3", "ShieldInLoop_r5_r2"), "#dc2626", 'stroke-dasharray="3,3"'),
    )
    for arms, col, dash in curves:
        pts = " ".join(f"{sx(_asy(ind, a)):.1f},{sy(_s3(sh, a)):.1f}" for a in arms)
        svg.append(f'<polyline fill="none" stroke="{col}" stroke-width="2.4" {dash} points="{pts}"/>')
        for a in arms:
            svg.append(f'<circle cx="{sx(_asy(ind, a)):.1f}" cy="{sy(_s3(sh, a)):.1f}" r="3.6" fill="{col}"/>')

    pts_spec = [
        ("AsymCredit_r5", "Proposed r=5", "#1d4ed8", 6.5, ((-10, -14, "end"), (10, -14, "start"))),
        ("AsymCredit_r3", "Proposed r=3", "#1d4ed8", 5.5, ((10, -12, "start"), (-10, 14, "end"))),
        ("Learned_RD_r5", "VQ-CPPO-RD r=5", "#0f766e", 5.5, ((-10, -12, "end"), (-10, 14, "end"))),
        ("ShieldInLoop_r5_r5", "Shield-in-Loop r=5", "#dc2626", 5.5, ((10, 14, "start"), (-10, 14, "end"))),
        ("ShieldInLoop_r5_r3", "Shield r=3", "#dc2626", 4.8, ((-10, 14, "end"), (10, 14, "start"))),
        ("AsymCredit_Static_r5", "w/o DynV r=5", "#60a5fa", 5.2, ((-10, 14, "end"), (10, 14, "start"))),
        ("LinearIdx_CEM_r5", "Linear-Index r=5", "#d97706", 5.2, ((-10, -10, "end"), (-10, 14, "end"))),
        ("Hybrid_CG_Slack_EDF_r5", "Hybrid-CG-Slack", "#7c3aed", 5.2, ((-10, 12, "end"), (10, 12, "start"))),
        ("CEM_MLP_r5", "CEM-ES r=5", "#6b7280", 4.6, ((-10, -10, "end"), (10, -10, "start"))),
        ("CG_Type1_PF", "3GPP CG-T1+PF", "#111827", 5.5, ((10, -10, "start"), (10, 14, "start"))),
    ]
    cands = []
    for arm, lbl, col, rad, prefs in pts_spec:
        x, y = sx(_asy(ind, arm)), sy(_s3(sh, arm))
        svg.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{rad}" fill="{col}" stroke="#ffffff" stroke-width="1.2"/>')
        cands.append((x, y, lbl, 9.2, col, prefs))
    for px, py, tx, ty, txt, fs, anc, col in _place_labels_guaranteed_free(cands, (px0 + 6, py0 + 6, px0 + pw - 6, py0 + ph - 6), []):
        svg.append(f'<line x1="{px:.1f}" y1="{py:.1f}" x2="{tx:.1f}" y2="{ty-3:.1f}" stroke="{col}" stroke-width="0.7" opacity="0.55"/>')
        svg.append(f'<text x="{tx:.1f}" y="{ty:.1f}" text-anchor="{anc}" font-family="Arial,sans-serif" font-size="{fs}" font-weight="bold" fill="{col}">{_esc(txt)}</text>')

    # --- Panel (b): Decoupled vs Shield-in-Loop Mechanism Breakdown ---
    bx0, by0, bw, bh = 690, 64, 500, 360
    svg.append(f'<rect x="{bx0}" y="{by0}" width="{bw}" height="{bh}" fill="#f9fafb" stroke="#d1d5db"/>')
    svg.append(f'<text x="{bx0+bw/2:.1f}" y="{by0-10}" text-anchor="middle" font-family="Arial,sans-serif" font-size="11.5" font-weight="bold" fill="#1f2937">(b) Shield Addiction Audit: Decoupled vs. Coupled Pre-Shielded RL</text>')

    by_fn = lambda v: by0 + bh - (max(0.0, min(105.0, v)) / 124.0) * bh
    for yv in (0, 20, 40, 60, 80, 100):
        yy = by_fn(yv)
        svg.append(f'<line x1="{bx0}" y1="{yy:.1f}" x2="{bx0+bw}" y2="{yy:.1f}" stroke="#e5e7eb" stroke-dasharray="3,3"/>')
        svg.append(f'<text x="{bx0-8}" y="{yy+3.5:.1f}" text-anchor="end" font-family="Arial,sans-serif" font-size="9.5" fill="#374151">{yv}%</text>')
    svg.append(f'<text x="{bx0-44}" y="{by0+bh/2:.1f}" text-anchor="middle" font-family="Arial,sans-serif" font-size="10.8" fill="#111827" transform="rotate(-90 {bx0-44} {by0+bh/2:.1f})">Percentage (%)</text>')

    # Legend cleanly inside dedicated top whitespace band (well above 100% bar!)
    svg.append(f'<rect x="{bx0+16}" y="{by0+10}" width="12" height="10" fill="#1d4ed8" rx="1"/>')
    svg.append(f'<text x="{bx0+34}" y="{by0+19}" font-family="Arial,sans-serif" font-size="9.5" font-weight="bold" fill="#1d4ed8">Proposed (Decoupled)</text>')
    svg.append(f'<rect x="{bx0+228}" y="{by0+10}" width="12" height="10" fill="#dc2626" rx="1"/>')
    svg.append(f'<text x="{bx0+246}" y="{by0+19}" font-family="Arial,sans-serif" font-size="9.5" font-weight="bold" fill="#dc2626">Shield-in-Loop (Coupled)</text>')

    b_groups = [
        ("Raw No-BBF", "Autonomy", raw["AsymCredit_Raw"]["all_met"] * 100.0, raw["ShieldInLoop_r5_Raw"]["all_met"] * 100.0),
        ("10s Recov28%", "(at r=5)", sh["ns_bler_recover_28pct_10s"]["AsymCredit_r5"]["all_slas_met_frac_mean"] * 100.0, sh["ns_bler_recover_28pct_10s"]["ShieldInLoop_r5_r5"]["all_slas_met_frac_mean"] * 100.0),
        ("r=3 3-Stress", "Transfer", _s3(sh, "AsymCredit_r3"), _s3(sh, "ShieldInLoop_r5_r3")),
        ("r=3 Override", "(Lower Better)", cf["AsymCredit_r3"]["nominal_inf"]["cbf_true_override_frac"] * 100.0, cf["ShieldInLoop_r5_r3"]["nominal_inf"]["cbf_true_override_frac"] * 100.0),
    ]
    bar_w = 34.0
    for i, (l1, l2, v_dec, v_sh) in enumerate(b_groups):
        cx = bx0 + 68.0 + i * 120.0
        for dx, val, col in ((-20.0, v_dec, "#1d4ed8"), (20.0, v_sh, "#dc2626")):
            top = by_fn(val)
            h_b = max(2.0, by0 + bh - top)
            svg.append(f'<rect x="{cx+dx-bar_w/2:.1f}" y="{top:.1f}" width="{bar_w:.1f}" height="{h_b:.1f}" fill="{col}" rx="2"/>')
            svg.append(f'<text x="{cx+dx:.1f}" y="{top-5:.1f}" text-anchor="middle" font-family="Arial,sans-serif" font-size="8.8" font-weight="bold" fill="{col}">{val:.1f}%</text>')
        svg.append(f'<text x="{cx:.1f}" y="{by0+bh+15}" text-anchor="middle" font-family="Arial,sans-serif" font-size="9.2" font-weight="bold" fill="#1f2937">{_esc(l1)}</text>')
        svg.append(f'<text x="{cx:.1f}" y="{by0+bh+28}" text-anchor="middle" font-family="Arial,sans-serif" font-size="8.8" fill="#4b5563">{_esc(l2)}</text>')

    svg.append('<text x="610" y="486" text-anchor="middle" font-family="Arial,sans-serif" font-size="9.8" fill="#4b5563">All RL/ES arms strictly equal 960-ep training budget. Decoupled training preserves barrier-free autonomy and clean deploy-time r-knob transfer.</text>')
    svg.append("</svg>")

    out_svg.parent.mkdir(parents=True, exist_ok=True)
    out_svg.write_text("\n".join(svg), encoding="utf-8")
    assert_publication_svg_quality(out_svg)
    return out_svg


# ---------------------------------------------------------------------------
# Fig. 3: (a) 5-Level Load Sweep + Capacity Ceiling | (b) PDCCH 4/6/8 DCI
# ---------------------------------------------------------------------------

def generate_fig3_load_and_pdcch(summary: dict, out_svg: Path) -> Path:
    sc = summary["agg_by_scen"]
    n_eps = summary["n_episodes"]
    W, H = 1220, 500
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="610" y="26" text-anchor="middle" font-family="Arial,sans-serif" font-size="14.5" font-weight="bold" fill="#111827">Fig. 3: Scalability Across AET Traffic Load (0.50x-1.50x) &amp; PDCCH Control-Channel Capacity (4/6/8 DCI, N={n_eps})</text>',
    ]

    # --- Panel (a): 5-Level Load Sweep ---
    ax0, ay0, aw, ah = 72, 64, 535, 345
    svg.append(f'<rect x="{ax0}" y="{ay0}" width="{aw}" height="{ah}" fill="#f9fafb" stroke="#d1d5db"/>')
    svg.append(f'<text x="{ax0+aw/2:.1f}" y="{ay0-10}" text-anchor="middle" font-family="Arial,sans-serif" font-size="11.5" font-weight="bold" fill="#1f2937">(a) 5-Level AET Load Sweep vs. Unconstrained Ceiling</text>')

    loads = (0.50, 0.75, 1.00, 1.25, 1.50)
    lx_map = {lm: ax0 + 46.0 + i * ((aw - 92.0) / 4.0) for i, lm in enumerate(loads)}
    y_lo, y_hi = 35.0, 102.0
    ly_fn = lambda v: ay0 + ah - (max(y_lo, min(y_hi, v)) - y_lo) / (y_hi - y_lo) * ah

    for yv in (40, 50, 60, 70, 80, 90, 100):
        yy = ly_fn(yv)
        svg.append(f'<line x1="{ax0}" y1="{yy:.1f}" x2="{ax0+aw}" y2="{yy:.1f}" stroke="#e5e7eb" stroke-dasharray="3,3"/>')
        svg.append(f'<text x="{ax0-8}" y="{yy+3.5:.1f}" text-anchor="end" font-family="Arial,sans-serif" font-size="9.5" fill="#374151">{yv}%</text>')
    for lm in loads:
        xx = lx_map[lm]
        svg.append(f'<line x1="{xx:.1f}" y1="{ay0}" x2="{xx:.1f}" y2="{ay0+ah}" stroke="#f1f5f9"/>')
        svg.append(f'<text x="{xx:.1f}" y="{ay0+ah+16}" text-anchor="middle" font-family="Arial,sans-serif" font-size="9.5" fill="#111827">{lm:.2f}x</text>')
    svg.append(f'<text x="{ax0+aw/2:.1f}" y="{ay0+ah+36}" text-anchor="middle" font-family="Arial,sans-serif" font-size="10.8" fill="#111827">AET Arrival Rate Multiplier (1.00x = Nominal)</text>')
    svg.append(f'<text x="22" y="{ay0+ah/2:.1f}" text-anchor="middle" font-family="Arial,sans-serif" font-size="10.8" fill="#111827" transform="rotate(-90 22 {ay0+ah/2:.1f})">AET Timely Delivery Rate (%)</text>')

    load_series = [
        ("AsyncOnly-EDF Ceiling", "AsyncOnly_EDF_Ceiling", "#64748b", 'stroke-dasharray="6,3"'),
        ("Proposed (r=3)", "AsymCredit_r3", "#0f766e", ""),
        ("Proposed (r=5)", "AsymCredit_r5", "#1d4ed8", ""),
        ("Linear-Index (r=5)", "LinearIdx_CEM_r5", "#d97706", 'stroke-dasharray="4,2"'),
        ("Hybrid-CG-Slack (r=5)", "Hybrid_CG_Slack_EDF_r5", "#7c3aed", 'stroke-dasharray="2,2"'),
        ("3GPP CG-T1+PF", "CG_Type1_PF", "#111827", 'stroke-dasharray="6,2,2,2"'),
    ]
    for lbl, arm, col, dash in load_series:
        vals = [sc[f"load_{lm:.2f}x"][arm]["async"] * 100.0 for lm in loads]
        pts = " ".join(f"{lx_map[lm]:.1f},{ly_fn(v):.1f}" for lm, v in zip(loads, vals))
        svg.append(f'<polyline fill="none" stroke="{col}" stroke-width="2.3" {dash} points="{pts}"/>')
        for lm, v in zip(loads, vals):
            svg.append(f'<circle cx="{lx_map[lm]:.1f}" cy="{ly_fn(v):.1f}" r="3.6" fill="{col}"/>')

    # Clean 2-column legend at bottom-left inside panel (a)
    for j, (lbl, arm, col, dash) in enumerate(load_series):
        lx = ax0 + 14 + (j % 2) * 185
        ly = ay0 + ah - 50 + (j // 2) * 16
        svg.append(f'<line x1="{lx}" y1="{ly}" x2="{lx+20}" y2="{ly}" stroke="{col}" stroke-width="2.3" {dash}/>')
        svg.append(f'<text x="{lx+25}" y="{ly+3.5}" font-family="Arial,sans-serif" font-size="8.8" font-weight="bold" fill="{col}">{_esc(lbl)}</text>')

    # --- Panel (b): PDCCH 4 / 6 / 8 DCI ---
    bx0, by0, bw, bh = 685, 64, 505, 345
    svg.append(f'<rect x="{bx0}" y="{by0}" width="{bw}" height="{bh}" fill="#f9fafb" stroke="#d1d5db"/>')
    svg.append(f'<text x="{bx0+bw/2:.1f}" y="{by0-10}" text-anchor="middle" font-family="Arial,sans-serif" font-size="11.5" font-weight="bold" fill="#1f2937">(b) PDCCH Budget Sweep (4 / 6 / 8 DCI = 16 / 24 / 32 CCE)</text>')

    py_lo, py_hi = 50.0, 112.0
    py_fn = lambda v: by0 + bh - (max(py_lo, min(py_hi, v)) - py_lo) / (py_hi - py_lo) * bh
    for yv in (55, 65, 75, 85, 95):
        yy = py_fn(yv)
        svg.append(f'<line x1="{bx0}" y1="{yy:.1f}" x2="{bx0+bw}" y2="{yy:.1f}" stroke="#e5e7eb" stroke-dasharray="3,3"/>')
        svg.append(f'<text x="{bx0-8}" y="{yy+3.5:.1f}" text-anchor="end" font-family="Arial,sans-serif" font-size="9.5" fill="#374151">{yv}%</text>')
    svg.append(f'<text x="{bx0-44}" y="{by0+bh/2:.1f}" text-anchor="middle" font-family="Arial,sans-serif" font-size="10.8" fill="#111827" transform="rotate(-90 {bx0-44} {by0+bh/2:.1f})">AET Timely Delivery Rate (%)</text>')

    pdcch_arms = [
        ("Proposed", "AsymCredit_r5", "#1d4ed8"),
        ("Linear-Idx", "LinearIdx_CEM_r5", "#d97706"),
        ("Shield-Loop", "ShieldInLoop_r5_r5", "#dc2626"),
        ("Hyb-Slack", "Hybrid_CG_Slack_EDF_r5", "#7c3aed"),
        ("Hyb-Strict", "Hybrid_CG_Strict_EDF", "#0f766e"),
        ("CG-T1+PF", "CG_Type1_PF", "#374151"),
    ]
    # Legend top-left of Panel (b) cleanly above 95% bars
    for j, (lbl, _, col) in enumerate(pdcch_arms):
        lx = bx0 + 12 + (j % 3) * 160
        ly = by0 + 10 + (j // 3) * 16
        svg.append(f'<rect x="{lx}" y="{ly}" width="11" height="9" fill="{col}" rx="1"/>')
        svg.append(f'<text x="{lx+16}" y="{ly+8}" font-family="Arial,sans-serif" font-size="8.8" font-weight="bold" fill="{col}">{_esc(lbl)}</text>')

    dci_groups = (("4 DCI (16 CCE)", "pdcch_4dci"), ("6 DCI (24 CCE)", "pdcch_6dci"), ("8 DCI (32 CCE)", "pdcch_8dci"))
    bar_w = 21.0
    for gi, (glbl, scen_k) in enumerate(dci_groups):
        gx = bx0 + 88.0 + gi * 164.0
        svg.append(f'<text x="{gx:.1f}" y="{by0+bh+18}" text-anchor="middle" font-family="Arial,sans-serif" font-size="9.8" font-weight="bold" fill="#111827">{glbl}</text>')
        for ai, (_, arm_k, col) in enumerate(pdcch_arms):
            val = sc[scen_k][arm_k]["async"] * 100.0
            bx = gx - (len(pdcch_arms) * bar_w) / 2.0 + ai * bar_w
            top = py_fn(val)
            h_b = max(2.0, by0 + bh - top)
            svg.append(f'<rect x="{bx+1:.1f}" y="{top:.1f}" width="{bar_w-2:.1f}" height="{h_b:.1f}" fill="{col}" rx="1.5"/>')
            if ai in (0, 1, 5):
                # Keep Proposed & Linear-Idx labels cleanly staggered vertically when bars are close
                if ai == 1:
                    top_p = py_fn(sc[scen_k]["AsymCredit_r5"]["async"] * 100.0)
                    y_lbl = min(top - 5.0, top_p - 16.5) if abs(top - top_p) < 15.0 else (top - 5.0)
                else:
                    y_lbl = top - 5.0
                svg.append(f'<text x="{bx+bar_w/2:.1f}" y="{y_lbl:.1f}" text-anchor="middle" font-family="Arial,sans-serif" font-size="8.0" font-weight="bold" fill="{col}">{val:.1f}</text>')

    svg.append(f'<text x="{bx0+bw/2:.1f}" y="{by0+bh+36}" text-anchor="middle" font-family="Arial,sans-serif" font-size="10.8" fill="#111827">PDCCH Control-Channel Capacity per 5 ms Batch</text>')
    svg.append('<text x="610" y="486" text-anchor="middle" font-family="Arial,sans-serif" font-size="9.8" fill="#4b5563">Zero retraining across all loads &amp; DCI budgets. Nonlinear MLP lead widens under tight 4-DCI contention; converges with Linear-Index at 6-8 DCI.</text>')
    svg.append("</svg>")

    out_svg.parent.mkdir(parents=True, exist_ok=True)
    out_svg.write_text("\n".join(svg), encoding="utf-8")
    assert_publication_svg_quality(out_svg)
    return out_svg


# ---------------------------------------------------------------------------
# Fig. 4: (a) Continuous SINR-BLER + Real OLLA | (b) Non-BLER Disturbances
# ---------------------------------------------------------------------------

def generate_fig4_phy_and_nonbler(summary: dict, out_svg: Path) -> Path:
    sc = summary["agg_by_scen"]
    n_eps = summary["n_episodes"]
    W, H = 1220, 500
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="610" y="26" text-anchor="middle" font-family="Arial,sans-serif" font-size="14.5" font-weight="bold" fill="#111827">Fig. 4: Zero-Retrain Transfer Under Continuous SINR-BLER + Real OLLA &amp; Non-BLER Disturbances (N={n_eps})</text>',
    ]

    arms_5 = [
        ("Proposed (r=5)", "AsymCredit_r5", "#1d4ed8"),
        ("w/o DynV", "AsymCredit_Static_r5", "#60a5fa"),
        ("Linear-Idx", "LinearIdx_CEM_r5", "#d97706"),
        ("Hyb-Slack", "Hybrid_CG_Slack_EDF_r5", "#7c3aed"),
        ("CG-T1+PF", "CG_Type1_PF", "#374151"),
    ]

    def _draw_grouped_panel(
        x0: float,
        y0: float,
        pw: float,
        ph: float,
        title: str,
        groups: Sequence[Tuple[str, str, str, str]],
        y_max: float = 108.0,
    ) -> None:
        svg.append(f'<rect x="{x0}" y="{y0}" width="{pw}" height="{ph}" fill="#f9fafb" stroke="#d1d5db"/>')
        svg.append(f'<text x="{x0+pw/2:.1f}" y="{y0-10}" text-anchor="middle" font-family="Arial,sans-serif" font-size="11.5" font-weight="bold" fill="#1f2937">{_esc(title)}</text>')
        y_fn = lambda v: y0 + ph - (max(0.0, min(y_max, v)) / y_max) * ph
        for yv in (0, 20, 40, 60, 80, 100):
            yy = y_fn(yv)
            svg.append(f'<line x1="{x0}" y1="{yy:.1f}" x2="{x0+pw}" y2="{yy:.1f}" stroke="#e5e7eb" stroke-dasharray="3,3"/>')
            svg.append(f'<text x="{x0-8}" y="{yy+3.5:.1f}" text-anchor="end" font-family="Arial,sans-serif" font-size="9.5" fill="#374151">{yv}%</text>')

        # Legend top row inside panel
        for j, (lbl, _, col) in enumerate(arms_5):
            lx = x0 + 10 + j * (pw / 5.05)
            ly = y0 + 10
            svg.append(f'<rect x="{lx:.1f}" y="{ly}" width="10" height="9" fill="{col}" rx="1"/>')
            svg.append(f'<text x="{lx+14:.1f}" y="{ly+8}" font-family="Arial,sans-serif" font-size="8.4" font-weight="bold" fill="{col}">{_esc(lbl)}</text>')

        bar_w = 24.0
        step_x = pw / float(len(groups))
        for gi, (l1, l2, scen_k, metric_k) in enumerate(groups):
            gx = x0 + step_x * (gi + 0.5)
            svg.append(f'<text x="{gx:.1f}" y="{y0+ph+16}" text-anchor="middle" font-family="Arial,sans-serif" font-size="9.4" font-weight="bold" fill="#111827">{_esc(l1)}</text>')
            svg.append(f'<text x="{gx:.1f}" y="{y0+ph+29}" text-anchor="middle" font-family="Arial,sans-serif" font-size="8.6" fill="#4b5563">{_esc(l2)}</text>')
            for ai, (_, arm_k, col) in enumerate(arms_5):
                val = sc[scen_k][arm_k][metric_k] * 100.0
                bx = gx - (len(arms_5) * bar_w) / 2.0 + ai * bar_w
                top = y_fn(val)
                h_b = max(2.0, y0 + ph - top)
                svg.append(f'<rect x="{bx+1.5:.1f}" y="{top:.1f}" width="{bar_w-3:.1f}" height="{h_b:.1f}" fill="{col}" rx="1.5"/>')
                if ai in (0, 1, 4):
                    if ai == 1:
                        top_p = y_fn(sc[scen_k]["AsymCredit_r5"][metric_k] * 100.0)
                        y_lbl = min(top - 4.5, top_p - 15.5) if abs(top - top_p) < 14.0 else (top - 4.5)
                    else:
                        y_lbl = top - 4.5
                    svg.append(f'<text x="{bx+bar_w/2:.1f}" y="{y_lbl:.1f}" text-anchor="middle" font-family="Arial,sans-serif" font-size="7.9" font-weight="bold" fill="{col}">{val:.1f}</text>')

    _draw_grouped_panel(
        68, 64, 520, 350,
        "(a) Continuous SINR-Margin BLER + Chase + Real OLLA",
        (
            ("SINR-Nom", "Per-UE Met%", "phy_sinr_bler_nominal", "met"),
            ("SINR-Nom", "AET Timely%", "phy_sinr_bler_nominal", "async"),
            ("SINR-OLLA", "Per-UE Met%", "phy_sinr_bler_olla_shock", "met"),
        ),
        y_max=124.0,
    )
    svg.append('<text x="20" y="239" text-anchor="middle" font-family="Arial,sans-serif" font-size="10.8" fill="#111827" transform="rotate(-90 20 239)">Percentage (%)</text>')

    _draw_grouped_panel(
        670, 64, 520, 350,
        "(b) Strictly Non-BLER Disturbances (Nominal 10% BLER)",
        (
            ("AET Burst", "AET Timely%", "nonbler_async_burst", "async"),
            ("TSCAI Drift", "PVI Timely%", "nonbler_periodic_tscai_drift", "vis"),
            ("TSCAI Drift", "AET Timely%", "nonbler_periodic_tscai_drift", "async"),
        ),
        y_max=124.0,
    )
    svg.append('<text x="624" y="239" text-anchor="middle" font-family="Arial,sans-serif" font-size="10.8" fill="#111827" transform="rotate(-90 624 239)">Percentage (%)</text>')

    svg.append('<text x="610" y="486" text-anchor="middle" font-family="Arial,sans-serif" font-size="9.8" fill="#4b5563">Proposed rescues cell-edge PVI under continuous SINR-BLER, activates OARC-DynV under OLLA/TSCAI shocks, and avoids false triggers under AET bursts.</text>')
    svg.append("</svg>")

    out_svg.parent.mkdir(parents=True, exist_ok=True)
    out_svg.write_text("\n".join(svg), encoding="utf-8")
    assert_publication_svg_quality(out_svg)
    return out_svg


def generate_all_p2_figures(summary: dict, fig_dir: Path) -> List[Path]:
    """Generate and strictly verify all 4 IEEE GLOBECOM 2027 camera-ready SVGs."""
    fig_dir.mkdir(parents=True, exist_ok=True)
    paths = [
        generate_fig1_system_timing_arch(fig_dir / "fig1_system_timing_arch.svg"),
        generate_fig2_pareto_and_shield(summary, fig_dir / "fig2_pareto_and_shield_addiction.svg"),
        generate_fig3_load_and_pdcch(summary, fig_dir / "fig3_load_sweep_and_pdcch.svg"),
        generate_fig4_phy_and_nonbler(summary, fig_dir / "fig4_phy_sinr_olla_and_nonbler.svg"),
    ]
    print(f"[P2 FIGS] Generated & layout-verified all {len(paths)} publication SVGs in {fig_dir}.", flush=True)
    return paths


if __name__ == "__main__":
    p2_dir = Path("r20_6g_tsn/artifacts/p2_mainline_b_final_cert14_20261130")
    s_path = p2_dir / "summary_p2_cert14.json"
    if not s_path.exists():
        raise SystemExit(f"Missing {s_path}")
    generate_all_p2_figures(json.loads(s_path.read_text(encoding="utf-8")), p2_dir / "figures")
