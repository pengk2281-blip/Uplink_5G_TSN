"""Camera-Ready Paper Fig. 1: Cross-Domain 5 ms TDD-TSN Timing & Decoupled CPG-CPPO Architecture SVG.

Pure conceptual/architectural vector diagram strictly aligned 1-to-1 with frozen `v4.6-ExactCredit-CPPO`
code and `THEORY_V46_FORMAL_FOUNDATIONS.md` (Propositions 1-5). Verified via `assert_svg_clean_layout()`
(ZERO text overflow + ZERO pairwise text overlap).
"""
from __future__ import annotations

from pathlib import Path

from r20_6g_tsn.hetero_vq.generate_c8_figures_v4 import assert_svg_clean_layout
from r20_6g_tsn.std_rl.generate_v46_core_figures import CORE_FIG_DIR


FIG1_ARCH_PATH = CORE_FIG_DIR / "core_fig0_system_architecture_and_timing.svg"


def generate_fig1_architecture(out_svg: Path = FIG1_ARCH_PATH) -> Path:
    W, H = 1200, 560
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        "<defs>",
        '<marker id="arrBlue" markerWidth="8" markerHeight="6" refX="7" refY="3" orient="auto"><polygon points="0 0, 8 3, 0 6" fill="#1d4ed8"/></marker>',
        '<marker id="arrDark" markerWidth="8" markerHeight="6" refX="7" refY="3" orient="auto"><polygon points="0 0, 8 3, 0 6" fill="#374151"/></marker>',
        '<marker id="arrTeal" markerWidth="8" markerHeight="6" refX="7" refY="3" orient="auto"><polygon points="0 0, 8 3, 0 6" fill="#0f766e"/></marker>',
        '<marker id="arrRed" markerWidth="8" markerHeight="6" refX="7" refY="3" orient="auto"><polygon points="0 0, 8 3, 0 6" fill="#dc2626"/></marker>',
        '<marker id="arrPurple" markerWidth="8" markerHeight="6" refX="7" refY="3" orient="auto"><polygon points="0 0, 8 3, 0 6" fill="#7c3aed"/></marker>',
        "</defs>",
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<text x="600" y="26" text-anchor="middle" font-family="Arial,sans-serif" font-size="15.5" font-weight="bold" fill="#111827">Fig. 1: 6G-TSN Cross-Domain 5 ms TDD-TAS Timing Coupling &amp; Decoupled CPG-CPPO + OARC-DynV/Lex-BBF Architecture</text>',
    ]

    # =========================================================================
    # PANEL (a): Cross-Domain 5 ms TDD-TSN Causal Timing & Delayed Credit Flow
    # =========================================================================
    ax0, ay0, aw, ah = 28, 42, 1144, 212
    svg.append(f'<rect x="{ax0}" y="{ay0}" width="{aw}" height="{ah}" rx="6" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.2"/>')
    svg.append(f'<text x="{ax0+14}" y="{ay0+20}" font-family="Arial,sans-serif" font-size="12" font-weight="bold" fill="#0f172a">(a) Strictly Causal 5 ms TDD (DDDDDDDSUU) to IEEE 802.1Qbv TAS Gate Coupling &amp; Delayed Credit Attribution (Prop. 1)</text>')

    # Horizontal timeline spanning Batch b [0..5 ms] and Batch b+1 [5..10 ms]
    tx0, tx1 = 80, 1130
    y_tdd = 122
    y_tsn = 192
    sx = lambda ms: tx0 + (ms / 10.5) * (tx1 - tx0)

    # Row labels
    svg.append(f'<text x="72" y="{y_tdd+4}" text-anchor="end" font-family="Arial,sans-serif" font-size="10.5" font-weight="bold" fill="#1e3a8a">NR TDD</text>')
    svg.append(f'<text x="72" y="{y_tsn+4}" text-anchor="end" font-family="Arial,sans-serif" font-size="10.5" font-weight="bold" fill="#0f766e">TSN TAS</text>')

    # Baselines
    svg.append(f'<line x1="{tx0}" y1="{y_tdd}" x2="{tx1}" y2="{y_tdd}" stroke="#94a3b8" stroke-width="1.5"/>')
    svg.append(f'<line x1="{tx0}" y1="{y_tsn}" x2="{tx1}" y2="{y_tsn}" stroke="#94a3b8" stroke-width="1.5"/>')

    # Batch dividers at 0, 5, 10 ms
    for ms, lbl in ((0.0, "0.0 ms (Batch b)"), (5.0, "5.0 ms (Batch b+1)"), (10.0, "10.0 ms (Batch b+2)")):
        xx = sx(ms)
        svg.append(f'<line x1="{xx:.1f}" y1="{ay0+34}" x2="{xx:.1f}" y2="{ay0+ah-10}" stroke="#cbd5e1" stroke-dasharray="4,3"/>')
        svg.append(f'<text x="{xx+4:.1f}" y="{ay0+45}" font-family="Arial,sans-serif" font-size="9.5" font-weight="bold" fill="#475569">{lbl}</text>')

    # Batch b & b+1 DL/S blocks + U0/U1 blocks + PDCCH Cut markers
    for b_off, b_tag in ((0.0, "b"), (5.0, "b+1")):
        # DL/S span [0..4.0 ms]
        x_dl0, x_dl1 = sx(b_off), sx(b_off + 4.0)
        svg.append(f'<rect x="{x_dl0:.1f}" y="{y_tdd-13}" width="{x_dl1-x_dl0:.1f}" height="26" rx="3" fill="#e2e8f0" stroke="#94a3b8"/>')
        svg.append(f'<text x="{(x_dl0+x_dl1)/2:.1f}" y="{y_tdd+4}" text-anchor="middle" font-family="Arial,sans-serif" font-size="9.5" fill="#475569">DL + S (7.5 slots)</text>')
        # PDCCH cut at +0.5 ms
        x_cut = sx(b_off + 0.5)
        svg.append(f'<line x1="{x_cut:.1f}" y1="{y_tdd-24}" x2="{x_cut:.1f}" y2="{y_tdd+20}" stroke="#dc2626" stroke-width="1.8"/>')
        cut_lbl = "Cut t_b (+0.5ms)" if b_tag == "b" else "Cut t_{b+1} (+5.5ms)"
        svg.append(f'<text x="{x_cut+4:.1f}" y="{y_tdd-18}" font-family="Arial,sans-serif" font-size="9" font-weight="bold" fill="#dc2626">{cut_lbl}</text>')
        # U0 [+4.0..+4.5 ms] and U1 [+4.5..+5.0 ms]
        x_u0, x_u1, x_u2 = sx(b_off + 4.0), sx(b_off + 4.5), sx(b_off + 5.0)
        svg.append(f'<rect x="{x_u0:.1f}" y="{y_tdd-13}" width="{x_u1-x_u0:.1f}" height="26" rx="3" fill="#1d4ed8"/>')
        svg.append(f'<text x="{(x_u0+x_u1)/2:.1f}" y="{y_tdd+4}" text-anchor="middle" font-family="Arial,sans-serif" font-size="9.5" font-weight="bold" fill="#ffffff">U0</text>')
        svg.append(f'<rect x="{x_u1:.1f}" y="{y_tdd-13}" width="{x_u2-x_u1:.1f}" height="26" rx="3" fill="#3b82f6"/>')
        svg.append(f'<text x="{(x_u1+x_u2)/2:.1f}" y="{y_tdd+4}" text-anchor="middle" font-family="Arial,sans-serif" font-size="9.5" font-weight="bold" fill="#ffffff">U1</text>')

    # IEEE 802.1Qbv TAS Gate open windows [+0.10..+0.42 ms] in each cycle (drawn slightly widened for readability)
    for g_ms, g_lbl in ((0.10, "TAS Gate b"), (5.10, "TAS Gate b+1"), (10.10, "Gate b+2")):
        xg0 = sx(g_ms)
        gw = max(34.0, sx(g_ms + 0.35) - xg0)
        svg.append(f'<rect x="{xg0:.1f}" y="{y_tsn-13}" width="{gw:.1f}" height="26" rx="3" fill="#0f766e"/>')
        svg.append(f'<text x="{xg0+gw/2:.1f}" y="{y_tsn+3.5}" text-anchor="middle" font-family="Arial,sans-serif" font-size="8.6" font-weight="bold" fill="#ffffff">{g_lbl}</text>')

    # Cross-domain coupling arrows:
    # 1) U0 (+4.0 ms) + 0.5 ms decode -> catches TAS Gate b+1 (+5.10 ms)
    x_u0_mid = sx(4.25)
    x_g1_mid = sx(5.10) + 17.0
    svg.append(f'<path d="M {x_u0_mid:.1f},{y_tdd+14} C {x_u0_mid:.1f},{y_tdd+42} {x_g1_mid-18:.1f},{y_tsn-38} {x_g1_mid-8:.1f},{y_tsn-15}" fill="none" stroke="#0f766e" stroke-width="2" marker-end="url(#arrTeal)"/>')
    svg.append(f'<text x="{x_u0_mid-12:.1f}" y="{y_tdd+48}" text-anchor="end" font-family="Arial,sans-serif" font-size="9" font-weight="bold" fill="#0f766e">U0 catches Gate b+1 (g=1.0)</text>')

    # 2) U1 (+4.5 ms) -> risks missing tight deadline / waits for Gate b+2
    x_u1_mid = sx(4.75)
    x_g2_left = sx(10.10) + 6.0
    svg.append(f'<path d="M {x_u1_mid+6:.1f},{y_tdd+14} Q {(x_u1_mid+x_g2_left)/2:.1f},{y_tdd+40} {x_g2_left-4:.1f},{y_tsn-15}" fill="none" stroke="#64748b" stroke-width="1.4" stroke-dasharray="4,3" marker-end="url(#arrDark)"/>')
    svg.append(f'<text x="{sx(7.65):.1f}" y="{y_tdd+48}" text-anchor="middle" font-family="Arial,sans-serif" font-size="8.8" fill="#475569">U1 late/fragment waits Gate b+2 (g=0.70 or 0)</text>')

    # 3) NW-TT Egress Settlement at Gate b+1 -> CPG-Credit Back-Attribution back to Cut t_b!
    x_settle = sx(5.45)
    x_cut_b = sx(0.50)
    svg.append(f'<path d="M {x_g1_mid+12:.1f},{y_tsn+14} C {x_g1_mid+12:.1f},{y_tsn+46} {x_cut_b+40:.1f},{y_tsn+46} {x_cut_b+4:.1f},{y_tdd+22}" fill="none" stroke="#7c3aed" stroke-width="2.1" stroke-dasharray="6,3" marker-end="url(#arrPurple)"/>')
    svg.append(f'<rect x="{sx(1.55):.1f}" y="{y_tsn+24}" width="320" height="20" rx="4" fill="#f3e8ff" stroke="#a855f7"/>')
    svg.append(f'<text x="{sx(1.55)+160:.1f}" y="{y_tsn+37.5}" text-anchor="middle" font-family="Arial,sans-serif" font-size="9.3" font-weight="bold" fill="#6b21a8">CPG-Credit Back-Attribution: grant_batch &amp; prot_skip_hist (38.4%-&gt;0% mis-attr)</text>')

    # Causal boundary badge centered cleanly between 1.45 ms and 4.75 ms (zero overlap with 0.0 ms label!)
    svg.append(f'<rect x="{sx(1.45):.1f}" y="{ay0+33}" width="320" height="20" rx="4" fill="#eff6ff" stroke="#93c5fd"/>')
    svg.append(f'<text x="{sx(1.45)+160:.1f}" y="{ay0+46.5}" text-anchor="middle" font-family="Arial,sans-serif" font-size="9" fill="#1e3a8a">Strictly Causal Inputs (pub_ns &lt; cut_ns): Lag-1 CQI, SR/BSR, NW-TT, Q_buf</text>')

    # =========================================================================
    # PANEL (b): Decoupled Training-Deployment Architecture (3 Clean Stages)
    # =========================================================================
    by0, bh = 270, 258
    svg.append(f'<rect x="{ax0}" y="{by0}" width="{aw}" height="{bh}" rx="6" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.2"/>')
    svg.append(f'<text x="{ax0+14}" y="{by0+20}" font-family="Arial,sans-serif" font-size="12" font-weight="bold" fill="#0f172a">(b) Training-Deployment Decoupled Architecture: CPG-CPPO Training (Left) -&gt; Bounded-VQ Actor (Center) -&gt; Orthogonal Risk Control (Right)</text>')

    # Stage 1 Box (Left): Offline/Training-Only CPG-CPPO
    s1x, s1y, s1w, s1h = 48, 304, 336, 206
    svg.append(f'<rect x="{s1x}" y="{s1y}" width="{s1w}" height="{s1h}" rx="6" fill="#f5f3ff" stroke="#8b5cf6" stroke-width="1.6"/>')
    svg.append(f'<rect x="{s1x}" y="{s1y}" width="{s1w}" height="28" rx="6" fill="#7c3aed"/>')
    svg.append(f'<text x="{s1x+s1w/2}" y="{s1y+18}" text-anchor="middle" font-family="Arial,sans-serif" font-size="11" font-weight="bold" fill="#ffffff">1. Training Only: CPG-CPPO (Lex-BBF OFF)</text>')
    s1_lines = [
        ("Exact Parent-Grant Credit (Prop. 1):", "#5b21b6", "bold"),
        ("  - Async NW-TT reward -&gt; grant_batch(u)", "#1f2937", "normal"),
        ("  - Periodic miss cost -&gt; prot_skip_hist(u)", "#1f2937", "normal"),
        ("  - 0.0 conservation err; r: 0.411 -&gt; 0.754", "#6b21a8", "bold"),
        ("Safe-RL Optimizer (960 eps, 16 UE):", "#5b21b6", "bold"),
        ("  - Dual 16-dim Huber Critics + k3 KL", "#1f2937", "normal"),
        ("  - Anti-Windup PID-Lag (0/10 ceiling lock)", "#1f2937", "normal"),
        ("  - No deployment shield -&gt; Zero risk comp.", "#0f766e", "bold"),
    ]
    for i, (txt, col, wt) in enumerate(s1_lines):
        svg.append(f'<text x="{s1x+12}" y="{s1y+47+i*19.5:.1f}" font-family="Arial,sans-serif" font-size="9.6" font-weight="{wt}" fill="{col}">{txt}</text>')

    # Arrow Stage 1 -> Stage 2 (Frozen Weights)
    svg.append(f'<line x1="{s1x+s1w+2}" y1="{s1y+103}" x2="{s1x+s1w+52}" y2="{s1y+103}" stroke="#7c3aed" stroke-width="2.2" marker-end="url(#arrPurple)"/>')
    svg.append(f'<text x="{s1x+s1w+27}" y="{s1y+84}" text-anchor="middle" font-family="Arial,sans-serif" font-size="8.8" font-weight="bold" fill="#6b21a8">Freeze</text>')
    svg.append(f'<text x="{s1x+s1w+27}" y="{s1y+96}" text-anchor="middle" font-family="Arial,sans-serif" font-size="8.8" font-weight="bold" fill="#6b21a8">225-p</text>')

    # Stage 2 Box (Center): Frozen Equivariant Bounded-Utility VQ Actor
    s2x, s2y, s2w, s2h = 440, 304, 328, 206
    svg.append(f'<rect x="{s2x}" y="{s2y}" width="{s2w}" height="{s2h}" rx="6" fill="#eff6ff" stroke="#2563eb" stroke-width="1.6"/>')
    svg.append(f'<rect x="{s2x}" y="{s2y}" width="{s2w}" height="28" rx="6" fill="#1d4ed8"/>')
    svg.append(f'<text x="{s2x+s2w/2}" y="{s2y+18}" text-anchor="middle" font-family="Arial,sans-serif" font-size="11" font-weight="bold" fill="#ffffff">2. Runtime Actor: Bounded-VQ MLP (3.26 KB)</text>')
    s2_lines = [
        ("Per-UE 18-dim Causal Features (O(N)):", "#1e3a8a", "bold"),
        ("  - Class, BSR/TSCAI, Lag-1 CQI, TSN flags", "#1f2937", "normal"),
        ("  - Buffered VQ Q_buf(u) &amp; gated starvation", "#1f2937", "normal"),
        ("Equivariant Scoring (18-&gt;10-&gt;3, Prop. 2):", "#1e3a8a", "bold"),
        ("  - u_tilde = V_u(t) * tanh(dl / V_u(t))", "#1d4ed8", "bold"),
        ("  - S = u_tilde*(.35+.65f) - w_p*w + w_vq*g*Q", "#1d4ed8", "bold"),
        ("  - Unlocks +9.0 / +13.1 pp Async vs NoVQ", "#0f766e", "bold"),
        ("  - 7,040 / 14,080 FLOPs (16 / 32 UE)", "#374151", "normal"),
    ]
    for i, (txt, col, wt) in enumerate(s2_lines):
        svg.append(f'<text x="{s2x+12}" y="{s2y+47+i*19.5:.1f}" font-family="Arial,sans-serif" font-size="9.5" font-weight="{wt}" fill="{col}">{txt}</text>')

    # Arrow Stage 2 -> Stage 3
    svg.append(f'<line x1="{s2x+s2w+2}" y1="{s2y+103}" x2="{s2x+s2w+52}" y2="{s2y+103}" stroke="#1d4ed8" stroke-width="2.2" marker-end="url(#arrBlue)"/>')
    svg.append(f'<text x="{s2x+s2w+27}" y="{s2y+84}" text-anchor="middle" font-family="Arial,sans-serif" font-size="8.8" font-weight="bold" fill="#1d4ed8">Scores</text>')
    svg.append(f'<text x="{s2x+s2w+27}" y="{s2y+96}" text-anchor="middle" font-family="Arial,sans-serif" font-size="8.8" font-weight="bold" fill="#1d4ed8">S(u,p)</text>')

    # Stage 3 Box (Right): Orthogonal Two-Channel Runtime Risk Control
    s3x, s3y, s3w, s3h = 824, 304, 330, 206
    svg.append(f'<rect x="{s3x}" y="{s3y}" width="{s3w}" height="{s3h}" rx="6" fill="#f0fdf4" stroke="#0f766e" stroke-width="1.6"/>')
    svg.append(f'<rect x="{s3x}" y="{s3y}" width="{s3w}" height="28" rx="6" fill="#0f766e"/>')
    svg.append(f'<text x="{s3x+s3w/2}" y="{s3y+18}" text-anchor="middle" font-family="Arial,sans-serif" font-size="11" font-weight="bold" fill="#ffffff">3. Orthogonal Risk Control &amp; Grant Allocator</text>')

    # Inner sub-box A: OARC-DynV
    svg.append(f'<rect x="{s3x+10}" y="{s3y+36}" width="{s3w-20}" height="74" rx="4" fill="#ffffff" stroke="#14b8a6"/>')
    svg.append(f'<text x="{s3x+18}" y="{s3y+51}" font-family="Arial,sans-serif" font-size="9.6" font-weight="bold" fill="#0f766e">Ch. 1: OARC-DynV (Radio Shocks, Prop. 3)</text>')
    svg.append(f'<text x="{s3x+18}" y="{s3y+67}" font-family="Arial,sans-serif" font-size="9" fill="#1f2937">Freedman-Bernstein BLER + RTT window (+ aux EMRI)</text>')
    svg.append(f'<text x="{s3x+18}" y="{s3y+83}" font-family="Arial,sans-serif" font-size="9" fill="#1f2937">V(t): 4.0 -&gt; 0.35 =&gt; Q_dom cut 10.8x (5.54 -&gt; 0.51)</text>')
    svg.append(f'<text x="{s3x+18}" y="{s3y+99}" font-family="Arial,sans-serif" font-size="9" font-weight="bold" fill="#0f766e">0.00 pp nominal tax | 322x-629x shock wakeup</text>')

    # Inner sub-box B: Lex-BBF + Fast Allocator
    svg.append(f'<rect x="{s3x+10}" y="{s3y+118}" width="{s3w-20}" height="78" rx="4" fill="#fff5f5" stroke="#ef4444"/>')
    svg.append(f'<text x="{s3x+18}" y="{s3y+133}" font-family="Arial,sans-serif" font-size="9.6" font-weight="bold" fill="#b91c1c">Ch. 2: Lex-BBF Filter (Tight SLA, Prop. 4)</text>')
    svg.append(f'<text x="{s3x+18}" y="{s3y+149}" font-family="Arial,sans-serif" font-size="9" fill="#1f2937">Barrier h_u(t) = B_u - M_u^pub &lt;= r (r=5 Def / r=3 Eff)</text>')
    svg.append(f'<text x="{s3x+18}" y="{s3y+165}" font-family="Arial,sans-serif" font-size="9" fill="#1f2937">0 / 27,964 non-preemption violations; 4.30 ms exact</text>')
    svg.append(f'<text x="{s3x+18}" y="{s3y+182}" font-family="Arial,sans-serif" font-size="9.2" font-weight="bold" fill="#1d4ed8">FastOARCv3 Out: 16UE 186 us | 32UE 268 us (&lt;500 us)</text>')

    # Feedback arrow from Ch. 1 (V(t)) back to Stage 2 Bounded-VQ Actor (clean bottom arc)
    svg.append(f'<path d="M {s3x+10},{s3y+72} L {s3x-24},{s3y+72} L {s3x-24},{s3y+160} L {s2x+s2w+2},{s3y+160}" fill="none" stroke="#0f766e" stroke-width="1.6" stroke-dasharray="4,2" marker-end="url(#arrTeal)"/>')
    svg.append(f'<text x="{s3x-24}" y="{s3y+178}" text-anchor="middle" font-family="Arial,sans-serif" font-size="8.6" font-weight="bold" fill="#0f766e">V(t)</text>')

    svg.append('<text x="600" y="548" text-anchor="middle" font-family="Arial,sans-serif" font-size="10" fill="#4b5563">All components execute strictly causally (pub_ns &lt; cut_ns). Zero retraining required across 20/24/32 UE, 2-hop TSN, and multi-cell ICI.</text>')
    svg.append("</svg>")
    out_svg.parent.mkdir(parents=True, exist_ok=True)
    out_svg.write_text("\n".join(svg), encoding="utf-8")
    assert_svg_clean_layout(out_svg)
    print(f"[FIG 1] Generated & layout-verified Paper Fig. 1: {out_svg}", flush=True)
    return out_svg


if __name__ == "__main__":
    generate_fig1_architecture()
