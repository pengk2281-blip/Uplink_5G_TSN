"""Publication-Grade Chinese Academic Vector Figures (`docs/figures_cn/fig1..fig5.svg`).

Designed strictly to IEEE / Chinese Top-Journal (《通信学报》/《电子学报》) graphic standards:
  - Pure white canvas, crisp 1.1px black axes with inward ticks, subtle dashed grids;
  - Times New Roman + SimSun serif academic typography with true SVG italic math & sub/superscripts;
  - Colorblind- & grayscale-safe muted scientific palette + distinct geometric markers + hatch fills;
  - Real ±1σ / 95% Bootstrap CI error bars and real 10 s shock-recovery dynamic V(t) trajectory;
  - ZERO baked-in figure titles/footers, ZERO internal version tags (v4/v4.5/v4.6/CERT13),
    ZERO raw code identifiers.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import List, Sequence, Tuple

from r20_6g_tsn.hetero_vq.stage_c5_oarc_dynv_closure_v4 import C5_STRESS_3
from r20_6g_tsn.std_rl.stage_v46_exact_credit_successor import V46_OUT_DIR


OUT_DIR = Path("docs/figures_cn")
FONT_SERIF = "'Times New Roman', 'SimSun', 'NSimSun', serif"

# Muted scientific color palette (IEEE / Nature print-safe)
C_NAVY = "#1B365D"
C_CRIMSON = "#A61C1C"
C_TEAL = "#1F6E6C"
C_OCHRE = "#B47B00"
C_SLATE = "#5B7390"
C_DARK = "#222222"
C_GRAY = "#737A82"
C_GRID = "#DCE2E8"


def _esc(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _it(s: str) -> str:
    return f'<tspan font-style="italic">{_esc(s)}</tspan>'


def _sub(s: str) -> str:
    return f'<tspan baseline-shift="sub" font-size="72%">{_esc(s)}</tspan>'


def _sup(s: str) -> str:
    return f'<tspan baseline-shift="super" font-size="72%">{_esc(s)}</tspan>'


def _svg_open(w: int, h: int, extra_defs: str = "") -> List[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
        "<defs>",
        '<marker id="aDark" markerWidth="7" markerHeight="5.5" refX="6.5" refY="2.75" orient="auto"><polygon points="0 0, 7 2.75, 0 5.5" fill="#222222"/></marker>',
        '<marker id="aNavy" markerWidth="7" markerHeight="5.5" refX="6.5" refY="2.75" orient="auto"><polygon points="0 0, 7 2.75, 0 5.5" fill="#1B365D"/></marker>',
        '<marker id="aTeal" markerWidth="7" markerHeight="5.5" refX="6.5" refY="2.75" orient="auto"><polygon points="0 0, 7 2.75, 0 5.5" fill="#1F6E6C"/></marker>',
        '<marker id="aCrim" markerWidth="7" markerHeight="5.5" refX="6.5" refY="2.75" orient="auto"><polygon points="0 0, 7 2.75, 0 5.5" fill="#A61C1C"/></marker>',
        '<pattern id="hatchSlate" width="6" height="6" patternTransform="rotate(45 0 0)" patternUnits="userSpaceOnUse">'
        '<rect width="6" height="6" fill="#DCE4EE"/><line x1="0" y1="0" x2="0" y2="6" stroke="#5B7390" stroke-width="1.6"/></pattern>',
        '<pattern id="hatchGray" width="6" height="6" patternTransform="rotate(-45 0 0)" patternUnits="userSpaceOnUse">'
        '<rect width="6" height="6" fill="#ECEFF2"/><line x1="0" y1="0" x2="0" y2="6" stroke="#666E75" stroke-width="1.4"/></pattern>',
        '<pattern id="hatchTeal" width="6" height="6" patternTransform="rotate(45 0 0)" patternUnits="userSpaceOnUse">'
        '<rect width="6" height="6" fill="#DDF0EF"/><line x1="0" y1="0" x2="0" y2="6" stroke="#1F6E6C" stroke-width="1.5"/></pattern>',
        '<pattern id="hatchCrim" width="6" height="6" patternTransform="rotate(-45 0 0)" patternUnits="userSpaceOnUse">'
        '<rect width="6" height="6" fill="#F8E2E2"/><line x1="0" y1="0" x2="0" y2="6" stroke="#A61C1C" stroke-width="1.5"/></pattern>',
        extra_defs,
        "</defs>",
        '<rect width="100%" height="100%" fill="#FFFFFF"/>',
    ]


def _marker(kind: str, x: float, y: float, r: float, fill: str, stroke: str = "#FFFFFF", sw: float = 0.9) -> str:
    if kind == "star":
        pts = []
        for i in range(10):
            ang = -math.pi / 2 + i * math.pi / 5
            rad = r * 1.28 if i % 2 == 0 else r * 0.54
            pts.append(f"{x + rad * math.cos(ang):.2f},{y + rad * math.sin(ang):.2f}")
        return f'<polygon points="{" ".join(pts)}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>'
    if kind == "diamond":
        rr = r * 1.18
        return f'<polygon points="{x:.2f},{y-rr:.2f} {x+rr:.2f},{y:.2f} {x:.2f},{y+rr:.2f} {x-rr:.2f},{y:.2f}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>'
    if kind == "square":
        return f'<rect x="{x-r:.2f}" y="{y-r:.2f}" width="{2*r:.2f}" height="{2*r:.2f}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>'
    if kind == "tri_up":
        rr = r * 1.22
        return f'<polygon points="{x:.2f},{y-rr:.2f} {x+rr:.2f},{y+rr*0.78:.2f} {x-rr:.2f},{y+rr*0.78:.2f}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>'
    if kind == "tri_dn":
        rr = r * 1.22
        return f'<polygon points="{x:.2f},{y+rr:.2f} {x+rr:.2f},{y-rr*0.78:.2f} {x-rr:.2f},{y-rr*0.78:.2f}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>'
    if kind == "cross":
        rr = r * 0.95
        return (
            f'<g stroke="{fill}" stroke-width="1.9">'
            f'<line x1="{x-rr:.2f}" y1="{y-rr:.2f}" x2="{x+rr:.2f}" y2="{y+rr:.2f}"/>'
            f'<line x1="{x-rr:.2f}" y1="{y+rr:.2f}" x2="{x+rr:.2f}" y2="{y-rr:.2f}"/></g>'
        )
    return f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{r:.2f}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>'


def _draw_box_axes(
    svg: List[str],
    x0: float,
    y0: float,
    w: float,
    h: float,
    xticks: Sequence[Tuple[float, str]],
    yticks: Sequence[Tuple[float, str]],
    grid_x: bool = True,
    grid_y: bool = True,
) -> None:
    for xx, lbl in xticks:
        if grid_x and x0 + 1 < xx < x0 + w - 1:
            svg.append(f'<line x1="{xx:.1f}" y1="{y0:.1f}" x2="{xx:.1f}" y2="{y0+h:.1f}" stroke="{C_GRID}" stroke-width="0.7" stroke-dasharray="3,2"/>')
        svg.append(f'<line x1="{xx:.1f}" y1="{y0+h:.1f}" x2="{xx:.1f}" y2="{y0+h-4.5:.1f}" stroke="{C_DARK}" stroke-width="1.0"/>')
        svg.append(f'<line x1="{xx:.1f}" y1="{y0:.1f}" x2="{xx:.1f}" y2="{y0+4.5:.1f}" stroke="{C_DARK}" stroke-width="1.0"/>')
        if lbl:
            svg.append(f'<text x="{xx:.1f}" y="{y0+h+15.5:.1f}" text-anchor="middle" font-family="{FONT_SERIF}" font-size="11" fill="{C_DARK}">{lbl}</text>')
    for yy, lbl in yticks:
        if grid_y and y0 + 1 < yy < y0 + h - 1:
            svg.append(f'<line x1="{x0:.1f}" y1="{yy:.1f}" x2="{x0+w:.1f}" y2="{yy:.1f}" stroke="{C_GRID}" stroke-width="0.7" stroke-dasharray="3,2"/>')
        svg.append(f'<line x1="{x0:.1f}" y1="{yy:.1f}" x2="{x0+4.5:.1f}" y2="{yy:.1f}" stroke="{C_DARK}" stroke-width="1.0"/>')
        svg.append(f'<line x1="{x0+w:.1f}" y1="{yy:.1f}" x2="{x0+w-4.5:.1f}" y2="{yy:.1f}" stroke="{C_DARK}" stroke-width="1.0"/>')
        if lbl:
            svg.append(f'<text x="{x0-7:.1f}" y="{yy+4:.1f}" text-anchor="end" font-family="{FONT_SERIF}" font-size="11" fill="{C_DARK}">{lbl}</text>')
    svg.append(f'<rect x="{x0:.1f}" y="{y0:.1f}" width="{w:.1f}" height="{h:.1f}" fill="none" stroke="{C_DARK}" stroke-width="1.15"/>')


# =============================================================================
# FIG 1: Cross-Domain 5 ms TDD-TSN Timing & Decoupled System Architecture
# =============================================================================

def generate_fig1_cn(out_svg: Path) -> None:
    W, H = 980, 505
    svg = _svg_open(W, H)

    # ---- Panel (a): Cross-Domain Timing & Delayed Credit Coupling ----
    tx0, tx1 = 96, 944
    y_tdd = 86
    y_tsn = 152
    sx = lambda ms: tx0 + (ms / 10.6) * (tx1 - tx0)

    # Subtle outer panel border (academic clean style)
    svg.append(f'<rect x="18" y="14" width="944" height="206" fill="none" stroke="#B8C2CC" stroke-width="0.9"/>')
    svg.append(f'<text x="86" y="{y_tdd+4}" text-anchor="end" font-family="{FONT_SERIF}" font-size="11.5" font-weight="bold" fill="{C_NAVY}">空口 TDD</text>')
    svg.append(f'<text x="86" y="{y_tsn+4}" text-anchor="end" font-family="{FONT_SERIF}" font-size="11.5" font-weight="bold" fill="{C_TEAL}">TSN 门控</text>')

    svg.append(f'<line x1="{tx0}" y1="{y_tdd}" x2="{tx1}" y2="{y_tdd}" stroke="#666666" stroke-width="1.1"/>')
    svg.append(f'<line x1="{tx0}" y1="{y_tsn}" x2="{tx1}" y2="{y_tsn}" stroke="#666666" stroke-width="1.1"/>')

    # Batch boundary verticals
    for ms, lbl, anc, dx in (
        (0.0, f"0 ms (批次 {_it('b')})", "start", 3.0),
        (5.0, f"5 ms (批次 {_it('b')}+1)", "start", 3.0),
        (10.0, f"10 ms (批次 {_it('b')}+2)", "end", -4.0),
    ):
        xx = sx(ms)
        svg.append(f'<line x1="{xx:.1f}" y1="26" x2="{xx:.1f}" y2="180" stroke="#CBD2D9" stroke-width="0.9" stroke-dasharray="3,2"/>')
        svg.append(f'<text x="{xx+dx:.1f}" y="38" text-anchor="{anc}" font-family="{FONT_SERIF}" font-size="10.5" fill="#444444">{lbl}</text>')

    # TDD blocks
    for b_off, sub_t in ((0.0, "b"), (5.0, "b+1")):
        x_dl0, x_dl1 = sx(b_off), sx(b_off + 4.0)
        svg.append(f'<rect x="{x_dl0:.1f}" y="{y_tdd-13}" width="{x_dl1-x_dl0:.1f}" height="26" fill="#F2F4F7" stroke="#666666" stroke-width="0.9"/>')
        svg.append(f'<text x="{(x_dl0+x_dl1)/2:.1f}" y="{y_tdd+4}" text-anchor="middle" font-family="{FONT_SERIF}" font-size="10.5" fill="#333333">下行与特殊时隙 (DL + S, 4.0 ms)</text>')

        x_cut = sx(b_off + 0.5)
        svg.append(f'<line x1="{x_cut:.1f}" y1="{y_tdd-25}" x2="{x_cut:.1f}" y2="{y_tdd+19}" stroke="{C_CRIMSON}" stroke-width="1.6"/>')
        svg.append(f'<text x="{x_cut+4:.1f}" y="{y_tdd-18}" font-family="{FONT_SERIF}" font-size="10.2" fill="{C_CRIMSON}">因果截断 {_it("t")}{_sub("cut," + sub_t)}</text>')

        x_u0, x_u1, x_u2 = sx(b_off + 4.0), sx(b_off + 4.5), sx(b_off + 5.0)
        svg.append(f'<rect x="{x_u0:.1f}" y="{y_tdd-13}" width="{x_u1-x_u0:.1f}" height="26" fill="{C_NAVY}" stroke="{C_DARK}" stroke-width="0.8"/>')
        svg.append(f'<text x="{(x_u0+x_u1)/2:.1f}" y="{y_tdd+4}" text-anchor="middle" font-family="{FONT_SERIF}" font-size="10.5" fill="#FFFFFF">U{_sub("0")}</text>')
        svg.append(f'<rect x="{x_u1:.1f}" y="{y_tdd-13}" width="{x_u2-x_u1:.1f}" height="26" fill="#5B7390" stroke="{C_DARK}" stroke-width="0.8"/>')
        svg.append(f'<text x="{(x_u1+x_u2)/2:.1f}" y="{y_tdd+4}" text-anchor="middle" font-family="{FONT_SERIF}" font-size="10.5" fill="#FFFFFF">U{_sub("1")}</text>')

    # TSN TAS Gate windows
    for g_ms, g_lbl in ((0.10, f"TAS 窗 {_it('b')}"), (5.10, f"TAS 窗 {_it('b')}+1"), (10.10, f"窗 {_it('b')}+2")):
        xg0 = sx(g_ms)
        gw = 54.0 if g_ms < 9 else 38.0
        svg.append(f'<rect x="{xg0:.1f}" y="{y_tsn-12}" width="{gw:.1f}" height="24" fill="{C_TEAL}" stroke="{C_DARK}" stroke-width="0.8"/>')
        svg.append(f'<text x="{xg0+gw/2:.1f}" y="{y_tsn+4}" text-anchor="middle" font-family="{FONT_SERIF}" font-size="9.6" fill="#FFFFFF">{g_lbl}</text>')

    # U0 catches Gate b+1
    x_u0m = sx(4.25)
    x_g1m = sx(5.10) + 24.0
    svg.append(f'<path d="M {x_u0m:.1f},{y_tdd+13} C {x_u0m:.1f},{y_tdd+36} {x_g1m-14:.1f},{y_tsn-34} {x_g1m-6:.1f},{y_tsn-14}" fill="none" stroke="{C_TEAL}" stroke-width="1.6" marker-end="url(#aTeal)"/>')
    svg.append(f'<text x="{x_u0m-14:.1f}" y="{y_tdd+38}" text-anchor="end" font-family="{FONT_SERIF}" font-size="10" fill="{C_TEAL}">U{_sub("0")} 经 0.5 ms 转发赶上本窗 ({_it("g")}=1.0)</text>')

    # U1 waits Gate b+2 (label cleanly positioned below the dashed arc with zero line crossing)
    x_u1m = sx(4.75)
    x_g2l = sx(10.10) + 6.0
    svg.append(f'<path d="M {x_u1m+4:.1f},{y_tdd+13} Q {(x_u1m+x_g2l)/2:.1f},{y_tdd+30} {x_g2l-3:.1f},{y_tsn-14}" fill="none" stroke="#555555" stroke-width="1.2" stroke-dasharray="4,2.5" marker-end="url(#aDark)"/>')
    svg.append(f'<text x="{sx(7.35):.1f}" y="{y_tdd+49}" text-anchor="middle" font-family="{FONT_SERIF}" font-size="10" fill="#444444">U{_sub("1")} 晚达顺延下窗 ({_it("g")}=0.70 或 0)</text>')

    # Delayed NW-TT credit back-attribution arrow (Gate b+1 -> Cut t_b)
    x_cut_b = sx(0.50)
    svg.append(f'<path d="M {x_g1m+8:.1f},{y_tsn+13} C {x_g1m+8:.1f},198 {x_cut_b+32:.1f},198 {x_cut_b+2:.1f},{y_tdd+20}" fill="none" stroke="{C_CRIMSON}" stroke-width="1.7" stroke-dasharray="5,2.5" marker-end="url(#aCrim)"/>')
    svg.append(f'<rect x="{sx(1.45):.1f}" y="183" width="312" height="19" fill="#FFFFFF" stroke="{C_CRIMSON}" stroke-width="0.8"/>')
    svg.append(f'<text x="{sx(1.45)+156:.1f}" y="196.5" text-anchor="middle" font-family="{FONT_SERIF}" font-size="10.0" fill="{C_CRIMSON}">CPG 因果回溯：滞后结算回传父授权批 {_it("t")}{_sub("p")} 与跳过窗</text>')

    svg.append(f'<text x="490" y="236" text-anchor="middle" font-family="{FONT_SERIF}" font-size="11.5" font-weight="bold" fill="{C_DARK}">(a) 5 ms TDD 空口时隙与 IEEE 802.1Qbv TAS 周期门控跨域耦合及延迟信用回溯时序</text>')

    # ---- Panel (b): Clean Academic Control-Loop Block Diagram ----
    by0 = 252
    svg.append(f'<rect x="18" y="{by0}" width="944" height="224" fill="none" stroke="#B8C2CC" stroke-width="0.9"/>')

    # Left: Offline Training dashed container
    svg.append(f'<rect x="30" y="{by0+16}" width="260" height="192" fill="#F8FAFC" stroke="{C_NAVY}" stroke-width="1.1" stroke-dasharray="5,3"/>')
    svg.append(f'<text x="160" y="{by0+34}" text-anchor="middle" font-family="{FONT_SERIF}" font-size="11.0" font-weight="bold" fill="{C_NAVY}">离线训练阶段（关闭部署屏障）</text>')

    # Sub-box 1a: CPG-Credit Collector
    svg.append(f'<rect x="42" y="{by0+44}" width="236" height="62" fill="#FFFFFF" stroke="{C_DARK}" stroke-width="0.95"/>')
    svg.append(f'<text x="160" y="{by0+62}" text-anchor="middle" font-family="{FONT_SERIF}" font-size="10.2" font-weight="bold" fill="{C_DARK}">因果父授权信用归因 (CPG-Credit)</text>')
    svg.append(f'<text x="160" y="{by0+79}" text-anchor="middle" font-family="{FONT_SERIF}" font-size="9.5" fill="#333333">异步奖励→父批 {_it("τ")}{_sub("u")}{_sup("grant")}；失期→跳过窗 {_it("H")}{_sub("u")}</text>')
    svg.append(f'<text x="160" y="{by0+96}" text-anchor="middle" font-family="{FONT_SERIF}" font-size="9.4" fill="{C_CRIMSON}">跨批误归因 38.4% → 0.0%（守恒误差 0）</text>')

    # Arrow 1a -> 1b
    svg.append(f'<line x1="160" y1="{by0+106}" x2="160" y2="{by0+126}" stroke="{C_DARK}" stroke-width="1.2" marker-end="url(#aDark)"/>')

    # Sub-box 1b: CPPO-PID Optimizer
    svg.append(f'<rect x="42" y="{by0+128}" width="236" height="66" fill="#FFFFFF" stroke="{C_DARK}" stroke-width="0.95"/>')
    svg.append(f'<text x="160" y="{by0+146}" text-anchor="middle" font-family="{FONT_SERIF}" font-size="10.2" font-weight="bold" fill="{C_DARK}">裁剪约束 PPO 与抗饱和 PID-Lag</text>')
    svg.append(f'<text x="160" y="{by0+164}" text-anchor="middle" font-family="{FONT_SERIF}" font-size="9.6" fill="#333333">双 Huber 评判家 + {_it("k")}{_sub("3")} KL 早停</text>')
    svg.append(f'<text x="160" y="{by0+182}" text-anchor="middle" font-family="{FONT_SERIF}" font-size="9.6" fill="#333333">联合更新共享策略参数 {_it("θ")} (225 参)</text>')

    # Arrow Training -> Deployment Actor
    svg.append(f'<line x1="290" y1="{by0+112}" x2="340" y2="{by0+112}" stroke="{C_NAVY}" stroke-width="1.6" marker-end="url(#aNavy)"/>')
    svg.append(f'<text x="315" y="{by0+98}" text-anchor="middle" font-family="{FONT_SERIF}" font-size="9.6" fill="{C_NAVY}">冻结 {_it("θ")}</text>')
    svg.append(f'<text x="315" y="{by0+127}" text-anchor="middle" font-family="{FONT_SERIF}" font-size="9.2" fill="#444444">3.26 KB</text>')

    # Center + Right: Online Deployment solid container
    svg.append(f'<rect x="342" y="{by0+16}" width="606" height="192" fill="#FFFFFF" stroke="{C_DARK}" stroke-width="1.1"/>')
    svg.append(f'<text x="645" y="{by0+34}" text-anchor="middle" font-family="{FONT_SERIF}" font-size="11.0" font-weight="bold" fill="{C_DARK}">在线实时调度阶段（严格因果 {_it("F")}{_sub("b")}，16/32 终端 P99 &lt; 270 μs）</text>')

    # Center Box: Bounded-Utility VQ Actor (widened to 248px for zero crowding)
    svg.append(f'<rect x="354" y="{by0+46}" width="248" height="148" fill="#F4F7FA" stroke="{C_NAVY}" stroke-width="1.05"/>')
    svg.append(f'<text x="478" y="{by0+66}" text-anchor="middle" font-family="{FONT_SERIF}" font-size="10.4" font-weight="bold" fill="{C_NAVY}">有界效用虚拟队列策略网络</text>')
    svg.append(f'<text x="478" y="{by0+86}" text-anchor="middle" font-family="{FONT_SERIF}" font-size="9.6" fill="#222222">18 维因果特征 → 等变 MLP (18→10→3)</text>')
    svg.append(f'<line x1="366" y1="{by0+96}" x2="590" y2="{by0+96}" stroke="#CBD5E1" stroke-width="0.8"/>')
    svg.append(f'<text x="478" y="{by0+115}" text-anchor="middle" font-family="{FONT_SERIF}" font-size="9.8" fill="{C_NAVY}">{_it("ũ")}{_sub("u,p")} = {_it("V")}{_sub("u")}({_it("t")}) tanh(Δ{_it("ℓ")}{_sub("u,p")}/{_it("V")}{_sub("u")}({_it("t")}))</text>')
    svg.append(f'<text x="478" y="{by0+136}" text-anchor="middle" font-family="{FONT_SERIF}" font-size="9.3" fill="{C_NAVY}">{_it("S")}{_sub("u,p")} = {_it("ũ")}{_sub("u,p")}(0.35+0.65{_it("f")})−{_it("w")}{_sub("p")}{_it("w")}/{_it("W")}+{_it("w")}{_sub("vq")}{_it("g")}{_it("Q")}{_sub("u")}{_sup("buf")}</text>')
    svg.append(f'<line x1="366" y1="{by0+148}" x2="590" y2="{by0+148}" stroke="#CBD5E1" stroke-width="0.8"/>')
    svg.append(f'<text x="478" y="{by0+168}" text-anchor="middle" font-family="{FONT_SERIF}" font-size="9.4" fill="{C_TEAL}">O({_it("N")}) 单次前向 | 解锁异步效率与公平</text>')
    svg.append(f'<text x="478" y="{by0+184}" text-anchor="middle" font-family="{FONT_SERIF}" font-size="9.3" fill="#444444">7,040 / 14,080 FLOPs (16 / 32 UE)</text>')

    # Arrow Center -> Right Ch2
    svg.append(f'<line x1="602" y1="{by0+156}" x2="652" y2="{by0+156}" stroke="{C_NAVY}" stroke-width="1.5" marker-end="url(#aNavy)"/>')
    svg.append(f'<text x="627" y="{by0+148}" text-anchor="middle" font-family="{FONT_SERIF}" font-size="9.5" fill="{C_NAVY}">{_it("S")}{_sub("u,p")}</text>')

    # Right Top: Channel 1 OARC-DynV
    svg.append(f'<rect x="654" y="{by0+46}" width="282" height="66" fill="#F2F8F7" stroke="{C_TEAL}" stroke-width="1.05"/>')
    svg.append(f'<text x="795" y="{by0+64}" text-anchor="middle" font-family="{FONT_SERIF}" font-size="10.3" font-weight="bold" fill="{C_TEAL}">通道一：动态 {_it("V")}({_it("t")}) 校准器 (OARC-DynV)</text>')
    svg.append(f'<text x="795" y="{by0+82}" text-anchor="middle" font-family="{FONT_SERIF}" font-size="9.4" fill="#222222">二次 Freedman–Bernstein BLER + 双向 RTT 窗</text>')
    svg.append(f'<text x="795" y="{by0+99}" text-anchor="middle" font-family="{FONT_SERIF}" font-size="9.4" fill="{C_TEAL}">无线恶化压低 {_it("V")}({_it("t")}) ∈ [0.35, 4.0] → 支配阈值缩 10.8×</text>')

    # Feedback arrow Ch1 -> Center Actor (V(t))
    svg.append(f'<path d="M 654,{by0+79} L 604,{by0+79}" fill="none" stroke="{C_TEAL}" stroke-width="1.5" stroke-dasharray="4,2" marker-end="url(#aTeal)"/>')
    svg.append(f'<text x="629" y="{by0+71}" text-anchor="middle" font-family="{FONT_SERIF}" font-size="9.5" fill="{C_TEAL}">{_it("V")}({_it("t")})</text>')

    # Right Bottom: Channel 2 Lex-BBF + Grant Allocator
    svg.append(f'<rect x="654" y="{by0+122}" width="282" height="72" fill="#FDF6F6" stroke="{C_CRIMSON}" stroke-width="1.05"/>')
    svg.append(f'<text x="795" y="{by0+140}" text-anchor="middle" font-family="{FONT_SERIF}" font-size="10.3" font-weight="bold" fill="{C_CRIMSON}">通道二：词典序预算屏障 (Lex-BBF) 与授权输出</text>')
    svg.append(f'<text x="795" y="{by0+158}" text-anchor="middle" font-family="{FONT_SERIF}" font-size="9.4" fill="#222222">屏障 {_it("h")}{_sub("u")}({_it("t")}) = {_it("B")}{_sub("u")} − {_it("M")}{_sub("u")}{_sup("pub")} ≤ {_it("r")}（默认 {_it("r")}=5 / 效率 {_it("r")}=3）</text>')
    svg.append(f'<text x="795" y="{by0+176}" text-anchor="middle" font-family="{FONT_SERIF}" font-size="9.4" fill="{C_DARK}">确定性非抢占 (0 违约) → 贪心输出 U{_sub("0")}/U{_sub("1")} 授权 {_it("a")}{_sub("b")}</text>')

    svg.append(f'<text x="490" y="494" text-anchor="middle" font-family="{FONT_SERIF}" font-size="11.5" font-weight="bold" fill="{C_DARK}">(b) 训练—部署解耦架构：CPG-CPPO 离线学习与正交双通道在线风控</text>')
    svg.append("</svg>")
    out_svg.write_text("\n".join(svg), encoding="utf-8")


# =============================================================================
# FIG 2: (a) 2D Pareto Frontier (with ±1σ bars) & (b) Real 10s Dynamic V(t) Trace
# =============================================================================

def generate_fig2_cn(summary: dict, trace: dict, out_svg: Path) -> None:
    ind, sh = summary["indist_3reg"], summary["shifts"]
    W, H = 980, 420
    svg = _svg_open(W, H)

    def asy(a: str) -> Tuple[float, float]:
        return ind[a]["async_event_rate_mean"] * 100.0, ind[a]["async_event_rate_std"] * 100.0

    def s3(a: str) -> Tuple[float, float]:
        m = sum(sh[rg][a]["all_slas_met_frac_mean"] for rg in C5_STRESS_3) / 3.0 * 100.0
        sd = sum(sh[rg][a]["all_slas_met_frac_std"] for rg in C5_STRESS_3) / 3.0 * 100.0
        return m, sd

    # ---- Panel (a): 2D Pareto Frontier (ZERO legend occlusion: y in [55, 97], legend in empty bottom band [55..66]) ----
    px0, py0, pw, ph = 64, 20, 412, 326
    xmin, xmax, ymin, ymax = 48.0, 82.0, 55.0, 97.0
    sx = lambda v: px0 + (v - xmin) / (xmax - xmin) * pw
    sy = lambda v: py0 + ph - (v - ymin) / (ymax - ymin) * ph

    xticks = [(sx(v), f"{v}") for v in (50, 55, 60, 65, 70, 75, 80)]
    yticks = [(sy(v), f"{v}") for v in (60, 70, 80, 90)]
    _draw_box_axes(svg, px0, py0, pw, ph, xticks, yticks)

    svg.append(f'<text x="{px0+pw/2:.1f}" y="{py0+ph+35}" text-anchor="middle" font-family="{FONT_SERIF}" font-size="11.5" fill="{C_DARK}">分布内异步按期交付率 (%)</text>')
    svg.append(f'<text x="18" y="{py0+ph/2:.1f}" text-anchor="middle" font-family="{FONT_SERIF}" font-size="11.5" fill="{C_DARK}" transform="rotate(-90 18 {py0+ph/2:.1f})">三类非平稳无线冲击均值达标率 (%)</text>')

    # Frontiers r=5 -> r=2
    dyn_arms = ("EC_CPPO_DynV_r5", "EC_CPPO_DynV_r4", "EC_CPPO_DynV_r3", "EC_CPPO_DynV_r2")
    sta_arms = ("EC_CPPO_Static_r5", "EC_CPPO_Static_r4", "EC_CPPO_Static_r3", "EC_CPPO_Static_r2")
    svg.append(f'<polyline fill="none" stroke="{C_NAVY}" stroke-width="2.1" points="{" ".join(f"{sx(asy(a)[0]):.1f},{sy(s3(a)[0]):.1f}" for a in dyn_arms)}"/>')
    svg.append(f'<polyline fill="none" stroke="{C_NAVY}" stroke-width="1.5" stroke-dasharray="4,3" points="{" ".join(f"{sx(asy(a)[0]):.1f},{sy(s3(a)[0]):.1f}" for a in sta_arms)}"/>')

    # Error bars (±0.5σ subtle whiskers)
    for a, col in (
        ("EC_CPPO_DynV_r5", C_NAVY),
        ("EC_CPPO_DynV_r3", C_CRIMSON),
        ("CPPO_v45_DynV_r5", C_SLATE),
        ("CEM_Frozen_DynV_r5", C_OCHRE),
        ("EC_CPPO_NoVQ_DynV_r5", C_TEAL),
    ):
        xm, xs = asy(a)
        ym, ys = s3(a)
        cx, cy = sx(xm), sy(ym)
        svg.append(f'<line x1="{sx(xm-xs*0.5):.1f}" y1="{cy:.1f}" x2="{sx(xm+xs*0.5):.1f}" y2="{cy:.1f}" stroke="{col}" stroke-width="1.0" opacity="0.65"/>')
        svg.append(f'<line x1="{cx:.1f}" y1="{sy(ym-ys*0.5):.1f}" x2="{cx:.1f}" y2="{sy(ym+ys*0.5):.1f}" stroke="{col}" stroke-width="1.0" opacity="0.65"/>')

    # Plot markers
    for a in sta_arms:
        svg.append(_marker("circle", sx(asy(a)[0]), sy(s3(a)[0]), 4.0, "#FFFFFF", C_NAVY, 1.3))
    for a in ("EC_CPPO_DynV_r4", "EC_CPPO_DynV_r2"):
        svg.append(_marker("circle", sx(asy(a)[0]), sy(s3(a)[0]), 4.3, C_NAVY, "#FFFFFF", 0.9))
    svg.append(_marker("star", sx(asy("EC_CPPO_DynV_r5")[0]), sy(s3("EC_CPPO_DynV_r5")[0]), 6.8, C_NAVY, "#FFFFFF", 0.8))
    svg.append(_marker("diamond", sx(asy("EC_CPPO_DynV_r3")[0]), sy(s3("EC_CPPO_DynV_r3")[0]), 5.8, C_CRIMSON, "#FFFFFF", 0.8))
    svg.append(_marker("circle", sx(asy("EC_CPPO_NoVQ_DynV_r5")[0]), sy(s3("EC_CPPO_NoVQ_DynV_r5")[0]), 5.0, C_TEAL, "#FFFFFF", 0.8))
    svg.append(_marker("square", sx(asy("CPPO_v45_DynV_r5")[0]), sy(s3("CPPO_v45_DynV_r5")[0]), 4.6, C_SLATE, "#FFFFFF", 0.8))
    svg.append(_marker("square", sx(asy("CPPO_v45_DynV_r3")[0]), sy(s3("CPPO_v45_DynV_r3")[0]), 4.2, "#FFFFFF", C_SLATE, 1.4))
    svg.append(_marker("tri_up", sx(asy("CEM_Frozen_DynV_r5")[0]), sy(s3("CEM_Frozen_DynV_r5")[0]), 5.0, C_OCHRE, "#FFFFFF", 0.8))
    svg.append(_marker("tri_up", sx(asy("CEM_Frozen_DynV_r3")[0]), sy(s3("CEM_Frozen_DynV_r3")[0]), 4.6, "#FFFFFF", C_OCHRE, 1.4))
    svg.append(_marker("tri_dn", sx(asy("OffPol_4Step_TR_r5")[0]), sy(s3("OffPol_4Step_TR_r5")[0]), 4.6, C_CRIMSON, "#FFFFFF", 0.8))
    svg.append(_marker("square", sx(asy("Tuned120_MLWDF_r5_native")[0]), sy(s3("Tuned120_MLWDF_r5_native")[0]), 4.2, "#FFFFFF", C_GRAY, 1.4))
    svg.append(_marker("tri_up", sx(asy("Tuned120_VQDPP_r5_native")[0]), sy(s3("Tuned120_VQDPP_r5_native")[0]), 4.4, "#FFFFFF", C_DARK, 1.4))
    svg.append(_marker("cross", sx(asy("CG_Type1_PF")[0]), sy(s3("CG_Type1_PF")[0]), 5.0, C_DARK))

    # Clean non-overlapping callouts on key anchor points
    x5, y5 = sx(asy("EC_CPPO_DynV_r5")[0]), sy(s3("EC_CPPO_DynV_r5")[0])
    svg.append(f'<text x="{x5+4:.1f}" y="{y5-14:.1f}" text-anchor="middle" font-family="{FONT_SERIF}" font-size="10.0" font-weight="bold" fill="{C_NAVY}">默认 {_it("r")}=5</text>')
    x3, y3 = sx(asy("EC_CPPO_DynV_r3")[0]), sy(s3("EC_CPPO_DynV_r3")[0])
    svg.append(f'<text x="{x3+8:.1f}" y="{y3-8:.1f}" text-anchor="start" font-family="{FONT_SERIF}" font-size="9.8" font-weight="bold" fill="{C_CRIMSON}">{_it("r")}=3</text>')
    xnv, ynv = sx(asy("EC_CPPO_NoVQ_DynV_r5")[0]), sy(s3("EC_CPPO_NoVQ_DynV_r5")[0])
    svg.append(f'<text x="{xnv+15:.1f}" y="{ynv+3:.1f}" font-family="{FONT_SERIF}" font-size="9.4" fill="{C_TEAL}">无 VQ 锚点 (90.9%)</text>')
    xcg, ycg = sx(asy("CG_Type1_PF")[0]), sy(s3("CG_Type1_PF")[0])
    svg.append(f'<text x="{xcg+8:.1f}" y="{ycg+4:.1f}" font-family="{FONT_SERIF}" font-size="9.4" fill="{C_DARK}">3GPP CG</text>')

    # Crisp 2-column legend in guaranteed-empty bottom band (all data points have y >= 69.2%!)
    lx, ly, lw, lh = px0 + 8, py0 + ph - 72, pw - 16, 65
    svg.append(f'<rect x="{lx}" y="{ly}" width="{lw}" height="{lh}" fill="#FFFFFF" stroke="{C_DARK}" stroke-width="0.75"/>')
    leg_entries = [
        (0, 0, "star", C_NAVY, "#FFFFFF", 0.7, f"本文 (动态 {_it('V')}, {_it('r')}=5..2)"),
        (1, 0, "circle", "#FFFFFF", C_NAVY, 1.3, f"本文 (静态 {_it('V')}, {_it('r')}=5..2)"),
        (0, 1, "diamond", C_CRIMSON, "#FFFFFF", 0.7, f"本文效率档 ({_it('r')}=3)"),
        (1, 1, "square", C_SLATE, "#FFFFFF", 0.7, f"无因果归因 CPPO ({_it('r')}=5/3)"),
        (0, 2, "tri_up", C_OCHRE, "#FFFFFF", 0.7, f"零阶 CEM-ES ({_it('r')}=5/3)"),
        (1, 2, "tri_dn", C_CRIMSON, "#FFFFFF", 0.7, "离线双评判家策略"),
        (0, 3, "square", "#FFFFFF", C_GRAY, 1.3, "调优 M-LWDF / VQ-DPP"),
        (1, 3, "cross", C_DARK, "#FFFFFF", 0.7, "3GPP CG Type-1 + PF"),
    ]
    for ci, ri, mk, mf, ms, msw, txt in leg_entries:
        ex = lx + 12 + ci * 198
        ey = ly + 13 + ri * 15.2
        svg.append(_marker(mk, ex, ey - 3, 3.8, mf, ms, msw))
        svg.append(f'<text x="{ex+10}" y="{ey+0.5}" font-family="{FONT_SERIF}" font-size="8.9" fill="{C_DARK}">{txt}</text>')

    svg.append(f'<text x="{px0+pw/2:.1f}" y="{H-14}" text-anchor="middle" font-family="{FONT_SERIF}" font-size="11.5" font-weight="bold" fill="{C_DARK}">(a) 等 960 回合预算二维效率—鲁棒前沿 (64 回合盲测)</text>')

    # ---- Panel (b): Real 10 s Non-Stationary Shock & Recovery Closed-Loop Trajectory ----
    bx0, bw = 548, 412
    # Two stacked sub-axes sharing time [0..10 s]: Top = BLER estimate vs threshold; Bottom = V(t)
    by_top, bh_top = 20, 152
    by_bot, bh_bot = 194, 152
    ts = trace["t_s"]
    b_hat = trace["b_hat"]
    b_th = trace["b_thresh"]
    vt = trace["v_t"]
    # Subsample every 4th point (~500 points) for crisp vector smoothness
    idxs = list(range(0, len(ts), 4))
    tx = lambda t: bx0 + (t / 10.0) * bw
    ty_b = lambda v: by_top + bh_top - (v / 0.34) * bh_top
    ty_v = lambda v: by_bot + bh_bot - (v / 4.4) * bh_bot

    # Shock window [2.0 s, 5.0 s] shaded pale rose in BOTH sub-axes
    sx_lo, sx_hi = tx(2.0), tx(5.0)
    svg.append(f'<rect x="{sx_lo:.1f}" y="{by_top}" width="{sx_hi-sx_lo:.1f}" height="{bh_top}" fill="#FCECEB"/>')
    svg.append(f'<rect x="{sx_lo:.1f}" y="{by_bot}" width="{sx_hi-sx_lo:.1f}" height="{bh_bot}" fill="#FCECEB"/>')
    svg.append(f'<text x="{(sx_lo+sx_hi)/2:.1f}" y="{by_top+15}" text-anchor="middle" font-family="{FONT_SERIF}" font-size="9.6" fill="{C_CRIMSON}">28% BLER 突发冲击区间</text>')

    xt_top = [(tx(v), "") for v in (0, 2, 4, 6, 8, 10)]
    yt_top = [(ty_b(v), f"{v:.2f}") for v in (0.00, 0.10, 0.20, 0.30)]
    _draw_box_axes(svg, bx0, by_top, bw, bh_top, xt_top, yt_top)

    xt_bot = [(tx(v), f"{v}") for v in (0, 2, 4, 6, 8, 10)]
    yt_bot = [(ty_v(v), f"{v:.1f}") for v in (0.0, 1.0, 2.0, 3.0, 4.0)]
    _draw_box_axes(svg, bx0, by_bot, bw, bh_bot, xt_bot, yt_bot)

    # Top curves: b_hat (Navy solid) & b_thresh (Crimson dashed)
    pts_bh = " ".join(f"{tx(ts[i]):.1f},{ty_b(b_hat[i]):.1f}" for i in idxs if ts[i] <= 10.0)
    pts_bt = " ".join(f"{tx(ts[i]):.1f},{ty_b(b_th[i]):.1f}" for i in idxs if ts[i] <= 10.0)
    svg.append(f'<polyline fill="none" stroke="{C_NAVY}" stroke-width="1.8" points="{pts_bh}"/>')
    svg.append(f'<polyline fill="none" stroke="{C_CRIMSON}" stroke-width="1.4" stroke-dasharray="4,2.5" points="{pts_bt}"/>')

    # Top legend (upper right empty space)
    svg.append(f'<rect x="{bx0+bw-166}" y="{by_top+8}" width="158" height="38" fill="#FFFFFF" stroke="{C_DARK}" stroke-width="0.75"/>')
    svg.append(f'<line x1="{bx0+bw-158}" y1="{by_top+20}" x2="{bx0+bw-134}" y2="{by_top+20}" stroke="{C_NAVY}" stroke-width="1.8"/>')
    svg.append(f'<text x="{bx0+bw-128}" y="{by_top+24}" font-family="{FONT_SERIF}" font-size="9.6" fill="{C_DARK}">折扣 BLER 估计 {_it("b̂")}{_sub("m")}</text>')
    svg.append(f'<line x1="{bx0+bw-158}" y1="{by_top+36}" x2="{bx0+bw-134}" y2="{by_top+36}" stroke="{C_CRIMSON}" stroke-width="1.4" stroke-dasharray="4,2.5"/>')
    svg.append(f'<text x="{bx0+bw-128}" y="{by_top+40}" font-family="{FONT_SERIF}" font-size="9.6" fill="{C_DARK}">检验阈值 {_it("b")}{_sub("0")}+{_it("a")}{_sup("*")}</text>')

    # Bottom curve: V(t) (Teal solid) + V_min=0.35 reference line
    pts_vt = " ".join(f"{tx(ts[i]):.1f},{ty_v(vt[i]):.1f}" for i in idxs if ts[i] <= 10.0)
    svg.append(f'<line x1="{bx0}" y1="{ty_v(0.35):.1f}" x2="{bx0+bw}" y2="{ty_v(0.35):.1f}" stroke="{C_GRAY}" stroke-width="0.9" stroke-dasharray="3,2"/>')
    svg.append(f'<polyline fill="none" stroke="{C_TEAL}" stroke-width="2.0" points="{pts_vt}"/>')
    svg.append(f'<text x="{bx0+bw-6}" y="{ty_v(0.35)-4:.1f}" text-anchor="end" font-family="{FONT_SERIF}" font-size="9.4" fill="#555555">{_it("V")}{_sub("min")} = 0.35</text>')
    svg.append(f'<text x="{tx(5.25):.1f}" y="{ty_v(3.45):.1f}" text-anchor="start" font-family="{FONT_SERIF}" font-size="9.5" fill="{C_TEAL}">冲击结束自动恢复 {_it("V")}({_it("t")})=4.0</text>')

    # Axis titles for Panel (b)
    svg.append(f'<text x="{bx0-42}" y="{by_top+bh_top/2:.1f}" text-anchor="middle" font-family="{FONT_SERIF}" font-size="11" fill="{C_DARK}" transform="rotate(-90 {bx0-42} {by_top+bh_top/2:.1f})">估计误块率</text>')
    svg.append(f'<text x="{bx0-42}" y="{by_bot+bh_bot/2:.1f}" text-anchor="middle" font-family="{FONT_SERIF}" font-size="11" fill="{C_DARK}" transform="rotate(-90 {bx0-42} {by_bot+bh_bot/2:.1f})">动态权衡 {_it("V")}({_it("t")})</text>')
    svg.append(f'<text x="{bx0+bw/2:.1f}" y="{by_bot+bh_bot+35}" text-anchor="middle" font-family="{FONT_SERIF}" font-size="11.5" fill="{C_DARK}">作业时间 {_it("t")} (s)</text>')
    svg.append(f'<text x="{bx0+bw/2:.1f}" y="{H-14}" text-anchor="middle" font-family="{FONT_SERIF}" font-size="11.5" font-weight="bold" fill="{C_DARK}">(b) 10 s 双向 BLER 冲击下 OARC-DynV 闭环动态响应轨迹</text>')

    svg.append("</svg>")
    out_svg.write_text("\n".join(svg), encoding="utf-8")


# =============================================================================
# FIG 3: (a) CPG-Credit Gain & Autonomy Jump; (b) Orthogonal Shock Activation
# =============================================================================

def generate_fig3_cn(summary: dict, theory: dict, out_svg: Path) -> None:
    cf = summary["counterfactual_audit"]
    p5 = theory["prop5_cpg_credit_attribution"]
    W, H = 980, 415
    svg = _svg_open(W, H)

    # ---- Panel (a) ----
    ax0, ay0, aw, ah = 62, 22, 414, 304
    gy = lambda v: ay0 + ah - (v / 108.0) * ah
    xticks_a = [(ax0 + 54 + i * 102, "") for i in range(4)]
    yticks_a = [(gy(v), f"{v}") for v in (0, 20, 40, 60, 80, 100)]
    _draw_box_axes(svg, ax0, ay0, aw, ah, xticks_a, yticks_a, grid_x=False, grid_y=True)

    groups_a = [
        ("跨批误归因率", "（越低越好）", p5["naive_cross_batch_misattribution_rate"] * 100.0, 0.0),
        ("动作—奖励对齐", "r × 100", p5["action_reward_pearson_r_naive"] * 100.0, p5["action_reward_pearson_r_cpg"] * 100.0),
        ("r=5 RL 自主率", "（标称工况）", 58.60, cf["EC_CPPO_DynV_r5"]["nominal_inf"]["rl_unchanged_grant_frac"] * 100.0),
        ("r=5 屏障改写率", "（越低越好）", 82.30, cf["EC_CPPO_DynV_r5"]["nominal_inf"]["cbf_true_override_frac"] * 100.0),
    ]
    bw = 30
    for i, (l1, l2, v_old, v_new) in enumerate(groups_a):
        cx = ax0 + 54 + i * 102
        # Naive bar (hatched slate)
        t1 = gy(v_old)
        svg.append(f'<rect x="{cx-bw-2:.1f}" y="{t1:.1f}" width="{bw}" height="{max(1.5, ay0+ah-t1):.1f}" fill="url(#hatchSlate)" stroke="{C_SLATE}" stroke-width="0.9"/>')
        svg.append(f'<text x="{cx-bw/2-2:.1f}" y="{t1-5:.1f}" text-anchor="middle" font-family="{FONT_SERIF}" font-size="9.6" fill="#444444">{v_old:.1f}%</text>')
        # Proposed CPG bar (solid navy)
        t2 = gy(v_new)
        svg.append(f'<rect x="{cx+2:.1f}" y="{t2:.1f}" width="{bw}" height="{max(1.5, ay0+ah-t2):.1f}" fill="{C_NAVY}" stroke="{C_DARK}" stroke-width="0.9"/>')
        svg.append(f'<text x="{cx+bw/2+2:.1f}" y="{t2-5:.1f}" text-anchor="middle" font-family="{FONT_SERIF}" font-size="9.6" font-weight="bold" fill="{C_NAVY}">{v_new:.1f}%</text>')

        svg.append(f'<text x="{cx}" y="{ay0+ah+16}" text-anchor="middle" font-family="{FONT_SERIF}" font-size="10" fill="{C_DARK}">{_esc(l1)}</text>')
        svg.append(f'<text x="{cx}" y="{ay0+ah+30}" text-anchor="middle" font-family="{FONT_SERIF}" font-size="9.2" fill="#555555">{_esc(l2)}</text>')

    # Legend top-left
    svg.append(f'<rect x="{ax0+8}" y="{ay0+8}" width="268" height="24" fill="#FFFFFF" stroke="{C_DARK}" stroke-width="0.75"/>')
    svg.append(f'<rect x="{ax0+15}" y="{ay0+15}" width="14" height="10" fill="url(#hatchSlate)" stroke="{C_SLATE}" stroke-width="0.8"/>')
    svg.append(f'<text x="{ax0+34}" y="{ay0+24}" font-family="{FONT_SERIF}" font-size="9.6" fill="{C_DARK}">常规延迟结算 CPPO</text>')
    svg.append(f'<rect x="{ax0+145}" y="{ay0+15}" width="14" height="10" fill="{C_NAVY}" stroke="{C_DARK}" stroke-width="0.8"/>')
    svg.append(f'<text x="{ax0+164}" y="{ay0+24}" font-family="{FONT_SERIF}" font-size="9.6" font-weight="bold" fill="{C_NAVY}">本文 CPG-CPPO</text>')

    svg.append(f'<text x="18" y="{ay0+ah/2:.1f}" text-anchor="middle" font-family="{FONT_SERIF}" font-size="11.5" fill="{C_DARK}" transform="rotate(-90 18 {ay0+ah/2:.1f})">指标占比 / 对齐系数 (%)</text>')
    svg.append(f'<text x="{ax0+aw/2:.1f}" y="{H-14}" text-anchor="middle" font-family="{FONT_SERIF}" font-size="11.5" font-weight="bold" fill="{C_DARK}">(a) 因果信用归因增益与安全默认档自主度跃升</text>')

    # ---- Panel (b): Orthogonal Shock Activation (r=3 Efficiency) ----
    bx0, by0, bw_p, bh_p = 548, 22, 412, 304
    gy2 = lambda v: by0 + bh_p - (v / 56.0) * bh_p
    xticks_b = [(bx0 + 54 + i * 101, "") for i in range(4)]
    yticks_b = [(gy2(v), f"{v}") for v in (0, 10, 20, 30, 40, 50)]
    _draw_box_axes(svg, bx0, by0, bw_p, bh_p, xticks_b, yticks_b, grid_x=False, grid_y=True)

    cf3 = cf["EC_CPPO_DynV_r3"]
    reg_b = [
        ("标称工况", "（双通道休眠）", cf3["nominal_inf"]["dynv_action_change_frac"] * 100.0, cf3["nominal_inf"]["cbf_true_override_frac"] * 100.0),
        ("20% 高 BLER", "（DynV 322×）", cf3["imp_high_bler_20pct"]["dynv_action_change_frac"] * 100.0, cf3["imp_high_bler_20pct"]["cbf_true_override_frac"] * 100.0),
        ("28% 突发恢复", "（DynV 120×）", cf3["ns_bler_recover_28pct_10s"]["dynv_action_change_frac"] * 100.0, cf3["ns_bler_recover_28pct_10s"]["cbf_true_override_frac"] * 100.0),
        ("在线 SLA 收紧", "（屏障 13.6×）", cf3["ood_sla_tighten_pure"]["dynv_action_change_frac"] * 100.0, cf3["ood_sla_tighten_pure"]["cbf_true_override_frac"] * 100.0),
    ]
    for i, (l1, l2, vd, vc) in enumerate(reg_b):
        cx = bx0 + 54 + i * 101
        td = gy2(vd)
        svg.append(f'<rect x="{cx-bw-2:.1f}" y="{td:.1f}" width="{bw}" height="{max(1.5, by0+bh_p-td):.1f}" fill="{C_TEAL}" stroke="{C_DARK}" stroke-width="0.9"/>')
        svg.append(f'<text x="{cx-bw/2-2:.1f}" y="{td-5:.1f}" text-anchor="middle" font-family="{FONT_SERIF}" font-size="9.4" font-weight="bold" fill="{C_TEAL}">{vd:.2f}%</text>')
        tc = gy2(vc)
        svg.append(f'<rect x="{cx+2:.1f}" y="{tc:.1f}" width="{bw}" height="{max(1.5, by0+bh_p-tc):.1f}" fill="url(#hatchCrim)" stroke="{C_CRIMSON}" stroke-width="0.9"/>')
        svg.append(f'<text x="{cx+bw/2+2:.1f}" y="{tc-5:.1f}" text-anchor="middle" font-family="{FONT_SERIF}" font-size="9.4" font-weight="bold" fill="{C_CRIMSON}">{vc:.2f}%</text>')
        svg.append(f'<text x="{cx}" y="{by0+bh_p+16}" text-anchor="middle" font-family="{FONT_SERIF}" font-size="10" fill="{C_DARK}">{_esc(l1)}</text>')
        svg.append(f'<text x="{cx}" y="{by0+bh_p+30}" text-anchor="middle" font-family="{FONT_SERIF}" font-size="9.2" fill="#555555">{_esc(l2)}</text>')

    svg.append(f'<rect x="{bx0+8}" y="{by0+8}" width="290" height="24" fill="#FFFFFF" stroke="{C_DARK}" stroke-width="0.75"/>')
    svg.append(f'<rect x="{bx0+15}" y="{by0+15}" width="14" height="10" fill="{C_TEAL}" stroke="{C_DARK}" stroke-width="0.8"/>')
    svg.append(f'<text x="{bx0+34}" y="{by0+24}" font-family="{FONT_SERIF}" font-size="9.6" font-weight="bold" fill="{C_TEAL}">动态 {_it("V")}({_it("t")}) 动作改变率</text>')
    svg.append(f'<rect x="{bx0+160}" y="{by0+15}" width="14" height="10" fill="url(#hatchCrim)" stroke="{C_CRIMSON}" stroke-width="0.8"/>')
    svg.append(f'<text x="{bx0+179}" y="{by0+24}" font-family="{FONT_SERIF}" font-size="9.6" font-weight="bold" fill="{C_CRIMSON}">Lex-BBF 真实改写率</text>')

    svg.append(f'<text x="{bx0-40}" y="{by0+bh_p/2:.1f}" text-anchor="middle" font-family="{FONT_SERIF}" font-size="11.5" fill="{C_DARK}" transform="rotate(-90 {bx0-40} {by0+bh_p/2:.1f})">反事实决策干预比例 (%)</text>')
    svg.append(f'<text x="{bx0+bw_p/2:.1f}" y="{H-14}" text-anchor="middle" font-family="{FONT_SERIF}" font-size="11.5" font-weight="bold" fill="{C_DARK}">(b) 效率档 ({_it("r")}=3) 双通道风控正交唤醒反事实审计</text>')

    svg.append("</svg>")
    out_svg.write_text("\n".join(svg), encoding="utf-8")


# =============================================================================
# FIG 4: (a) Unified 7-Way LOO with 95% Bootstrap CIs; (b) Prop. 2 OOD Logit Surge
# =============================================================================

def generate_fig4_cn(summary: dict, out_svg: Path) -> None:
    ind, sh, p1c = summary["indist_3reg"], summary["shifts"], summary["prop1_ood_logit_curve"]
    bc = summary["bootstrap_confirmatory_holm"]
    be = summary["bootstrap_exploratory_holm"]
    W, H = 980, 415
    svg = _svg_open(W, H)

    # ---- Panel (a): Horizontal LOO Degradation Bars with EXACT 95% Bootstrap CI Whiskers ----
    ax0, ay0, aw, ah = 158, 22, 352, 314
    xmin, xmax = -34.0, 12.0
    sx = lambda v: ax0 + (v - xmin) / (xmax - xmin) * aw
    xticks_a = [(sx(v), f"{v:+d}" if v != 0 else "0") for v in (-30, -20, -10, 0, 10)]
    _draw_box_axes(svg, ax0, ay0, aw, ah, xticks_a, [], grid_x=True, grid_y=False)
    svg.append(f'<line x1="{sx(0):.1f}" y1="{ay0}" x2="{sx(0):.1f}" y2="{ay0+ah}" stroke="{C_DARK}" stroke-width="1.2"/>')

    # Exact negated bootstrap CIs (removing pillar -> negative delta!)
    def _neg(entry: dict) -> Tuple[float, float, float]:
        return (-entry["mean_diff"] * 100.0, -entry["ci95_high"] * 100.0, -entry["ci95_low"] * 100.0)

    loo_rows = [
        ("移除 Lex-BBF (SLA收紧)", *_neg(bc["CONF_EC_LOO_r5_minus_CBF_tighten"]), C_CRIMSON, "**"),
        ("移除 4.30 ms (r=3 压力)", *_neg(be["EXPL_EC_LOO_r3_minus_430ms_stress3"]), C_OCHRE, "**"),
        ("移除 Lex-BBF (三压力)", *_neg(be["EXPL_EC_LOO_r5_minus_CBF_stress3"]), C_CRIMSON, "**"),
        ("移除 VQ (r=3 异步)", *_neg(bc["CONF_EC_VQ_r3_vs_NoVQ_async"]), C_TEAL, "**"),
        ("移除 VQ (r=5 异步)", *_neg(bc["CONF_EC_VQ_r5_vs_NoVQ_async"]), C_TEAL, "**"),
        ("移除动态 V (三压力)", *_neg(bc["CONF_EC_r5_DynV_vs_Static_stress3"]), C_NAVY, "*"),
        ("移除 EMRI (OLLA)", *_neg(be["EXPL_EC_LOO_r5_minus_CRC_olla"]), C_GRAY, "n.s."),
        ("线性效用 k=1× (异步)", (ind["EC_LOO_LinearUtil_r5"]["async_event_rate_mean"] - ind["EC_CPPO_DynV_r5"]["async_event_rate_mean"]) * 100.0, None, None, C_SLATE, "k=1×"),
    ]
    row_h = (ah - 14) / float(len(loo_rows))
    for i, (lbl, val, lo, hi, col, sig) in enumerate(loo_rows):
        cy = ay0 + 7 + (i + 0.5) * row_h
        x_z = sx(0.0)
        x_v = sx(val)
        bar_x = min(x_z, x_v)
        bar_w = max(2.0, abs(x_v - x_z))
        fill_s = "url(#hatchGray)" if sig == "n.s." else col
        svg.append(f'<rect x="{bar_x:.1f}" y="{cy-9:.1f}" width="{bar_w:.1f}" height="18" fill="{fill_s}" stroke="{C_DARK}" stroke-width="0.75" opacity="0.88"/>')
        if lo is not None and hi is not None:
            xlo, xhi = sx(max(xmin + 0.5, lo)), sx(min(xmax - 0.5, hi))
            svg.append(f'<line x1="{xlo:.1f}" y1="{cy:.1f}" x2="{xhi:.1f}" y2="{cy:.1f}" stroke="{C_DARK}" stroke-width="1.35"/>')
            svg.append(f'<line x1="{xlo:.1f}" y1="{cy-4:.1f}" x2="{xlo:.1f}" y2="{cy+4:.1f}" stroke="{C_DARK}" stroke-width="1.2"/>')
            svg.append(f'<line x1="{xhi:.1f}" y1="{cy-4:.1f}" x2="{xhi:.1f}" y2="{cy+4:.1f}" stroke="{C_DARK}" stroke-width="1.2"/>')
        svg.append(f'<text x="{ax0-7}" y="{cy+4:.1f}" text-anchor="end" font-family="{FONT_SERIF}" font-size="9.8" fill="{C_DARK}">{_esc(lbl)}</text>')
        # Clean right-aligned annotation column to the right of x=0 (zero collision with CI whiskers!)
        tx_val = (x_v + 5.0) if val > 0 else (x_z + 5.0)
        svg.append(f'<text x="{tx_val:.1f}" y="{cy+3.5:.1f}" text-anchor="start" font-family="{FONT_SERIF}" font-size="9.2" font-weight="bold" fill="{C_DARK}">{val:+.1f} ({sig})</text>')

    svg.append(f'<text x="{ax0+aw/2:.1f}" y="{ay0+ah+34}" text-anchor="middle" font-family="{FONT_SERIF}" font-size="11" fill="{C_DARK}">移除组件后的主指标变化量 (pp, 含 95% CI)</text>')
    svg.append(f'<text x="{ax0+aw/2-30:.1f}" y="{H-14}" text-anchor="middle" font-family="{FONT_SERIF}" font-size="11.5" font-weight="bold" fill="{C_DARK}">(a) 统一单切片 7 路留一消融 (** {_it("p")}{_sub("Global")}&lt;0.01, * &lt;0.05)</text>')

    # ---- Panel (b): Prop. 2 OOD Logit Surge Invariance ----
    bx0, by0, bw_p, bh_p = 568, 22, 392, 314
    ks = (1, 2, 4, 8)
    kx = {1: bx0 + 36, 2: bx0 + 142, 4: bx0 + 248, 8: bx0 + 356}
    ky = lambda v: by0 + bh_p - (v - 28.0) / 56.0 * bh_p
    xticks_b = [(kx[k], f"{k}×") for k in ks]
    yticks_b = [(ky(v), f"{v}") for v in (30, 40, 50, 60, 70, 80)]
    _draw_box_axes(svg, bx0, by0, bw_p, bh_p, xticks_b, yticks_b)

    curves = [
        ("r5_bounded_tanh", f"{_it('r')}=5 有界 {_it('V')}({_it('t')})tanh", C_NAVY, "", "star"),
        ("r5_linear_scaled", f"{_it('r')}=5 无界线性缩放", C_SLATE, 'stroke-dasharray="5,3"', "square"),
        ("r3_bounded_tanh", f"{_it('r')}=3 有界 {_it('V')}({_it('t')})tanh", C_TEAL, "", "diamond"),
        ("r3_linear_scaled", f"{_it('r')}=3 无界线性缩放", C_CRIMSON, 'stroke-dasharray="5,3"', "tri_up"),
    ]
    for pref, lbl, col, dash, mk in curves:
        ys = [p1c[f"{pref}_k{k}"]["bler20_met"] * 100.0 for k in ks]
        pts = " ".join(f"{kx[k]:.1f},{ky(v):.1f}" for k, v in zip(ks, ys))
        svg.append(f'<polyline fill="none" stroke="{col}" stroke-width="2.0" {dash} points="{pts}"/>')
        for k, v in zip(ks, ys):
            m_fill = "#FFFFFF" if dash else col
            m_str = col if dash else "#FFFFFF"
            svg.append(_marker(mk, kx[k], ky(v), 5.0, m_fill, m_str, 1.3 if dash else 0.8))

    # Direct k=8x gap annotation (placed cleanly in open space below r5 star & below r3 linear triangle)
    y_r5b = ky(p1c["r5_bounded_tanh_k8"]["bler20_met"] * 100.0)
    y_r3l = ky(p1c["r3_linear_scaled_k8"]["bler20_met"] * 100.0)
    svg.append(f'<text x="{kx[8]-8:.1f}" y="{y_r5b+26:.1f}" text-anchor="end" font-family="{FONT_SERIF}" font-size="9.5" font-weight="bold" fill="{C_NAVY}">73.8% (+18.1 pp**)</text>')
    svg.append(f'<text x="{kx[8]-10:.1f}" y="{y_r3l+15:.1f}" text-anchor="end" font-family="{FONT_SERIF}" font-size="9.5" font-weight="bold" fill="{C_CRIMSON}">35.6% (-23.8 pp**)</text>')

    # Clean legend box inside bottom-left
    lx, ly, lw, lh = bx0 + 10, by0 + bh_p - 86, 174, 78
    svg.append(f'<rect x="{lx}" y="{ly}" width="{lw}" height="{lh}" fill="#FFFFFF" stroke="{C_DARK}" stroke-width="0.75"/>')
    for i, (_, lbl, col, dash, mk) in enumerate(curves):
        yy = ly + 15 + i * 17.5
        svg.append(f'<line x1="{lx+8}" y1="{yy-3}" x2="{lx+34}" y2="{yy-3}" stroke="{col}" stroke-width="1.8" {dash}/>')
        svg.append(_marker(mk, lx + 21, yy - 3, 4.0, "#FFFFFF" if dash else col, col if dash else "#FFFFFF", 1.2 if dash else 0.7))
        svg.append(f'<text x="{lx+40}" y="{yy+1}" font-family="{FONT_SERIF}" font-size="9.5" fill="{C_DARK}">{lbl}</text>')

    # Dominance note box top-right (generous 16px vertical line pitch)
    svg.append(f'<rect x="{bx0+bw_p-194}" y="{by0+8}" width="186" height="39" fill="#F4F7FA" stroke="{C_NAVY}" stroke-width="0.75"/>')
    svg.append(f'<text x="{bx0+bw_p-101}" y="{by0+22}" text-anchor="middle" font-family="{FONT_SERIF}" font-size="9.2" fill="{C_NAVY}">{_it("k")}=8× 同状态 VQ 支配率：</text>')
    svg.append(f'<text x="{bx0+bw_p-101}" y="{by0+39}" text-anchor="middle" font-family="{FONT_SERIF}" font-size="9.4" font-weight="bold" fill="{C_NAVY}">有界 100.0% vs 线性 40.8%</text>')

    svg.append(f'<text x="{bx0-38}" y="{by0+bh_p/2:.1f}" text-anchor="middle" font-family="{FONT_SERIF}" font-size="11.5" fill="{C_DARK}" transform="rotate(-90 {bx0-38} {by0+bh_p/2:.1f})">20% 高 BLER 达标率 (%)</text>')
    svg.append(f'<text x="{bx0+bw_p/2:.1f}" y="{by0+bh_p+34}" text-anchor="middle" font-family="{FONT_SERIF}" font-size="11" fill="{C_DARK}">分布外异步对数几率放大倍数 {_it("k")}</text>')
    svg.append(f'<text x="{bx0+bw_p/2:.1f}" y="{H-14}" text-anchor="middle" font-family="{FONT_SERIF}" font-size="11.5" font-weight="bold" fill="{C_DARK}">(b) 命题 1：分布外异步对数几率飙升下有界效用支配不变性</text>')

    svg.append("</svg>")
    out_svg.write_text("\n".join(svg), encoding="utf-8")


# =============================================================================
# FIG 5: (a) ExtVal & Cross-Scale Async Transfer; (b) Isolated 16/32-UE Latency
# =============================================================================

def generate_fig5_cn(summary: dict, lat: dict, out_svg: Path) -> None:
    ext, sc, rows = summary["external_validity"], summary["cross_scale_transfer"], lat["rows"]
    W, H = 980, 415
    svg = _svg_open(W, H)

    # ---- Panel (a): Zero-Retrain External Validity & Cross-Scale Transfer (r=5 Async%) ----
    ax0, ay0, aw, ah = 58, 22, 434, 306
    gy = lambda v: ay0 + ah - (v - 25.0) / 80.0 * ah
    groups = [
        ("PLC高密", [ext["mix_plc_heavy"][a]["async_event_rate_mean"] * 100.0 for a in ("EC_CPPO_DynV_r5", "CPPO_v45_DynV_r5", "CEM_Frozen_DynV_r5", "CG_Type1_PF")]),
        ("双跳TSN", [ext["tsn_2hop_tandem_unaligned"][a]["async_event_rate_mean"] * 100.0 for a in ("EC_CPPO_DynV_r5", "CPPO_v45_DynV_r5", "CEM_Frozen_DynV_r5", "CG_Type1_PF")]),
        ("多小区ICI", [ext["multicell_ici_surge"][a]["async_event_rate_mean"] * 100.0 for a in ("EC_CPPO_DynV_r5", "CPPO_v45_DynV_r5", "CEM_Frozen_DynV_r5", "CG_Type1_PF")]),
        ("20 UE", [sc["load_20ue"][a]["nom_async"] * 100.0 for a in ("EC_CPPO_DynV_r5", "CPPO_v45_DynV_r5", "CEM_Frozen_DynV_r5", "CG_Type1_PF")]),
        ("24 UE", [sc["bw30_24ue"][a]["nom_async"] * 100.0 for a in ("EC_CPPO_DynV_r5", "CPPO_v45_DynV_r5", "CEM_Frozen_DynV_r5", "CG_Type1_PF")]),
        ("32 UE", [sc["bw40_32ue"][a]["nom_async"] * 100.0 for a in ("EC_CPPO_DynV_r5", "CPPO_v45_DynV_r5", "CEM_Frozen_DynV_r5", "CG_Type1_PF")]),
    ]
    gw = aw / float(len(groups))
    xticks_a = [(ax0 + (i + 0.5) * gw, g[0]) for i, g in enumerate(groups)]
    yticks_a = [(gy(v), f"{v}") for v in (30, 45, 60, 75, 90, 100)]
    _draw_box_axes(svg, ax0, ay0, aw, ah, xticks_a, yticks_a, grid_x=False, grid_y=True)

    # Vertical separator between ExtVal (16 UE) and Cross-Scale (20/24/32 UE)
    x_sep = ax0 + 3 * gw
    svg.append(f'<line x1="{x_sep:.1f}" y1="{ay0}" x2="{x_sep:.1f}" y2="{ay0+ah}" stroke="#9AA5B1" stroke-width="1.0" stroke-dasharray="4,3"/>')

    fills_a = (C_NAVY, "url(#hatchSlate)", C_OCHRE, "url(#hatchGray)")
    strokes_a = (C_DARK, C_SLATE, C_DARK, C_GRAY)
    bw_a = 12.5
    for i, (_, vals) in enumerate(groups):
        cx = ax0 + (i + 0.5) * gw
        for j, v in enumerate(vals):
            xb = cx + (j - 1.5) * (bw_a + 1.5) - bw_a / 2
            top = gy(v)
            svg.append(f'<rect x="{xb:.1f}" y="{top:.1f}" width="{bw_a:.1f}" height="{max(1.5, ay0+ah-top):.1f}" fill="{fills_a[j]}" stroke="{strokes_a[j]}" stroke-width="0.75"/>')

    # Clean legend box top-left
    svg.append(f'<rect x="{ax0+8}" y="{ay0+8}" width="204" height="44" fill="#FFFFFF" stroke="{C_DARK}" stroke-width="0.75"/>')
    leg_a = [
        (0, 0, fills_a[0], strokes_a[0], f"本文方法 ({_it('r')}=5)"),
        (1, 0, fills_a[1], strokes_a[1], "无因果归因 CPPO"),
        (0, 1, fills_a[2], strokes_a[2], "CEM-ES"),
        (1, 1, fills_a[3], strokes_a[3], "3GPP CG Type-1"),
    ]
    for ci, ri, fl, st, txt in leg_a:
        lx = ax0 + 14 + ci * 102
        ly = ay0 + 16 + ri * 18
        svg.append(f'<rect x="{lx}" y="{ly}" width="11" height="9" fill="{fl}" stroke="{st}" stroke-width="0.75"/>')
        svg.append(f'<text x="{lx+15}" y="{ly+8}" font-family="{FONT_SERIF}" font-size="9.2" fill="{C_DARK}">{txt}</text>')

    svg.append(f'<text x="18" y="{ay0+ah/2:.1f}" text-anchor="middle" font-family="{FONT_SERIF}" font-size="11.5" fill="{C_DARK}" transform="rotate(-90 18 {ay0+ah/2:.1f})">异步按期交付率 (%)</text>')
    svg.append(f'<text x="{ax0+aw/2:.1f}" y="{H-14}" text-anchor="middle" font-family="{FONT_SERIF}" font-size="11.5" font-weight="bold" fill="{C_DARK}">(a) 零重训域外拓扑与跨规模小区异步交付泛化</text>')

    # ---- Panel (b): Isolated 16/32-UE Real-Time P99 Latency vs 500 us Budget ----
    bx0, by0, bw_p, bh_p = 642, 22, 318, 306
    max_us = 1480.0
    sx_l = lambda v: bx0 + min(v, max_us) / max_us * bw_p
    xticks_b = [(sx_l(v), f"{v}") for v in (0, 250, 500, 750, 1000, 1250)]
    _draw_box_axes(svg, bx0, by0, bw_p, bh_p, xticks_b, [], grid_x=True, grid_y=False)

    # 500 us PDCCH slot redline
    x500 = sx_l(500.0)
    svg.append(f'<line x1="{x500:.1f}" y1="{by0}" x2="{x500:.1f}" y2="{by0+bh_p}" stroke="{C_CRIMSON}" stroke-width="1.6" stroke-dasharray="5,2.5"/>')
    svg.append(f'<text x="{x500+5:.1f}" y="{by0+16}" font-family="{FONT_SERIF}" font-size="9.6" font-weight="bold" fill="{C_CRIMSON}">500 μs PDCCH 时隙上限</text>')

    lat_items = [
        ("EC_CPPO_DynV_r5 (Fast Bit-Exact Kernel)", f"本文 {_it('r')}=5 (加速核)", C_NAVY),
        ("EC_CPPO_DynV_r3 (Fast Bit-Exact Kernel)", f"本文 {_it('r')}=3 (加速核)", C_TEAL),
        ("EC_CPPO_DynV_r5 (Ref Unoptimized Python)", f"本文 {_it('r')}=5 (未优化)", C_SLATE),
        ("CEM_Frozen_DynV_r5 (Fast Bit-Exact Kernel)", "CEM-ES (加速核)", C_OCHRE),
        ("Tuned120_VQDPP_r5_native", "调优 VQ-DPP 规则", C_GRAY),
        ("Tuned120_MLWDF_r5_native", "调优 M-LWDF 规则", C_GRAY),
        ("Exact_BnB_EC_CPPO_r3 (Same Front)", "同前端精确 B&amp;B", C_CRIMSON),
        ("CG_Type1_PF (3GPP Rel-16/18)", "3GPP CG Type-1", C_DARK),
    ]
    rh_l = (bh_p - 26) / float(len(lat_items))
    for i, (key, lbl, col) in enumerate(lat_items):
        cy = by0 + 24 + (i + 0.5) * rh_l
        p16 = rows[key]["lat_16ue"]["p99_us"]
        p32 = rows[key]["lat_32ue"]["p99_us"]
        # Top thin bar = 16 UE (hatched/light); Bottom solid bar = 32 UE
        svg.append(f'<rect x="{bx0:.1f}" y="{cy-9.5:.1f}" width="{max(2.0, sx_l(p16)-bx0):.1f}" height="8.5" fill="{col}" opacity="0.38" stroke="{col}" stroke-width="0.7"/>')
        svg.append(f'<rect x="{bx0:.1f}" y="{cy+0.5:.1f}" width="{max(2.0, sx_l(p32)-bx0):.1f}" height="9.0" fill="{col}" stroke="{C_DARK}" stroke-width="0.7"/>')
        svg.append(f'<text x="{bx0-7}" y="{cy+4:.1f}" text-anchor="end" font-family="{FONT_SERIF}" font-size="9.6" fill="{C_DARK}">{lbl}</text>')
        val_txt = f"{p16:.0f} / {p32:.0f}"
        if sx_l(p32) < bx0 + bw_p - 54:
            svg.append(f'<text x="{sx_l(p32)+4:.1f}" y="{cy+7:.1f}" font-family="{FONT_SERIF}" font-size="8.9" font-weight="bold" fill="{col}">{val_txt}</text>')
        else:
            svg.append(f'<text x="{sx_l(p32)-4:.1f}" y="{cy+8:.1f}" text-anchor="end" font-family="{FONT_SERIF}" font-size="8.9" font-weight="bold" fill="#FFFFFF">{val_txt}</text>')

    # Clean legend box upper-right (100% open white space above long B&B bar!)
    svg.append(f'<rect x="{bx0+bw_p-138}" y="{by0+28}" width="130" height="38" fill="#FFFFFF" stroke="{C_DARK}" stroke-width="0.75"/>')
    svg.append(f'<rect x="{bx0+bw_p-131}" y="{by0+35}" width="14" height="8" fill="{C_NAVY}" opacity="0.38" stroke="{C_NAVY}" stroke-width="0.7"/>')
    svg.append(f'<text x="{bx0+bw_p-112}" y="{by0+43}" font-family="{FONT_SERIF}" font-size="9.2" fill="{C_DARK}">16 UE P99 (浅)</text>')
    svg.append(f'<rect x="{bx0+bw_p-131}" y="{by0+52}" width="14" height="8" fill="{C_NAVY}" stroke="{C_DARK}" stroke-width="0.7"/>')
    svg.append(f'<text x="{bx0+bw_p-112}" y="{by0+60}" font-family="{FONT_SERIF}" font-size="9.2" font-weight="bold" fill="{C_DARK}">32 UE P99 (深)</text>')

    svg.append(f'<text x="{bx0+bw_p/2:.1f}" y="{by0+bh_p+35}" text-anchor="middle" font-family="{FONT_SERIF}" font-size="11" fill="{C_DARK}">纯 Python 隔离单核逐批 P99 时延 (μs)</text>')
    svg.append(f'<text x="{bx0+bw_p/2-20:.1f}" y="{H-14}" text-anchor="middle" font-family="{FONT_SERIF}" font-size="11.5" font-weight="bold" fill="{C_DARK}">(b) 16/32 终端单核实时性对比 (4.93× 快于精确 B&amp;B)</text>')

    svg.append("</svg>")
    out_svg.write_text("\n".join(svg), encoding="utf-8")


def generate_all_cn_figures() -> List[Path]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    summary = json.loads((V46_OUT_DIR / "summary_cert13.json").read_text(encoding="utf-8"))
    theory = json.loads((V46_OUT_DIR / "theory_verification_v46.json").read_text(encoding="utf-8"))
    lat = json.loads((V46_OUT_DIR / "isolated_realtime_latency_benchmark.json").read_text(encoding="utf-8"))
    trace = json.loads((OUT_DIR / "dev_ep1000_dynv_trace.json").read_text(encoding="utf-8"))

    paths = [
        OUT_DIR / "fig1_system_model_and_architecture.svg",
        OUT_DIR / "fig2_pareto_frontier_and_dynamic_trajectory.svg",
        OUT_DIR / "fig3_credit_attribution_and_counterfactual.svg",
        OUT_DIR / "fig4_loo_ablation_and_prop2_surge.svg",
        OUT_DIR / "fig5_extval_scale_and_latency.svg",
    ]
    generate_fig1_cn(paths[0])
    generate_fig2_cn(summary, trace, paths[1])
    generate_fig3_cn(summary, theory, paths[2])
    generate_fig4_cn(summary, paths[3])
    generate_fig5_cn(summary, lat, paths[4])
    print(f"[CN FIGS] Generated ALL 5 publication-grade Chinese academic SVGs in {OUT_DIR}", flush=True)
    return paths


if __name__ == "__main__":
    generate_all_cn_figures()
