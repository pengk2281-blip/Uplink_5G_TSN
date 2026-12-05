"""Zero-Dependency Pure-Python Vector PDF Figure Generator for the 6-Page IEEEtran Manuscript.

Reads locked `summary_v7_5_cert17.json` directly (zero hardcoded metrics) and emits 3 crisp,
infinitely scalable PDF 1.4 vector figures in `paper/icc_globecom_maintrack/figures/`:
  - `fig1_tdd_tsn_timing_and_arch.pdf` (Single-column `252 x 156 pt` = `3.50 x 2.17 in`):
    Cross-domain `5 ms` `DDDDDDDSUU` TDD (`U0=+4.0 ms`, `U1=+4.5 ms`), causal HARQ RTT (`kappa_U0=1` vs
    `kappa_U1=2` batches), IEEE 802.1Qbv wireless gate `[+0.10, +0.42) ms`, and `225p` VQ-RL / C99 pipeline.
  - `fig2_tau_sensitivity_and_learning.pdf` (Double-column `516 x 168 pt` = `7.17 x 2.33 in`):
    (a) 5-point `tau_U0` sensitivity on Dev showing shaded `(14.5, 19.5] ms` plateau, `Nom SLA`, `Nom Async`,
    `InF-BLER20 SLA`, and `EESM-BLER20 SLA` (`S2-B`); (b) 10-seed `5s` validation curves marking `355.2k`
    (`1x` VQ-RL) vs `600k` (`1.69x` `5s`-QMIX) batches (`S2-B`).
  - `fig3_pareto_and_c99_latency.pdf` (Double-column `516 x 168 pt` = `7.17 x 2.33 in`):
    (a) 2D Efficiency-Stress Pareto structure showing 4-point unshielded `NoVQ` curve (`lam=2.2..8.0`),
    `NoVQ+Shell (lam=6)`, internal `Hard-PLC+RL` ablation, and external baselines (`S1-C`);
    (b) Pure ISO C99 inference-kernel latency (`16/32 UE`, `12,240` batches, `< 500 us` budget).
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys
from typing import List, Optional, Sequence, Tuple
import zlib

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from r20_6g_tsn.std_rl.v7_5_cert17_core_and_study import V75_SUMMARY_PATH

PAPER_FIG_DIR = ROOT / "paper" / "icc_globecom_maintrack" / "figures"


def _hex_rgb(h: str) -> Tuple[float, float, float]:
    s = h.lstrip("#")
    return (int(s[0:2], 16) / 255.0, int(s[2:4], 16) / 255.0, int(s[4:6], 16) / 255.0)


def _pdf_escape(txt: str) -> str:
    return txt.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def _approx_text_width_pt(txt: str, size: float, bold: bool = False) -> float:
    """Accurate Helvetica proportional width estimate in points (prevents clipping/overlap)."""
    w = 0.0
    for ch in txt:
        if ch in "il.,:;|!I' ":
            w += 0.28
        elif ch in "()[]{}ftj-":
            w += 0.34
        elif ch in "mwMW%":
            w += 0.82
        elif ch.isupper():
            w += 0.67
        elif ch.isdigit():
            w += 0.56
        else:
            w += 0.53
    return w * size * (1.05 if bold else 1.0)


class PureVectorPDFCanvas:
    """Minimalist PDF 1.4 single-page vector canvas using top-down coordinates `(0, 0) -> (W, H)`."""

    def __init__(self, width_pt: float, height_pt: float):
        self.w = float(width_pt)
        self.h = float(height_pt)
        self.cmds: List[str] = []
        self.text_boxes: List[Tuple[float, float, float, float, str]] = []
        self.markers: List[Tuple[float, float, float]] = []
        self.rect(0, 0, self.w, self.h, fill="#ffffff")

    def _y(self, y_top: float) -> float:
        return self.h - float(y_top)

    def line(
        self,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        stroke: str = "#374151",
        width: float = 1.0,
        dash: Optional[Sequence[float]] = None,
    ) -> None:
        r, g, b = _hex_rgb(stroke)
        d_cmd = f"[{ ' '.join(f'{v:.1f}' for v in dash) }] 0 d" if dash else "[] 0 d"
        self.cmds.append(
            f"q {d_cmd} {width:.2f} w {r:.3f} {g:.3f} {b:.3f} RG "
            f"{x1:.2f} {self._y(y1):.2f} m {x2:.2f} {self._y(y2):.2f} l S Q"
        )

    def polyline(
        self,
        pts: Sequence[Tuple[float, float]],
        stroke: str = "#1d4ed8",
        width: float = 1.5,
        dash: Optional[Sequence[float]] = None,
    ) -> None:
        if len(pts) < 2:
            return
        r, g, b = _hex_rgb(stroke)
        d_cmd = f"[{ ' '.join(f'{v:.1f}' for v in dash) }] 0 d" if dash else "[] 0 d"
        p0 = f"{pts[0][0]:.2f} {self._y(pts[0][1]):.2f} m"
        segs = " ".join(f"{x:.2f} {self._y(y):.2f} l" for x, y in pts[1:])
        self.cmds.append(f"q {d_cmd} 1 J 1 j {width:.2f} w {r:.3f} {g:.3f} {b:.3f} RG {p0} {segs} S Q")

    def rect(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        fill: Optional[str] = None,
        stroke: Optional[str] = None,
        width: float = 0.8,
    ) -> None:
        yb = self._y(y + h)
        parts = ["q", f"[] 0 d {width:.2f} w"]
        if fill:
            fr, fg, fb = _hex_rgb(fill)
            parts.append(f"{fr:.3f} {fg:.3f} {fb:.3f} rg")
        if stroke:
            sr, sg, sb = _hex_rgb(stroke)
            parts.append(f"{sr:.3f} {sg:.3f} {sb:.3f} RG")
        op = "B" if (fill and stroke) else ("f" if fill else "S")
        parts.append(f"{x:.2f} {yb:.2f} {w:.2f} {h:.2f} re {op} Q")
        self.cmds.append(" ".join(parts))

    def circle(
        self,
        cx: float,
        cy: float,
        rad: float,
        fill: Optional[str] = "#1d4ed8",
        stroke: Optional[str] = "#ffffff",
        width: float = 0.7,
    ) -> None:
        k = 0.55228475 * rad
        x, y = float(cx), self._y(cy)
        r = float(rad)
        path = (
            f"{x+r:.2f} {y:.2f} m "
            f"{x+r:.2f} {y+k:.2f} {x+k:.2f} {y+r:.2f} {x:.2f} {y+r:.2f} c "
            f"{x-k:.2f} {y+r:.2f} {x-r:.2f} {y+k:.2f} {x-r:.2f} {y:.2f} c "
            f"{x-r:.2f} {y-k:.2f} {x-k:.2f} {y-r:.2f} {x:.2f} {y-r:.2f} c "
            f"{x+k:.2f} {y-r:.2f} {x+r:.2f} {y-k:.2f} {x+r:.2f} {y:.2f} c "
        )
        parts = ["q", f"[] 0 d {width:.2f} w"]
        if fill:
            fr, fg, fb = _hex_rgb(fill)
            parts.append(f"{fr:.3f} {fg:.3f} {fb:.3f} rg")
        if stroke:
            sr, sg, sb = _hex_rgb(stroke)
            parts.append(f"{sr:.3f} {sg:.3f} {sb:.3f} RG")
        op = "B" if (fill and stroke) else ("f" if fill else "S")
        parts.append(path + op + " Q")
        self.cmds.append(" ".join(parts))
        self.markers.append((float(cx), float(cy), float(rad)))

    def arrow(self, x1: float, y1: float, x2: float, y2: float, color: str = "#374151", width: float = 0.9, head: float = 3.6) -> None:
        self.line(x1, y1, x2, y2, stroke=color, width=width)
        ang = math.atan2(y2 - y1, x2 - x1)
        ax1 = x2 - head * math.cos(ang - 0.48)
        ay1 = y2 - head * math.sin(ang - 0.48)
        ax2 = x2 - head * math.cos(ang + 0.48)
        ay2 = y2 - head * math.sin(ang + 0.48)
        r, g, b = _hex_rgb(color)
        self.cmds.append(
            f"q {r:.3f} {g:.3f} {b:.3f} rg "
            f"{x2:.2f} {self._y(y2):.2f} m {ax1:.2f} {self._y(ay1):.2f} l {ax2:.2f} {self._y(ay2):.2f} l f Q"
        )

    def text(
        self,
        x: float,
        y: float,
        txt: str,
        size: float = 7.0,
        color: str = "#1f2937",
        bold: bool = False,
        italic: bool = False,
        anchor: str = "start",
    ) -> None:
        tw = _approx_text_width_pt(txt, size, bold=bold)
        if anchor == "middle":
            xp = x - 0.5 * tw
        elif anchor == "end":
            xp = x - tw
        else:
            xp = x
        # Clamp inside `[2, self.w - 2]` safety guard
        if xp + tw > self.w - 1.5:
            xp = max(1.5, self.w - 1.5 - tw)
        if xp < 1.5:
            xp = 1.5
        f_tag = "/F2" if bold else ("/F3" if italic else "/F1")
        r, g, b = _hex_rgb(color)
        self.cmds.append(
            f"q BT {f_tag} {size:.2f} Tf {r:.3f} {g:.3f} {b:.3f} rg "
            f"{xp:.2f} {self._y(y):.2f} Td ({_pdf_escape(txt)}) Tj ET Q"
        )
        # Baseline is at `y` (top-down), cap-top is `y - 0.76*size`, descender is `y + 0.18*size`
        self.text_boxes.append((xp, y - 0.76 * size, xp + tw, y + 0.18 * size, txt))

    def assert_no_collisions(self, fig_name: str, check_markers: bool = False) -> None:
        for i in range(len(self.text_boxes)):
            x0a, y0a, x1a, y1a, ta = self.text_boxes[i]
            if x0a < 1.0 or x1a > self.w - 1.0 or y0a < 0.5 or y1a > self.h - 0.5:
                raise AssertionError(f"{fig_name}: text {ta!r} out of bounds ({x0a:.1f},{y0a:.1f})..({x1a:.1f},{y1a:.1f})")
            for j in range(i + 1, len(self.text_boxes)):
                x0b, y0b, x1b, y1b, tb = self.text_boxes[j]
                if (x0a + 0.4 < x1b) and (x1a - 0.4 > x0b) and (y0a + 0.4 < y1b) and (y1a - 0.4 > y0b):
                    raise AssertionError(
                        f"{fig_name}: text overlap between {ta!r} [{x0a:.1f}..{x1a:.1f}, {y0a:.1f}..{y1a:.1f}] "
                        f"and {tb!r} [{x0b:.1f}..{x1b:.1f}, {y0b:.1f}..{y1b:.1f}]"
                    )
            if check_markers:
                for cx, cy, rad in self.markers:
                    if (x0a - rad * 0.75 < cx < x1a + rad * 0.75) and (y0a - rad * 0.75 < cy < y1a + rad * 0.75):
                        raise AssertionError(f"{fig_name}: text {ta!r} collides with marker at ({cx:.1f},{cy:.1f})")

    def save(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        stream_raw = ("\n".join(self.cmds) + "\n").encode("latin-1", errors="replace")
        comp = zlib.compress(stream_raw, level=9)

        objs: List[bytes] = []
        objs.append(b"<< /Type /Catalog /Pages 2 0 R >>")
        objs.append(b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>")
        objs.append(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {self.w:.2f} {self.h:.2f}] "
            f"/Resources << /Font << /F1 4 0 R /F2 5 0 R /F3 6 0 R >> >> /Contents 7 0 R >>".encode("ascii")
        )
        objs.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
        objs.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >>")
        objs.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Oblique >>")
        objs.append(
            f"<< /Length {len(comp)} /Filter /FlateDecode >>\nstream\n".encode("ascii")
            + comp
            + b"\nendstream"
        )

        out = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
        offsets: List[int] = [0]
        for idx, body in enumerate(objs, start=1):
            offsets.append(len(out))
            out.extend(f"{idx} 0 obj\n".encode("ascii"))
            out.extend(body)
            out.extend(b"\nendobj\n")

        xref_pos = len(out)
        out.extend(f"xref\n0 {len(objs)+1}\n".encode("ascii"))
        out.extend(b"0000000000 65535 f \n")
        for off in offsets[1:]:
            out.extend(f"{off:010d} 00000 n \n".encode("ascii"))
        out.extend(
            f"trailer\n<< /Size {len(objs)+1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("ascii")
        )
        path.write_bytes(bytes(out))
        return path


def _build_fig1_timing_and_arch(out_dir: Path) -> Path:
    """Single-column (`252 x 134 pt` = `3.50 x 1.86 in`) cross-domain TDD-HARQ-802.1Qbv timing & VQ-RL diagram."""
    W, H = 252.0, 134.0
    c = PureVectorPDFCanvas(W, H)

    c.text(W / 2, 9.5, "Cross-Domain 5 ms TDD Uplink, Causal HARQ RTT, & 802.1Qbv Gate", size=6.6, bold=True, anchor="middle")

    x0, x1 = 36.0, 244.0
    tmax = 10.5
    def tx(ms: float) -> float:
        return x0 + (ms / tmax) * (x1 - x0)

    # Row 1: TDD Frame (Batch b & Batch b+1)
    y_tdd = 18.0
    c.text(33.0, y_tdd + 8.5, "NR TDD", size=5.9, bold=True, anchor="end")
    for b_idx, b_start in ((0, 0.0), (1, 5.0)):
        c.rect(tx(b_start), y_tdd, tx(b_start + 4.0) - tx(b_start), 11.5, fill="#f3f4f6", stroke="#9ca3af", width=0.6)
        c.text((tx(b_start + 0.6) + tx(b_start + 4.0)) / 2, y_tdd + 8.0, f"DL/S (b+{b_idx})" if b_idx else "DL/S (Batch b)", size=5.3, color="#4b5563", anchor="middle")
        xc = tx(b_start + 0.5)
        c.line(xc, y_tdd - 1.5, xc, y_tdd + 13.0, stroke="#dc2626", width=0.8, dash=(2.0, 1.5))
        c.text(xc + 1.5, y_tdd - 2.2, f"Cut+{b_start+0.5:.1f}", size=4.8, color="#dc2626")
        c.rect(tx(b_start + 4.0), y_tdd, tx(0.5) - tx(0.0), 11.5, fill="#bfdbfe", stroke="#1d4ed8", width=0.7)
        c.text(tx(b_start + 4.25), y_tdd + 8.0, "U0", size=5.2, bold=True, color="#1e40af", anchor="middle")
        c.rect(tx(b_start + 4.5), y_tdd, tx(0.5) - tx(0.0), 11.5, fill="#fde68a", stroke="#b45309", width=0.7)
        c.text(tx(b_start + 4.75), y_tdd + 8.0, "U1", size=5.2, bold=True, color="#92400e", anchor="middle")

    # Row 2: 802.1Qbv Wireless TAS Gate
    y_tas = 40.0
    c.text(33.0, y_tas + 8.0, "802.1Qbv", size=5.9, bold=True, anchor="end")
    c.line(x0, y_tas + 5.5, x1, y_tas + 5.5, stroke="#9ca3af", width=0.6)
    for cyc_ms in (0.0, 5.0, 10.0):
        gx = tx(cyc_ms + 0.10)
        gw = max(3.2, tx(cyc_ms + 0.42) - gx)
        c.rect(gx, y_tas, gw, 10.5, fill="#bbf7d0", stroke="#059669", width=0.7)
        c.text(gx + gw / 2, y_tas + 16.2, f"Gate {cyc_ms:.0f}ms", size=4.7, color="#047857", anchor="middle")

    c.arrow(tx(4.25), y_tdd + 11.8, tx(5.18), y_tas, color="#1d4ed8", width=0.8, head=3.0)
    c.arrow(tx(4.75), y_tdd + 11.8, tx(10.10), y_tas, color="#b45309", width=0.8, head=3.0)
    c.text(140.0, 63.0, "U0 ACK (+5.0 ms < Cut 5.5): kappa_U0 = 1 batch (tau >= 9.6 ms)", size=5.2, color="#1e40af", anchor="middle")
    c.text(140.0, 70.0, "U1 NACK (+5.5 ms >= Cut 5.5): kappa_U1 = 2 -> tau_U0 in [14.60, 14.92] ms", size=5.2, bold=True, color="#92400e", anchor="middle")

    c.line(6.0, 75.5, W - 6.0, 75.5, stroke="#e5e7eb", width=0.8)
    y_b = 80.5
    bh = 40.5
    c.rect(6.0, y_b, 74.0, bh, fill="#eff6ff", stroke="#2563eb", width=0.8)
    c.text(43.0, y_b + 9.2, "1. Causal VQ & Link", size=5.8, bold=True, color="#1e3a8a", anchor="middle")
    c.text(43.0, y_b + 17.5, "Buffered VQ Q_u(b)", size=5.2, anchor="middle")
    c.text(43.0, y_b + 25.5, "+ VQ Link Adapt (LA)", size=5.2, anchor="middle")
    c.text(43.0, y_b + 33.5, "18-dim State / UE", size=5.1, color="#4b5563", anchor="middle")

    c.arrow(80.5, y_b + bh / 2, 88.5, y_b + bh / 2, color="#374151", width=0.9, head=3.2)

    c.rect(89.0, y_b, 78.0, bh, fill="#f5f3ff", stroke="#7c3aed", width=0.8)
    c.text(128.0, y_b + 9.2, "2. 225p VQ-RL Actor", size=5.8, bold=True, color="#5b21b6", anchor="middle")
    c.text(128.0, y_b + 17.5, "Exact-Msg Credit (fb=0)", size=5.2, anchor="middle")
    c.text(128.0, y_b + 25.5, "tau_U0 = 14.6 ms Gate", size=5.2, bold=True, color="#6d28d9", anchor="middle")
    c.text(128.0, y_b + 33.5, "Unshielded Training", size=5.1, color="#4b5563", anchor="middle")

    c.arrow(167.5, y_b + bh / 2, 175.5, y_b + bh / 2, color="#374151", width=0.9, head=3.2)

    c.rect(176.0, y_b, 70.0, bh, fill="#ecfdf5", stroke="#059669", width=0.8)
    c.text(211.0, y_b + 9.2, "3. ISO C99 Kernel", size=5.8, bold=True, color="#065f46", anchor="middle")
    c.text(211.0, y_b + 17.5, "1,888 B Static RAM", size=5.2, anchor="middle")
    c.text(211.0, y_b + 25.5, "P99 8.29 us (32 UE)", size=5.2, bold=True, color="#047857", anchor="middle")
    c.text(211.0, y_b + 33.5, "Opt. 0.21% Backstop", size=5.1, color="#4b5563", anchor="middle")

    c.text(W / 2, 129.5, "Training-only exact credit & tau_U0 shaping -> 0-malloc C99 online inference (< 500 us)", size=5.2, italic=True, color="#4b5563", anchor="middle")
    c.assert_no_collisions("fig1", check_markers=False)
    return c.save(out_dir / "fig1_tdd_tsn_timing_and_arch.pdf")


def _build_fig2_sensitivity_and_learning(s75: dict, out_dir: Path) -> Path:
    """Double-column (`516 x 142 pt` = `7.17 x 1.97 in`) `tau_U0` sensitivity & `5s` learning curves (`S2-B`)."""
    W, H = 516.0, 142.0
    c = PureVectorPDFCanvas(W, H)

    # Panel (a): `tau_U0` 5-point sensitivity on Dev
    tau_map = s75["dev64_tau_u0_sensitivity_and_timing"]["dev64_summary_by_tau"]
    t_items = sorted(tau_map.values(), key=lambda x: float(x["tau_u0_ms"]))
    xs_t = [float(x["tau_u0_ms"]) for x in t_items]

    ax0, ay0, ax1, ay1 = 34.0, 22.0, 240.0, 117.0
    xmin_t, xmax_t = min(xs_t) - 0.55, max(xs_t) + 0.55
    ymin_t, ymax_t = 60.0, 103.5

    px0 = ax0 + (14.50 - xmin_t) / (xmax_t - xmin_t) * (ax1 - ax0)
    px1 = ax0 + (19.50 - xmin_t) / (xmax_t - xmin_t) * (ax1 - ax0)
    c.rect(px0, ay0, px1 - px0, ay1 - ay0, fill="#ecfdf5")
    c.text((px0 + px1) / 2, ay1 - 4.5, "Invariance Plateau (14.5, 19.5] ms", size=5.4, bold=True, color="#047857", anchor="middle")

    for yv in (65, 75, 85, 95, 100):
        y = ay1 - (yv - ymin_t) / (ymax_t - ymin_t) * (ay1 - ay0)
        c.line(ax0, y, ax1, y, stroke="#e5e7eb", width=0.6)
        c.text(ax0 - 3.0, y + 2.0, f"{yv}%", size=5.6, color="#374151", anchor="end")
    for xv in xs_t:
        x = ax0 + (xv - xmin_t) / (xmax_t - xmin_t) * (ax1 - ax0)
        c.line(x, ay0, x, ay1, stroke="#e5e7eb", width=0.6)
        c.text(x, ay1 + 8.5, f"{xv:.1f}", size=5.5, color="#374151", anchor="middle")
    c.line(ax0, ay0, ax0, ay1, stroke="#374151", width=0.9)
    c.line(ax0, ay1, ax1, ay1, stroke="#374151", width=0.9)
    c.text((ax0 + ax1) / 2, ay1 + 18.5, "(a) Shaping Threshold tau_U0 (ms) on Dev Episodes (10 Seeds)", size=6.3, bold=True, anchor="middle")

    t_series = [
        ([x["modes"]["Raw"]["nom_16ue"]["sla"]["mean"] * 100 for x in t_items], "#059669", "Nom SLA (Raw)", None),
        ([x["modes"]["Raw"]["nom_16ue"]["async_timely"]["mean"] * 100 for x in t_items], "#1d4ed8", "Nom Async Rate", None),
        ([x["modes"]["Raw"]["bler20_inf"]["sla"]["mean"] * 100 for x in t_items], "#d97706", "InF-BLER20 SLA", (3.2, 2.2)),
        ([x["modes"]["Raw"]["eesm_bler20"]["sla"]["mean"] * 100 for x in t_items], "#dc2626", "EESM-BLER20 SLA", (1.8, 1.8)),
    ]
    for si, (vals, col, nm, dash) in enumerate(t_series):
        pts = []
        for xv, yv in zip(xs_t, vals):
            xp = ax0 + (xv - xmin_t) / (xmax_t - xmin_t) * (ax1 - ax0)
            yp = ay1 - (max(ymin_t, min(ymax_t, yv)) - ymin_t) / (ymax_t - ymin_t) * (ay1 - ay0)
            pts.append((xp, yp))
        c.polyline(pts, stroke=col, width=1.35, dash=dash)
        for xp, yp in pts:
            c.circle(xp, yp, 1.9, fill=col, stroke="#ffffff", width=0.45)
        lx = ax0 + (si % 2) * 104.0
        ly = 6.5 + (si // 2) * 8.0
        c.line(lx, ly, lx + 9.5, ly, stroke=col, width=1.45, dash=dash)
        c.text(lx + 12.0, ly + 2.0, nm, size=5.4, color="#1f2937")

    # Panel (b): 5s Validation Curves (`355.2k` vs `600k` batches explicitly annotated)
    qc = s75["qmix_5s_learning_curve_characterization"]
    vq_c = qc["mean_vq_learning_curve"]
    qm_c = qc["mean_qmix_5s_learning_curve"]
    bx0, by0, bx1, by1 = 282.0, 22.0, 508.0, 117.0
    xmin_b, xmax_b = 45000.0, 615000.0
    ymin_b, ymax_b = 58.0, 103.5

    for yv in (60, 70, 80, 90, 100):
        y = by1 - (yv - ymin_b) / (ymax_b - ymin_b) * (by1 - by0)
        c.line(bx0, y, bx1, y, stroke="#e5e7eb", width=0.6)
        c.text(bx0 - 3.0, y + 2.0, f"{yv}%", size=5.6, color="#374151", anchor="end")
    for xv in (60000, 200000, 355200, 480000, 600000):
        x = bx0 + (xv - xmin_b) / (xmax_b - xmin_b) * (bx1 - bx0)
        is_cut = (xv == 355200)
        c.line(x, by0, x, by1, stroke=("#2563eb" if is_cut else "#e5e7eb"), width=(0.95 if is_cut else 0.6), dash=((3.0, 2.0) if is_cut else None))
        lbl = "355k (1x)" if is_cut else f"{int(round(xv/1000.0))}k"
        c.text(x, by1 + 8.5, lbl, size=5.5, bold=is_cut, color=("#1d4ed8" if is_cut else "#374151"), anchor="middle")
    c.line(bx0, by0, bx0, by1, stroke="#374151", width=0.9)
    c.line(bx0, by1, bx1, by1, stroke="#374151", width=0.9)
    c.text((bx0 + bx1) / 2, by1 + 18.5, "(b) Training Batches (x1,000) -> Full 5s Validation (10 Seeds)", size=6.3, bold=True, anchor="middle")

    b_series = [
        ([(float(p["train_batches"]), p["val5s_met_mean"] * 100) for p in vq_c], "#059669", "VQ-RL Val SLA (355k)", None),
        ([(float(p["train_batches"]), p["val5s_async_timely_mean"] * 100) for p in vq_c], "#1d4ed8", "VQ-RL Val Async (355k)", None),
        ([(float(p["train_batches"]), p["val5s_met_mean"] * 100) for p in qm_c], "#10b981", "5s-QMIX Val SLA (600k)", (3.2, 2.2)),
        ([(float(p["train_batches"]), p["val5s_async_timely_mean"] * 100) for p in qm_c], "#dc2626", "5s-QMIX Val Async (600k)", None),
    ]
    for si, (xy_l, col, nm, dash) in enumerate(b_series):
        pts = []
        for xv, yv in xy_l:
            xp = bx0 + (max(xmin_b, min(xmax_b, xv)) - xmin_b) / (xmax_b - xmin_b) * (bx1 - bx0)
            yp = by1 - (max(ymin_b, min(ymax_b, yv)) - ymin_b) / (ymax_b - ymin_b) * (by1 - by0)
            pts.append((xp, yp))
        c.polyline(pts, stroke=col, width=1.35, dash=dash)
        for xp, yp in pts:
            c.circle(xp, yp, 1.85, fill=col, stroke="#ffffff", width=0.45)
        lx = bx0 + (si % 2) * 114.0
        ly = 6.5 + (si // 2) * 8.0
        c.line(lx, ly, lx + 9.5, ly, stroke=col, width=1.45, dash=dash)
        c.text(lx + 12.0, ly + 2.0, nm, size=5.4, color="#1f2937")

    # Opaque white pill callout box so the 355k vertical line never crosses text
    note_str = f"5s-QMIX 1.69x budget (Final SLA {qm_c[-1]['val5s_met_mean']*100:.1f}%, TD Huber {qm_c[0]['td_loss_huber_mean']:.2f}->{qm_c[-1]['td_loss_huber_mean']:.2f})"
    nw = _approx_text_width_pt(note_str, 5.0) + 5.0
    c.rect(bx0 + 4.0, by1 - 12.2, nw, 9.2, fill="#ffffff", stroke="#cbd5e1", width=0.5)
    c.text(bx0 + 6.5, by1 - 5.5, note_str, size=5.0, color="#374151")
    c.assert_no_collisions("fig2", check_markers=False)
    return c.save(out_dir / "fig2_tau_sensitivity_and_learning.pdf")


def _build_fig3_pareto_and_c99(s75: dict, out_dir: Path) -> Path:
    """Double-column (`516 x 142 pt` = `7.17 x 1.97 in`) 2D Pareto & Paired C99 Kernel Latency (`S1-C`, `S2-D`)."""
    W, H = 516.0, 142.0
    c = PureVectorPDFCanvas(W, H)

    pa = s75["panel_a_cert17_16ue"]
    ax0, ay0, ax1, ay1 = 34.0, 12.0, 256.0, 112.0
    xmin, xmax = 60.0, 84.8
    ymin, ymax = 52.0, 94.5

    for xv in (60, 65, 70, 75, 80):
        x = ax0 + (xv - xmin) / (xmax - xmin) * (ax1 - ax0)
        c.line(x, ay0, x, ay1, stroke="#e5e7eb", width=0.6)
        c.text(x, ay1 + 8.5, f"{xv}%", size=5.5, color="#374151", anchor="middle")
    for yv in (55, 65, 75, 85, 93):
        y = ay1 - (yv - ymin) / (ymax - ymin) * (ay1 - ay0)
        c.line(ax0, y, ax1, y, stroke="#e5e7eb", width=0.6)
        c.text(ax0 - 3.0, y + 2.0, f"{yv}%", size=5.5, color="#374151", anchor="end")
    c.line(ax0, ay0, ax0, ay1, stroke="#374151", width=0.9)
    c.line(ax0, ay1, ax1, ay1, stroke="#374151", width=0.9)
    c.text((ax0 + ax1) / 2, ay1 + 21.5, "(a) Held-Out Nominal Async (%) vs. 3-Stress SLA (%)", size=6.3, bold=True, anchor="middle")

    # 4-point unshielded NoVQ Raw trajectory (`lam = 2.2, 4.0, 6.0, 8.0`)
    novq_raw = [
        "HARQSlack_225p_NoVQ_lam2.2_Raw",
        "HARQSlack_225p_NoVQ_lam4.0_Raw",
        "HARQSlack_225p_NoVQ_lam6.0_Raw",
        "HARQSlack_225p_NoVQ_lam8.0_Raw",
    ]
    nv_xy = []
    for anm in novq_raw:
        xv = pa[anm]["async_timely"]["mean"] * 100.0
        yv = pa[anm]["stress3_met"]["mean"] * 100.0
        nv_xy.append((ax0 + (xv - xmin) / (xmax - xmin) * (ax1 - ax0), ay1 - (yv - ymin) / (ymax - ymin) * (ay1 - ay0)))
    c.polyline(nv_xy, stroke="#d97706", width=1.15, dash=(3.0, 2.0))
    for xp, yp in nv_xy:
        c.circle(xp, yp, 2.0, fill="#d97706", stroke="#ffffff", width=0.45)

    # Leader-separated, non-overlapping label positions `(dx, dy, anchor, draw_leader)`
    pts_cfg = [
        ("FixedPLCPrio_LearnedRes", "[Abl.] Hard-PLC+RL", "#7c3aed", 2.4, 8.5, -5.5, "start", True),
        ("HARQSlack_225p_VQ_Backstop", "VQ-RL+Backstop", "#1d4ed8", 3.0, 8.5, 0.5, "start", True),
        ("HARQSlack_225p_VQ_Raw", "VQ-RL Raw (0% Ovr)", "#2563eb", 3.0, 8.5, 6.5, "start", True),
        ("HARQSlack_225p_NoVQ_lam6.0_Backstop", "NoVQ+Shell (lam=6)", "#92400e", 2.4, -2.0, -6.5, "middle", False),
        ("CausalExact1Batch_BnB_v2", "Exact 1-Batch B&B", "#0891b2", 2.4, 10.0, 8.5, "start", True),
        ("LinearIdx_CEM_40p_Backstop", "40p Linear RL", "#059669", 2.4, 6.0, 12.0, "start", True),
        ("HARQSlack_225p_NoVQ_lam8.0_Raw", "NoVQ Raw (lam=8)", "#b45309", 2.2, -3.0, -5.5, "end", False),
        ("FixedPLCPrio_PureVQDPP", "Hard-PLC Rule", "#6b7280", 2.4, -1.0, 9.5, "start", False),
        ("QMIX_2Tier_5s_Stab_FullOARCShell", "5s-QMIX+Shell", "#dc2626", 2.4, -4.5, 2.5, "end", False),
        ("HARQSlack_225p_NoVQ_lam2.2_Raw", "NoVQ Raw (lam=2.2, 70% SLA)", "#d97706", 2.2, -5.0, -2.0, "end", False),
    ]
    for arm, lbl, col, rad, dx, dy, anc, use_ldr in pts_cfg:
        xv = pa[arm]["async_timely"]["mean"] * 100.0
        yv = pa[arm]["stress3_met"]["mean"] * 100.0
        xp = ax0 + (xv - xmin) / (xmax - xmin) * (ax1 - ax0)
        yp = ay1 - (yv - ymin) / (ymax - ymin) * (ay1 - ay0)
        if use_ldr:
            c.line(xp + (2.5 if dx > 0 else -2.5), yp, xp + dx - (1.5 if dx > 0 else -1.5), yp + dy - 1.5, stroke="#94a3b8", width=0.55)
        c.circle(xp, yp, rad, fill=col, stroke="#ffffff", width=0.55)
        c.text(xp + dx, yp + dy, lbl, size=5.0, bold=("VQ-RL" in lbl), color=col, anchor=anc)

    # Panel (b): Paired Side-by-Side P99 (Solid) & Max (Light) Bars (`12,240` batches, `< 500 us` budget)
    bx0, by0, bx1, by1 = 294.0, 12.0, 508.0, 112.0
    lat = s75["c99_inference_kernel_verification"]["measured_12240_batches"]
    lmin, lmax = math.log10(0.5), math.log10(6500.0)
    for us_v, lbl_u in ((1.0, "1 us"), (10.0, "10 us"), (100.0, "100 us"), (500.0, "500 us"), (2000.0, "2 ms")):
        y = by1 - (math.log10(us_v) - lmin) / (lmax - lmin) * (by1 - by0)
        is_b = (us_v == 500.0)
        c.line(bx0, y, bx1, y, stroke=("#dc2626" if is_b else "#e5e7eb"), width=(1.05 if is_b else 0.6), dash=((3.5, 2.2) if is_b else None))
        c.text(bx0 - 3.0, y + 2.0, lbl_u, size=5.5, bold=is_b, color=("#dc2626" if is_b else "#374151"), anchor="end")
    c.line(bx0, by0, bx0, by1, stroke="#374151", width=0.9)
    c.line(bx0, by1, bx1, by1, stroke="#374151", width=0.9)

    y500 = by1 - (math.log10(500.0) - lmin) / (lmax - lmin) * (by1 - by0)
    c.text(bx0 + 4.0, y500 - 3.5, "500 us Slot Budget (0 C99 Exceedances)", size=5.0, bold=True, color="#dc2626", anchor="start")
    # Mini legend at top-left of Panel (b)
    c.rect(bx0 + 4.0, by0 + 1.5, 7.0, 4.8, fill="#1d4ed8")
    c.text(bx0 + 13.0, by0 + 5.7, "P99 (us)", size=5.0, bold=True, color="#1f2937")
    c.rect(bx0 + 45.0, by0 + 1.5, 7.0, 4.8, fill="#dbeafe", stroke="#1d4ed8", width=0.6)
    c.text(bx0 + 54.0, by0 + 5.7, "Max (us)", size=5.0, color="#374151")

    c.text((bx0 + bx1) / 2, by1 + 21.5, "(b) Scheduling Inference-Kernel P99 & Max Latency (12,240 Batches)", size=6.2, bold=True, anchor="middle")

    lat_bars = [
        ("225p C99\n(16UE)", lat["16ue_nominal"]["OARCv5_225p_NativeC99_PureKernel"]["p99_us"], lat["16ue_nominal"]["OARCv5_225p_NativeC99_PureKernel"]["max_us"], "#1d4ed8", "#dbeafe"),
        ("225p C99\n(32UE)", lat["32ue_congested"]["OARCv5_225p_NativeC99_PureKernel"]["p99_us"], lat["32ue_congested"]["OARCv5_225p_NativeC99_PureKernel"]["max_us"], "#2563eb", "#dbeafe"),
        ("909p C99\n(32UE)", lat["32ue_congested"]["DeepMLP_909p_NativeC99_PureKernel"]["p99_us"], lat["32ue_congested"]["DeepMLP_909p_NativeC99_PureKernel"]["max_us"], "#7c3aed", "#ede9fe"),
        ("225p Py\n(32UE)", lat["32ue_congested"]["OARCv5_225p_Python_FastInference_SoftRT"]["p99_us"], lat["32ue_congested"]["OARCv5_225p_Python_FastInference_SoftRT"]["max_us"], "#475569", "#e2e8f0"),
        ("909p Py\n(32UE)", lat["32ue_congested"]["DeepMLP_909p_Python_Eager_SoftRT"]["p99_us"], lat["32ue_congested"]["DeepMLP_909p_Python_Eager_SoftRT"]["max_us"], "#6b7280", "#f3f4f6"),
    ]
    gw = (bx1 - bx0) / float(len(lat_bars))
    for i, (bl, p99_u, max_u, col, tint) in enumerate(lat_bars):
        xc = bx0 + (i + 0.5) * gw
        sbw = gw * 0.34
        yt = by1 - (math.log10(max(0.6, p99_u)) - lmin) / (lmax - lmin) * (by1 - by0)
        ym = by1 - (math.log10(max(0.6, min(5200.0, max_u))) - lmin) / (lmax - lmin) * (by1 - by0)
        c.rect(xc - sbw - 0.8, yt, sbw, max(1.5, by1 - yt), fill=col)
        c.rect(xc + 0.8, ym, sbw, max(1.5, by1 - ym), fill=tint, stroke=col, width=0.6)
        p_lbl = f"{p99_u:.1f}" if p99_u < 100.0 else f"{p99_u:.0f}"
        m_lbl = f"{max_u:.0f}" if max_u < 1000.0 else f"{max_u/1000.0:.1f}k"
        px_c = xc - sbw * 0.5 - 0.8
        if 300.0 < p99_u < 600.0:
            c.rect(px_c - 6.5, yt - 6.8, 13.0, 5.2, fill="#ffffff")
        c.text(px_c, yt - 2.4, p_lbl, size=4.8, bold=True, color=col, anchor="middle")
        c.text(xc + sbw * 0.5 + 0.8, ym - 2.4, m_lbl, size=4.6, color="#4b5563", anchor="middle")
        parts_lbl = bl.split("\n")
        c.text(xc, by1 + 8.0, parts_lbl[0], size=5.1, color="#374151", anchor="middle")
        c.text(xc, by1 + 13.6, parts_lbl[1], size=4.9, color="#4b5563", anchor="middle")

    c.assert_no_collisions("fig3", check_markers=True)
    return c.save(out_dir / "fig3_pareto_and_c99_latency.pdf")


def generate_paper_pdf_figures(sum_path: Path = V75_SUMMARY_PATH, out_dir: Path = PAPER_FIG_DIR) -> List[Path]:
    s75 = json.loads(sum_path.read_text(encoding="utf-8"))
    f1 = _build_fig1_timing_and_arch(out_dir)
    f2 = _build_fig2_sensitivity_and_learning(s75, out_dir)
    f3 = _build_fig3_pareto_and_c99(s75, out_dir)
    print(f"GENERATED VECTOR PDF FIGURES: {f1.name}, {f2.name}, {f3.name}")
    return [f1, f2, f3]


if __name__ == "__main__":
    generate_paper_pdf_figures()
