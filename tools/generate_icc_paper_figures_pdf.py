"""Zero-Dependency Pure-Python Vector PDF Figure Generator (Times-Roman + Adobe Symbol Math Fonts).

Reads locked `summary_v7_5_cert17.json` and `summary_v7_6_fortification.json` directly and emits 3 crisp,
print-legible PDF 1.4 vector figures in `paper/icc_globecom_maintrack/figures/` using IEEE Times-Roman
(`/F1..F3`) and Adobe `/Symbol` (`/F4`) for authentic Greek symbols (`tau`, `kappa`, `lambda`, `mu`, `Delta`)
and subscripts (`_{U0}`, `_{max}`), with automated bounding-box & marker collision assertions:
  - `fig1_tdd_tsn_timing_and_arch.pdf` (`252 x 140 pt` = `3.50 x 1.94 in`)
  - `fig2_tau_sensitivity_and_learning.pdf` (`516 x 146 pt` = `7.17 x 2.03 in`)
  - `fig3_pareto_and_c99_latency.pdf` (`516 x 146 pt` = `7.17 x 2.03 in`)
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import re
import sys
from typing import List, Optional, Sequence, Tuple
import zlib

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from r20_6g_tsn.std_rl.v7_5_cert17_core_and_study import V75_SUMMARY_PATH

V76_SUMMARY_PATH = ROOT / "r20_6g_tsn" / "artifacts" / "v7_6_reviewer_fortification_20261206" / "summary_v7_6_fortification.json"
PAPER_FIG_DIR = ROOT / "paper" / "icc_globecom_maintrack" / "figures"

# Adobe Base-14 `/Symbol` single-byte encodings
SYM_MAP = {
    "tau": "\x74",
    "kappa": "\x6b",
    "lambda": "\x6c",
    "mu": "\x6d",
    "Delta": "\x44",
    "eta": "\x68",
    "beta": "\x62",
    "ge": "\xb3",
    "le": "\xa3",
    "in": "\xce",
    "to": "\xae",
    "times": "\xb4",
}

_TOKEN_RE = re.compile(r"\{([A-Za-z]+)\}|_\{([^}]+)\}")


def _hex_rgb(h: str) -> Tuple[float, float, float]:
    s = h.lstrip("#")
    return (int(s[0:2], 16) / 255.0, int(s[2:4], 16) / 255.0, int(s[4:6], 16) / 255.0)


def _pdf_escape_bytes(raw_latin1: str) -> str:
    out: List[str] = []
    for ch in raw_latin1:
        code = ord(ch)
        if ch == "\\":
            out.append("\\\\")
        elif ch == "(":
            out.append("\\(")
        elif ch == ")":
            out.append("\\)")
        elif 32 <= code <= 126:
            out.append(ch)
        else:
            out.append(f"\\{code:03o}")
    return "".join(out)


def _char_width_em(ch: str, is_symbol: bool = False) -> float:
    if is_symbol:
        if ch == "\xae":
            return 1.00
        if ch in ("\xb4", "\xb3", "\xa3", "\xce"):
            return 0.68
        return 0.58
    if ch in "il.,:;|!I' ":
        return 0.27
    if ch in "()[]{}ftjr-":
        return 0.34
    if ch in "mwMW%":
        return 0.80
    if ch.isupper():
        return 0.66
    if ch.isdigit():
        return 0.50
    return 0.48


def _parse_rich_runs(markup: str) -> List[Tuple[str, str, float, float]]:
    """Parse `{tau}_{U0}` markup into `(kind, text, size_scale, dy_em)` runs (`kind` in `'text'|'sym'`)."""
    runs: List[Tuple[str, str, float, float]] = []
    pos = 0
    for m in _TOKEN_RE.finditer(markup):
        if m.start() > pos:
            runs.append(("text", markup[pos : m.start()], 1.0, 0.0))
        sym_nm, sub_txt = m.group(1), m.group(2)
        if sym_nm is not None:
            if sym_nm in SYM_MAP:
                runs.append(("sym", SYM_MAP[sym_nm], 1.0, 0.0))
            else:
                runs.append(("text", sym_nm, 1.0, 0.0))
        elif sub_txt is not None:
            runs.append(("text", sub_txt, 0.76, 0.22))
        pos = m.end()
    if pos < len(markup):
        runs.append(("text", markup[pos:], 1.0, 0.0))
    return runs


def _measure_rich_width_pt(markup: str, size: float, bold: bool = False) -> float:
    w = 0.0
    for kind, txt, sc, _ in _parse_rich_runs(markup):
        is_sym = kind == "sym"
        for ch in txt:
            w += _char_width_em(ch, is_symbol=is_sym) * size * sc * (1.05 if (bold and not is_sym) else 1.0)
    return w


class PureVectorPDFCanvas:
    """Minimalist PDF 1.4 vector canvas with Times-Roman (`/F1..F3`) and `/Symbol` (`/F4`)."""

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
        markup: str,
        size: float = 6.8,
        color: str = "#1f2937",
        bold: bool = False,
        italic: bool = False,
        anchor: str = "start",
    ) -> None:
        tw = _measure_rich_width_pt(markup, size, bold=bold)
        if anchor == "middle":
            xp = x - 0.5 * tw
        elif anchor == "end":
            xp = x - tw
        else:
            xp = x
        if xp + tw > self.w - 1.5:
            xp = max(1.5, self.w - 1.5 - tw)
        if xp < 1.5:
            xp = 1.5

        base_font = "/F2" if bold else ("/F3" if italic else "/F1")
        r, g, b = _hex_rgb(color)
        cur_x = xp
        for kind, seg_txt, sc, dy_em in _parse_rich_runs(markup):
            f_tag = "/F4" if kind == "sym" else base_font
            f_sz = size * sc
            yy = self._y(y + dy_em * size)
            self.cmds.append(
                f"q BT {f_tag} {f_sz:.2f} Tf {r:.3f} {g:.3f} {b:.3f} rg "
                f"{cur_x:.2f} {yy:.2f} Td ({_pdf_escape_bytes(seg_txt)}) Tj ET Q"
            )
            is_sym = kind == "sym"
            for ch in seg_txt:
                cur_x += _char_width_em(ch, is_symbol=is_sym) * f_sz * (1.05 if (bold and not is_sym) else 1.0)

        self.text_boxes.append((xp, y - 0.74 * size, xp + tw, y + 0.22 * size, markup))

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
                    if (x0a - rad * 0.70 < cx < x1a + rad * 0.70) and (y0a - rad * 0.70 < cy < y1a + rad * 0.70):
                        raise AssertionError(f"{fig_name}: text {ta!r} collides with marker at ({cx:.1f},{cy:.1f})")

    def save(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        stream_raw = ("\n".join(self.cmds) + "\n").encode("ascii")
        comp = zlib.compress(stream_raw, level=9)

        objs: List[bytes] = []
        objs.append(b"<< /Type /Catalog /Pages 2 0 R >>")
        objs.append(b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>")
        objs.append(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {self.w:.2f} {self.h:.2f}] "
            f"/Resources << /Font << /F1 4 0 R /F2 5 0 R /F3 6 0 R /F4 7 0 R >> >> /Contents 8 0 R >>".encode("ascii")
        )
        objs.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Times-Roman >>")
        objs.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Times-Bold >>")
        objs.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Times-Italic >>")
        objs.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Symbol >>")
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
    """Single-column (`252 x 140 pt` = `3.50 x 1.94 in`) cross-domain TDD-HARQ-802.1Qbv timing & VQ-RL diagram."""
    W, H = 252.0, 140.0
    c = PureVectorPDFCanvas(W, H)

    c.text(W / 2, 10.0, "Cross-Domain 5 ms TDD Uplink, Causal HARQ RTT, & 802.1Qbv Gate", size=7.1, bold=True, anchor="middle")

    x0, x1 = 38.0, 244.0
    tmax = 10.5
    def tx(ms: float) -> float:
        return x0 + (ms / tmax) * (x1 - x0)

    y_tdd = 19.0
    c.text(35.0, y_tdd + 8.5, "NR TDD", size=6.3, bold=True, anchor="end")
    for b_idx, b_start in ((0, 0.0), (1, 5.0)):
        c.rect(tx(b_start), y_tdd, tx(b_start + 4.0) - tx(b_start), 12.0, fill="#f3f4f6", stroke="#9ca3af", width=0.6)
        c.text((tx(b_start + 0.65) + tx(b_start + 4.0)) / 2, y_tdd + 8.5, f"DL/S (b+{b_idx})" if b_idx else "DL/S (Batch b)", size=5.8, color="#4b5563", anchor="middle")
        xc = tx(b_start + 0.5)
        c.line(xc, y_tdd - 1.5, xc, y_tdd + 13.5, stroke="#dc2626", width=0.8, dash=(2.0, 1.5))
        c.text(xc + 1.5, y_tdd - 2.3, f"Cut+{b_start+0.5:.1f}", size=5.3, color="#dc2626")
        c.rect(tx(b_start + 4.0), y_tdd, tx(0.5) - tx(0.0), 12.0, fill="#bfdbfe", stroke="#1d4ed8", width=0.7)
        c.text(tx(b_start + 4.25), y_tdd + 8.5, "U_{0}", size=5.7, bold=True, color="#1e40af", anchor="middle")
        c.rect(tx(b_start + 4.5), y_tdd, tx(0.5) - tx(0.0), 12.0, fill="#fde68a", stroke="#b45309", width=0.7)
        c.text(tx(b_start + 4.75), y_tdd + 8.5, "U_{1}", size=5.7, bold=True, color="#92400e", anchor="middle")

    y_tas = 42.0
    c.text(35.0, y_tas + 8.0, "802.1Qbv", size=6.3, bold=True, anchor="end")
    c.line(x0, y_tas + 5.5, x1, y_tas + 5.5, stroke="#9ca3af", width=0.6)
    for cyc_ms in (0.0, 5.0, 10.0):
        gx = tx(cyc_ms + 0.10)
        gw = max(3.4, tx(cyc_ms + 0.42) - gx)
        c.rect(gx, y_tas, gw, 11.0, fill="#bbf7d0", stroke="#059669", width=0.7)
        c.text(gx + gw / 2, y_tas + 17.0, f"Gate {cyc_ms:.0f}ms", size=5.2, color="#047857", anchor="middle")

    c.arrow(tx(4.25), y_tdd + 12.2, tx(5.18), y_tas, color="#1d4ed8", width=0.8, head=3.0)
    c.arrow(tx(4.75), y_tdd + 12.2, tx(10.10), y_tas, color="#b45309", width=0.8, head=3.0)
    c.text(138.0, 66.5, "U_{0} ACK (+5.0 < Cut 5.5): {kappa}_{U0} = 1 batch ({tau} {ge} 9.6 ms)", size=5.8, color="#1e40af", anchor="middle")
    c.text(138.0, 74.0, "U_{1} NACK (+5.5 {ge} Cut 5.5): {kappa}_{U1} = 2 {to} {tau}_{U0} {in} [14.60, 14.92] ms", size=5.8, bold=True, color="#92400e", anchor="middle")

    c.line(6.0, 79.5, W - 6.0, 79.5, stroke="#e5e7eb", width=0.8)
    y_b = 84.0
    bh = 42.5
    c.rect(5.0, y_b, 75.0, bh, fill="#eff6ff", stroke="#2563eb", width=0.8)
    c.text(42.5, y_b + 9.8, "1. Causal VQ & Link", size=6.2, bold=True, color="#1e3a8a", anchor="middle")
    c.text(42.5, y_b + 18.5, "Buffered VQ Q_{u}(b)", size=5.8, anchor="middle")
    c.text(42.5, y_b + 27.0, "+ VQ Link Adapt (LA)", size=5.8, anchor="middle")
    c.text(42.5, y_b + 35.5, "18-dim State / UE", size=5.6, color="#4b5563", anchor="middle")

    c.arrow(80.5, y_b + bh / 2, 88.0, y_b + bh / 2, color="#374151", width=0.9, head=3.2)

    c.rect(88.5, y_b, 79.0, bh, fill="#f5f3ff", stroke="#7c3aed", width=0.8)
    c.text(128.0, y_b + 9.8, "2. VQ-RL Actor (225)", size=6.2, bold=True, color="#5b21b6", anchor="middle")
    c.text(128.0, y_b + 18.5, "Exact Credit (0 Fallback)", size=5.8, anchor="middle")
    c.text(128.0, y_b + 27.0, "{tau}_{U0}({kappa}_{U1}) Slack Gate", size=5.8, bold=True, color="#6d28d9", anchor="middle")
    c.text(128.0, y_b + 35.5, "Unshielded CPPO-PID", size=5.6, color="#4b5563", anchor="middle")

    c.arrow(168.0, y_b + bh / 2, 175.5, y_b + bh / 2, color="#374151", width=0.9, head=3.2)

    c.rect(176.0, y_b, 71.0, bh, fill="#ecfdf5", stroke="#059669", width=0.8)
    c.text(211.5, y_b + 9.8, "3. ISO C99 Kernel", size=6.2, bold=True, color="#065f46", anchor="middle")
    c.text(211.5, y_b + 18.5, "1,888 B Static RAM", size=5.8, anchor="middle")
    c.text(211.5, y_b + 27.0, "P99 8.29 {mu}s (32 UE)", size=5.8, bold=True, color="#047857", anchor="middle")
    c.text(211.5, y_b + 35.5, "Opt. 0.21% Backstop", size=5.6, color="#4b5563", anchor="middle")

    c.text(W / 2, 135.5, "Offline {tau}_{U0} credit shaping {to} 0-malloc C99 kernel (< 500 {mu}s budget)", size=5.7, italic=True, color="#4b5563", anchor="middle")
    c.assert_no_collisions("fig1", check_markers=False)
    return c.save(out_dir / "fig1_tdd_tsn_timing_and_arch.pdf")


def _build_fig2_sensitivity_and_learning(s75: dict, s76: Optional[dict], out_dir: Path) -> Path:
    """Double-column (`516 x 146 pt` = `7.17 x 2.03 in`) Cross-Timing `{tau}_{U0}` Plateau & `5s` Learning Curves."""
    W, H = 516.0, 146.0
    c = PureVectorPDFCanvas(W, H)

    # Panel (a): `tau_U0` 5-point sensitivity on Dev (`kappa_U1=2`, `(14.50, 19.50] ms` plateau)
    tau_map = s75["dev64_tau_u0_sensitivity_and_timing"]["dev64_summary_by_tau"]
    t_items = sorted(tau_map.values(), key=lambda x: float(x["tau_u0_ms"]))
    xs_k2 = [float(x["tau_u0_ms"]) for x in t_items]

    ax0, ay0, ax1, ay1 = 36.0, 23.0, 246.0, 118.0
    xmin_t, xmax_t = min(xs_k2) - 0.55, max(xs_k2) + 0.55
    ymin_t, ymax_t = 60.0, 103.5

    px0 = ax0 + (14.50 - xmin_t) / (xmax_t - xmin_t) * (ax1 - ax0)
    px1 = ax0 + (19.50 - xmin_t) / (xmax_t - xmin_t) * (ax1 - ax0)
    c.rect(px0, ay0, px1 - px0, ay1 - ay0, fill="#ecfdf5")
    c.text((px0 + px1) / 2, ay1 - 5.0, "Invariance Plateau (14.5, 19.5] ms", size=5.7, bold=True, color="#047857", anchor="middle")

    for yv in (65, 75, 85, 95, 100):
        y = ay1 - (yv - ymin_t) / (ymax_t - ymin_t) * (ay1 - ay0)
        c.line(ax0, y, ax1, y, stroke="#e5e7eb", width=0.6)
        c.text(ax0 - 3.0, y + 2.1, f"{yv}%", size=6.0, color="#374151", anchor="end")

    for xv in xs_k2:
        x = ax0 + (xv - xmin_t) / (xmax_t - xmin_t) * (ax1 - ax0)
        c.line(x, ay0, x, ay1, stroke="#e5e7eb", width=0.6)
        c.text(x, ay1 + 9.0, f"{xv:.1f}", size=5.8, bold=(xv == 14.6), color="#1f2937", anchor="middle")
    c.line(ax0, ay0, ax0, ay1, stroke="#374151", width=0.9)
    c.line(ax0, ay1, ax1, ay1, stroke="#374151", width=0.9)
    c.text((ax0 + ax1) / 2, ay1 + 20.5, "(a) Threshold {tau}_{U0} (ms) on Dev Episodes (10 Seeds)", size=6.8, bold=True, anchor="middle")

    t_series = [
        (xs_k2, [x["modes"]["Raw"]["nom_16ue"]["sla"]["mean"] * 100 for x in t_items], "#059669", "Nom SLA (Raw)", None),
        (xs_k2, [x["modes"]["Raw"]["nom_16ue"]["async_timely"]["mean"] * 100 for x in t_items], "#1d4ed8", "Nom Async Rate", None),
        (xs_k2, [x["modes"]["Raw"]["bler20_inf"]["sla"]["mean"] * 100 for x in t_items], "#d97706", "InF-BLER20 SLA", (3.2, 2.0)),
        (xs_k2, [x["modes"]["Raw"]["eesm_bler20"]["sla"]["mean"] * 100 for x in t_items], "#dc2626", "EESM-BLER20 SLA", (1.8, 1.8)),
    ]

    for si, (xlist, vals, col, nm, dash) in enumerate(t_series):
        pts = []
        for xv, yv in zip(xlist, vals):
            xp = ax0 + (xv - xmin_t) / (xmax_t - xmin_t) * (ax1 - ax0)
            yp = ay1 - (max(ymin_t, min(ymax_t, yv)) - ymin_t) / (ymax_t - ymin_t) * (ay1 - ay0)
            pts.append((xp, yp))
        c.polyline(pts, stroke=col, width=1.4, dash=dash)
        for xp, yp in pts:
            c.circle(xp, yp, 2.0, fill=col, stroke="#ffffff", width=0.45)
        lx = ax0 + (si % 2) * 108.0
        ly = 6.8 + (si // 2) * 8.5
        c.line(lx, ly, lx + 9.5, ly, stroke=col, width=1.5, dash=dash)
        c.text(lx + 12.0, ly + 2.1, nm, size=5.8, color="#1f2937")

    # Panel (b): 5s Validation Curves (`355.2k` vs `600k` batches)
    qc = s75["qmix_5s_learning_curve_characterization"]
    vq_c = qc["mean_vq_learning_curve"]
    qm_c = qc["mean_qmix_5s_learning_curve"]
    bx0, by0, bx1, by1 = 284.0, 23.0, 508.0, 118.0
    xmin_b, xmax_b = 45000.0, 615000.0
    ymin_b, ymax_b = 58.0, 103.5

    for yv in (60, 70, 80, 90, 100):
        y = by1 - (yv - ymin_b) / (ymax_b - ymin_b) * (by1 - by0)
        c.line(bx0, y, bx1, y, stroke="#e5e7eb", width=0.6)
        c.text(bx0 - 3.0, y + 2.1, f"{yv}%", size=6.0, color="#374151", anchor="end")
    for xv in (60000, 200000, 355200, 480000, 600000):
        x = bx0 + (xv - xmin_b) / (xmax_b - xmin_b) * (bx1 - bx0)
        is_cut = xv == 355200
        c.line(x, by0, x, by1, stroke=("#2563eb" if is_cut else "#e5e7eb"), width=(0.95 if is_cut else 0.6), dash=((3.0, 2.0) if is_cut else None))
        lbl = "355k (1{times})" if is_cut else f"{int(round(xv/1000.0))}k"
        c.text(x, by1 + 9.0, lbl, size=5.8, bold=is_cut, color=("#1d4ed8" if is_cut else "#374151"), anchor="middle")
    c.line(bx0, by0, bx0, by1, stroke="#374151", width=0.9)
    c.line(bx0, by1, bx1, by1, stroke="#374151", width=0.9)
    c.text((bx0 + bx1) / 2, by1 + 20.5, "(b) Training Batches ({times}1000) {to} 5 s Validation (10 Seeds)", size=6.8, bold=True, anchor="middle")

    b_series = [
        ([(float(p["train_batches"]), p["val5s_met_mean"] * 100) for p in vq_c], "#059669", "VQ-RL SLA (355k)", None),
        ([(float(p["train_batches"]), p["val5s_async_timely_mean"] * 100) for p in vq_c], "#1d4ed8", "VQ-RL Async (355k)", None),
        ([(float(p["train_batches"]), p["val5s_met_mean"] * 100) for p in qm_c], "#10b981", "5s-QMIX SLA (600k)", (3.2, 2.2)),
        ([(float(p["train_batches"]), p["val5s_async_timely_mean"] * 100) for p in qm_c], "#dc2626", "5s-QMIX Async (600k)", None),
    ]
    for si, (xy_l, col, nm, dash) in enumerate(b_series):
        pts = []
        for xv, yv in xy_l:
            xp = bx0 + (max(xmin_b, min(xmax_b, xv)) - xmin_b) / (xmax_b - xmin_b) * (bx1 - bx0)
            yp = by1 - (max(ymin_b, min(ymax_b, yv)) - ymin_b) / (ymax_b - ymin_b) * (by1 - by0)
            pts.append((xp, yp))
        c.polyline(pts, stroke=col, width=1.4, dash=dash)
        for xp, yp in pts:
            c.circle(xp, yp, 1.9, fill=col, stroke="#ffffff", width=0.45)
        lx = bx0 + (si % 2) * 113.0
        ly = 6.8 + (si // 2) * 8.5
        c.line(lx, ly, lx + 9.5, ly, stroke=col, width=1.5, dash=dash)
        c.text(lx + 12.0, ly + 2.1, nm, size=5.8, color="#1f2937")

    note_str = f"5s-QMIX 1.69{{times}} budget (Final SLA {qm_c[-1]['val5s_met_mean']*100:.1f}%, TD {qm_c[0]['td_loss_huber_mean']:.2f} {{to}} {qm_c[-1]['td_loss_huber_mean']:.2f})"
    nw = _measure_rich_width_pt(note_str, 5.5) + 6.0
    c.rect(bx0 + 4.0, by1 - 13.0, nw, 10.0, fill="#ffffff", stroke="#cbd5e1", width=0.5)
    c.text(bx0 + 7.0, by1 - 5.8, note_str, size=5.5, color="#374151")
    c.assert_no_collisions("fig2", check_markers=False)
    return c.save(out_dir / "fig2_tau_sensitivity_and_learning.pdf")


def _build_fig3_pareto_and_c99(s75: dict, out_dir: Path) -> Path:
    """Double-column (`516 x 146 pt` = `7.17 x 2.03 in`) 2D Pareto & Paired C99 Kernel Latency."""
    W, H = 516.0, 146.0
    c = PureVectorPDFCanvas(W, H)

    pa = s75["panel_a_cert17_16ue"]
    ax0, ay0, ax1, ay1 = 34.0, 12.0, 256.0, 114.0
    xmin, xmax = 60.0, 85.2
    ymin, ymax = 52.0, 94.8

    for xv in (60, 65, 70, 75, 80):
        x = ax0 + (xv - xmin) / (xmax - xmin) * (ax1 - ax0)
        c.line(x, ay0, x, ay1, stroke="#e5e7eb", width=0.6)
        c.text(x, ay1 + 9.0, f"{xv}%", size=5.9, color="#374151", anchor="middle")
    for yv in (55, 65, 75, 85, 93):
        y = ay1 - (yv - ymin) / (ymax - ymin) * (ay1 - ay0)
        c.line(ax0, y, ax1, y, stroke="#e5e7eb", width=0.6)
        c.text(ax0 - 3.0, y + 2.1, f"{yv}%", size=5.9, color="#374151", anchor="end")
    c.line(ax0, ay0, ax0, ay1, stroke="#374151", width=0.9)
    c.line(ax0, ay1, ax1, ay1, stroke="#374151", width=0.9)
    c.text((ax0 + ax1) / 2, ay1 + 21.5, "(a) Blind Nominal Async (%) vs. 3-Stress SLA (%)", size=6.8, bold=True, anchor="middle")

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
    c.polyline(nv_xy, stroke="#d97706", width=1.2, dash=(3.0, 2.0))
    for xp, yp in nv_xy:
        c.circle(xp, yp, 2.1, fill="#d97706", stroke="#ffffff", width=0.45)

    pts_cfg = [
        ("FixedPLCPrio_LearnedRes", "[Abl.] Hard-PLC+RL", "#7c3aed", 2.4, 8.5, -5.8, "start", True),
        ("HARQSlack_225p_VQ_Backstop", "VQ-RL+Backstop", "#1d4ed8", 3.0, 8.5, 0.6, "start", True),
        ("HARQSlack_225p_VQ_Raw", "VQ-RL Raw (0% Ovr)", "#2563eb", 3.0, 8.5, 7.2, "start", True),
        ("HARQSlack_225p_NoVQ_lam6.0_Backstop", "NoVQ+Shell ({lambda}=6)", "#92400e", 2.4, -2.0, -6.8, "middle", False),
        ("CausalExact1Batch_BnB_v2", "Exact 1-Batch B&B", "#0891b2", 2.4, 10.0, 9.2, "start", True),
        ("LinearIdx_CEM_40p_Backstop", "Linear-40 RL", "#059669", 2.4, 6.5, 13.0, "start", True),
        ("HARQSlack_225p_NoVQ_lam8.0_Raw", "NoVQ Raw ({lambda}=8)", "#b45309", 2.2, -3.0, -5.8, "end", False),
        ("FixedPLCPrio_PureVQDPP", "Hard-PLC+VQ-DPP", "#6b7280", 2.4, -1.0, 10.0, "start", False),
        ("QMIX_2Tier_5s_Stab_FullOARCShell", "5s-QMIX+Shell", "#dc2626", 2.4, -4.5, 2.8, "end", False),
        ("HARQSlack_225p_NoVQ_lam2.2_Raw", "NoVQ Raw ({lambda}=2.2, 70% SLA)", "#d97706", 2.2, -5.0, -2.0, "end", False),
    ]
    for arm, lbl, col, rad, dx, dy, anc, use_ldr in pts_cfg:
        xv = pa[arm]["async_timely"]["mean"] * 100.0
        yv = pa[arm]["stress3_met"]["mean"] * 100.0
        xp = ax0 + (xv - xmin) / (xmax - xmin) * (ax1 - ax0)
        yp = ay1 - (yv - ymin) / (ymax - ymin) * (ay1 - ay0)
        if use_ldr:
            c.line(xp + (2.6 if dx > 0 else -2.6), yp, xp + dx - (1.5 if dx > 0 else -1.5), yp + dy - 1.5, stroke="#94a3b8", width=0.55)
        c.circle(xp, yp, rad, fill=col, stroke="#ffffff", width=0.55)
        c.text(xp + dx, yp + dy, lbl, size=5.5, bold=("VQ-RL" in lbl), color=col, anchor=anc)

    # Panel (b): Paired Side-by-Side P99 & Max Bars (`12,240` batches, `< 500 us` budget)
    bx0, by0, bx1, by1 = 294.0, 12.0, 508.0, 114.0
    lat = s75["c99_inference_kernel_verification"]["measured_12240_batches"]
    lmin, lmax = math.log10(0.5), math.log10(6800.0)
    for us_v, lbl_u in ((1.0, "1 {mu}s"), (10.0, "10 {mu}s"), (100.0, "100 {mu}s"), (500.0, "500 {mu}s"), (2000.0, "2 ms")):
        y = by1 - (math.log10(us_v) - lmin) / (lmax - lmin) * (by1 - by0)
        is_b = us_v == 500.0
        c.line(bx0, y, bx1, y, stroke=("#dc2626" if is_b else "#e5e7eb"), width=(1.05 if is_b else 0.6), dash=((3.5, 2.2) if is_b else None))
        c.text(bx0 - 3.0, y + 2.1, lbl_u, size=5.8, bold=is_b, color=("#dc2626" if is_b else "#374151"), anchor="end")
    c.line(bx0, by0, bx0, by1, stroke="#374151", width=0.9)
    c.line(bx0, by1, bx1, by1, stroke="#374151", width=0.9)

    y500 = by1 - (math.log10(500.0) - lmin) / (lmax - lmin) * (by1 - by0)
    c.text(bx0 + 4.0, y500 - 3.8, "500 {mu}s Slot Budget (0 C99 Exceedances)", size=5.5, bold=True, color="#dc2626", anchor="start")
    c.rect(bx0 + 4.0, by0 + 1.5, 7.2, 5.0, fill="#1d4ed8")
    c.text(bx0 + 13.0, by0 + 6.0, "P99 ({mu}s)", size=5.5, bold=True, color="#1f2937")
    c.rect(bx0 + 48.0, by0 + 1.5, 7.2, 5.0, fill="#dbeafe", stroke="#1d4ed8", width=0.6)
    c.text(bx0 + 57.0, by0 + 6.0, "Max ({mu}s)", size=5.5, color="#374151")

    c.text((bx0 + bx1) / 2, by1 + 21.5, "(b) Kernel-Only P99 & Max Latency (12,240 Batches)", size=6.8, bold=True, anchor="middle")

    lat_bars = [
        ("MLP-225 C99\n(16 UE)", lat["16ue_nominal"]["OARCv5_225p_NativeC99_PureKernel"]["p99_us"], lat["16ue_nominal"]["OARCv5_225p_NativeC99_PureKernel"]["max_us"], "#1d4ed8", "#dbeafe"),
        ("MLP-225 C99\n(32 UE)", lat["32ue_congested"]["OARCv5_225p_NativeC99_PureKernel"]["p99_us"], lat["32ue_congested"]["OARCv5_225p_NativeC99_PureKernel"]["max_us"], "#2563eb", "#dbeafe"),
        ("MLP-909 C99\n(32 UE)", lat["32ue_congested"]["DeepMLP_909p_NativeC99_PureKernel"]["p99_us"], lat["32ue_congested"]["DeepMLP_909p_NativeC99_PureKernel"]["max_us"], "#7c3aed", "#ede9fe"),
        ("MLP-225 Py\n(32 UE)", lat["32ue_congested"]["OARCv5_225p_Python_FastInference_SoftRT"]["p99_us"], lat["32ue_congested"]["OARCv5_225p_Python_FastInference_SoftRT"]["max_us"], "#475569", "#e2e8f0"),
        ("MLP-909 Py\n(32 UE)", lat["32ue_congested"]["DeepMLP_909p_Python_Eager_SoftRT"]["p99_us"], lat["32ue_congested"]["DeepMLP_909p_Python_Eager_SoftRT"]["max_us"], "#6b7280", "#f3f4f6"),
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
            c.rect(px_c - 7.0, yt - 7.2, 14.0, 5.6, fill="#ffffff")
        c.text(px_c, yt - 2.5, p_lbl, size=5.3, bold=True, color=col, anchor="middle")
        c.text(xc + sbw * 0.5 + 0.8, ym - 2.5, m_lbl, size=5.1, color="#4b5563", anchor="middle")
        parts_lbl = bl.split("\n")
        c.text(xc, by1 + 8.5, parts_lbl[0], size=5.4, color="#374151", anchor="middle")
        c.text(xc, by1 + 14.5, parts_lbl[1], size=5.2, color="#4b5563", anchor="middle")

    c.assert_no_collisions("fig3", check_markers=True)
    return c.save(out_dir / "fig3_pareto_and_c99_latency.pdf")


def generate_paper_pdf_figures(
    sum_path: Path = V75_SUMMARY_PATH,
    s76_path: Path = V76_SUMMARY_PATH,
    out_dir: Path = PAPER_FIG_DIR,
) -> List[Path]:
    s75 = json.loads(sum_path.read_text(encoding="utf-8"))
    s76 = json.loads(s76_path.read_text(encoding="utf-8")) if s76_path.exists() else None
    f1 = _build_fig1_timing_and_arch(out_dir)
    f2 = _build_fig2_sensitivity_and_learning(s75, s76, out_dir)
    f3 = _build_fig3_pareto_and_c99(s75, out_dir)
    print(f"GENERATED VECTOR PDF FIGURES (s76_loaded={s76 is not None}): {f1.name}, {f2.name}, {f3.name}")
    return [f1, f2, f3]


if __name__ == "__main__":
    generate_paper_pdf_figures()
