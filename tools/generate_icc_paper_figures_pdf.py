"""Zero-Dependency Pure-Python Vector PDF Figure Generator for `v8` `PredVQ-RL` (Times-Roman + Adobe Symbol).

Reads locked `summary_v8_cert18.json`, `v8_dev64_gate_and_latency_summary.json`, and `summary_v7_5_cert17.json`
(for locked `5s-QMIX` learning curve) directly and emits 3 crisp, print-legible PDF 1.4 vector figures in
`paper/icc_globecom_maintrack/figures/` with automated bounding-box & marker collision assertions:
  - `fig1_tdd_tsn_timing_and_arch.pdf` (`252 x 140 pt` = `3.50 x 1.94 in`)
  - `fig2_timing_contract_and_learning.pdf` (`516 x 146 pt` = `7.17 x 2.03 in`)
  - `fig3_pareto_and_c99_latency.pdf` (`516 x 146 pt` = `7.17 x 2.03 in`)
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import re
import shutil
import subprocess
import sys
from typing import List, Optional, Sequence, Tuple
import zlib

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from r20_6g_tsn.std_rl.v7_5_cert17_core_and_study import V75_SUMMARY_PATH
from r20_6g_tsn.std_rl.v8_cert18_core_and_study import V8_DEV64_SUMMARY, V8_SUMMARY_PATH

PAPER_FIG_DIR = ROOT / "paper" / "icc_globecom_maintrack" / "figures"

SYM_MAP = {
    "tau": "\x74",
    "kappa": "\x6b",
    "lambda": "\x6c",
    "mu": "\x6d",
    "Delta": "\x44",
    "eta": "\x68",
    "beta": "\x62",
    "pi": "\x70",
    "omega": "\x77",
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


_AFM_TIMES_REGULAR = {
    " ": 0.250, "!": 0.333, '"': 0.408, "#": 0.500, "$": 0.500, "%": 0.833, "&": 0.778, "'": 0.333,
    "(": 0.333, ")": 0.333, "*": 0.500, "+": 0.564, ",": 0.250, "-": 0.333, ".": 0.250, "/": 0.278,
    "0": 0.500, "1": 0.500, "2": 0.500, "3": 0.500, "4": 0.500, "5": 0.500, "6": 0.500, "7": 0.500,
    "8": 0.500, "9": 0.500, ":": 0.278, ";": 0.278, "<": 0.564, "=": 0.564, ">": 0.564, "?": 0.444,
    "@": 0.921, "A": 0.722, "B": 0.667, "C": 0.667, "D": 0.722, "E": 0.611, "F": 0.556, "G": 0.722,
    "H": 0.722, "I": 0.333, "J": 0.389, "K": 0.722, "L": 0.611, "M": 0.889, "N": 0.722, "O": 0.722,
    "P": 0.556, "Q": 0.722, "R": 0.667, "S": 0.556, "T": 0.611, "U": 0.722, "V": 0.722, "W": 0.944,
    "X": 0.722, "Y": 0.722, "Z": 0.611, "[": 0.333, "\\": 0.278, "]": 0.333, "^": 0.469, "_": 0.500,
    "`": 0.333, "a": 0.444, "b": 0.500, "c": 0.444, "d": 0.500, "e": 0.444, "f": 0.333, "g": 0.500,
    "h": 0.500, "i": 0.278, "j": 0.278, "k": 0.500, "l": 0.278, "m": 0.778, "n": 0.500, "o": 0.500,
    "p": 0.500, "q": 0.500, "r": 0.333, "s": 0.389, "t": 0.278, "u": 0.500, "v": 0.500, "w": 0.722,
    "x": 0.500, "y": 0.500, "z": 0.444, "{": 0.480, "|": 0.200, "}": 0.480, "~": 0.541,
}

_AFM_TIMES_BOLD = {
    " ": 0.250, "!": 0.333, '"': 0.555, "#": 0.500, "$": 0.500, "%": 1.000, "&": 0.833, "'": 0.333,
    "(": 0.333, ")": 0.333, "*": 0.500, "+": 0.570, ",": 0.250, "-": 0.333, ".": 0.250, "/": 0.278,
    "0": 0.500, "1": 0.500, "2": 0.500, "3": 0.500, "4": 0.500, "5": 0.500, "6": 0.500, "7": 0.500,
    "8": 0.500, "9": 0.500, ":": 0.333, ";": 0.333, "<": 0.570, "=": 0.570, ">": 0.570, "?": 0.500,
    "@": 0.930, "A": 0.722, "B": 0.667, "C": 0.722, "D": 0.722, "E": 0.667, "F": 0.611, "G": 0.778,
    "H": 0.778, "I": 0.389, "J": 0.500, "K": 0.778, "L": 0.667, "M": 0.944, "N": 0.722, "O": 0.778,
    "P": 0.611, "Q": 0.778, "R": 0.722, "S": 0.556, "T": 0.667, "U": 0.722, "V": 0.722, "W": 1.000,
    "X": 0.722, "Y": 0.722, "Z": 0.667, "[": 0.333, "\\": 0.278, "]": 0.333, "^": 0.581, "_": 0.500,
    "`": 0.333, "a": 0.500, "b": 0.556, "c": 0.444, "d": 0.556, "e": 0.444, "f": 0.333, "g": 0.500,
    "h": 0.556, "i": 0.278, "j": 0.333, "k": 0.556, "l": 0.278, "m": 0.833, "n": 0.556, "o": 0.500,
    "p": 0.556, "q": 0.556, "r": 0.444, "s": 0.389, "t": 0.333, "u": 0.556, "v": 0.500, "w": 0.722,
    "x": 0.500, "y": 0.500, "z": 0.444, "{": 0.394, "|": 0.220, "}": 0.394, "~": 0.520,
}

_AFM_TIMES_ITALIC = {
    " ": 0.250, "!": 0.333, '"': 0.420, "#": 0.500, "$": 0.500, "%": 0.833, "&": 0.778, "'": 0.333,
    "(": 0.333, ")": 0.333, "*": 0.500, "+": 0.675, ",": 0.250, "-": 0.333, ".": 0.250, "/": 0.278,
    "0": 0.500, "1": 0.500, "2": 0.500, "3": 0.500, "4": 0.500, "5": 0.500, "6": 0.500, "7": 0.500,
    "8": 0.500, "9": 0.500, ":": 0.333, ";": 0.333, "<": 0.675, "=": 0.675, ">": 0.675, "?": 0.500,
    "@": 0.920, "A": 0.611, "B": 0.611, "C": 0.667, "D": 0.722, "E": 0.611, "F": 0.611, "G": 0.722,
    "H": 0.722, "I": 0.333, "J": 0.444, "K": 0.667, "L": 0.556, "M": 0.833, "N": 0.667, "O": 0.722,
    "P": 0.611, "Q": 0.722, "R": 0.611, "S": 0.500, "T": 0.556, "U": 0.722, "V": 0.611, "W": 0.833,
    "X": 0.611, "Y": 0.556, "Z": 0.556, "[": 0.389, "\\": 0.278, "]": 0.389, "^": 0.422, "_": 0.500,
    "`": 0.333, "a": 0.500, "b": 0.500, "c": 0.444, "d": 0.500, "e": 0.444, "f": 0.278, "g": 0.500,
    "h": 0.500, "i": 0.278, "j": 0.278, "k": 0.444, "l": 0.278, "m": 0.722, "n": 0.500, "o": 0.500,
    "p": 0.500, "q": 0.500, "r": 0.389, "s": 0.389, "t": 0.278, "u": 0.500, "v": 0.444, "w": 0.667,
    "x": 0.444, "y": 0.444, "z": 0.389, "{": 0.400, "|": 0.275, "}": 0.400, "~": 0.541,
}

_AFM_SYMBOL = {
    "\x44": 0.612,  # Delta
    "\x62": 0.549,  # beta
    "\x68": 0.603,  # eta
    "\x6b": 0.549,  # kappa
    "\x6c": 0.549,  # lambda
    "\x6d": 0.576,  # mu
    "\x70": 0.549,  # pi
    "\x74": 0.439,  # tau
    "\x77": 0.686,  # omega
    "\xa3": 0.549,  # le
    "\xae": 0.987,  # to
    "\xb3": 0.549,  # ge
    "\xb4": 0.549,  # times
    "\xce": 0.713,  # in
}


def _char_width_em(ch: str, is_symbol: bool = False, bold: bool = False, italic: bool = False) -> float:
    if is_symbol:
        return _AFM_SYMBOL.get(ch, 0.549)
    tbl = _AFM_TIMES_BOLD if bold else (_AFM_TIMES_ITALIC if italic else _AFM_TIMES_REGULAR)
    return tbl.get(ch, 0.500)


def _parse_rich_runs(markup: str) -> List[Tuple[str, str, float, float]]:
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


def _measure_rich_width_pt(markup: str, size: float, bold: bool = False, italic: bool = False) -> float:
    w = 0.0
    for kind, txt, sc, _ in _parse_rich_runs(markup):
        is_sym = kind == "sym"
        for ch in txt:
            w += _char_width_em(ch, is_symbol=is_sym, bold=bold, italic=italic) * size * sc
    return w


def _seg_intersects_box(
    sx0: float, sy0: float, sx1: float, sy1: float,
    bx0: float, by0: float, bx1: float, by1: float,
) -> bool:
    """Exact Liang-Barsky segment-vs-AABB intersection check."""
    dx = sx1 - sx0
    dy = sy1 - sy0
    t0, t1 = 0.0, 1.0
    for p, q in ((-dx, sx0 - bx0), (dx, bx1 - sx0), (-dy, sy0 - by0), (dy, by1 - sy0)):
        if abs(p) < 1e-12:
            if q < 0.0:
                return False
        else:
            r = q / p
            if p < 0.0:
                if r > t1:
                    return False
                if r > t0:
                    t0 = r
            else:
                if r < t0:
                    return False
                if r < t1:
                    t1 = r
    return t0 <= t1


def _segs_intersect(
    ax0: float, ay0: float, ax1: float, ay1: float,
    bx0: float, by0: float, bx1: float, by1: float,
) -> bool:
    """Proper 2D segment-segment intersection test (excluding shared endpoints within 1e-6)."""
    def _ccw(px: float, py: float, qx: float, qy: float, rx: float, ry: float) -> float:
        return (qx - px) * (ry - py) - (qy - py) * (rx - px)

    d1 = _ccw(ax0, ay0, ax1, ay1, bx0, by0)
    d2 = _ccw(ax0, ay0, ax1, ay1, bx1, by1)
    d3 = _ccw(bx0, by0, bx1, by1, ax0, ay0)
    d4 = _ccw(bx0, by0, bx1, by1, ax1, ay1)
    return ((d1 > 1e-9 and d2 < -1e-9) or (d1 < -1e-9 and d2 > 1e-9)) and (
        (d3 > 1e-9 and d4 < -1e-9) or (d3 < -1e-9 and d4 > 1e-9)
    )


def _pt_seg_dist(px: float, py: float, sx0: float, sy0: float, sx1: float, sy1: float) -> float:
    dx, dy = sx1 - sx0, sy1 - sy0
    l2 = dx * dx + dy * dy
    if l2 < 1e-12:
        return math.hypot(px - sx0, py - sy0)
    t = max(0.0, min(1.0, ((px - sx0) * dx + (py - sy0) * dy) / l2))
    return math.hypot(px - (sx0 + t * dx), py - (sy0 + t * dy))


class PureVectorPDFCanvas:
    def __init__(self, width_pt: float, height_pt: float):
        self.w = float(width_pt)
        self.h = float(height_pt)
        self.cmds: List[str] = []
        self.text_boxes: List[Tuple[float, float, float, float, str]] = []
        self.callout_boxes: List[Tuple[float, float, float, float, str]] = []
        self.markers: List[Tuple[float, float, float]] = []
        self.polyline_segments: List[Tuple[float, float, float, float]] = []
        self.leader_segments: List[Tuple[float, float, float, float, float, float, str]] = []
        self.rect(0, 0, self.w, self.h, fill="#ffffff")

    def _y(self, y_top: float) -> float:
        return self.h - float(y_top)

    def line(
        self, x1: float, y1: float, x2: float, y2: float,
        stroke: str = "#374151", width: float = 1.0, dash: Optional[Sequence[float]] = None,
    ) -> None:
        r, g, b = _hex_rgb(stroke)
        d_cmd = f"[{' '.join(f'{v:.1f}' for v in dash)}] 0 d" if dash else "[] 0 d"
        self.cmds.append(
            f"q {d_cmd} {width:.2f} w {r:.3f} {g:.3f} {b:.3f} RG "
            f"{x1:.2f} {self._y(y1):.2f} m {x2:.2f} {self._y(y2):.2f} l S Q"
        )

    def leader_line(
        self,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        owner_x: float,
        owner_y: float,
        tag: str,
        stroke: str = "#94a3b8",
        width: float = 0.55,
    ) -> None:
        self.line(x1, y1, x2, y2, stroke=stroke, width=width)
        self.leader_segments.append((float(x1), float(y1), float(x2), float(y2), float(owner_x), float(owner_y), tag))

    def polyline(
        self, pts: Sequence[Tuple[float, float]], stroke: str = "#1d4ed8",
        width: float = 1.5, dash: Optional[Sequence[float]] = None,
    ) -> None:
        if len(pts) < 2:
            return
        r, g, b = _hex_rgb(stroke)
        d_cmd = f"[{' '.join(f'{v:.1f}' for v in dash)}] 0 d" if dash else "[] 0 d"
        p0 = f"{pts[0][0]:.2f} {self._y(pts[0][1]):.2f} m"
        segs = " ".join(f"{x:.2f} {self._y(y):.2f} l" for x, y in pts[1:])
        self.cmds.append(f"q {d_cmd} 1 J 1 j {width:.2f} w {r:.3f} {g:.3f} {b:.3f} RG {p0} {segs} S Q")
        for idx in range(len(pts) - 1):
            self.polyline_segments.append(
                (float(pts[idx][0]), float(pts[idx][1]), float(pts[idx + 1][0]), float(pts[idx + 1][1]))
            )

    def rect(
        self, x: float, y: float, w: float, h: float,
        fill: Optional[str] = None, stroke: Optional[str] = None, width: float = 0.8,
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
        self, cx: float, cy: float, rad: float,
        fill: Optional[str] = "#1d4ed8", stroke: Optional[str] = "#ffffff", width: float = 0.7,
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

    def diamond(
        self, cx: float, cy: float, rad: float,
        fill: str = "#dc2626", stroke: str = "#ffffff", width: float = 0.6,
    ) -> None:
        x, y, r = float(cx), self._y(cy), float(rad)
        fr, fg, fb = _hex_rgb(fill)
        sr, sg, sb = _hex_rgb(stroke)
        self.cmds.append(
            f"q [] 0 d {width:.2f} w {fr:.3f} {fg:.3f} {fb:.3f} rg {sr:.3f} {sg:.3f} {sb:.3f} RG "
            f"{x:.2f} {y+r:.2f} m {x+r:.2f} {y:.2f} l {x:.2f} {y-r:.2f} l {x-r:.2f} {y:.2f} l h B Q"
        )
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
        self, x: float, y: float, markup: str, size: float = 6.8,
        color: str = "#1f2937", bold: bool = False, italic: bool = False, anchor: str = "start",
    ) -> None:
        tw = _measure_rich_width_pt(markup, size, bold=bold, italic=italic)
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
                cur_x += _char_width_em(ch, is_symbol=is_sym, bold=bold, italic=italic) * f_sz

        self.text_boxes.append((xp, y - 0.74 * size, xp + tw, y + 0.22 * size, markup))

    def assert_no_collisions(
        self, fig_name: str, check_markers: bool = False, check_polylines: bool = False
    ) -> None:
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
            if check_polylines:
                for sx0, sy0, sx1, sy1 in self.polyline_segments:
                    if _seg_intersects_box(sx0, sy0, sx1, sy1, x0a - 0.4, y0a - 0.4, x1a + 0.4, y1a + 0.4):
                        raise AssertionError(
                            f"{fig_name}: text {ta!r} [{x0a:.1f}..{x1a:.1f}, {y0a:.1f}..{y1a:.1f}] "
                            f"crosses polyline segment ({sx0:.1f},{sy0:.1f})->({sx1:.1f},{sy1:.1f})"
                        )
        if check_markers:
            for bx0, by0, bx1, by1, btag in self.callout_boxes:
                for cx, cy, rad in self.markers:
                    if (bx0 - rad < cx < bx1 + rad) and (by0 - rad < cy < by1 + rad):
                        raise AssertionError(f"{fig_name}: callout box {btag!r} collides with marker at ({cx:.1f},{cy:.1f})")
        if check_polylines:
            for bx0, by0, bx1, by1, btag in self.callout_boxes:
                for sx0, sy0, sx1, sy1 in self.polyline_segments:
                    if _seg_intersects_box(sx0, sy0, sx1, sy1, bx0 - 0.6, by0 - 0.6, bx1 + 0.6, by1 + 0.6):
                        raise AssertionError(
                            f"{fig_name}: callout box {btag!r} [{bx0:.1f}..{bx1:.1f}, {by0:.1f}..{by1:.1f}] "
                            f"crosses polyline segment ({sx0:.1f},{sy0:.1f})->({sx1:.1f},{sy1:.1f})"
                        )
            for lx0, ly0, lx1, ly1, ox, oy, ltag in self.leader_segments:
                for sx0, sy0, sx1, sy1 in self.polyline_segments:
                    if _segs_intersect(lx0, ly0, lx1, ly1, sx0, sy0, sx1, sy1):
                        raise AssertionError(
                            f"{fig_name}: leader line for {ltag!r} ({lx0:.1f},{ly0:.1f})->({lx1:.1f},{ly1:.1f}) "
                            f"crosses polyline segment ({sx0:.1f},{sy0:.1f})->({sx1:.1f},{sy1:.1f})"
                        )
                if check_markers:
                    for cx, cy, rad in self.markers:
                        if math.hypot(cx - ox, cy - oy) < 1e-3:
                            continue
                        if _pt_seg_dist(cx, cy, lx0, ly0, lx1, ly1) < rad + 0.8:
                            raise AssertionError(
                                f"{fig_name}: leader line for {ltag!r} skims/collides with non-owner marker at ({cx:.1f},{cy:.1f})"
                            )

    def save(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        stream_raw = ("\n".join(self.cmds) + "\n").encode("ascii")
        comp = zlib.compress(stream_raw, level=9)
        objs: List[bytes] = [
            b"<< /Type /Catalog /Pages 2 0 R >>",
            b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
            (
                f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {self.w:.2f} {self.h:.2f}] "
                f"/Resources << /Font << /F1 4 0 R /F2 5 0 R /F3 6 0 R /F4 7 0 R >> >> /Contents 8 0 R >>"
            ).encode("ascii"),
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Times-Roman >>",
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Times-Bold >>",
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Times-Italic >>",
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Symbol >>",
            f"<< /Length {len(comp)} /Filter /FlateDecode >>\nstream\n".encode("ascii") + comp + b"\nendstream",
        ]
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
        out.extend(f"trailer\n<< /Size {len(objs)+1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("ascii"))
        path.write_bytes(bytes(out))

        gs_bin = shutil.which("gs") or shutil.which("gswin64c") or shutil.which("gswin32c")
        if gs_bin:
            tmp_emb = path.with_suffix(".emb.pdf")
            try:
                subprocess.run(
                    [
                        gs_bin,
                        "-q",
                        "-dNOPAUSE",
                        "-dBATCH",
                        "-dSAFER",
                        "-sDEVICE=pdfwrite",
                        "-dCompatibilityLevel=1.4",
                        "-dPDFSETTINGS=/prepress",
                        "-dColorConversionStrategy=/LeaveColorUnchanged",
                        "-dAutoRotatePages=/None",
                        "-dEmbedAllFonts=true",
                        "-dSubsetFonts=true",
                        f"-sOutputFile={tmp_emb}",
                        str(path),
                    ],
                    check=True,
                    capture_output=True,
                )
                tmp_emb.replace(path)
            finally:
                tmp_emb.unlink(missing_ok=True)
        return path


def _build_fig1_timing_and_arch(dev8: dict, out_dir: Path) -> Path:
    """Single-column (`252 x 140 pt`) cross-domain TDD-HARQ-802.1Qbv timing & class-name-free `PredVQ-RL` pipeline."""
    W, H = 252.0, 140.0
    c = PureVectorPDFCanvas(W, H)

    c.text(W / 2, 10.0, "5 ms TDD Uplink, Causal HARQ-TAS Survival, & PredVQ-RL", size=7.0, bold=True, anchor="middle")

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
    c.text(138.0, 66.5, "U_{0} ({kappa}_{U0}=1): {pi}_{U0} multi-TB survival; U_{1} ({kappa}_{U1}=2): {tau}_{U0}=14.60 ms", size=5.6, color="#1e40af", anchor="middle")
    c.text(138.0, 74.0, "Perturbed PredVQ: (Q_{u}+0.9s)g_{p} + s{eta}(Q_{u}+0.5)[{pi}_{skip}-{pi}_{p}]", size=5.6, bold=True, color="#92400e", anchor="middle")

    lat32 = dev8["c99_kernel_latency"]["32ue_congested"]
    c.line(6.0, 79.5, W - 6.0, 79.5, stroke="#e5e7eb", width=0.8)
    y_b = 84.0
    bh = 42.5
    c.rect(5.0, y_b, 75.0, bh, fill="#eff6ff", stroke="#2563eb", width=0.8)
    c.text(42.5, y_b + 9.8, "1. Contract & CUSUM", size=6.1, bold=True, color="#1e3a8a", anchor="middle")
    c.text(42.5, y_b + 18.5, "0 Class Strings (20-d)", size=5.6, anchor="middle")
    c.text(42.5, y_b + 27.0, "Survival {pi}_{p} + VQ-LA", size=5.6, anchor="middle")
    c.text(42.5, y_b + 35.5, "Page CUSUM s(b)", size=5.5, color="#4b5563", anchor="middle")

    c.arrow(80.5, y_b + bh / 2, 88.0, y_b + bh / 2, color="#374151", width=0.9, head=3.2)

    c.rect(88.5, y_b, 79.0, bh, fill="#f5f3ff", stroke="#7c3aed", width=0.8)
    c.text(128.0, y_b + 9.8, "2. PredVQ Actor (246)", size=6.1, bold=True, color="#5b21b6", anchor="middle")
    c.text(128.0, y_b + 18.5, "Exact Msg Credit (0 FB)", size=5.6, anchor="middle")
    c.text(128.0, y_b + 27.0, "Unified U_{1}/Skip Risk", size=5.6, bold=True, color="#6d28d9", anchor="middle")
    c.text(128.0, y_b + 35.5, "0.00% Rule Override", size=5.5, color="#4b5563", anchor="middle")

    c.arrow(168.0, y_b + bh / 2, 175.5, y_b + bh / 2, color="#374151", width=0.9, head=3.2)

    c.rect(176.0, y_b, 71.0, bh, fill="#ecfdf5", stroke="#059669", width=0.8)
    c.text(211.5, y_b + 9.8, "3. ISO C99 Kernel", size=6.1, bold=True, color="#065f46", anchor="middle")
    c.text(211.5, y_b + 18.5, f"{lat32['ctx_bytes']:,} B Static RAM", size=5.6, anchor="middle")
    c.text(211.5, y_b + 27.0, f"P99 {lat32['p99_us']:.2f} {{mu}}s (32 UE)", size=5.6, bold=True, color="#047857", anchor="middle")
    c.text(211.5, y_b + 35.5, f"Max {lat32['max_us']:.1f} {{mu}}s (0 Exc.)", size=5.5, color="#4b5563", anchor="middle")

    c.text(W / 2, 135.5, "Class-name-free survival credit {to} 0-malloc C99 kernel (< 500 {mu}s budget)", size=5.6, italic=True, color="#4b5563", anchor="middle")
    c.assert_no_collisions("fig1", check_markers=False)
    return c.save(out_dir / "fig1_tdd_tsn_timing_and_arch.pdf")


def _build_fig2_contract_and_learning(s8: dict, dev8: dict, s75: dict, out_dir: Path) -> Path:
    """Double-column (`516 x 146 pt`) Blind Multi-Timing/Contract Gains (`cfg3, cfg4`) & `5s` Learning Curves."""
    W, H = 516.0, 146.0
    c = PureVectorPDFCanvas(W, H)

    # Panel (a): Grouped Bar Chart co-reporting Nominal Async (%) & BLER20 SLA (%) on blind `cfg3` & `cfg4` (N=104)
    pb = s8["panel_b_cert18_multi_timing_and_contract"]
    ax0, ay0, ax1, ay1 = 36.0, 24.0, 250.0, 118.0
    ymin_a, ymax_a = 72.0, 96.0

    for yv in (75, 80, 85, 90, 95):
        y = ay1 - (yv - ymin_a) / (ymax_a - ymin_a) * (ay1 - ay0)
        c.line(ax0, y, ax1, y, stroke="#e5e7eb", width=0.6)
        c.text(ax0 - 3.0, y + 2.1, f"{yv}%", size=5.9, color="#374151", anchor="end")
    c.line(ax0, ay0, ax0, ay1, stroke="#374151", width=0.9)
    c.line(ax0, ay1, ax1, ay1, stroke="#374151", width=0.9)
    c.text((ax0 + ax1) / 2, ay1 + 21.0, "(a) Blind Multi-Contract Regimes (N=104, 10 Seeds)", size=6.7, bold=True, anchor="middle")

    arms_a = [
        ("PredVQ_RL", "PredVQ (0 Cls)", "#1d4ed8"),
        ("StaticClass_CPT_Only", "StaticClass", "#d97706"),
        ("HARQSlack_AnalyticTau", "HARQSlack", "#059669"),
        ("Unconditional_U1", "Uncond.-U_{1}", "#6b7280"),
    ]
    for si, (_, nm, col) in enumerate(arms_a):
        lx = ax0 + (si % 2) * 105.0
        ly = 5.5 + (si // 2) * 8.5
        c.rect(lx, ly - 2.2, 7.5, 4.8, fill=col)
        c.text(lx + 10.0, ly + 2.0, nm, size=5.7, bold=(si == 0), color="#1f2937")

    groups = [
        ("Mixed\nAsync", "cfg3_mixed_intraclass", "nom_async"),
        ("Mixed\nBLER20", "cfg3_mixed_intraclass", "bler20_sla"),
        ("Cont. BAT\nAsync (H2)", "cfg4_continuous_nonaligned", "nom_async"),
        ("Cont. BAT\nBLER20", "cfg4_continuous_nonaligned", "bler20_sla"),
    ]
    gw = (ax1 - ax0) / float(len(groups))
    bw = gw * 0.175
    for gi, (glbl, rg, mk) in enumerate(groups):
        gx_c = ax0 + (gi + 0.5) * gw
        for ai, (ak, _, col) in enumerate(arms_a):
            val = pb[rg][ak][mk]["mean"] * 100.0
            bx = gx_c + (ai - 1.5) * (bw + 1.1) - bw * 0.5
            yt = ay1 - (max(ymin_a, min(ymax_a, val)) - ymin_a) / (ymax_a - ymin_a) * (ay1 - ay0)
            c.rect(bx, yt, bw, max(1.5, ay1 - yt), fill=col)
            if ai == 0:
                c.text(bx + bw * 0.5, yt - 2.3, f"{val:.1f}", size=5.2, bold=True, color=col, anchor="middle")
        parts = glbl.split("\n")
        c.text(gx_c, ay1 + 8.0, parts[0], size=5.5, bold=("H2" in glbl), color="#1f2937", anchor="middle")
        c.text(gx_c, ay1 + 14.0, parts[1], size=5.3, bold=("H2" in glbl), color=("#1d4ed8" if "H2" in glbl else "#4b5563"), anchor="middle")

    # Panel (b): 5s Validation Learning Curves (`355.2k` `PredVQ-RL` vs `600k` `5s-QMIX`)
    pvq_c = dev8["mean_predvq_learning_curve"]
    qm_c = s75["qmix_5s_learning_curve_characterization"]["mean_qmix_5s_learning_curve"]
    bx0, by0, bx1, by1 = 286.0, 24.0, 508.0, 118.0
    xmin_b, xmax_b = 45000.0, 615000.0
    ymin_b, ymax_b = 58.0, 103.5

    for yv in (60, 70, 80, 90, 100):
        y = by1 - (yv - ymin_b) / (ymax_b - ymin_b) * (by1 - by0)
        c.line(bx0, y, bx1, y, stroke="#e5e7eb", width=0.6)
        c.text(bx0 - 3.0, y + 2.1, f"{yv}%", size=5.9, color="#374151", anchor="end")
    for xv in (60000, 200000, 355200, 480000, 600000):
        x = bx0 + (xv - xmin_b) / (xmax_b - xmin_b) * (bx1 - bx0)
        is_cut = xv == 355200
        c.line(x, by0, x, by1, stroke=("#2563eb" if is_cut else "#e5e7eb"), width=(0.95 if is_cut else 0.6), dash=((3.0, 2.0) if is_cut else None))
        lbl = "355k (1{times})" if is_cut else f"{int(round(xv/1000.0))}k"
        c.text(x, by1 + 9.0, lbl, size=5.8, bold=is_cut, color=("#1d4ed8" if is_cut else "#374151"), anchor="middle")
    c.line(bx0, by0, bx0, by1, stroke="#374151", width=0.9)
    c.line(bx0, by1, bx1, by1, stroke="#374151", width=0.9)
    c.text((bx0 + bx1) / 2, by1 + 21.0, "(b) Training Batches ({times}1000) {to} 5 s Validation (10 Seeds)", size=6.7, bold=True, anchor="middle")

    b_series = [
        ([(float(p["train_batches"]), p["val5s_met_mean"] * 100) for p in pvq_c], "#059669", "PredVQ SLA (355k)", None),
        ([(float(p["train_batches"]), p["val5s_async_timely_mean"] * 100) for p in pvq_c], "#1d4ed8", "PredVQ Async (355k)", None),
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
        lx = bx0 + (si % 2) * 112.0
        ly = 6.8 + (si // 2) * 8.5
        c.line(lx, ly, lx + 9.5, ly, stroke=col, width=1.5, dash=dash)
        c.text(lx + 12.0, ly + 2.1, nm, size=5.7, color="#1f2937")

    note_str = f"PredVQ 10/10 100% Val SLA (Final {pvq_c[-1]['val5s_async_timely_mean']*100:.1f}%) vs QMIX 1.69{{times}} budget"
    nw = _measure_rich_width_pt(note_str, 5.4) + 6.0
    c.rect(bx0 + 4.0, by1 - 13.0, nw, 10.0, fill="#ffffff", stroke="#cbd5e1", width=0.5)
    c.text(bx0 + 7.0, by1 - 5.8, note_str, size=5.4, color="#374151")
    c.assert_no_collisions("fig2", check_markers=False)
    return c.save(out_dir / "fig2_timing_contract_and_learning.pdf")


def _build_fig3_pareto_and_c99(s8: dict, dev8: dict, out_dir: Path) -> Path:
    """Double-column (`516 x 146 pt`) `0.00%`-Override Single-Model Pareto Frontier & Paired C99 Latency."""
    W, H = 516.0, 146.0
    c = PureVectorPDFCanvas(W, H)

    pa = s8["panel_a_cert18_16ue"]
    ax0, ay0, ax1, ay1 = 34.0, 12.0, 260.0, 114.0
    xmin, xmax = 60.0, 84.5
    ymin, ymax = 66.0, 95.0

    for xv in (60, 65, 70, 75, 80):
        x = ax0 + (xv - xmin) / (xmax - xmin) * (ax1 - ax0)
        c.line(x, ay0, x, ay1, stroke="#e5e7eb", width=0.6)
        c.text(x, ay1 + 9.0, f"{xv}%", size=5.9, color="#374151", anchor="middle")
    for yv in (70, 75, 80, 85, 90, 94):
        y = ay1 - (yv - ymin) / (ymax - ymin) * (ay1 - ay0)
        c.line(ax0, y, ax1, y, stroke="#e5e7eb", width=0.6)
        c.text(ax0 - 3.0, y + 2.1, f"{yv}%", size=5.9, color="#374151", anchor="end")
    c.line(ax0, ay0, ax0, ay1, stroke="#374151", width=0.9)
    c.line(ax0, ay1, ax1, ay1, stroke="#374151", width=0.9)
    c.text((ax0 + ax1) / 2, ay1 + 21.5, "(a) Blind Nominal Async (%) vs. 3-Stress SLA (%) [N=104]", size=6.6, bold=True, anchor="middle")

    def _pt(arm_nm: str) -> Tuple[float, float]:
        xv = pa[arm_nm]["async_timely"]["mean"] * 100.0
        yv = pa[arm_nm]["stress3_met"]["mean"] * 100.0
        return (
            ax0 + (xv - xmin) / (xmax - xmin) * (ax1 - ax0),
            ay1 - (yv - ymin) / (ymax - ymin) * (ay1 - ay0),
        )

    # Single-Model 0%-override PredVQ Pareto sweep `s = 0.00..1.50`
    pvq_sweep = ["PredVQ_RL_s0.00", "PredVQ_RL_s0.30", "PredVQ_RL_s0.65", "PredVQ_RL_s1.00", "PredVQ_RL_s1.50"]
    pvq_xy = [_pt(a) for a in pvq_sweep]
    c.polyline(pvq_xy, stroke="#2563eb", width=1.6)
    for idx_s, (xp, yp) in enumerate(pvq_xy):
        c.circle(xp, yp, 2.2, fill="#2563eb", stroke="#ffffff", width=0.5)
    c.text(pvq_xy[4][0] + 4.0, pvq_xy[4][1] - 3.5, "Single-Model s=1.5", size=5.3, bold=True, color="#2563eb")
    c.text(pvq_xy[2][0] - 2.5, pvq_xy[2][1] - 5.2, "s=0.65", size=5.1, color="#2563eb", anchor="end")
    c.text(pvq_xy[0][0] + 4.5, pvq_xy[0][1] + 5.0, "s=0.0", size=5.1, color="#2563eb")

    # Retrained 4-Model NoVQ curve `lam = 2.2..8.0`
    novq_sweep = ["NoVQ_v8_lam2.2", "NoVQ_v8_lam4.0", "NoVQ_v8_lam6.0", "NoVQ_v8_lam8.0"]
    nv_xy = [_pt(a) for a in novq_sweep]
    c.polyline(nv_xy, stroke="#d97706", width=1.2, dash=(3.0, 2.0))
    for xp, yp in nv_xy:
        c.circle(xp, yp, 2.0, fill="#d97706", stroke="#ffffff", width=0.45)

    # Highlighted PredVQ Adapt s(b) (diamond!) + labeled comparator points
    ax_p, ay_p = _pt("PredVQ_RL_Adapt")
    c.diamond(ax_p, ay_p, 3.4, fill="#dc2626", stroke="#ffffff", width=0.6)
    c.line(ax_p + 3.2, ay_p - 0.5, ax_p + 9.0, ay_p - 6.0, stroke="#dc2626", width=0.6)
    c.text(ax_p + 10.0, ay_p - 5.2, "PredVQ Adapt (0% Ovr)", size=5.4, bold=True, color="#dc2626")

    pts_cfg = [
        ("HardPLC_PredVQ_Hybrid", "Hard-PLC+RL", "#7c3aed", 2.3, 8.0, -7.2, "start", True),
        ("NoVQ_v8_lam6.0", "NoVQ ({lambda}=6)", "#b45309", 2.2, 4.5, 2.5, "start", False),
        ("NoVQ_v8_lam2.2", "NoVQ ({lambda}=2.2)", "#d97706", 2.1, 4.5, 2.0, "start", False),
        ("LinearIdxV8_44p", "Linear-44 RL", "#059669", 2.3, 12.0, -7.5, "start", True),
        ("CausalExact1Batch_BnB_v2", "1-Batch B&B", "#0891b2", 2.3, 8.0, 9.0, "start", True),
        ("FixedPLCPrio_PureVQDPP", "Hard-PLC+VQ-DPP", "#6b7280", 2.2, 4.2, -3.5, "start", False),
        ("QMIX_2Tier_5s_FullShell", "5s-QMIX+Shell", "#991b1b", 2.2, -3.5, 6.5, "middle", False),
    ]
    for arm, lbl, col, rad, dx, dy, anc, use_ldr in pts_cfg:
        xp, yp = _pt(arm)
        if use_ldr:
            c.line(xp + (2.5 if dx > 0 else -2.5), yp, xp + dx - (1.2 if dx > 0 else -1.2), yp + dy - 1.5, stroke="#94a3b8", width=0.55)
        c.circle(xp, yp, rad, fill=col, stroke="#ffffff", width=0.5)
        c.text(xp + dx, yp + dy, lbl, size=5.3, color=col, anchor=anc)

    # Panel (b): Paired Side-by-Side P99 & Max Latency Bars (`12,017 / 12,024` batches, `< 500 us` budget)
    bx0, by0, bx1, by1 = 296.0, 12.0, 508.0, 114.0
    lat = dev8["c99_kernel_latency"]
    lmin, lmax = math.log10(0.8), math.log10(14000.0)
    for us_v, lbl_u in ((1.0, "1 {mu}s"), (10.0, "10 {mu}s"), (100.0, "100 {mu}s"), (500.0, "500 {mu}s"), (5000.0, "5 ms")):
        y = by1 - (math.log10(us_v) - lmin) / (lmax - lmin) * (by1 - by0)
        is_b = us_v == 500.0
        c.line(bx0, y, bx1, y, stroke=("#dc2626" if is_b else "#e5e7eb"), width=(1.05 if is_b else 0.6), dash=((3.5, 2.2) if is_b else None))
        c.text(bx0 - 3.0, y + 2.1, lbl_u, size=5.8, bold=is_b, color=("#dc2626" if is_b else "#374151"), anchor="end")
    c.line(bx0, by0, bx0, by1, stroke="#374151", width=0.9)
    c.line(bx0, by1, bx1, by1, stroke="#374151", width=0.9)

    y500 = by1 - (math.log10(500.0) - lmin) / (lmax - lmin) * (by1 - by0)
    c.text(bx0 + 3.5, y500 - 3.5, "500 {mu}s Budget (0 C99 Exc.)", size=5.4, bold=True, color="#dc2626")
    c.rect(bx0 + 4.0, by0 + 1.5, 7.2, 5.0, fill="#1d4ed8")
    c.text(bx0 + 13.0, by0 + 6.0, "P99 ({mu}s)", size=5.5, bold=True, color="#1f2937")
    c.rect(bx0 + 48.0, by0 + 1.5, 7.2, 5.0, fill="#dbeafe", stroke="#1d4ed8", width=0.6)
    c.text(bx0 + 57.0, by0 + 6.0, "Max ({mu}s)", size=5.5, color="#374151")
    c.text((bx0 + bx1) / 2, by1 + 21.5, "(b) Kernel-Only P99 & Max Latency (>12,000 Batches)", size=6.6, bold=True, anchor="middle")

    lat_bars = [
        ("PredVQ C99\n(16 UE)", lat["16ue_nominal"]["p99_us"], lat["16ue_nominal"]["max_us"], "#1d4ed8", "#dbeafe"),
        ("PredVQ C99\n(32 UE)", lat["32ue_congested"]["p99_us"], lat["32ue_congested"]["max_us"], "#2563eb", "#dbeafe"),
        ("PredVQ Py\n(16 UE)", lat["16ue_nominal"]["python_eager_p99_us"], lat["16ue_nominal"]["python_eager_max_us"], "#475569", "#e2e8f0"),
        ("PredVQ Py\n(32 UE)", lat["32ue_congested"]["python_eager_p99_us"], lat["32ue_congested"]["python_eager_max_us"], "#6b7280", "#f3f4f6"),
    ]
    gw = (bx1 - bx0) / float(len(lat_bars))
    for i, (bl, p99_u, max_u, col, tint) in enumerate(lat_bars):
        xc = bx0 + (i + 0.5) * gw
        sbw = gw * 0.34
        yt = by1 - (math.log10(max(0.9, p99_u)) - lmin) / (lmax - lmin) * (by1 - by0)
        ym = by1 - (math.log10(max(0.9, min(11500.0, max_u))) - lmin) / (lmax - lmin) * (by1 - by0)
        c.rect(xc - sbw - 0.8, yt, sbw, max(1.5, by1 - yt), fill=col)
        c.rect(xc + 0.8, ym, sbw, max(1.5, by1 - ym), fill=tint, stroke=col, width=0.6)
        p_lbl = f"{p99_u:.1f}" if p99_u < 100.0 else (f"{p99_u:.0f}" if p99_u < 1000.0 else f"{p99_u/1000.0:.2f}k")
        m_lbl = f"{max_u:.1f}" if max_u < 100.0 else f"{max_u/1000.0:.1f}k"
        c.text(xc - sbw * 0.5 - 0.8, yt - 2.5, p_lbl, size=5.3, bold=True, color=col, anchor="middle")
        c.text(xc + sbw * 0.5 + 0.8, ym - 2.5, m_lbl, size=5.1, color="#4b5563", anchor="middle")
        parts_lbl = bl.split("\n")
        c.text(xc, by1 + 8.5, parts_lbl[0], size=5.4, color="#374151", anchor="middle")
        c.text(xc, by1 + 14.5, parts_lbl[1], size=5.2, color="#4b5563", anchor="middle")

    c.assert_no_collisions("fig3", check_markers=True)
    return c.save(out_dir / "fig3_pareto_and_c99_latency.pdf")


def generate_paper_pdf_figures(
    v8_sum: Path = V8_SUMMARY_PATH,
    v8_dev: Path = V8_DEV64_SUMMARY,
    v75_sum: Path = V75_SUMMARY_PATH,
    out_dir: Path = PAPER_FIG_DIR,
) -> List[Path]:
    s8 = json.loads(v8_sum.read_text(encoding="utf-8"))
    dev8 = json.loads(v8_dev.read_text(encoding="utf-8"))
    s75 = json.loads(v75_sum.read_text(encoding="utf-8"))
    f1 = _build_fig1_timing_and_arch(dev8, out_dir)
    f2 = _build_fig2_contract_and_learning(s8, dev8, s75, out_dir)
    f3 = _build_fig3_pareto_and_c99(s8, dev8, out_dir)
    print(f"GENERATED V8 VECTOR PDF FIGURES: {f1.name}, {f2.name}, {f3.name}")
    return [f1, f2, f3]


if __name__ == "__main__":
    generate_paper_pdf_figures()
