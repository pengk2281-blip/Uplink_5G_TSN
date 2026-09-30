"""P72: comprehensive extraction of ALL curve/line objects in Fig.9 panels.

Extract every curve and line object (any color, filled or stroked) inside the
Fig.9(a)/(b) frames, classify by color, and reconstruct the 4 data curves
(CQF/AoS x Beta/Poisson) at the 12 data x-positions (5k..60k).
"""
from __future__ import annotations

import sys as _repo_sys
from pathlib import Path as _RepoPath
_REPO_ROOT = _RepoPath(__file__).resolve().parents[3]
for _path in (_REPO_ROOT, _REPO_ROOT / "extensions/legacy_5g/tools", _REPO_ROOT / "archive/legacy_5g/tools"):
    if str(_path) not in _repo_sys.path:
        _repo_sys.path.insert(0, str(_path))
from extensions.legacy_5g.paths import tool_path

import json
from collections import defaultdict
from pathlib import Path

import pdfplumber

ROOT = Path(__file__).resolve().parents[3]
PDF = ROOT / "archive" / "paper_versions" / (
    "A_Joint_Flow_Scheduling_Scheme_for_the_Uplink_of_5G-TSN_in_"
    "Industrial_Internet_of_Things_Systems.pdf"
)

PANELS = {
    "fig9a": (71.8, 234.0, 171.8, 308.5),
    "fig9b": (192.1, 234.0, 292.1, 308.5),
}

# data x positions (5k..60k), matching marker scan: x0+4.2 + i*(w-8.4)/11
N_POINTS = 12
X_MIN, X_MAX = 5000, 60000

# y calibration (PDF y -> value), from OCR'd tick labels
Y_FIT = {
    # value = a*y + b; fig9a ticks 5000..22500 (8 ticks)
    "fig9a": (-279.30292319410154, 90098.40473251406),
    # fig9b ticks 2500..20000 (8 ticks) -- verify below
    "fig9b": (-267.022644043089, 84180.55965426868),
}


def color_key(c) -> str:
    if c is None:
        return "none"
    if isinstance(c, (int, float)):
        c = [c]
    rgb = tuple(round(float(x), 2) for x in c)
    r, g, b = (list(rgb) + [0, 0, 0])[:3]
    if r > 0.6 and g < 0.4 and b < 0.4:
        return "red"
    if b > 0.5 and r < 0.4:
        return "blue"
    if r < 0.4 and g < 0.4 and b < 0.4:
        return "dark"
    if r > 0.6 and g > 0.6 and b < 0.4:
        return "orange"
    return f"other{rgb}"


def main() -> int:
    pdf = pdfplumber.open(PDF)
    page = pdf.pages[12]
    out = {}
    for name, (x0, top, x1, bottom) in PANELS.items():
        a, b = Y_FIT[name]
        data_xs = [x0 + 4.2 + i * ((x1 - x0 - 8.4) / (N_POINTS - 1))
                   for i in range(N_POINTS)]

        objs = []
        # curves (filled outlines etc.)
        for o in page.objects.get("curve", []):
            if o["x0"] < x0 - 2 or o["x1"] > x1 + 2:
                continue
            if o["top"] < top - 2 or o["bottom"] > bottom + 2:
                continue
            pts = [(round(p[0], 2), round(p[1], 2)) for p in (o.get("pts") or [])]
            if len(pts) >= 4:
                objs.append({
                    "type": "curve",
                    "fill": color_key(o.get("non_stroking_color")),
                    "stroke": color_key(o.get("stroking_color")),
                    "bbox": [round(o["x0"], 1), round(o["top"], 1),
                             round(o["x1"], 1), round(o["bottom"], 1)],
                    "pts": pts,
                })
        # lines
        for o in page.objects.get("line", []):
            if o["x0"] < x0 - 2 or o["x1"] > x1 + 2:
                continue
            if o["top"] < top - 2 or o["bottom"] > bottom + 2:
                continue
            pts = [(round(p[0], 2), round(p[1], 2)) for p in (o.get("pts") or [])]
            if len(pts) >= 2:
                objs.append({
                    "type": "line",
                    "fill": color_key(o.get("non_stroking_color")),
                    "stroke": color_key(o.get("stroking_color")),
                    "bbox": [round(o["x0"], 1), round(o["top"], 1),
                             round(o["x1"], 1), round(o["bottom"], 1)],
                    "pts": pts,
                })
        objs.sort(key=lambda o: (o["bbox"][0], o["bbox"][1]))
        print(f"\n=== {name}: {len(objs)} objects ===")
        for o in objs:
            w = o["bbox"][2] - o["bbox"][0]
            print(f"  {o['type']} fill={o['fill']} stroke={o['stroke']} "
                  f"bbox={o['bbox']} npts={len(o['pts'])}")

        # For each data x position, find y of each colored object
        # (exclude legend region: fig9a legend right-lower, fig9b legend left-upper)
        legend_boxes = {
            "fig9a": (110, 275, 171.8, 308.5),
            "fig9b": (192.1, 234.0, 245, 262),
        }
        lx0, ltop, lx1, lbot = legend_boxes[name]

        curves_y = defaultdict(lambda: [None] * N_POINTS)
        for o in objs:
            if o["fill"] == "none" and o["stroke"] == "dark":
                continue  # axis/frame
            # object-level color: prefer fill (filled curves), else stroke
            col = o["fill"] if o["fill"] not in ("none",) else o["stroke"]
            if col in ("dark", "none", "other(0.4, 0.34, 0.56)"):
                continue
            # skip legend objects (bbox intersects legend box)
            bx0, btop, bx1, bbot = o["bbox"]
            if not (bx1 < lx0 or bx0 > lx1 or bbot < ltop or btop > lbot):
                continue
            for i, dx in enumerate(data_xs):
                # collect pts within +-3pt of dx
                ys = [py for (px, py) in o["pts"] if abs(px - dx) <= 3.0]
                if ys:
                    # representative y: median
                    ys.sort()
                    curves_y[col][i] = ys[len(ys) // 2]

        table = {}
        for col, ys in sorted(curves_y.items()):
            vals = [round(a * y + b) if y is not None else None for y in ys]
            table[col] = vals
            print(f"  {col}: {vals}")
        out[name] = {
            "objects": [{k: v for k, v in o.items()} for o in objs],
            "curves": table,
        }

    (ROOT / "artifacts/legacy_5g/logs" / "p72_fig9_allcurves.json").write_text(
        json.dumps(out, indent=1), encoding="utf-8")
    print("\nsaved artifacts/legacy_5g/logs/p72_fig9_allcurves.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
