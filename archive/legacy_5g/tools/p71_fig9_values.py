"""P71 (2026-08-19): 精确数字化 Fig.9(a)(b) - marker 提取 + 轴标定.

Method:
  1. Use pytesseract image_to_data on the left label strip to locate y-tick
     numbers (pixel positions) -> linear calibration y_px -> value.
  2. Extract all small marker objects (red stroke curves) inside each frame
     from the PDF vector layer, cluster by x (6 data columns), classify by
     fill color (red=CQF family, blue=AoS family), average y per cluster.
  3. Convert to data values and save.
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
import re
from collections import defaultdict
from pathlib import Path

import pdfplumber
import pytesseract
from PIL import Image

pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

ROOT = Path(__file__).resolve().parents[3]
PDF = ROOT / "archive" / "paper_versions" / (
    "A_Joint_Flow_Scheduling_Scheme_for_the_Uplink_of_5G-TSN_in_"
    "Industrial_Internet_of_Things_Systems.pdf"
)

PANELS = {
    "fig9a": (71.8, 234.0, 171.8, 308.5),
    "fig9b": (192.1, 234.0, 292.1, 308.5),
}
SCALE = 12.0
# crop origin used in p71_fig9_crops.py: (x0-42, top-30)
CROP_ORIGIN = {"fig9a": (71.8 - 42, 234.0 - 30), "fig9b": (192.1 - 42, 234.0 - 30)}


def y_calibration(name: str):
    """Locate y-tick numbers in the crop image, return (px, value) pairs in PDF coords."""
    img = Image.open(ROOT / "artifacts/legacy_5g/logs" / f"p71_{name}_full.png")
    w, h = img.size
    strip = img.crop((0, 0, int(46 * 12), h))
    strip = strip.resize((strip.width * 2, strip.height * 2), Image.LANCZOS)
    data = pytesseract.image_to_data(strip, config="--psm 6", output_type=pytesseract.Output.DICT)
    ox, oy = CROP_ORIGIN[name]
    pairs = []
    for txt, left, top, width, height in zip(
        data["text"], data["left"], data["top"], data["width"], data["height"]
    ):
        t = txt.strip()
        if re.fullmatch(r"\d{4,5}", t):
            v = int(t)
            if 4000 <= v <= 23000:
                # strip coords (x2 scale) -> img coords -> PDF page coords
                cy_img = (top + height / 2) / 2.0
                cy_pdf = oy + cy_img / SCALE
                pairs.append((cy_pdf, v))
    pairs.sort()
    return pairs


def main() -> int:
    pdf = pdfplumber.open(PDF)
    page = pdf.pages[12]
    out = {}
    for name, (x0, top, x1, bottom) in PANELS.items():
        cal = y_calibration(name)
        print(f"=== {name} y-calibration (pdf_y, value) ===")
        for p in cal:
            print(f"   y={p[0]:.2f} -> {p[1]}")
        # fit linear: value = a*y + b
        ys = [p[0] for p in cal]
        vs = [p[1] for p in cal]
        a, b = None, None
        if len(cal) >= 2:
            import numpy as np
            A = np.polyfit(ys, vs, 1)
            a, b = float(A[0]), float(A[1])
            print(f"   fit: value = {a:.4f}*y + {b:.2f}")

        # x-calibration: 6 ticks 10000..60000 across frame width.
        # find small tick lines below bottom axis? none found; use frame edges:
        # markers' x cluster centers should map to 10000..60000.
        # Collect marker objects inside frame
        markers = []
        for o in page.objects.get("curve", []):
            if o["x0"] < x0 - 2 or o["x1"] > x1 + 2:
                continue
            if o["top"] < top - 2 or o["bottom"] > bottom + 2:
                continue
            stroke = o.get("stroking_color")
            if not isinstance(stroke, (list, tuple)) or len(stroke) < 3:
                continue
            r, g, bl = stroke[:3]
            is_red_stroke = abs(r - 0.93333) < 0.05 and abs(g - 0.17647) < 0.08 and abs(bl - 0.18431) < 0.08
            if not is_red_stroke:
                continue
            # marker-sized only (<4pt bbox)
            w = o["x1"] - o["x0"]
            hgt = o["bottom"] - o["top"]
            if w > 4.5 or hgt > 4.5:
                continue
            fill = o.get("non_stroking_color")
            fill_key = None
            if isinstance(fill, (list, tuple)) and len(fill) >= 3:
                fr, fg, fb = fill[:3]
                if abs(fr - 0.93333) < 0.1 and abs(fg - 0.17647) < 0.15:
                    fill_key = "red"
                elif abs(fr - 0.13725) < 0.15 and abs(fg - 0.12157) < 0.15:
                    fill_key = "dark"
                elif fr < 0.5 and fg > 0.3 and fb > 0.6:
                    fill_key = "blue"
                else:
                    fill_key = f"other({fr:.2f},{fg:.2f},{fb:.2f})"
            markers.append({
                "cx": (o["x0"] + o["x1"]) / 2,
                "cy": (o["top"] + o["bottom"]) / 2,
                "fill": fill_key,
            })
        print(f"   markers found: {len(markers)}")
        # cluster by x
        xs = sorted(set(round(m["cx"], 0) for m in markers))
        clusters = []
        cur = [xs[0]]
        for v in xs[1:]:
            if v - cur[-1] <= 3.0:
                cur.append(v)
            else:
                clusters.append(cur)
                cur = [v]
        clusters.append(cur)
        print(f"   x clusters: {len(clusters)} -> {[round(sum(c)/len(c), 1) for c in clusters]}")

        # assign markers to clusters
        centers = [sum(c) / len(c) for c in clusters]
        series = defaultdict(list)
        for m in markers:
            ci = min(range(len(centers)), key=lambda i: abs(centers[i] - m["cx"]))
            series[ci].append(m)

        rows = {}
        for ci in sorted(series):
            vals = series[ci]
            by_fill = defaultdict(list)
            for m in vals:
                by_fill[m["fill"]].append(m["cy"])
            row = {}
            for fill, ys2 in by_fill.items():
                row[fill] = {
                    "n": len(ys2),
                    "y_mean": sum(ys2) / len(ys2),
                    "y_min": min(ys2), "y_max": max(ys2),
                }
            rows[ci] = {"x_center": centers[ci], "fills": row}
            detail = ", ".join(
                f"{f}:n={d['n']} y={d['y_mean']:.2f} [{d['y_min']:.2f},{d['y_max']:.2f}]"
                for f, d in sorted(row.items()))
            print(f"   x={centers[ci]:.1f}: {detail}")

        out[name] = {"calibration": cal, "fit": [a, b], "rows": rows}

    (ROOT / "artifacts/legacy_5g/logs" / "p71_fig9_values.json").write_text(
        json.dumps(out, indent=1, default=float), encoding="utf-8")
    print("saved artifacts/legacy_5g/logs/p71_fig9_values.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
