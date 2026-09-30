"""P99b: Fig.11/12 完整数字化 (轴标定 OCR + 双色曲线顶点提取)."""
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

import numpy as np
import pdfplumber
import pytesseract
from PIL import Image

pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

ROOT = Path(__file__).resolve().parents[3]
PDF = ROOT / "archive" / "paper_versions" / (
    "A_Joint_Flow_Scheduling_Scheme_for_the_Uplink_of_5G-TSN_in_"
    "Industrial_Internet_of_Things_Systems.pdf"
)

SCALE = 16.0
Image.MAX_IMAGE_PIXELS = None
BLACK = "(0.13725, 0.12157, 0.12549)"
RED = "(0.93333, 0.17647, 0.18431)"

FIGS = {
    "fig11_light": (92.4, 54.0, 271.0, 187.1),
    "fig12_heavy": (94.1, 237.6, 272.7, 370.6),
}


def ocr_strip(img, box, vertical, whitelist="0123456789."):
    x0, top, x1, bottom = box
    strip = img.crop((int(x0 * SCALE), int(top * SCALE),
                      int(x1 * SCALE), int(bottom * SCALE)))
    arr = np.asarray(strip.convert("L"))
    ink = arr < 160
    out = []
    if vertical:
        rows = np.where(ink.any(axis=1))[0]
        if len(rows) == 0:
            return out
        groups, start, prev = [], rows[0], rows[0]
        for rr in rows[1:]:
            if rr - prev > 5:
                groups.append((start, prev))
                start = rr
            prev = rr
        groups.append((start, prev))
        for s, e in groups:
            sub = strip.crop((0, max(0, s - 4), strip.width, min(strip.height, e + 5)))
            sub = sub.resize((sub.width * 2, sub.height * 2), Image.LANCZOS)
            txt = pytesseract.image_to_string(
                sub, config=f"--psm 7 -c tessedit_char_whitelist={whitelist}").strip()
            if txt:
                out.append((top + (s + e) / 2 / SCALE, txt))
    else:
        cols = np.where(ink.any(axis=0))[0]
        if len(cols) == 0:
            return out
        groups, start, prev = [], cols[0], cols[0]
        for cc in cols[1:]:
            if cc - prev > 8:
                groups.append((start, prev))
                start = cc
            prev = cc
        groups.append((start, prev))
        for s, e in groups:
            sub = strip.crop((max(0, s - 6), 0, min(strip.width, e + 7), strip.height))
            sub = sub.resize((sub.width * 2, sub.height * 2), Image.LANCZOS)
            txt = pytesseract.image_to_string(
                sub, config=f"--psm 7 -c tessedit_char_whitelist={whitelist}").strip()
            if txt:
                out.append((x0 + (s + e) / 2 / SCALE, txt))
    return out


def main() -> int:
    import pypdfium2 as pdfium
    pdf_doc = pdfium.PdfDocument(PDF)
    img = pdf_doc[13].render(scale=SCALE).to_pil()
    img.save(ROOT / "artifacts/legacy_5g/logs" / "p99_fig1112_full.png")

    pdf = pdfplumber.open(PDF)
    page = pdf.pages[13]
    result = {}
    for name, (x0, top, x1, bottom) in FIGS.items():
        print(f"===== {name} =====")
        # y 轴刻度 (轴左侧 30pt), x 轴刻度 (轴下方 10pt)
        yticks = ocr_strip(img, (x0 - 32, top - 2, x0 - 0.5, bottom + 1), True)
        xticks = ocr_strip(img, (x0 - 2, bottom + 0.5, x1 + 2, bottom + 10), False)
        print("y ticks:", yticks)
        print("x ticks:", xticks)
        # 图例 OCR (图内右下或顶部)
        legend = ocr_strip(img, (x0 + 1, top + 1, x1 - 1, top + 14), False,
                           whitelist="ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz- ()")
        print("legend-ish top strip:", legend)

        # 曲线顶点提取
        infig = [c for c in page.curves
                 if x0 - 3 <= c["x0"] and c["x1"] <= x1 + 3
                 and top - 3 <= c["top"] and c["bottom"] <= bottom + 3]
        series = defaultdict(list)
        for c in infig:
            color = str(c.get("stroking_color"))
            pts = c.get("pts") or [(c["x0"], c["top"]), (c["x1"], c["bottom"])]
            for (px, py) in pts:
                series[color].append((float(px), float(py)))
        for color, pts in series.items():
            print(f"  {color}: {len(pts)} vertices")
        result[name] = {
            "yticks": yticks, "xticks": xticks,
            "black_pts": series.get(BLACK, []),
            "red_pts": series.get(RED, []),
        }
    with open(ROOT / "artifacts/legacy_5g/logs" / "p99_fig1112_raw.json", "w") as f:
        json.dump(result, f, indent=1)
    print("saved artifacts/legacy_5g/logs/p99_fig1112_raw.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
