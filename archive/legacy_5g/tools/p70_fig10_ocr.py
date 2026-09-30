"""P70 OCR: 用 pytesseract 识别 Fig.10 各面板坐标轴刻度标签数值."""
from __future__ import annotations

import sys as _repo_sys
from pathlib import Path as _RepoPath
_REPO_ROOT = _RepoPath(__file__).resolve().parents[3]
for _path in (_REPO_ROOT, _REPO_ROOT / "extensions/legacy_5g/tools", _REPO_ROOT / "archive/legacy_5g/tools"):
    if str(_path) not in _repo_sys.path:
        _repo_sys.path.insert(0, str(_path))
from extensions.legacy_5g.paths import tool_path

import json
from pathlib import Path

import numpy as np
import pypdfium2 as pdfium
import pytesseract
from PIL import Image

pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

ROOT = Path(__file__).resolve().parents[3]
PDF = ROOT / "archive" / "paper_versions" / (
    "A_Joint_Flow_Scheduling_Scheme_for_the_Uplink_of_5G-TSN_in_"
    "Industrial_Internet_of_Things_Systems.pdf"
)

SCALE = 16.0

PANELS = {
    "a": (333.7, 54.0, 431.7, 127.0),
    "b": (454.8, 54.2, 552.7, 127.2),
    "c": (335.3, 171.6, 433.2, 244.6),
    "d": (456.2, 171.6, 554.1, 244.6),
}


def ocr_bar(img: Image.Image, vertical: bool) -> list:
    """OCR 一条标签栏, 返回 [(中心像素位置, 识别文本)]."""
    arr = np.asarray(img.convert("L"))
    ink = arr < 160
    if vertical:
        rows = np.where(ink.any(axis=1))[0]
        if len(rows) == 0:
            return []
        groups = []
        start = prev = rows[0]
        for rr in rows[1:]:
            if rr - prev > 5:
                groups.append((start, prev))
                start = rr
            prev = rr
        groups.append((start, prev))
        out = []
        for s, e in groups:
            strip = img.crop((0, max(0, s - 4), img.width, min(img.height, e + 5)))
            strip = strip.resize((strip.width * 2, strip.height * 2), Image.LANCZOS)
            txt = pytesseract.image_to_string(
                strip, config="--psm 7 -c tessedit_char_whitelist=0123456789.").strip()
            if txt:
                out.append((round((s + e) / 2 / SCALE, 2), txt))
        return out
    cols = np.where(ink.any(axis=0))[0]
    if len(cols) == 0:
        return []
    groups = []
    start = prev = cols[0]
    for cc in cols[1:]:
        if cc - prev > 12:
            groups.append((start, prev))
            start = cc
        prev = cc
    groups.append((start, prev))
    out = []
    for s, e in groups:
        strip = img.crop((max(0, s - 6), 0, min(img.width, e + 7), img.height))
        strip = strip.resize((strip.width * 2, strip.height * 2), Image.LANCZOS)
        txt = pytesseract.image_to_string(
            strip, config="--psm 7 -c tessedit_char_whitelist=0123456789.").strip()
        if txt:
            out.append((round((s + e) / 2 / SCALE, 2), txt))
    return out


def main() -> int:
    pdf = pdfium.PdfDocument(PDF)
    page = pdf[12]
    img = page.render(scale=SCALE).to_pil()
    result = {}
    for name, (x0, top, x1, bottom) in PANELS.items():
        xbar = img.crop((int(x0 * SCALE), int((bottom + 0.5) * SCALE),
                         int(x1 * SCALE), int((bottom + 14) * SCALE)))
        ybar = img.crop((int((x0 - 30) * SCALE), int(top * SCALE),
                         int((x0 - 0.5) * SCALE), int(bottom * SCALE)))
        xl = ocr_bar(xbar, vertical=False)
        yl = ocr_bar(ybar, vertical=True)
        result[name] = {"xlabels_px": xl, "ylabels_px": yl}
        print(f"=== panel {name} ===")
        print(f"  x(px,txt): {xl}")
        print(f"  y(px,txt): {yl}")
    with open(ROOT / "artifacts/legacy_5g/logs" / "p70_fig10_ocr.json", "w") as f:
        json.dump(result, f, indent=1, default=str)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
