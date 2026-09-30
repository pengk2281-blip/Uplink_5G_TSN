"""P76: pixel-level legend analysis for Fig.9(a)/(b) and Fig.10 panels.

For each legend row (identified via OCR word boxes), sample the line-sample
pixels to the LEFT of the text and classify: color (red/blue/other) and
line style (solid vs dashed) + marker shape (circle vs cross).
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
from pathlib import Path

import numpy as np
import pypdfium2 as pdfium
import pytesseract

pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

ROOT = Path(__file__).resolve().parents[3]
PDF = ROOT / "archive" / "paper_versions" / (
    "A_Joint_Flow_Scheduling_Scheme_for_the_Uplink_of_5G-TSN_in_"
    "Industrial_Internet_of_Things_Systems.pdf"
)

SCALE = 24.0

LEGENDS = {
    # (page_idx, x0, top, x1, bottom) in PDF points
    "fig9a": (12, 108, 270, 172, 312),
    "fig9b": (12, 190, 230, 264, 278),
    "fig10ab": (12, 60, 150, 175, 180),   # placeholder; refined below
    "fig10cd": (12, 60, 260, 175, 292),
}


def classify_rows(img: "np.ndarray", text: str, data: dict):
    """Use OCR data to find each legend text line, then sample pixels left of it."""
    rows = []
    lines = {}
    for i, txt in enumerate(data["text"]):
        if not txt.strip():
            continue
        key = (data["block_num"][i], data["par_num"][i], data["line_num"][i])
        lines.setdefault(key, []).append(i)
    # group words into visual rows by top coordinate
    words = [(data["left"][i], data["top"][i], data["width"][i],
              data["height"][i], data["text"][i])
             for i in range(len(data["text"])) if data["text"][i].strip()]
    words.sort(key=lambda w: w[1])
    row_groups = []
    for w in words:
        placed = False
        for g in row_groups:
            if abs(g[0][1] - w[1]) < 12:
                g.append(w)
                placed = True
                break
        if not placed:
            row_groups.append([w])
    for g in row_groups:
        g.sort(key=lambda w: w[0])
        label = " ".join(w[4] for w in g)
        x_min = min(w[0] for w in g)
        top = min(w[1] for w in g)
        bot = max(w[1] + w[3] for w in g)
        rows.append({"label": label, "text_x": x_min, "top": top, "bottom": bot})
    return rows


def sample_line_style(img: "np.ndarray", x_end: int, top: int, bottom: int):
    """Sample pixels in the strip [x_end-160, x_end] x [top, bottom]."""
    h, w = img.shape[:2]
    x0 = max(0, x_end - 170)
    x1 = max(0, x_end - 4)
    strip = img[top:bottom, x0:x1]
    if strip.size == 0:
        return {"error": "empty"}
    r = strip[:, :, 0].astype(int)
    g = strip[:, :, 1].astype(int)
    b = strip[:, :, 2].astype(int)
    red_mask = (r > 130) & (g < 110) & (b < 110)
    blue_mask = (b > 110) & (r < 110) & (g < 150)
    n_red = int(red_mask.sum())
    n_blue = int(blue_mask.sum())
    # column coverage for dash detection
    col_any = (red_mask | blue_mask).any(axis=0)
    if col_any.sum() == 0:
        return {"n_red": 0, "n_blue": 0, "style": "none"}
    # count runs of covered columns -> dashed has many runs
    runs = 0
    prev = False
    for c in col_any:
        if c and not prev:
            runs += 1
        prev = c
    coverage = col_any.sum() / max(1, len(col_any))
    style = "solid" if coverage > 0.6 else ("dashed" if runs >= 2 else "sparse")
    return {
        "n_red": n_red, "n_blue": n_blue,
        "color": "red" if n_red > n_blue else ("blue" if n_blue > n_red else "?"),
        "runs": runs, "coverage": round(float(coverage), 2), "style": style,
    }


def main() -> int:
    pdf = pdfium.PdfDocument(PDF)
    out = {}
    for name, (pidx, x0, top, x1, bottom) in LEGENDS.items():
        page = pdf[pidx]
        img = page.render(scale=SCALE).to_pil()
        crop = img.crop((int(x0 * SCALE), int(top * SCALE),
                         int(x1 * SCALE), int(bottom * SCALE)))
        crop_big = crop.resize((crop.width * 2, crop.height * 2),
                               Image.LANCZOS if hasattr(Image, "LANCZOS") else Image.BICUBIC)
        data = pytesseract.image_to_data(
            crop_big, output_type=pytesseract.Output.DICT)
        rows = classify_rows(np.asarray(crop_big), "", data)
        print(f"\n=== {name} legend rows ===")
        row_info = []
        for r in rows:
            # sample strip left of text at 2x scale
            style = sample_line_style(
                np.asarray(crop_big), r["text_x"], r["top"], r["bottom"])
            info = {"label": r["label"], **style}
            row_info.append(info)
            print(f"  '{r['label']}' -> {style}")
        out[name] = row_info
        crop.save(ROOT / "artifacts/legacy_5g/logs" / f"p76_{name}_legend.png")

    (ROOT / "artifacts/legacy_5g/logs" / "p76_legend_pixels.json").write_text(
        json.dumps(out, indent=1), encoding="utf-8")
    print("\nsaved artifacts/legacy_5g/logs/p76_legend_pixels.json")
    return 0


if __name__ == "__main__":
    from PIL import Image
    raise SystemExit(main())
