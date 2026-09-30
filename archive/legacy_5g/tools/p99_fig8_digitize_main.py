"""P99 (2026-08-26): Fig.8 精确数字化.

Fig.8 位于 PDF 页 12 (0-indexed), 分组柱状图 4 场景 x 6 方案.
坐标: 轴框 x0=96.7 top=53.6 x1=271.1 bottom=190.0;
      y 网格线 y=190.0/171.3/152.6/133.9/115.1/96.4/77.7/59.0 (间距~18.7pt);
      bar 基线 y=190, 24 bar (4 组 x 6), 填充图案 P5-P11.
刻度/图例文字均为矢量轮廓 -> 渲染 scale=16 后 OCR.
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
AXIS_X0, AXIS_TOP, AXIS_X1, AXIS_BASE = 96.7, 53.6, 271.1, 190.0
GRID_YS = [190.0, 171.3, 152.6, 133.9, 115.1, 96.4, 77.7, 59.0]


def render() -> Image.Image:
    import pypdfium2 as pdfium
    pdf = pdfium.PdfDocument(PDF)
    page = pdf[12]
    return page.render(scale=SCALE).to_pil()


def ocr_strip(img: Image.Image, box, vertical: bool, whitelist: str) -> list:
    """OCR 一条标签栏, 返回 [(中心 pdf 坐标, 文本)]."""
    x0, top, x1, bottom = box
    strip = img.crop((int(x0 * SCALE), int(top * SCALE),
                      int(x1 * SCALE), int(bottom * SCALE)))
    arr = np.asarray(strip.convert("L"))
    ink = arr < 160
    out = []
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
            return []
        groups = []
        start = prev = cols[0]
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


def find_legend_and_bars():
    pdf = pdfplumber.open(PDF)
    page = pdf.pages[12]
    rects = page.rects
    # bars: 基线 190 的窄矩形
    bars = [r for r in rects if 0.5 < (r["x1"] - r["x0"]) < 15
            and 1 < (r["bottom"] - r["top"]) < 300
            and round(r["bottom"]) == 190]
    # 图例色块: 图区域内 (top 40-210), 不在基线, 宽度>2, 填充为 P 图案
    legend = [r for r in rects if 40 < r["top"] < 208
              and 2 < (r["x1"] - r["x0"]) < 15 and 2 < (r["bottom"] - r["top"]) < 12
              and round(r["bottom"]) != 190
              and str(r.get("non_stroking_color", "")).startswith("P")]
    return bars, legend


def main() -> int:
    img = render()
    img.save(ROOT / "artifacts/legacy_5g/logs" / "p99_fig8_full.png")

    bars, legend = find_legend_and_bars()
    print(f"bars: {len(bars)}, legend swatches: {len(legend)}")

    # --- y 轴刻度 OCR (轴左侧 30pt) ---
    yticks = ocr_strip(img, (AXIS_X0 - 32, AXIS_TOP - 2, AXIS_X0 - 0.5, AXIS_BASE),
                       vertical=True, whitelist="0123456789")
    print("y ticks (pdf_y, text):", yticks)

    # --- x 轴组标签 OCR (基线下方) ---
    xticks = ocr_strip(img, (AXIS_X0, AXIS_BASE + 0.5, AXIS_X1, AXIS_BASE + 9),
                       vertical=False,
                       whitelist="ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz,")
    print("x ticks (pdf_x, text):", xticks)

    # --- 图例: 色块位置 + 右侧文字 ---
    if legend:
        lg = sorted(legend, key=lambda r: (round(r["top"]), r["x0"]))
        print("legend swatches (x0, top, fill):")
        for r in lg:
            print(f"  x0={r['x0']:.1f} top={r['top']:.1f} "
                  f"fill={r.get('non_stroking_color')}")
        # 图例文字 OCR: 色块右侧整条
        lx0 = min(r["x0"] for r in legend) - 2
        ltop = min(r["top"] for r in legend) - 2
        lx1 = max(r["x1"] for r in legend) + 60
        lbot = max(r["bottom"] for r in legend) + 2
        legend_words = ocr_strip(
            img, (lx0, ltop, min(lx1, 306), lbot), vertical=False,
            whitelist="ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz-+")
        print("legend text region:", (lx0, ltop, lx1, lbot))

    # --- 标定: 用 OCR 的 y 刻度做线性拟合 ---
    # 刻度值 -> pdf y 坐标 (刻度文字中心与网格线对齐)
    calib = []
    grid_arr = np.array(GRID_YS)
    for py, txt in yticks:
        v = float(txt.replace(",", ""))
        # 匹配最近网格线
        i = int(np.argmin(abs(grid_arr - py)))
        if abs(grid_arr[i] - py) < 4:
            calib.append((grid_arr[i], v))
    print("calibration (grid_y, value):", calib)
    if len(calib) >= 2:
        ys = np.array([c[0] for c in calib])
        vs = np.array([c[1] for c in calib])
        k, b = np.polyfit(ys, vs, 1)
        print(f"linear fit: value = {k:.4f} * y + {b:.2f}")
        # bar 值
        uniq = {}
        for r in bars:
            key = round(r["x0"], 1)
            h = r["bottom"] - r["top"]
            uniq[key] = max(h, uniq.get(key, 0))
        keys = sorted(uniq)
        groups = [keys[i:i + 6] for i in range(0, len(keys), 6)]
        result = {"calibration": {"slope": float(k), "intercept": float(b)},
                  "groups": []}
        for gi, g in enumerate(groups):
            vals = [round(float(k * (AXIS_BASE - uniq[x]) + b), 1) for x in g]
            print(f"group {gi + 1}: x0s={[round(x,1) for x in g]} values={vals}")
            result["groups"].append(
                {"x0s": [round(x, 1) for x in g], "values": vals})
        with open(ROOT / "artifacts/legacy_5g/logs" / "p99_fig8_digitize.json", "w") as f:
            json.dump(result, f, indent=1)
        print("saved artifacts/legacy_5g/logs/p99_fig8_digitize.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
