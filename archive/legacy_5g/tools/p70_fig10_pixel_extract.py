"""P70 pixel extract: 从高分辨率渲染图中按颜色提取 Fig.10 各面板数据点像素位置.

在每个 xtick 的 x 位置附近扫描垂直条带, 按颜色聚类红色/蓝色像素,
输出每个数据点位置上的曲线 y 像素值 (用于结合 yticks 标定转换为数值).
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

ROOT = Path(__file__).resolve().parents[3]
PDF = ROOT / "archive" / "paper_versions" / (
    "A_Joint_Flow_Scheduling_Scheme_for_the_Uplink_of_5G-TSN_in_"
    "Industrial_Internet_of_Things_Systems.pdf"
)

SCALE = 8.0

PANELS = {
    "a": (333.7, 54.0, 431.7, 127.0),
    "b": (454.8, 54.2, 552.7, 127.2),
    "c": (335.3, 171.6, 433.2, 244.6),
    "d": (456.2, 171.6, 554.1, 244.6),
}

# panel a/b 的 xticks 共用 (12 个), panel c/d 共用
XTICKS = {
    "a": [346.29, 362.47, 378.66, 394.85, 411.04, 427.22,
          467.32, 483.51, 499.7, 515.88, 532.07, 548.26],
    "b": [346.29, 362.47, 378.66, 394.85, 411.04, 427.22,
          467.32, 483.51, 499.7, 515.88, 532.07, 548.26],
    "c": [347.84, 364.03, 380.22, 396.41, 412.59, 428.78,
          468.74, 484.93, 501.11, 517.3, 533.49, 549.68],
    "d": [347.84, 364.03, 380.22, 396.41, 412.59, 428.78,
          468.74, 484.93, 501.11, 517.3, 533.49, 549.68],
}

# 注意: xticks 实际只有 12 个位置, 但上面 a/b 有 12 个值 (6+6 中间有空隙).
# 前面 6 个属于本面板, 后面 6 个混入了相邻面板? 需要按 frame 过滤.
YTICKS = {
    "a": [58.32, 69.21, 80.11, 91.0, 101.89, 112.78, 123.67],
    "b": [54.22, 66.29, 78.36, 90.43, 102.5, 114.57, 126.64],
    "c": [174.68, 187.03, 199.38, 211.73, 224.07, 236.42],
    "d": [174.91, 187.18, 199.45, 211.71, 223.98, 236.25],
}


def classify_colors(img: np.ndarray) -> dict[str, np.ndarray]:
    """返回 red / blue 布尔掩码 (RGB uint8 图像)."""
    r = img[:, :, 0].astype(int)
    g = img[:, :, 1].astype(int)
    b = img[:, :, 2].astype(int)
    red = (r > 180) & (g < 120) & (b < 120)
    blue = (b > 150) & (b - r > 40) & (g > 80) & (g < 200)
    return {"red": red, "blue": blue}


def extract_panel(img: np.ndarray, name: str) -> dict:
    x0, top, x1, bottom = PANELS[name]
    sx0, stop = int(x0 * SCALE), int(top * SCALE)
    sx1, sbottom = int(x1 * SCALE), int(bottom * SCALE)
    sub = img[stop:sbottom, sx0:sx1]
    masks = classify_colors(sub)

    # 过滤本面板 frame 内的 xticks
    xticks = [t for t in XTICKS[name] if x0 <= t <= x1]
    yticks = YTICKS[name]

    out = {"xticks": xticks, "yticks": yticks, "curves": {}}
    for cname, mask in masks.items():
        series = []
        for xt in xticks:
            # xtick 附近 ±1.5pt 的垂直条带
            col_c = (xt - x0) * SCALE
            col_lo = max(0, int(col_c - 1.5 * SCALE))
            col_hi = min(mask.shape[1], int(col_c + 1.5 * SCALE))
            band = mask[:, col_lo:col_hi]
            rows = np.where(band.any(axis=1))[0]
            if len(rows) == 0:
                series.append(None)
                continue
            # 聚类: 连续行分组
            groups = []
            start = rows[0]
            prev = rows[0]
            for rr in rows[1:]:
                if rr - prev > 4:
                    groups.append((start, prev))
                    start = rr
                prev = rr
            groups.append((start, prev))
            # 每组中心 (可能有多个曲线交叠), 记录所有组
            centers = [round((s + e) / 2 / SCALE + top, 2) for s, e in groups]
            series.append(centers)
        out["curves"][cname] = series
    return out


def main() -> int:
    pdf = pdfium.PdfDocument(PDF)
    page = pdf[12]
    img = np.asarray(page.render(scale=SCALE).to_pil().convert("RGB"))
    result = {}
    for name in PANELS:
        result[name] = extract_panel(img, name)
        print(f"=== panel {name} ===")
        print(f"  xticks({len(result[name]['xticks'])}):",
              [round(t, 1) for t in result[name]['xticks']])
        for cname, series in result[name]["curves"].items():
            print(f"  {cname}:")
            for i, pts in enumerate(series):
                print(f"    x{i}: {pts}")
    with open(ROOT / "artifacts/legacy_5g/logs" / "p70_fig10_pixel_extract.json", "w") as f:
        json.dump(result, f, indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
