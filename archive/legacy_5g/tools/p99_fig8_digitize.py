"""P99 (2026-08-26): 从论文 PDF 矢量路径精确数字化 Fig.8 原图数据.

Fig.8 (分组柱状图: 4 场景 × 6 方案) 为矢量图, 位于 PDF 页 12 (0-indexed).
阶段 1 (locate): 定位 caption、坐标轴框架、矩形 bar、刻度标签
阶段 2 (digitize): 提取各 bar 的高度, 标定映射为数据值
用法: python archive/legacy_5g/tools/p99_fig8_digitize.py [locate]
"""
from __future__ import annotations

import sys as _repo_sys
from pathlib import Path as _RepoPath
_REPO_ROOT = _RepoPath(__file__).resolve().parents[3]
for _path in (_REPO_ROOT, _REPO_ROOT / "extensions/legacy_5g/tools", _REPO_ROOT / "archive/legacy_5g/tools"):
    if str(_path) not in _repo_sys.path:
        _repo_sys.path.insert(0, str(_path))
from extensions.legacy_5g.paths import tool_path

import sys
from collections import defaultdict
from pathlib import Path

import pdfplumber

ROOT = Path(__file__).resolve().parents[3]
PDF = ROOT / "archive" / "paper_versions" / (
    "A_Joint_Flow_Scheduling_Scheme_for_the_Uplink_of_5G-TSN_in_"
    "Industrial_Internet_of_Things_Systems.pdf"
)


def locate() -> int:
    pdf = pdfplumber.open(PDF)
    for page_no in (11, 12):
        page = pdf.pages[page_no]
        words = page.extract_words()
        print(f"===== PAGE {page_no} =====")
        for i, w in enumerate(words):
            if w["text"].startswith("Fig"):
                ctx = " ".join(x["text"] for x in words[i:i + 9])
                print("  caption?", round(w["x0"], 1), round(w["top"], 1), ctx[:90])

        # 矩形 bar: 柱状图的 bar 在 pdfplumber 里是 rects (填充矩形)
        rects = page.rects
        print(f"  total rects: {len(rects)}")
        # 柱状图 bar 特征: 宽度窄 (<15pt), 高度可变, 底边对齐
        narrow = [r for r in rects if 0.5 < (r["x1"] - r["x0"]) < 15
                  and 1 < (r["bottom"] - r["top"]) < 300]
        print(f"  narrow bar-like rects: {len(narrow)}")
        # 按底边 (bottom) 分组 -> 每组是一条基线上的 bar 序列
        groups = defaultdict(list)
        for r in narrow:
            groups[round(r["bottom"])].append(r)
        for bottom in sorted(groups):
            bars = sorted(groups[bottom], key=lambda r: r["x0"])
            if len(bars) >= 6:
                heights = [round(r["bottom"] - r["top"], 1) for r in bars]
                xs = [round(r["x0"], 1) for r in bars]
                fills = sorted({str(r.get("non_stroking_color")) for r in bars})
                print(f"  baseline y={bottom}: n={len(bars)}")
                print(f"    x0s: {xs}")
                print(f"    heights: {heights}")
                print(f"    fills({len(fills)}): {fills[:8]}")
        # y 轴刻度文字 (数字, 在图左侧, 图区域 top<210)
        nums = [w for w in words if w["text"].replace(".", "").replace(",", "").isdigit()
                and w["top"] < 210]
        print("  numeric words (top<210):")
        for w in sorted(nums, key=lambda w: (round(w["top"]), w["x0"])):
            print(f"    {w['text']:>8}  x0={w['x0']:.1f} top={w['top']:.1f} bottom={w['bottom']:.1f}")
        # 轴框 (大矩形)
        big = [r for r in rects if (r["x1"] - r["x0"]) > 150
               and (r["bottom"] - r["top"]) > 100 and r["top"] < 210]
        print("  axis-frame-like big rects:")
        for r in big:
            print(f"    x0={r['x0']:.1f} top={r['top']:.1f} x1={r['x1']:.1f} "
                  f"bottom={r['bottom']:.1f}")
        # bar 的描边色 (区分方案)
        narrow_all = [r for r in rects if 0.5 < (r["x1"] - r["x0"]) < 15
                      and 1 < (r["bottom"] - r["top"]) < 300 and round(r["bottom"]) == 190]
        print("  bar stroke colors (sorted by x0):")
        for r in sorted(narrow_all, key=lambda r: r["x0"]):
            print(f"    x0={r['x0']:.1f} h={r['bottom']-r['top']:.1f} "
                  f"stroke={r.get('stroking_color')} fill={r.get('non_stroking_color')} "
                  f"dash={r.get('dash')} hatch={r.get('fill')}")
        # 图例文字
        legend_words = [w for w in words if w["top"] < 210 and w["x0"] > 260]
        print("  legend-ish words (x0>260, top<210):")
        wlines = defaultdict(list)
        for w in legend_words:
            wlines[round(w["top"])].append((w["x0"], w["text"]))
        for t in sorted(wlines):
            print(f"    {t}: {' '.join(x[1] for x in sorted(wlines[t]))[:90]}")
        # 图区域内全部文字 (含 x 轴标签)
        print("  ALL words top 40-230:")
        wlines2 = defaultdict(list)
        for w in words:
            if 40 < w["top"] < 230:
                wlines2[round(w["top"])].append((w["x0"], w["text"]))
        for t in sorted(wlines2):
            print(f"    {t}: {' '.join(x[1] for x in sorted(wlines2[t]))[:100]}")
        # 线条: y 轴刻度/网格线
        print("  horizontal lines (grid/ticks) in plot area:")
        for ln in page.lines:
            y = ln["top"]
            if 50 < y < 195 and abs(ln["bottom"] - ln["top"]) < 0.5:
                print(f"    y={ln['top']:.1f} x {ln['x0']:.1f}->{ln['x1']:.1f} "
                      f"stroke={ln.get('stroking_color')}")
        print("  curves count:", len(page.curves))
        for cv in page.curves[:10]:
            print(f"    curve bbox x0={cv['x0']:.1f} top={cv['top']:.1f} "
                  f"x1={cv['x1']:.1f} bottom={cv['bottom']:.1f} "
                  f"stroke={cv.get('stroking_color')}")
    return 0


if __name__ == "__main__":
    sys.exit(locate())
