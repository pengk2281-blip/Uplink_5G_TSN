"""P70 (2026-08-19): 从论文 PDF 矢量路径精确数字化 Fig.10 原图数据.

Fig.10 (2x2: a/b 时延, c/d 利用率) 为矢量图, 位于 PDF 页 13 (0-indexed).
阶段 1 (locate): 定位 caption、4 个子图轴框架、刻度标签
阶段 2 (digitize): 按颜色提取曲线点, 标定映射为数据值
用法: python archive/legacy_5g/tools/p70_fig10_digitize.py [locate]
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
from pathlib import Path

import pdfplumber

ROOT = Path(__file__).resolve().parents[3]
PDF = ROOT / "archive" / "paper_versions" / (
    "A_Joint_Flow_Scheduling_Scheme_for_the_Uplink_of_5G-TSN_in_"
    "Industrial_Internet_of_Things_Systems.pdf"
)


def locate() -> int:
    pdf = pdfplumber.open(PDF)
    page = pdf.pages[13]
    words = page.extract_words()

    print("--- Fig captions / references on page 13 ---")
    for i, w in enumerate(words):
        if w["text"].startswith("Fig"):
            ctx = " ".join(x["text"] for x in words[i:i + 8])
            print(round(w["x0"], 1), round(w["top"], 1), ctx[:80])

    print("--- axes-like rects ---")
    for r in page.rects:
        w = r["x1"] - r["x0"]
        h = r["bottom"] - r["top"]
        if 60 < w < 320 and 40 < h < 250:
            print(f"  x0={r['x0']:.1f} top={r['top']:.1f} x1={r['x1']:.1f} "
                  f"bottom={r['bottom']:.1f} w={w:.1f} h={h:.1f}")

    print("--- words in top half (top<400), grouped by line ---")
    lines = {}
    for w in words:
        if w["top"] < 400:
            lines.setdefault(round(w["top"]), []).append((w["x0"], w["text"]))
    for t in sorted(lines):
        line = " ".join(x[1] for x in sorted(lines[t]))
        print(f"  {t}: {line[:100]}")
    return 0


if __name__ == "__main__":
    sys.exit(locate())
