"""P99b: 定位 Fig.11/12 (rewards 曲线图) 的页码与结构."""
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

pdf = pdfplumber.open(PDF)
for page_no in (13, 14, 15):
    if page_no >= len(pdf.pages):
        break
    page = pdf.pages[page_no]
    words = page.extract_words()
    print(f"===== PAGE {page_no} ({len(words)} words, {len(page.curves)} curves) =====")
    for i, w in enumerate(words):
        if w["text"].startswith("Fig"):
            ctx = " ".join(x["text"] for x in words[i:i + 9])
            print("  caption?", round(w["x0"], 1), round(w["top"], 1), ctx[:80])
    # 轴框大矩形
    big = [r for r in page.rects if (r["x1"] - r["x0"]) > 100
           and (r["bottom"] - r["top"]) > 80]
    for r in big:
        print(f"  big rect: x0={r['x0']:.1f} top={r['top']:.1f} "
              f"x1={r['x1']:.1f} bottom={r['bottom']:.1f}")
    # 文字行
    lines = defaultdict(list)
    for w in words:
        lines[round(w["top"])].append((w["x0"], w["text"]))
    print("  --- first/last text lines ---")
    for t in sorted(lines)[:4]:
        print(f"    {t}: {' '.join(x[1] for x in sorted(lines[t]))[:80]}")
    for t in sorted(lines)[-4:]:
        print(f"    {t}: {' '.join(x[1] for x in sorted(lines[t]))[:80]}")
sys.exit(0)
