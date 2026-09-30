"""P99b: 分析 Fig.11/12 的曲线结构 (颜色分组, 点数, 走向)."""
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

FIGS = {
    "fig11_light": (92.4, 54.0, 271.0, 187.1),
    "fig12_heavy": (94.1, 237.6, 272.7, 370.6),
}

pdf = pdfplumber.open(PDF)
page = pdf.pages[13]

for name, (x0, top, x1, bottom) in FIGS.items():
    print(f"===== {name} =====")
    # 曲线按颜色分组 (数据线), 只看图区域内
    infig = [c for c in page.curves
             if x0 - 2 <= c["x0"] and c["x1"] <= x1 + 2
             and top - 2 <= c["top"] and c["bottom"] <= bottom + 2]
    print(f"curves in fig: {len(infig)}")
    by_color = defaultdict(list)
    for c in infig:
        by_color[str(c.get("stroking_color"))].append(c)
    for color, cs in sorted(by_color.items(), key=lambda kv: -len(kv[1])):
        xs = [c["x0"] for c in cs]
        tops = [c["top"] for c in cs]
        print(f"  color={color}: n={len(cs)} x_range=[{min(xs):.1f},{max(xs):.1f}] "
              f"top_range=[{min(tops):.1f},{max(tops):.1f}]")
    # lines 也分组
    infig_l = [l for l in page.lines
               if x0 - 2 <= l["x0"] and l["x1"] <= x1 + 2
               and top - 2 <= l["top"] and l["bottom"] <= bottom + 2]
    by_color_l = defaultdict(list)
    for c in infig_l:
        by_color_l[str(c.get("stroking_color"))].append(c)
    print(f"lines in fig: {len(infig_l)}")
    for color, cs in sorted(by_color_l.items(), key=lambda kv: -len(kv[1])):
        print(f"  line color={color}: n={len(cs)}")
sys.exit(0)
