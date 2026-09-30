"""P70 vector: 提取 Fig.10 四面板内矢量对象 (曲线/线段), 按颜色分组."""
from __future__ import annotations

import sys as _repo_sys
from pathlib import Path as _RepoPath
_REPO_ROOT = _RepoPath(__file__).resolve().parents[3]
for _path in (_REPO_ROOT, _REPO_ROOT / "extensions/legacy_5g/tools", _REPO_ROOT / "archive/legacy_5g/tools"):
    if str(_path) not in _repo_sys.path:
        _repo_sys.path.insert(0, str(_path))
from extensions.legacy_5g.paths import tool_path

from collections import defaultdict
from pathlib import Path

import pdfplumber

ROOT = Path(__file__).resolve().parents[3]
PDF = ROOT / "archive" / "paper_versions" / (
    "A_Joint_Flow_Scheduling_Scheme_for_the_Uplink_of_5G-TSN_in_"
    "Industrial_Internet_of_Things_Systems.pdf"
)

PANELS = {
    "a": (333.7, 54.0, 431.7, 127.0),
    "b": (454.8, 54.2, 552.7, 127.2),
    "c": (335.3, 171.6, 433.2, 244.6),
    "d": (456.2, 171.6, 554.1, 244.6),
}


def obj_color(o):
    c = o.get("stroking_color") or o.get("non_stroking_color")
    if c is None:
        return None
    if isinstance(c, (list, tuple)):
        return tuple(round(float(x), 3) for x in c)
    return (round(float(c), 3),)


def main() -> int:
    pdf = pdfplumber.open(PDF)
    page = pdf.pages[12]

    for name, (x0, top, x1, bottom) in PANELS.items():
        # 含边框及略外扩 (刻度标签除外)
        bx0, btop, bx1, bbot = x0 - 1, top - 1, x1 + 1, bottom + 1
        stats = defaultdict(lambda: {"n": 0, "pts": 0})
        samples = defaultdict(list)
        for kind, objs in (("curve", page.curves), ("line", page.lines),
                           ("rect", page.rects)):
            for o in objs:
                if not (bx0 <= o["x0"] and o["x1"] <= bx1
                        and btop <= o["top"] and o["bottom"] <= bbot):
                    continue
                col = obj_color(o)
                key = (kind, col)
                stats[key]["n"] += 1
                pts = o.get("pts") or []
                stats[key]["pts"] += len(pts)
                if len(samples[key]) < 3:
                    samples[key].append(
                        (round(o["x0"], 2), round(o["top"], 2),
                         round(o["x1"], 2), round(o["bottom"], 2),
                         len(pts)))
        print(f"=== panel {name} ===")
        for key in sorted(stats, key=lambda k: -stats[k]["n"]):
            kind, col = key
            s = stats[key]
            print(f"  {kind} color={col}: {s['n']} objs, {s['pts']} pts, "
                  f"samples={samples[key][:2]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
