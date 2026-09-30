"""P70 dump: 面板 a 周围标签带的全部矢量对象 (诊断)."""
from __future__ import annotations

import sys as _repo_sys
from pathlib import Path as _RepoPath
_REPO_ROOT = _RepoPath(__file__).resolve().parents[3]
for _path in (_REPO_ROOT, _REPO_ROOT / "extensions/legacy_5g/tools", _REPO_ROOT / "archive/legacy_5g/tools"):
    if str(_path) not in _repo_sys.path:
        _repo_sys.path.insert(0, str(_path))
from extensions.legacy_5g.paths import tool_path

from pathlib import Path

import pdfplumber

ROOT = Path(__file__).resolve().parents[3]
PDF = ROOT / "archive" / "paper_versions" / (
    "A_Joint_Flow_Scheduling_Scheme_for_the_Uplink_of_5G-TSN_in_"
    "Industrial_Internet_of_Things_Systems.pdf"
)


def main() -> int:
    pdf = pdfplumber.open(PDF)
    page = pdf.pages[12]
    print("=== objects in x-label strip (x 330-435, y 127-150) panel a ===")
    for kind, objs in (("curve", page.curves), ("line", page.lines),
                       ("rect", page.rects)):
        for o in objs:
            if 330 <= o["x0"] and o["x1"] <= 435 and 127 <= o["top"] <= 150:
                print(f"  {kind} x[{o['x0']:.1f},{o['x1']:.1f}] "
                      f"y[{o['top']:.1f},{o['bottom']:.1f}]")
    print("=== objects in y-label strip (x 300-334, y 50-130) panel a ===")
    for kind, objs in (("curve", page.curves), ("line", page.lines),
                       ("rect", page.rects)):
        for o in objs:
            if 300 <= o["x0"] and o["x1"] <= 334 and 50 <= o["top"] <= 130:
                print(f"  {kind} x[{o['x0']:.1f},{o['x1']:.1f}] "
                      f"y[{o['top']:.1f},{o['bottom']:.1f}]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
