"""P70 colors: dump panel d 全部曲线的 (stroke, fill) 颜色组合, 找蓝色曲线."""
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


def norm(c):
    if c is None:
        return None
    if isinstance(c, (list, tuple)):
        return tuple(round(float(x), 3) for x in c)
    return (round(float(c), 3),)


def main() -> int:
    pdf = pdfplumber.open(PDF)
    page = pdf.pages[12]
    for name, (x0, top, x1, bottom) in PANELS.items():
        bx0, btop, bx1, bbot = x0 - 1, top - 1, x1 + 1, bottom + 1
        combos = defaultdict(int)
        for o in page.curves:
            if not (bx0 <= o["x0"] and o["x1"] <= bx1
                    and btop <= o["top"] and o["bottom"] <= bbot):
                continue
            combos[(norm(o.get("stroking_color")),
                    norm(o.get("non_stroking_color")))] += 1
        print(f"=== panel {name} curve (stroke, fill) combos ===")
        for k in sorted(combos, key=lambda k: -combos[k]):
            print("  ", k, combos[k])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
