"""P70 ticks: 提取 Fig.10 四面板周围全部文字标签 (刻度/轴标/图例)."""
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

PANELS = {
    "a": (333.7, 54.0, 431.7, 127.0),
    "b": (454.8, 54.2, 552.7, 127.2),
    "c": (335.3, 171.6, 433.2, 244.6),
    "d": (456.2, 171.6, 554.1, 244.6),
}


def main() -> int:
    pdf = pdfplumber.open(PDF)
    page = pdf.pages[12]
    words = page.extract_words()
    # 右栏图区整体: x 310-575, top 30-300
    zone = [w for w in words if 310 < w["x0"] < 575 and 30 < w["top"] < 300]
    zone.sort(key=lambda w: (round(w["top"]), w["x0"]))
    lines = {}
    for w in zone:
        lines.setdefault(round(w["top"]), []).append((round(w["x0"], 1), w["text"]))
    print("=== all words in right-column figure zone ===")
    for t in sorted(lines):
        seg = "  ".join(f"{x[1]}@{x[0]}" for x in sorted(lines[t]))
        print(f"top={t}: {seg}")

    # chars 统计 (小字体刻度可能被拆成 chars)
    print("\n=== chars density check (x>310, 30<top<300) ===")
    chars = [c for c in page.chars if 310 < c["x0"] < 575 and 30 < c["top"] < 300]
    print("char count:", len(chars), " distinct fonts:",
          {c.get("fontname") for c in chars[:50]})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
