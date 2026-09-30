"""P70 full panels: scale-12 完整面板裁剪 (含轴标签+图例)."""
from __future__ import annotations

import sys as _repo_sys
from pathlib import Path as _RepoPath
_REPO_ROOT = _RepoPath(__file__).resolve().parents[3]
for _path in (_REPO_ROOT, _REPO_ROOT / "extensions/legacy_5g/tools", _REPO_ROOT / "archive/legacy_5g/tools"):
    if str(_path) not in _repo_sys.path:
        _repo_sys.path.insert(0, str(_path))
from extensions.legacy_5g.paths import tool_path

from pathlib import Path

import pypdfium2 as pdfium

ROOT = Path(__file__).resolve().parents[3]
PDF = ROOT / "archive" / "paper_versions" / (
    "A_Joint_Flow_Scheduling_Scheme_for_the_Uplink_of_5G-TSN_in_"
    "Industrial_Internet_of_Things_Systems.pdf"
)
OUT = ROOT / "artifacts/legacy_5g/logs"

PANELS = {
    "a": (333.7, 54.0, 431.7, 127.0),
    "b": (454.8, 54.2, 552.7, 127.2),
    "c": (335.3, 171.6, 433.2, 244.6),
    "d": (456.2, 171.6, 554.1, 244.6),
}

SCALE = 12.0


def main() -> int:
    pdf = pdfium.PdfDocument(PDF)
    page = pdf[12]
    img = page.render(scale=SCALE).to_pil()
    for name, (x0, top, x1, bottom) in PANELS.items():
        # 含左标签36pt、下标签20pt、上4pt、右4pt
        box = (int((x0 - 36) * SCALE), int((top - 4) * SCALE),
               int((x1 + 4) * SCALE), int((bottom + 20) * SCALE))
        pc = img.crop(box)
        pc.save(OUT / f"p70_{name}_full.png")
        print(f"panel {name} full:", pc.size)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
