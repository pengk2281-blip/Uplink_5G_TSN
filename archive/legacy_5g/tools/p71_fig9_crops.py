"""P71: render Fig.9(a)(b) high-res crops from PDF page 12 (0-indexed)."""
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
    "fig9a": (71.8, 234.0, 171.8, 308.5),
    "fig9b": (192.1, 234.0, 292.1, 308.5),
}
SCALE = 12.0


def main() -> int:
    pdf = pdfium.PdfDocument(PDF)
    page = pdf[12]
    img = page.render(scale=SCALE).to_pil()
    for name, (x0, top, x1, bottom) in PANELS.items():
        box = (int((x0 - 42) * SCALE), int((top - 30) * SCALE),
               int((x1 + 8) * SCALE), int((bottom + 22) * SCALE))
        pc = img.crop(box)
        pc.save(OUT / f"p71_{name}_full.png")
        print(f"{name} full:", pc.size)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
