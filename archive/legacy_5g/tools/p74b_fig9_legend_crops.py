"""P74b: high-res crops of Fig.9 legend regions."""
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

REGIONS = {
    # fig9a legend: right-lower inside panel (symbols at x~123-129, y 285-303)
    "fig9a_legend": (110, 278, 172, 308),
    # fig9b legend: left-upper inside panel (symbols at x~235-244, y 236-270)
    "fig9b_legend": (192, 233, 258, 275),
    # fig9a full panel again for reference
    "fig9a_panel": (66, 230, 176, 315),
    "fig9b_panel": (186, 230, 296, 315),
}

SCALE = 16.0


def main() -> int:
    pdf = pdfium.PdfDocument(PDF)
    page = pdf[12]
    img = page.render(scale=SCALE).to_pil()
    for name, (x0, top, x1, bottom) in REGIONS.items():
        box = (int(x0 * SCALE), int(top * SCALE), int(x1 * SCALE), int(bottom * SCALE))
        pc = img.crop(box)
        pc.save(OUT / f"p74_{name}.png")
        print(f"{name}: {pc.size}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
