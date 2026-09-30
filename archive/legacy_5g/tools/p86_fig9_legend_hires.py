"""P86: high-res crops of the CORRECT legend regions of Fig.9(a)/(b).

fig9a legend: bottom-right inside panel, x 108-172, y 276-310 (pdf pts).
fig9b legend: top-left inside panel, x 192-258, y 231-277.
Also crop tight data-curve segments (55k-60k) of both panels to visually
confirm which curves are dashed vs solid.
"""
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

SCALE = 40.0
OUT = ROOT / "artifacts/legacy_5g/logs"

REGIONS = {
    # legends
    "fig9a_legend": (106.0, 274.0, 173.0, 310.0),
    "fig9b_legend": (191.0, 231.0, 262.0, 277.0),
    # data-curve right-end segments (55k-60k region)
    "fig9a_data_right": (150.0, 234.0, 172.0, 308.5),
    "fig9b_data_right": (270.0, 234.0, 292.1, 308.5),
    # fig9b mid region (30k-45k) where curves separate
    "fig9b_data_mid": (235.0, 234.0, 262.0, 308.5),
}


def main() -> int:
    pdf = pdfium.PdfDocument(PDF)
    page = pdf[12]
    img = page.render(scale=SCALE).to_pil()
    for name, (x0, top, x1, bottom) in REGIONS.items():
        box = (int(x0 * SCALE), int(top * SCALE), int(x1 * SCALE), int(bottom * SCALE))
        img.crop(box).save(OUT / f"p86_{name}.png")
        print(f"saved p86_{name}.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
