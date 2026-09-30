"""P71: enumerate line objects in Fig.9 frames."""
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
    "fig9a": (71.8, 234.0, 171.8, 308.5),
    "fig9b": (192.1, 234.0, 292.1, 308.5),
}


def main() -> int:
    pdf = pdfplumber.open(PDF)
    page = pdf.pages[12]
    for name, (x0, top, x1, bottom) in PANELS.items():
        print(f"=== {name}: line objects (length>5) ===")
        for o in page.objects.get("line", []):
            if o["x0"] < x0 - 2 or o["x1"] > x1 + 2:
                continue
            if o["top"] < top - 2 or o["bottom"] > bottom + 2:
                continue
            w = o["x1"] - o["x0"]
            h = o["bottom"] - o["top"]
            length = (w * w + h * h) ** 0.5
            if length < 5:
                continue
            print(f"  ({o['x0']:.1f},{o['top']:.1f})->({o['x1']:.1f},{o['bottom']:.1f}) "
                  f"stroke={o.get('stroking_color')} w={o.get('linewidth')}")
    # also check "paths" summary: count curves by fill color in each frame
    for name, (x0, top, x1, bottom) in PANELS.items():
        print(f"\n=== {name}: curve fill-color histogram ===")
        hist = {}
        for o in page.objects.get("curve", []):
            if o["x0"] < x0 - 2 or o["x1"] > x1 + 2:
                continue
            if o["top"] < top - 2 or o["bottom"] > bottom + 2:
                continue
            w = o["x1"] - o["x0"]
            h = o["bottom"] - o["top"]
            if w < 15 or h < 3:
                continue
            key = (str(o.get("stroking_color")), str(o.get("non_stroking_color")))
            hist[key] = hist.get(key, 0) + 1
        for k, v in hist.items():
            print(f"  {v}x stroke={k[0]} fill={k[1]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
