"""P71: OCR y-axis labels of Fig.9(a)(b) + enumerate ALL vector objects."""
from __future__ import annotations

import sys as _repo_sys
from pathlib import Path as _RepoPath
_REPO_ROOT = _RepoPath(__file__).resolve().parents[3]
for _path in (_REPO_ROOT, _REPO_ROOT / "extensions/legacy_5g/tools", _REPO_ROOT / "archive/legacy_5g/tools"):
    if str(_path) not in _repo_sys.path:
        _repo_sys.path.insert(0, str(_path))
from extensions.legacy_5g.paths import tool_path

import json
from pathlib import Path

import pdfplumber
import pytesseract
from PIL import Image

pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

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
    # OCR the left label strip of each panel crop
    for name in PANELS:
        img = Image.open(ROOT / "artifacts/legacy_5g/logs" / f"p71_{name}_full.png")
        w, h = img.size
        # left strip: labels are within ~46pt of frame at scale 12
        strip = img.crop((0, 0, int(46 * 12), h)).resize((int(46 * 12), h))
        txt = pytesseract.image_to_string(strip, config="--psm 6")
        print(f"=== {name} left-strip OCR ===")
        print(txt)
        # bottom strip
        bstrip = img.crop((0, h - int(24 * 12), w, h))
        btxt = pytesseract.image_to_string(bstrip, config="--psm 6")
        print(f"=== {name} bottom-strip OCR ===")
        print(btxt)

    # enumerate all vector objects inside each frame
    pdf = pdfplumber.open(PDF)
    page = pdf.pages[12]
    for name, (x0, top, x1, bottom) in PANELS.items():
        print(f"\n=== {name} all objects in frame ===")
        counts = {}
        for kind in ("curve", "line", "rect"):
            objs = [
                o for o in page.objects.get(kind, [])
                if o["x0"] >= x0 - 2 and o["x1"] <= x1 + 2
                and o["top"] >= top - 2 and o["bottom"] <= bottom + 2
            ]
            counts[kind] = len(objs)
            if kind == "curve":
                for o in objs:
                    stroke = o.get("stroking_color")
                    fill = o.get("non_stroking_color")
                    n = len(o.get("pts") or [])
                    print(f"  curve: x[{o['x0']:.1f},{o['x1']:.1f}] "
                          f"y[{o['top']:.1f},{o['bottom']:.1f}] n={n} "
                          f"stroke={stroke} fill={fill}")
        print(" counts:", counts)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
