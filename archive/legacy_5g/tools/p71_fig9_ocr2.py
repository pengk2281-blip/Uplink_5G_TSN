"""P71: OCR only - read axis labels of Fig.9(a)(b)."""
from __future__ import annotations

import sys as _repo_sys
from pathlib import Path as _RepoPath
_REPO_ROOT = _RepoPath(__file__).resolve().parents[3]
for _path in (_REPO_ROOT, _REPO_ROOT / "extensions/legacy_5g/tools", _REPO_ROOT / "archive/legacy_5g/tools"):
    if str(_path) not in _repo_sys.path:
        _repo_sys.path.insert(0, str(_path))
from extensions.legacy_5g.paths import tool_path

from pathlib import Path

import pytesseract
from PIL import Image

pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "artifacts/legacy_5g/logs" / "p71_fig9_ocr.txt"

parts = []
for name in ("fig9a", "fig9b"):
    img = Image.open(ROOT / "artifacts/legacy_5g/logs" / f"p71_{name}_full.png")
    w, h = img.size
    # left strip (y labels), upscale x2 for better OCR
    strip = img.crop((0, 0, int(46 * 12), h))
    strip = strip.resize((strip.width * 2, strip.height * 2), Image.LANCZOS)
    txt = pytesseract.image_to_string(strip, config="--psm 6")
    parts.append(f"=== {name} LEFT strip (y labels) ===\n{txt}\n")
    # bottom strip (x labels)
    bstrip = img.crop((0, h - int(24 * 12), w, h))
    bstrip = bstrip.resize((bstrip.width * 2, bstrip.height * 2), Image.LANCZOS)
    btxt = pytesseract.image_to_string(bstrip, config="--psm 6")
    parts.append(f"=== {name} BOTTOM strip (x labels) ===\n{btxt}\n")
    # top strip (legend)
    tstrip = img.crop((0, 0, w, int(36 * 12)))
    tstrip = tstrip.resize((int(tstrip.width * 1.5), int(tstrip.height * 1.5)), Image.LANCZOS)
    ttxt = pytesseract.image_to_string(tstrip, config="--psm 6")
    parts.append(f"=== {name} TOP strip (legend) ===\n{ttxt}\n")

OUT.write_text("\n".join(parts), encoding="utf-8")
print("\n".join(parts))
