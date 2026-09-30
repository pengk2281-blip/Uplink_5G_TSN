"""P70 inside text: OCR 定位 Fig.10 各面板内部的图例文字位置."""
from __future__ import annotations

import sys as _repo_sys
from pathlib import Path as _RepoPath
_REPO_ROOT = _RepoPath(__file__).resolve().parents[3]
for _path in (_REPO_ROOT, _REPO_ROOT / "extensions/legacy_5g/tools", _REPO_ROOT / "archive/legacy_5g/tools"):
    if str(_path) not in _repo_sys.path:
        _repo_sys.path.insert(0, str(_path))
from extensions.legacy_5g.paths import tool_path

import pypdfium2 as pdfium
import pytesseract
from PIL import Image  # noqa: F401  (pytesseract 依赖)

pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

PDF = (r"c:\Users\Administrator\Desktop\复现改良\Uplink_5G_TSN\archive\paper_versions\\"
       r"A_Joint_Flow_Scheduling_Scheme_for_the_Uplink_of_5G-TSN_in_"
       r"Industrial_Internet_of_Things_Systems.pdf")
SCALE = 8.0
PANELS = {
    "a": (333.7, 54.0, 431.7, 127.0),
    "b": (454.8, 54.2, 552.7, 127.2),
    "c": (335.3, 171.6, 433.2, 244.6),
    "d": (456.2, 171.6, 554.1, 244.6),
}


def main() -> int:
    pdf = pdfium.PdfDocument(PDF)
    page = pdf[12]
    img = page.render(scale=SCALE).to_pil()
    for name, (x0, top, x1, bottom) in PANELS.items():
        sub = img.crop((int(x0 * SCALE), int(top * SCALE),
                        int(x1 * SCALE), int(bottom * SCALE)))
        sub2 = sub.resize((sub.width * 2, sub.height * 2), Image.LANCZOS)
        data = pytesseract.image_to_data(sub2, output_type=pytesseract.Output.DICT,
                                         config="--psm 11")
        print(f"=== panel {name} inside text ===")
        for i, t in enumerate(data["text"]):
            conf = data["conf"][i]
            if t.strip() and int(conf) > 30:
                px = data["left"][i] / 2 / SCALE + x0
                py = data["top"][i] / 2 / SCALE + top
                print(f"  ({px:.1f},{py:.1f}) {t!r} conf={conf}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
