"""P99: OCR Fig.8 图例整块 (x 99-265, y 54-103)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytesseract
from PIL import Image

pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

ROOT = Path(__file__).resolve().parents[1]
SCALE = 16.0

Image.MAX_IMAGE_PIXELS = None
img = Image.open(ROOT / "logs" / "p99_fig8_full.png")

# 整个图例块 (含色块与文字)
box = (int(99 * SCALE), int(54 * SCALE), int(265 * SCALE), int(103 * SCALE))
block = img.crop(box)
block.save(ROOT / "logs" / "p99_fig8_legend_block.png")
for scale in (3, 4):
    big = block.resize((block.width * scale, block.height * scale), Image.LANCZOS)
    for psm in (6, 11, 4):
        txt = pytesseract.image_to_string(big, config=f"--psm {psm}").strip()
        print(f"--- scale={scale} psm={psm} ---")
        print(txt)
        print()
