"""P99: OCR Fig.8 图例文字, 确认 6 个方案的排列顺序."""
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
SCALE = 16.0

# 图例色块: x0=101.1, top=58.3..94.3, 每 7.2pt 一个; 文字在色块右侧
SWATCH_TOPS = [58.3, 65.5, 72.7, 79.9, 87.1, 94.3]

img = Image.open(ROOT / "artifacts/legacy_5g/logs" / "p99_fig8_full.png")
print("full image size:", img.size)
for i, top in enumerate(SWATCH_TOPS):
    # 色块右侧文字条: 加宽 x 106-200, 上下各留 2.2pt
    box = (int(106 * SCALE), int((top - 2.2) * SCALE),
           int(200 * SCALE), int((top + 9.2) * SCALE))
    strip = img.crop(box)
    strip = strip.resize((strip.width * 3, strip.height * 3), Image.LANCZOS)
    # 二值化增强 (墨迹为黑, 背景为白)
    import numpy as np
    arr = np.asarray(strip.convert("L"))
    binimg = Image.fromarray(np.where(arr < 150, 0, 255).astype("uint8"))
    txt = pytesseract.image_to_string(
        binimg, config="--psm 7 -c tessedit_char_whitelist="
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz-+() ").strip()
    if not txt:
        txt = pytesseract.image_to_string(
            strip, config="--psm 7").strip()
    print(f"legend {i + 1} (P{6 + i}): {txt!r}")
