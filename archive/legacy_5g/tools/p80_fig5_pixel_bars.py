"""P80: pixel analysis of Fig.5 subplots -- arrival distribution shapes.

Fig.5 frame (page idx 11): big frame (95.8, 54.4, 274.4, 187.5).
Red-filled wavy objects in two bands: upper y~111-134, lower y~158-181.
Reconstruct the bar/wave profile of each band to see whether the arrival
count is bursty-concentrated (Beta shape) or uniform-fluctuating (Poisson).
"""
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

import numpy as np
import pypdfium2 as pdfium

ROOT = Path(__file__).resolve().parents[3]
PDF = ROOT / "archive" / "paper_versions" / (
    "A_Joint_Flow_Scheduling_Scheme_for_the_Uplink_of_5G-TSN_in_"
    "Industrial_Internet_of_Things_Systems.pdf"
)

SCALE = 16.0
FRAME = (95.8, 54.4, 274.4, 187.5)


def main() -> int:
    pdf = pdfium.PdfDocument(PDF)
    page = pdf[11]
    img = page.render(scale=SCALE).to_pil()
    arr = np.asarray(img.convert("RGB")).astype(int)

    r = arr[:, :, 0]; g = arr[:, :, 1]; b = arr[:, :, 2]
    red_mask = (r > 130) & (g < 110) & (b < 110)

    x0, top, x1, bottom = FRAME
    px0, ptop, px1, pbot = (int(x0 * SCALE), int(top * SCALE),
                            int(x1 * SCALE), int(bottom * SCALE))
    sub = red_mask[ptop:pbot, px0:px1]

    # row profile: which horizontal bands contain red pixels
    row_any = sub.any(axis=1)
    bands = []
    in_band = False
    for y, v in enumerate(row_any):
        if v and not in_band:
            start = y; in_band = True
        elif not v and in_band:
            bands.append((start, y)); in_band = False
    if in_band:
        bands.append((start, len(row_any)))
    print(f"red bands (pixel rows within frame): {bands}")
    print(f"(frame height {pbot-ptop}px = {bottom-top:.0f}pt)")

    out = {"bands": bands, "profiles": {}}
    for bi, (ys, ye) in enumerate(bands):
        if ye - ys < 8:
            continue
        band = sub[ys:ye, :]
        # column profile: topmost red pixel per column = bar height
        cols = []
        for c in range(band.shape[1]):
            col = np.flatnonzero(band[:, c])
            cols.append(int(col[0]) if len(col) else -1)
        # convert to height (band height - top offset)
        height = [max(0, (ye - ys) - c) if c >= 0 else 0 for c in cols]
        # thin to ~60 samples
        n = len(height)
        thinned = [height[j] for j in range(0, n, max(1, n // 60))]
        print(f"\nband {bi}: y_px[{ys}:{ye}] width={n}px, "
              f"thinned bar heights (60 samples): {thinned}")
        out["profiles"][f"band{bi}"] = thinned

    (ROOT / "artifacts/legacy_5g/logs" / "p80_fig5_bars.json").write_text(
        json.dumps(out, indent=1), encoding="utf-8")
    print("\nsaved artifacts/legacy_5g/logs/p80_fig5_bars.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
