"""P77: pixel-level full-column scan of Fig.9(a)/(b) at the 12 data x positions.

At each data x (5k..60k), scan the ENTIRE column for red and blue pixel
clusters, then convert each cluster's y-center to a value. This rebuilds ALL
curves (CQF/AoS x Beta/Poisson) without vector-object confusion.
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
PAGE = 12

PANELS = {
    "fig9a": (71.8, 234.0, 171.8, 308.5),
    "fig9b": (192.1, 234.0, 292.1, 308.5),
}
# value = a*y_pdf + b  (y_pdf = top-based PDF coords)
Y_FIT = {
    "fig9a": (-279.30292319410154, 90098.40473251406),
    "fig9b": (-267.022644043089, 84180.55965426868),
}
N_POINTS = 12
X_VALS = [5000 * (i + 1) for i in range(N_POINTS)]


def clusters_from_column(col_mask: np.ndarray) -> list:
    """Find vertical pixel clusters (runs) in a boolean column mask."""
    ys = np.flatnonzero(col_mask)
    if len(ys) == 0:
        return []
    clusters = []
    start = prev = ys[0]
    for y in ys[1:]:
        if y - prev > 4:  # gap => new cluster
            clusters.append((start, prev))
            start = y
        prev = y
    clusters.append((start, prev))
    return clusters


def main() -> int:
    pdf = pdfium.PdfDocument(PDF)
    page = pdf[PAGE]
    img = page.render(scale=SCALE).to_pil()
    arr = np.asarray(img.convert("RGB")).astype(int)
    H, W = arr.shape[:2]

    out = {}
    for name, (x0, top, x1, bottom) in PANELS.items():
        a, b = Y_FIT[name]
        data_xs = [x0 + 4.2 + i * ((x1 - x0 - 8.4) / (N_POINTS - 1))
                   for i in range(N_POINTS)]
        r = arr[:, :, 0]
        g = arr[:, :, 1]
        bl = arr[:, :, 2]
        red_mask = (r > 130) & (g < 110) & (bl < 110)
        blue_mask = (bl > 110) & (r < 110) & (g < 150)

        print(f"\n=== {name}: pixel columns (value = {a:.1f}*y + {b:.0f}) ===")
        table = {}
        for i, dx in enumerate(data_xs):
            px = int(round(dx * SCALE))
            # scan a 5px-wide band around the data x
            band = slice(max(0, px - 3), min(W, px + 4))
            colmask_red = red_mask[:, band].any(axis=1)
            colmask_blue = blue_mask[:, band].any(axis=1)
            # restrict to panel vertical range (PDF top..bottom -> pixels)
            y_lo = int(top * SCALE) - 4
            y_hi = int(bottom * SCALE) + 4
            sub_red = np.zeros_like(colmask_red)
            sub_red[y_lo:y_hi] = colmask_red[y_lo:y_hi]
            sub_blue = np.zeros_like(colmask_blue)
            sub_blue[y_lo:y_hi] = colmask_blue[y_lo:y_hi]

            vals_red = []
            for (ya, yb) in clusters_from_column(sub_red):
                y_pdf = ((ya + yb) / 2) / SCALE  # top-based pdf y
                vals_red.append(round(a * y_pdf + b))
            vals_blue = []
            for (ya, yb) in clusters_from_column(sub_blue):
                y_pdf = ((ya + yb) / 2) / SCALE
                vals_blue.append(round(a * y_pdf + b))
            print(f"  x={X_VALS[i]:6d}: red={[v for v in vals_red]}  blue={[v for v in vals_blue]}")
            table[X_VALS[i]] = {"red": vals_red, "blue": vals_blue}
        out[name] = table

    (ROOT / "artifacts/legacy_5g/logs" / "p77_fig9_pixel_columns.json").write_text(
        json.dumps(out, indent=1), encoding="utf-8")
    print("\nsaved artifacts/legacy_5g/logs/p77_fig9_pixel_columns.json")
    return 0


SCALE_PRE = SCALE

if __name__ == "__main__":
    raise SystemExit(main())
