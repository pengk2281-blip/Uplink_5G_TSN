"""P71: pixel-level marker extraction for Fig.9(a)(b).

For each of the 12 data x positions (5k..60k), scan a vertical strip of the
high-res render, find marker pixels (red / blue / black), cluster into
markers, report each marker's y center by color.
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
from collections import defaultdict
from pathlib import Path

import numpy as np
import pypdfium2 as pdfium

ROOT = Path(__file__).resolve().parents[3]
PDF = ROOT / "archive" / "paper_versions" / (
    "A_Joint_Flow_Scheduling_Scheme_for_the_Uplink_of_5G-TSN_in_"
    "Industrial_Internet_of_Things_Systems.pdf"
)

PANELS = {
    "fig9a": (71.8, 234.0, 171.8, 308.5),
    "fig9b": (192.1, 234.0, 292.1, 308.5),
}
SCALE = 12.0
N_POINTS = 12  # 5k..60k
X_MIN, X_MAX = 5000, 60000


def color_class(r, g, b):
    if r > 170 and g < 130 and b < 130:
        return "red"
    if b > 140 and r < 130 and g < 160:
        return "blue"
    if r < 110 and g < 110 and b < 110:
        return "black"
    return None


def main() -> int:
    pdf = pdfium.PdfDocument(PDF)
    page = pdf[12]
    img = np.asarray(page.render(scale=SCALE).to_pil().convert("RGB"))
    out = {}
    for name, (x0, top, x1, bottom) in PANELS.items():
        print(f"\n=== {name} ===")
        # data x positions in PDF coords (linear 5k..60k inside frame)
        data_xs = [
            x0 + 4.2 + i * ((x1 - x0 - 8.4) / (N_POINTS - 1))
            for i in range(N_POINTS)
        ]
        results = []
        for i, dx in enumerate(data_xs):
            inj = X_MIN + i * (X_MAX - X_MIN) // (N_POINTS - 1)
            px = int(dx * SCALE)
            # scan strip +/- 3pt
            x_lo, x_hi = int((dx - 3) * SCALE), int((dx + 3) * SCALE)
            strip = img[int(top * SCALE):int(bottom * SCALE), x_lo:x_hi]
            h, w, _ = strip.shape
            found = defaultdict(list)
            for yy in range(h):
                for xx in range(w):
                    r, g, b = strip[yy, xx]
                    c = color_class(r, g, b)
                    if c:
                        found[c].append((yy, xx))
            # cluster each color's pixels by y gaps > 6px
            markers = {}
            for c, pts in found.items():
                pts.sort()
                groups = []
                cur = [pts[0]]
                for p in pts[1:]:
                    if p[0] - cur[-1][0] > 6:
                        groups.append(cur)
                        cur = [p]
                    else:
                        cur.append(p)
                groups.append(cur)
                # only keep groups with >=8 px (marker-sized, not line)
                kept = []
                for gpts in groups:
                    ys = [p[0] for p in gpts]
                    xs = [p[1] for p in gpts]
                    if len(gpts) >= 8 and (max(ys) - min(ys)) <= 30:
                        cy_pdf = top + (sum(ys) / len(ys)) / SCALE
                        kept.append(round(cy_pdf, 2))
                kept.sort()
                markers[c] = kept
            results.append({"injected": inj, "x_pdf": round(dx, 1), "markers": markers})
            mstr = {c: v for c, v in markers.items()}
            print(f"  inj={inj:5d}: {mstr}")
        out[name] = results

    (ROOT / "artifacts/legacy_5g/logs" / "p71_fig9_markers.json").write_text(
        json.dumps(out, indent=1), encoding="utf-8")
    print("\nsaved artifacts/legacy_5g/logs/p71_fig9_markers.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
