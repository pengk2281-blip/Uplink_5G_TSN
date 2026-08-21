"""P81: (1) high-res crops of Fig.5 for browser reading;
(2) solid-vs-dashed classification of Fig.9 curves BETWEEN data markers.

Legend evidence (p76): color = scheduler (red=CQF, blue=AoS+CQF),
line style = distribution (solid=Beta, dashed=Poisson). The Beta/Poisson
assignment of the digitized curves (p77/p78) must be verified by checking
pixel continuity of each curve between adjacent data x positions:
solid line => continuous run; dashed line => many short runs with gaps.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pypdfium2 as pdfium

ROOT = Path(__file__).resolve().parents[1]
PDF = ROOT / "archive" / "paper_versions" / (
    "A_Joint_Flow_Scheduling_Scheme_for_the_Uplink_of_5G-TSN_in_"
    "Industrial_Internet_of_Things_Systems.pdf"
)

SCALE = 20.0

# Fig.5 lives on page idx 11, frame (95.8, 54.4, 274.4, 187.5) incl. labels
FIG5 = (88.0, 46.0, 282.0, 200.0)

# Fig.9 panels on page idx 12 (pdfplumber 0-based)
PANELS = {
    "fig9a": (71.8, 234.0, 171.8, 308.5),
    "fig9b": (192.1, 234.0, 292.1, 308.5),
}
N_POINTS = 12


def main() -> int:
    out_dir = ROOT / "logs"
    pdf = pdfium.PdfDocument(PDF)

    # --- part 1: Fig.5 crops ---
    page5 = pdf[11]
    img5 = page5.render(scale=SCALE).to_pil()
    x0, top, x1, bottom = FIG5
    box = (int(x0 * SCALE), int(top * SCALE), int(x1 * SCALE), int(bottom * SCALE))
    img5.crop(box).save(out_dir / "p81_fig5_full.png")
    # left/right halves (2 subplots side by side?)
    mid = (box[0] + box[2]) // 2
    img5.crop((box[0], box[1], mid, box[3])).save(out_dir / "p81_fig5_left.png")
    img5.crop((mid, box[1], box[2], box[3])).save(out_dir / "p81_fig5_right.png")
    print("Fig.5 crops saved: p81_fig5_full/left/right.png")

    # --- part 2: Fig.9 solid/dashed classification ---
    page = pdf[12]
    img = page.render(scale=SCALE).to_pil()
    arr = np.asarray(img.convert("RGB")).astype(int)
    H, W = arr.shape[:2]
    r = arr[:, :, 0]
    g = arr[:, :, 1]
    b = arr[:, :, 2]
    red_mask = (r > 130) & (g < 110) & (b < 110)
    blue_mask = (b > 110) & (r < 110) & (g < 150)

    result = {}
    for name, (px0, ptop, px1, pbot) in PANELS.items():
        data_xs = [px0 + 4.2 + i * ((px1 - px0 - 8.4) / (N_POINTS - 1))
                   for i in range(N_POINTS)]
        # For each adjacent pair of data points, scan the MIDPOINT column
        # and classify the red/blue clusters there by local continuity:
        # look at a horizontal window of +/-60px around the midpoint,
        # count runs of colored pixels in the row band of each cluster.
        info = []
        for i in range(1, N_POINTS):
            mx = (data_xs[i - 1] + data_xs[i]) / 2
            cx = int(round(mx * SCALE))
            y_lo = int(ptop * SCALE)
            y_hi = int(pbot * SCALE)
            for cname, mask in (("red", red_mask), ("blue", blue_mask)):
                col = np.zeros(H, dtype=bool)
                col[y_lo:y_hi] = mask[y_lo:y_hi, max(0, cx - 2):cx + 3].any(axis=1)
                ys = np.flatnonzero(col)
                if len(ys) == 0:
                    continue
                # cluster ys
                clusters = []
                start = prev = ys[0]
                for y in ys[1:]:
                    if y - prev > 4:
                        clusters.append((start, prev))
                        start = y
                    prev = y
                clusters.append((start, prev))
                for (ya, yb) in clusters:
                    yc = (ya + yb) // 2
                    # horizontal run analysis in row band yc-2..yc+2
                    band = mask[yc - 2:yc + 3, max(0, cx - 60):cx + 61]
                    rows = band.any(axis=0)
                    # count runs and gaps
                    runs = 0
                    in_run = False
                    run_lens = []
                    rl = 0
                    for v in rows:
                        if v and not in_run:
                            runs += 1
                            in_run = True
                            rl = 1
                        elif v:
                            rl += 1
                        elif in_run:
                            in_run = False
                            run_lens.append(rl)
                    if in_run:
                        run_lens.append(rl)
                    tot = int(rows.sum())
                    frac = tot / len(rows) if len(rows) else 0.0
                    style = "solid" if frac > 0.75 else ("dashed" if frac < 0.45 else "mixed")
                    info.append({
                        "x_idx": i, "color": cname,
                        "y_px": yc, "coverage": round(frac, 3),
                        "runs": runs, "style": style,
                    })
        result[name] = info
        print(f"\n=== {name}: midpoint line-style scan ===")
        for e in info:
            print(f"  x[{e['x_idx']-1}->{e['x_idx']}] {e['color']:5s} "
                  f"y={e['y_px']:4d} cov={e['coverage']:.2f} runs={e['runs']:2d} -> {e['style']}")

    (out_dir / "p81_fig9_linestyle.json").write_text(
        json.dumps(result, indent=1), encoding="utf-8")
    print("\nsaved logs/p81_fig9_linestyle.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
