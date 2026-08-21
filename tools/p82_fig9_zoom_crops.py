"""P82: ultra-high-res crops of Fig.9(a) saturation region + legend for
visual solid/dashed adjudication. Also crops Fig.9(b) legend."""
from __future__ import annotations

from pathlib import Path

import pypdfium2 as pdfium

ROOT = Path(__file__).resolve().parents[1]
PDF = ROOT / "archive" / "paper_versions" / (
    "A_Joint_Flow_Scheduling_Scheme_for_the_Uplink_of_5G-TSN_in_"
    "Industrial_Internet_of_Things_Systems.pdf"
)

SCALE = 32.0
OUT = ROOT / "logs"

# fig9a panel frame (pdf pts, top-based)
FIG9A = (71.8, 234.0, 171.8, 308.5)
FIG9B = (192.1, 234.0, 292.1, 308.5)


def main() -> int:
    pdf = pdfium.PdfDocument(PDF)
    page = pdf[12]
    img = page.render(scale=SCALE).to_pil()
    S = SCALE

    # fig9a: right 40% of panel (saturation region, x from ~38k to 60k)
    x0, top, x1, bottom = FIG9A
    rx0 = x0 + (x1 - x0) * 0.55
    box = (int(rx0 * S), int(top * S), int(x1 * S), int(bottom * S))
    img.crop(box).save(OUT / "p82_fig9a_right_zoom.png")

    # fig9a: legend area (top-left inside panel)
    lx0 = x0 + 2
    box = (int(lx0 * S), int(top * S), int((x0 + 55) * S), int((top + 40) * S))
    img.crop(box).save(OUT / "p82_fig9a_legend_zoom.png")

    # fig9b legend (inside panel, location from p74b: 192,233 - 258,275)
    x0, top, x1, bottom = FIG9B
    box = (int((x0 + 1) * S), int((top - 1) * S), int((x0 + 70) * S), int((top + 45) * S))
    img.crop(box).save(OUT / "p82_fig9b_legend_zoom.png")

    # fig9a full panel at this scale for context
    x0, top, x1, bottom = FIG9A
    box = (int(x0 * S), int(top * S), int(x1 * S), int(bottom * S))
    img.crop(box).save(OUT / "p82_fig9a_full_zoom.png")

    print("saved: p82_fig9a_right_zoom.png, p82_fig9a_legend_zoom.png, "
          "p82_fig9b_legend_zoom.png, p82_fig9a_full_zoom.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
