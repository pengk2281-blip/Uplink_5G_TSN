"""P75: extract Fig.5 arrival-distribution shapes + Fig.9 legend OCR.

Evidence needed to settle the Beta/Poisson arrival semantics:
1. Fig.5 (page 12, pdf index 11) shows the arrival flow curves for the Beta
   and Poisson distributions -- their time-axis shape and amplitude.
2. Fig.9 legend text (page 13, pdf index 12) identifies which curve color
   belongs to which (CQF/AoS x Beta/Poisson).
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

import pdfplumber
import pypdfium2 as pdfium

ROOT = Path(__file__).resolve().parents[3]
PDF = ROOT / "archive" / "paper_versions" / (
    "A_Joint_Flow_Scheduling_Scheme_for_the_Uplink_of_5G-TSN_in_"
    "Industrial_Internet_of_Things_Systems.pdf"
)


def color_key(c) -> str:
    if c is None:
        return "none"
    if isinstance(c, (int, float)):
        c = [c]
    rgb = tuple(round(float(x), 2) for x in c)
    r, g, b = (list(rgb) + [0, 0, 0])[:3]
    if r > 0.6 and g < 0.4 and b < 0.4:
        return "red"
    if b > 0.5 and r < 0.4:
        return "blue"
    if r < 0.4 and g < 0.4 and b < 0.4:
        return "dark"
    if r > 0.6 and g > 0.6 and b < 0.4:
        return "orange"
    if g > 0.5 and r < 0.4 and b < 0.4:
        return "green"
    return f"other{rgb}"


def find_fig5_frame(page):
    """Locate Fig.5 plot frames: dark rect/line objects forming axis boxes."""
    frames = []
    for o in page.objects.get("rect", []) + page.objects.get("line", []):
        col = color_key(o.get("stroking_color"))
        if col != "dark":
            continue
        w = o["x1"] - o["x0"]
        h = o["bottom"] - o["top"]
        if w > 60 and h > 30:
            frames.append({
                "bbox": [round(o["x0"], 1), round(o["top"], 1),
                         round(o["x1"], 1), round(o["bottom"], 1)],
                "w": round(w, 1), "h": round(h, 1),
                "type": o["object_type"],
            })
    return frames


def main() -> int:
    out = {}

    # ---- Part 1: Fig.5 shapes on page index 11 ----
    pdf = pdfplumber.open(PDF)
    page = pdf.pages[11]
    words = page.extract_words()
    fig5_caption = [w for w in words if w["text"].startswith("Fig.")]
    print("=== page 12 (idx 11) 'Fig.' captions ===")
    for w in fig5_caption:
        print(f"  '{w['text']}' at x0={w['x0']:.1f} top={w['top']:.1f}")

    frames = find_fig5_frame(page)
    print(f"\n=== candidate axis frames on page idx 11 ({len(frames)}) ===")
    for f in frames:
        print(f"  {f}")

    out["page11_frames"] = frames

    # Extract curves inside the two largest frames (Fig.5 has 2 subplots?)
    for fi, f in enumerate(sorted(frames, key=lambda f: -f["w"] * f["h"])[:3]):
        x0, top, x1, bottom = f["bbox"]
        curves = []
        for o in page.objects.get("curve", []) + page.objects.get("line", []):
            if o["x0"] < x0 - 2 or o["x1"] > x1 + 2:
                continue
            if o["top"] < top - 2 or o["bottom"] > bottom + 2:
                continue
            w = o["x1"] - o["x0"]
            if w < 20:
                continue
            pts = [(round(p[0], 2), round(p[1], 2)) for p in (o.get("pts") or [])]
            curves.append({
                "type": o["object_type"],
                "fill": color_key(o.get("non_stroking_color")),
                "stroke": color_key(o.get("stroking_color")),
                "bbox": [round(o["x0"], 1), round(o["top"], 1),
                         round(o["x1"], 1), round(o["bottom"], 1)],
                "npts": len(pts),
                "pts": pts[:40],
            })
        curves.sort(key=lambda c: (-c["npts"]))
        print(f"\n=== frame {fi} bbox={f['bbox']}: {len(curves)} wide curves ===")
        for c in curves[:12]:
            print(f"  {c['type']} fill={c['fill']} stroke={c['stroke']} "
                  f"bbox={c['bbox']} n={c['npts']}")
            print(f"    pts[:14]={c['pts'][:14]}")
        out[f"frame{fi}_curves"] = curves[:12]

    # ---- Part 2: Fig.9 legend OCR at high resolution ----
    pdfium_pdf = pdfium.PdfDocument(PDF)
    p13 = pdfium_pdf[12]
    SCALE = 20.0
    img = p13.render(scale=SCALE).to_pil()
    legend_regions = {
        # from p74b: fig9a legend and fig9b legend boxes (PDF pts)
        "fig9a_legend": (108, 272, 172, 310),
        "fig9b_legend": (190, 232, 262, 276),
        "fig10a_legend": None,  # filled later if needed
    }
    import pytesseract
    pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
    for name, box in legend_regions.items():
        if box is None:
            continue
        crop = img.crop((int(box[0] * SCALE), int(box[1] * SCALE),
                         int(box[2] * SCALE), int(box[3] * SCALE)))
        # upscale x2 more and grayscale for OCR robustness
        crop = crop.resize((crop.width * 2, crop.height * 2))
        text = pytesseract.image_to_string(crop)
        print(f"\n=== {name} OCR ===")
        print(text.strip())
        out[f"{name}_ocr"] = text.strip()
        crop.save(ROOT / "artifacts/legacy_5g/logs" / f"p75_{name}.png")

    # ---- Part 3: legend vector line samples (color + dash pattern) ----
    p13pl = pdf.pages[12]
    for name, box in legend_regions.items():
        if box is None:
            continue
        lx0, ltop, lx1, lbot = box
        samples = []
        for o in p13pl.objects.get("curve", []) + p13pl.objects.get("line", []):
            if o["x0"] < lx0 - 1 or o["x1"] > lx1 + 1:
                continue
            if o["top"] < ltop - 1 or o["bottom"] > lbot + 1:
                continue
            pts = [(round(p[0], 2), round(p[1], 2)) for p in (o.get("pts") or [])]
            if len(pts) < 2:
                continue
            samples.append({
                "type": o["object_type"],
                "fill": color_key(o.get("non_stroking_color")),
                "stroke": color_key(o.get("stroking_color")),
                "dash": o.get("dash"),
                "w": round(o["x1"] - o["x0"], 1),
                "h": round(o["bottom"] - o["top"], 1),
                "npts": len(pts),
                "pts": pts[:8],
            })
        samples.sort(key=lambda s: (s["pts"][0][1] if s["pts"] else 0))
        print(f"\n=== {name} vector samples ({len(samples)}) ===")
        for s in samples:
            print(f"  {s}")
        out[f"{name}_samples"] = samples

    (ROOT / "artifacts/legacy_5g/logs" / "p75_fig5_legend.json").write_text(
        json.dumps(out, indent=1, default=str), encoding="utf-8")
    print("\nsaved artifacts/legacy_5g/logs/p75_fig5_legend.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
