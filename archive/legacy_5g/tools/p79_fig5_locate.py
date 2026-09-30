"""P79: locate Fig.5 precisely on page idx 11 and extract its data curves."""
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
    return f"other{rgb}"


def main() -> int:
    pdf = pdfplumber.open(PDF)
    page = pdf.pages[11]
    words = page.extract_words()
    print("=== all 'Fig.' captions on page idx 11 ===")
    caps = []
    for i, w in enumerate(words):
        if w["text"] == "Fig." or w["text"].startswith("Fig"):
            ctx = " ".join(x["text"] for x in words[i:i + 8])
            print(f"  y={w['top']:.1f} x={w['x0']:.1f}: {ctx}")
            caps.append((w["top"], ctx))

    # Fig.5 caption is BELOW the figure: figure frame is above the caption.
    # Find the largest dark rect/line frame between y_caption-160 and y_caption
    out = {}
    for cap_top, ctx in caps:
        if "Arrival" not in ctx:
            continue
        print(f"\nFig.5 caption at y={cap_top:.1f}")
        frames = []
        for o in page.objects.get("rect", []):
            if o["top"] > cap_top - 170 and o["bottom"] < cap_top + 10:
                frames.append(o)
        for o in page.objects.get("line", []):
            if o["top"] > cap_top - 170 and o["bottom"] < cap_top + 10:
                frames.append(o)
        big = [o for o in frames if (o["x1"] - o["x0"]) > 40
               and (o["bottom"] - o["top"]) > 20]
        for o in big:
            print(f"  frame: bbox=({o['x0']:.1f},{o['top']:.1f},{o['x1']:.1f},{o['bottom']:.1f}) "
                  f"stroke={color_key(o.get('stroking_color'))}")
        if not big:
            continue
        # union bbox of the frames
        x0 = min(o["x0"] for o in big); top = min(o["top"] for o in big)
        x1 = max(o["x1"] for o in big); bottom = max(o["bottom"] for o in big)
        print(f"  union: ({x0:.1f},{top:.1f},{x1:.1f},{bottom:.1f})")

        curves = []
        for o in page.objects.get("curve", []):
            if o["x0"] < x0 - 2 or o["x1"] > x1 + 2:
                continue
            if o["top"] < top - 2 or o["bottom"] > bottom + 2:
                continue
            wdt = o["x1"] - o["x0"]
            if wdt < 30:
                continue
            pts = [(round(p[0], 2), round(p[1], 2)) for p in (o.get("pts") or [])]
            curves.append({
                "fill": color_key(o.get("non_stroking_color")),
                "stroke": color_key(o.get("stroking_color")),
                "bbox": [round(o["x0"], 1), round(o["top"], 1),
                         round(o["x1"], 1), round(o["bottom"], 1)],
                "npts": len(pts),
                "pts": pts[:60],
            })
        curves.sort(key=lambda c: -c["npts"])
        print(f"  wide curves: {len(curves)}")
        for c in curves[:8]:
            print(f"    fill={c['fill']} stroke={c['stroke']} bbox={c['bbox']} n={c['npts']}")
            # print a thinned y-profile: sample pts every len/12
            thinned = [c["pts"][j] for j in range(0, len(c["pts"]),
                                                  max(1, len(c["pts"]) // 14))]
            print(f"      thinned: {thinned}")
        out["fig5_curves"] = curves[:8]

    (ROOT / "artifacts/legacy_5g/logs" / "p79_fig5_locate.json").write_text(
        json.dumps(out, indent=1, default=str), encoding="utf-8")
    print("\nsaved artifacts/legacy_5g/logs/p79_fig5_locate.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
