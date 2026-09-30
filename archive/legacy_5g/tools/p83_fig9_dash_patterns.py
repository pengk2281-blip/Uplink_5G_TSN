"""P83: extract dash patterns of Fig.9 curve objects directly from PDF vectors.

PDF stroke graphics state carries the dash array used at plot time -- this is
ground truth for solid vs dashed, with zero pixel ambiguity. For each
curve/line object inside the Fig.9(a)/(b) frames, report stroke color, dash
array, line width, and bbox, then map the big data curves to values via the
Y_FIT calibration used in p72/p77.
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

ROOT = Path(__file__).resolve().parents[3]
PDF = ROOT / "archive" / "paper_versions" / (
    "A_Joint_Flow_Scheduling_Scheme_for_the_Uplink_of_5G-TSN_in_"
    "Industrial_Internet_of_Things_Systems.pdf"
)

PANELS = {
    "fig9a": (71.8, 234.0, 171.8, 308.5),
    "fig9b": (192.1, 234.0, 292.1, 308.5),
}
Y_FIT = {
    "fig9a": (-279.30292319410154, 90098.40473251406),
    "fig9b": (-267.022644043089, 84180.55965426868),
}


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
    page = pdf.pages[12]
    out = {}
    for name, (x0, top, x1, bottom) in PANELS.items():
        a, b = Y_FIT[name]
        rows = []
        for kind in ("curve", "line"):
            for o in page.objects.get(kind, []):
                if o["x0"] < x0 - 2 or o["x1"] > x1 + 2:
                    continue
                if o["top"] < top - 2 or o["bottom"] > bottom + 2:
                    continue
                w = o["x1"] - o["x0"]
                if w < 8:  # data-curve segments (incl. dashed short segments)
                    continue
                stroke = color_key(o.get("stroking_color"))
                dash = o.get("dash")
                if dash is None or dash == []:
                    dash_desc = "solid"
                elif isinstance(dash, (list, tuple)):
                    dash_desc = f"dashed{tuple(dash)}"
                else:
                    dash_desc = f"dash={dash}"
                # value range spanned (top-based y)
                v_top = a * o["bottom"] + b     # bottom of bbox = smaller value? y grows downward
                v_bot = a * o["top"] + b
                rows.append({
                    "kind": kind,
                    "stroke": stroke,
                    "fill": color_key(o.get("non_stroking_color")),
                    "dash": dash_desc,
                    "width_pt": round(w, 1),
                    "bbox_top": round(o["top"], 1),
                    "bbox_bottom": round(o["bottom"], 1),
                    "val_at_top": round(v_bot),
                    "val_at_bottom": round(v_top),
                    "n_pts": len(o.get("pts") or []),
                    "linewidth": o.get("linewidth"),
                })
        rows.sort(key=lambda r: (-r["width_pt"]))
        print(f"\n=== {name}: {len(rows)} long objects (w>=30pt) ===")
        print(f"{'kind':5s} {'stroke':6s} {'dash':16s} {'w_pt':>6s} "
              f"{'val_top':>8s} {'val_bot':>8s} {'pts':>4s} {'lw':>4s}")
        for r in rows:
            print(f"{r['kind']:5s} {r['stroke']:6s} {r['dash']:16s} "
                  f"{r['width_pt']:6.1f} {r['val_at_top']:8d} {r['val_at_bottom']:8d} "
                  f"{r['n_pts']:4d} {str(r['linewidth']):>4s}")
        out[name] = rows

    (ROOT / "artifacts/legacy_5g/logs" / "p83_fig9_dash.json").write_text(
        json.dumps(out, indent=1), encoding="utf-8")
    print("\nsaved artifacts/legacy_5g/logs/p83_fig9_dash.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
