"""P71: enumerate ALL sizable curve objects in Fig.9 frames (any color)."""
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


def main() -> int:
    pdf = pdfplumber.open(PDF)
    page = pdf.pages[12]
    out = {}
    for name, (x0, top, x1, bottom) in PANELS.items():
        print(f"\n=== {name}: sizable curves (w>15, h>3) ===")
        curves = []
        for o in page.objects.get("curve", []):
            if o["x0"] < x0 - 2 or o["x1"] > x1 + 2:
                continue
            if o["top"] < top - 2 or o["bottom"] > bottom + 2:
                continue
            w = o["x1"] - o["x0"]
            h = o["bottom"] - o["top"]
            n = len(o.get("pts") or [])
            if w > 15 and h > 3 and n >= 4:
                pts = [(round(p[0], 2), round(p[1], 2)) for p in (o.get("pts") or [])]
                curves.append({
                    "stroke": o.get("stroking_color"),
                    "fill": o.get("non_stroking_color"),
                    "bbox": [round(o["x0"], 1), round(o["top"], 1),
                             round(o["x1"], 1), round(o["bottom"], 1)],
                    "n": n, "pts": pts,
                })
        curves.sort(key=lambda c: (c["bbox"][0]))
        for c in curves:
            print(f"  stroke={c['stroke']} fill={c['fill']} bbox={c['bbox']} n={c['n']}")
            print(f"    pts={c['pts'][:24]}")
        out[name] = curves
    (ROOT / "artifacts/legacy_5g/logs" / "p71_fig9_strokes.json").write_text(
        json.dumps(out, indent=1, default=str), encoding="utf-8")
    print("\nsaved artifacts/legacy_5g/logs/p71_fig9_strokes.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
