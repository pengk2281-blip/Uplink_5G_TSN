"""P84: dump ALL Fig.9 vector objects (any width) with fill+stroke colors.

Data curves are drawn as FILLED paths (red/blue fill). Dashed curves appear
as MANY SHORT filled segments; solid curves as ONE LONG object. Group objects
by fill color and analyze segment structure to classify each of the 4 curves
per panel as solid vs dashed.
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
    if r > 0.6 and g > 0.4 and b < 0.4:
        return "orange"
    return f"other{rgb}"


def main() -> int:
    pdf = pdfplumber.open(PDF)
    page = pdf.pages[12]
    out = {}
    for name, (x0, top, x1, bottom) in PANELS.items():
        a, b = Y_FIT[name]
        groups = defaultdict(list)
        for kind in ("curve", "line"):
            for o in page.objects.get(kind, []):
                if o["x0"] < x0 - 2 or o["x1"] > x1 + 2:
                    continue
                if o["top"] < top - 2 or o["bottom"] > bottom + 2:
                    continue
                fill = color_key(o.get("non_stroking_color"))
                stroke = color_key(o.get("stroking_color"))
                key = f"{kind}/{fill}-fill/{stroke}-stroke"
                w = round(o["x1"] - o["x0"], 1)
                v_top = round(a * o["top"] + b)
                v_bot = round(a * o["bottom"] + b)
                groups[key].append({
                    "w": w, "x0": round(o["x0"], 1),
                    "v_top": v_top, "v_bot": v_bot,
                    "n_pts": len(o.get("pts") or []),
                    "dash": str(o.get("dash")),
                })
        print(f"\n{'='*90}\n=== {name} ===")
        for key in sorted(groups, key=lambda k: -len(groups[k])):
            objs = groups[key]
            objs.sort(key=lambda o: -o["w"])
            total_w = sum(o["w"] for o in objs)
            print(f"\n  [{key}]  n={len(objs)}  total_width={total_w:.0f}pt")
            for o in objs[:14]:
                print(f"    w={o['w']:6.1f} x0={o['x0']:6.1f} "
                      f"v=[{o['v_bot']:6d}..{o['v_top']:6d}] pts={o['n_pts']:3d} "
                      f"dash={o['dash']}")
            if len(objs) > 14:
                print(f"    ... +{len(objs)-14} more")
        out[name] = {k: v for k, v in groups.items()}

    (ROOT / "artifacts/legacy_5g/logs" / "p84_fig9_objects.json").write_text(
        json.dumps(out, indent=1), encoding="utf-8")
    print("\nsaved artifacts/legacy_5g/logs/p84_fig9_objects.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
