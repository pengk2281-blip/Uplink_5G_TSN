"""P70 curves: 提取 Fig.10 面板内的大跨度折线 (数据曲线) 完整点列."""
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
    "a": (333.7, 54.0, 431.7, 127.0),
    "b": (454.8, 54.2, 552.7, 127.2),
    "c": (335.3, 171.6, 433.2, 244.6),
    "d": (456.2, 171.6, 554.1, 244.6),
}


def obj_color(o):
    c = o.get("stroking_color")
    if c is None:
        return None
    if isinstance(c, (list, tuple)):
        return tuple(round(float(x), 3) for x in c)
    return (round(float(c), 3),)


def main() -> int:
    pdf = pdfplumber.open(PDF)
    page = pdf.pages[12]
    out = {}

    for name, (x0, top, x1, bottom) in PANELS.items():
        bx0, btop, bx1, bbot = x0 - 1, top - 1, x1 + 1, bottom + 1
        curves = []
        for o in page.curves:
            if not (bx0 <= o["x0"] and o["x1"] <= bx1
                    and btop <= o["top"] and o["bottom"] <= bbot):
                continue
            w = o["x1"] - o["x0"]
            n = len(o.get("pts") or [])
            if w > 40 and n >= 6:
                curves.append({
                    "color": obj_color(o),
                    "bbox": [round(o["x0"], 2), round(o["top"], 2),
                             round(o["x1"], 2), round(o["bottom"], 2)],
                    "npts": n,
                    "pts": [[round(p[0], 3), round(p[1], 3)]
                            for p in (o.get("pts") or [])],
                })
        curves.sort(key=lambda c: -c["npts"])
        out[name] = curves
        print(f"=== panel {name}: {len(curves)} large curves ===")
        for c in curves[:10]:
            xs = [p[0] for p in c["pts"]]
            ys = [p[1] for p in c["pts"]]
            print(f"  color={c['color']} n={c['npts']} "
                  f"x:[{min(xs):.1f},{max(xs):.1f}] "
                  f"y:[{min(ys):.1f},{max(ys):.1f}] "
                  f"first={c['pts'][0]} last={c['pts'][-1]}")

    with open(ROOT / "artifacts/legacy_5g/logs" / "p70_fig10_curves.json", "w") as f:
        json.dump(out, f)
    print("saved artifacts/legacy_5g/logs/p70_fig10_curves.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
