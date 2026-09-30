"""P70 ticks: 提取 Fig.10 各面板坐标轴刻度线位置 (标定用)."""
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
    "a": (333.7, 54.0, 431.7, 127.0),
    "b": (454.8, 54.2, 552.7, 127.2),
    "c": (335.3, 171.6, 433.2, 244.6),
    "d": (456.2, 171.6, 554.1, 244.6),
}


def main() -> int:
    pdf = pdfplumber.open(PDF)
    page = pdf.pages[12]
    result = {}

    for name, (x0, top, x1, bottom) in PANELS.items():
        xticks = []  # 底轴下方短竖线
        yticks = []  # 左轴左侧短横线
        for o in page.lines:
            cx = (o["x0"] + o["x1"]) / 2
            cy = (o["top"] + o["bottom"]) / 2
            w = o["x1"] - o["x0"]
            h = o["bottom"] - o["top"]
            # 底轴刻度: 竖短线, 紧贴 bottom
            if abs(w) < 0.01 and 0.3 < h < 3 and bottom - 3 < o["top"] < bottom + 3:
                xticks.append(round(cx, 2))
            # 左轴刻度: 横短线, 紧贴 x0
            if abs(h) < 0.01 and 0.3 < w < 3 and x0 - 3 < o["x0"] < x0 + 3:
                yticks.append(round(cy, 2))
        xticks = sorted(set(xticks))
        yticks = sorted(set(yticks))
        result[name] = {"xticks": xticks, "yticks": yticks,
                        "frame": [x0, top, x1, bottom]}
        print(f"panel {name}: xticks({len(xticks)})={xticks}")
        print(f"          yticks({len(yticks)})={yticks}")

    with open(ROOT / "artifacts/legacy_5g/logs" / "p70_fig10_ticks.json", "w") as f:
        json.dump(result, f, indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
