"""P70 glyphs: 提取面板左侧/下方刻度标签字形簇 (矢量), 确定标签中心与刻度对齐."""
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


def cluster(items, gap):
    items = sorted(items)
    groups = []
    cur = [items[0]]
    for v in items[1:]:
        if v - cur[-1] <= gap:
            cur.append(v)
        else:
            groups.append(cur)
            cur = [v]
    groups.append(cur)
    return groups


def main() -> int:
    pdf = pdfplumber.open(PDF)
    page = pdf.pages[12]
    out = {}
    for name, (x0, top, x1, bottom) in PANELS.items():
        # 纵轴标签字形: 黑色 curve, 位于面板左侧带
        ys = []
        for o in page.curves:
            if not (x0 - 32 <= o["x0"] and o["x1"] <= x0 - 1
                    and top - 4 <= o["top"] and o["bottom"] <= bottom + 4):
                continue
            ys.append((o["top"] + o["bottom"]) / 2)
        groups = cluster(ys, 3.0) if ys else []
        ylabels = [round(sum(g) / len(g), 2) for g in groups]
        # 横轴标签字形: 面板下方带
        xs = []
        for o in page.curves:
            if not (x0 - 2 <= o["x0"] and o["x1"] <= x1 + 2
                    and bottom + 1 <= o["top"] and o["bottom"] <= bottom + 14):
                continue
            xs.append((o["x0"] + o["x1"]) / 2)
        xgroups = cluster(xs, 6.0) if xs else []
        xlabels = [round(sum(g) / len(g), 2) for g in xgroups]
        out[name] = {"ylabels": ylabels, "xlabels": xlabels}
        print(f"panel {name}: {len(ylabels)} y-labels at {ylabels}")
        print(f"          {len(xlabels)} x-labels at {xlabels}")

    with open(ROOT / "artifacts/legacy_5g/logs" / "p70_fig10_labels.json", "w") as f:
        json.dump(out, f, indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
