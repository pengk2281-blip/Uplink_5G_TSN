"""P70 labels text: 提取 Fig.10 各面板坐标轴刻度标签的文本字符及位置."""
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


def group_chars(chars, axis):
    """按中心位置聚类字符为标签."""
    if axis == "x":
        key = lambda c: (c["x0"] + c["x1"]) / 2
        rows = {}
        for c in chars:
            cy = round((c["top"] + c["bottom"]) / 2, 0)
            rows.setdefault(cy, []).append(c)
        labels = []
        for cy, cs in sorted(rows.items()):
            cs.sort(key=key)
            labels.append((round(sum(key(c) for c in cs) / len(cs), 2),
                           "".join(c["text"] for c in cs)))
        return sorted(labels)
    key = lambda c: (c["top"] + c["bottom"]) / 2
    cols = {}
    for c in chars:
        cx = round((c["x0"] + c["x1"]) / 2, 0)
        cols.setdefault(cx, []).append(c)
    labels = []
    for cx, cs in sorted(cols.items()):
        cs.sort(key=key)
        labels.append((round(sum(key(c) for c in cs) / len(cs), 2),
                       "".join(c["text"] for c in cs)))
    return sorted(labels, key=lambda t: t[0])


def main() -> int:
    pdf = pdfplumber.open(PDF)
    page = pdf.pages[12]
    out = {}
    for name, (x0, top, x1, bottom) in PANELS.items():
        # Y 轴刻度标签: 左侧带 (x0-30, x0-1), 垂直范围 frame±4
        ychars = [c for c in page.chars
                  if x0 - 30 <= c["x0"] and c["x1"] <= x0 - 1
                  and top - 4 <= c["top"] and c["bottom"] <= bottom + 4]
        # X 轴刻度标签: 下方带 (bottom+1, bottom+13), 水平范围 frame±2
        xchars = [c for c in page.chars
                  if x0 - 2 <= c["x0"] and c["x1"] <= x1 + 2
                  and bottom + 1 <= c["top"] and c["bottom"] <= bottom + 13]
        ylabels = group_chars(ychars, "y")
        xlabels = group_chars(xchars, "x")
        out[name] = {"ylabels": ylabels, "xlabels": xlabels}
        print(f"=== panel {name} ===")
        print(f"  y-labels({len(ylabels)}): {ylabels}")
        print(f"  x-labels({len(xlabels)}): {xlabels}")
    with open(ROOT / "artifacts/legacy_5g/logs" / "p70_fig10_labels_text.json", "w") as f:
        json.dump(out, f, indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
