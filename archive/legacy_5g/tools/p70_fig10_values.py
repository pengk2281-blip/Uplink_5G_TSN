"""P70 values: 将像素提取的 Fig.10 曲线位置转换为数值, 输出论文原图数字化数据."""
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

ROOT = Path(__file__).resolve().parents[3]

# 标定 (来自 OCR + 矢量刻度):
# y = y0_px 时 value = y0_val; 线性映射到 y1_px -> y1_val
CALIB = {
    "a": {"y0": (58.32, 740.0), "y1": (123.67, 620.0), "x": [10000, 20000, 30000, 40000, 50000, 60000]},
    "b": {"y0": (54.22, 660.0), "y1": (126.64, 540.0), "x": [10000, 20000, 30000, 40000, 50000, 60000]},
    "c": {"y0": (174.68, 100.0), "y1": (236.42, 97.5), "x": [10000, 20000, 30000, 40000, 50000, 60000]},
    "d": {"y0": (174.91, 100.0), "y1": (236.25, 50.0), "x": [10000, 20000, 30000, 40000, 50000, 60000]},
}


def y2v(panel: str, y: float) -> float:
    (y0, v0), (y1, v1) = CALIB[panel]["y0"], CALIB[panel]["y1"]
    return v0 + (y - y0) / (y1 - y0) * (v1 - v0)


def main() -> int:
    src = json.load(open(ROOT / "artifacts/legacy_5g/logs" / "p70_fig10_pixel_extract.json", encoding="utf-8"))
    out = {}
    for panel in ("a", "b", "c", "d"):
        xs = CALIB[panel]["x"]
        row = {"x": xs}
        for color in ("red", "blue"):
            series = src[panel]["curves"][color]
            vals = []
            for i, clusters in enumerate(series):
                if not clusters:
                    vals.append(None)
                    continue
                vals.append([round(y2v(panel, y), 1) for y in clusters])
            row[color] = vals
        out[panel] = row
        print(f"=== panel {panel} (x={xs}) ===")
        for color in ("red", "blue"):
            print(f"  {color}:")
            for i, v in enumerate(row[color]):
                print(f"    {xs[i]:>6}: {v}")
    with open(ROOT / "artifacts/legacy_5g/logs" / "p70_fig10_values.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
