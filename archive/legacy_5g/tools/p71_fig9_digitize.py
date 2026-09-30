"""P71 (2026-08-19): 从论文 PDF 矢量路径精确数字化 Fig.9 原图数据.

Fig.9 (a/b 成功传输流数 vs 注入流数) 为矢量图, 应位于 PDF 页 12 (0-indexed).
阶段 1 (locate): 定位 caption、2 个子图轴框架、刻度线
阶段 2 (curves): 按颜色提取曲线点
用法: python archive/legacy_5g/tools/p71_fig9_digitize.py [locate|curves]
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
import sys
from collections import defaultdict
from pathlib import Path

import pdfplumber

ROOT = Path(__file__).resolve().parents[3]
PDF = ROOT / "archive" / "paper_versions" / (
    "A_Joint_Flow_Scheduling_Scheme_for_the_Uplink_of_5G-TSN_in_"
    "Industrial_Internet_of_Things_Systems.pdf"
)
PAGE = 12


def locate() -> int:
    pdf = pdfplumber.open(PDF)
    page = pdf.pages[PAGE]
    words = page.extract_words()
    print("--- Fig captions on page 12 ---")
    for i, w in enumerate(words):
        if w["text"].startswith("Fig"):
            ctx = " ".join(x["text"] for x in words[i:i + 10])
            print(round(w["x0"], 1), round(w["top"], 1), ctx[:90])

    print("--- axes-like rects ---")
    for r in page.rects:
        w = r["x1"] - r["x0"]
        h = r["bottom"] - r["top"]
        if 60 < w < 320 and 40 < h < 250:
            print(f"  x0={r['x0']:.1f} top={r['top']:.1f} x1={r['x1']:.1f} "
                  f"bottom={r['bottom']:.1f} w={w:.1f} h={h:.1f}")

    print("--- lines (potential axes) ---")
    for ln in page.lines:
        w = abs(ln["x1"] - ln["x0"])
        h = abs(ln["bottom"] - ln["top"])
        if w > 100 or h > 50:
            print(f"  ({ln['x0']:.1f},{ln['top']:.1f})-({ln['x1']:.1f},{ln['bottom']:.1f}) w={w:.1f} h={h:.1f}")
    return 0


def curves() -> int:
    """Extract tick marks and curve points from the two Fig.9 panels."""
    pdf = pdfplumber.open(PDF)
    page = pdf.pages[PAGE]
    words = page.extract_words()
    # Identify panel frames first
    frames = [
        r for r in page.rects
        if 60 < (r["x1"] - r["x0"]) < 320 and 40 < (r["bottom"] - r["top"]) < 250
    ]
    frames.sort(key=lambda r: (r["top"], r["x0"]))
    print(f"found {len(frames)} frames")
    for idx, fr in enumerate(frames):
        print(f"frame{idx}: x0={fr['x0']:.1f} top={fr['top']:.1f} "
              f"x1={fr['x1']:.1f} bottom={fr['bottom']:.1f}")

    out = {"frames": [], "ticks": defaultdict(list), "curves": defaultdict(list),
           "labels": []}
    for idx, fr in enumerate(frames):
        x0, x1, top, bottom = fr["x0"], fr["x1"], fr["top"], fr["bottom"]
        out["frames"].append({"idx": idx, "x0": x0, "x1": x1, "top": top, "bottom": bottom})
        # ticks: short lines attached to the frame
        for ln in page.lines:
            lx0, lx1 = ln["x0"], ln["x1"]
            lt, lb = ln["top"], ln["bottom"]
            # vertical tick near left axis
            if abs(lx0 - x0) < 3 and abs(lx1 - x0) < 3 and 2 < (lb - lt) < 12 and top - 5 <= lt <= bottom:
                out["ticks"][f"{idx}_y"].append(round((lt + lb) / 2, 2))
            # horizontal tick near bottom axis
            if abs(lt - bottom) < 3 and abs(lb - bottom) < 3 and 2 < (lx1 - lx0) < 12 and x0 - 5 <= lx0 <= x1:
                out["ticks"][f"{idx}_x"].append(round((lx0 + lx1) / 2, 2))
        # curves: colored stroke objects inside the frame
        for obj in page.objects.get("curve", []):
            ox0, ox1 = obj["x0"], obj["x1"]
            ot, ob = obj["top"], obj["bottom"]
            if ox0 < x0 - 20 or ox1 > x1 + 20 or ot < top - 20 or ob > bottom + 20:
                continue
            if (ox1 - ox0) < 30 or (ob - ot) < 4:
                continue
            stroke = obj.get("stroking_color") or obj.get("non_stroking_color")
            pts = [(round(p[0], 2), round(p[1], 2)) for p in obj.get("pts", [])]
            out["curves"][f"{idx}"].append({
                "x0": round(ox0, 1), "x1": round(ox1, 1),
                "top": round(ot, 1), "bottom": round(ob, 1),
                "color": stroke if not isinstance(stroke, list) else tuple(stroke),
                "n_pts": len(pts), "pts": pts[:60],
            })
        # axis label words near the frame
        for w in words:
            if (x0 - 60 <= w["x0"] <= x1 + 60) and (top - 40 <= w["top"] <= bottom + 40):
                out["labels"].append({
                    "frame": idx, "x0": round(w["x0"], 1), "top": round(w["top"], 1),
                    "x1": round(w["x1"], 1), "text": w["text"],
                })

    out["ticks"] = dict(out["ticks"])
    out["curves"] = {k: v for k, v in out["curves"].items()}
    (ROOT / "artifacts/legacy_5g/logs" / "p71_fig9_raw.json").write_text(
        json.dumps(out, indent=1, default=str), encoding="utf-8")
    print(f"saved artifacts/legacy_5g/logs/p71_fig9_raw.json")
    for k in sorted(out["curves"]):
        for c in out["curves"][k]:
            print(f"  frame{k}: x[{c['x0']},{c['x1']}] y[{c['top']},{c['bottom']}] "
                  f"color={c['color']} n={c['n_pts']}")
    return 0


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "locate"
    sys.exit(curves() if mode == "curves" else locate())
