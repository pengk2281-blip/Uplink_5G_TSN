"""P74: extract legend text + axis tick positions for Fig.9 panels via pdfplumber words."""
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

# Fig.9 panels on page index 12; widen region to catch legend + axis labels
PANELS = {
    "fig9a": (60, 230, 290, 315),
    "fig9b": (180, 230, 300, 315),
}


def main() -> int:
    pdf = pdfplumber.open(PDF)
    page = pdf.pages[12]
    words = page.extract_words(extra_attrs=["size"])
    out = {}
    for name, (x0, top, x1, bottom) in PANELS.items():
        sel = [w for w in words
               if x0 <= w["x0"] and w["x1"] <= x1
               and top <= w["top"] and w["bottom"] <= bottom]
        sel.sort(key=lambda w: (round(w["top"], 1), w["x0"]))
        print(f"\n=== {name} words ===")
        rows = {}
        for w in sel:
            key = round(w["top"], 0)
            rows.setdefault(key, []).append((round(w["x0"], 1), w["text"]))
        for key in sorted(rows):
            items = sorted(rows[key])
            print(f"  y={key}: {items}")
        out[name] = [
            {"x0": round(w["x0"], 1), "top": round(w["top"], 1),
             "x1": round(w["x1"], 1), "bottom": round(w["bottom"], 1),
             "text": w["text"]}
            for w in sel
        ]

    # Also extract tick line positions (short vertical lines below axis) for calibration
    print("\n=== tick-ish lines (fig9a / fig9b bottom axis) ===")
    for name, (x0, top, x1, bottom) in PANELS.items():
        px0, _, px1, _ = (71.8, 234.0, 171.8, 308.5) if name == "fig9a" else (192.1, 234.0, 292.1, 308.5)
        ticks = []
        for o in page.objects.get("line", []) + page.objects.get("rect", []):
            if o["x0"] < px0 - 2 or o["x1"] > px1 + 2:
                continue
            h = o["bottom"] - o["top"]
            w = o["x1"] - o["x0"]
            # vertical short ticks just below panel bottom (308.5..310)
            if 307.5 <= o["top"] <= 310.5 and h <= 2.5 and w <= 1.5:
                ticks.append(round((o["x0"] + o["x1"]) / 2, 2))
        ticks = sorted(set(ticks))
        print(f"  {name}: x-ticks at {ticks}")
        # horizontal short ticks at left of panel (71.8..73 or 192.1..193.5)
        yticks = []
        for o in page.objects.get("line", []) + page.objects.get("rect", []):
            if o["top"] < 233 or o["bottom"] > 310:
                continue
            h = o["bottom"] - o["top"]
            w = o["x1"] - o["x0"]
            lx = px0
            if abs(o["x1"] - lx) <= 2.5 and w <= 2.5 and 2 <= h <= 4:
                yticks.append(round((o["top"] + o["bottom"]) / 2, 2))
        yticks = sorted(set(yticks))
        print(f"  {name}: y-ticks at {yticks}")

    (ROOT / "artifacts/legacy_5g/logs" / "p74_fig9_words.json").write_text(
        json.dumps(out, indent=1), encoding="utf-8")
    print("\nsaved artifacts/legacy_5g/logs/p74_fig9_words.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
