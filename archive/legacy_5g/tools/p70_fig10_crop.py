"""P70 crop: 高分辨率渲染 Fig.10 右栏图区并裁剪保存."""
from __future__ import annotations

import sys as _repo_sys
from pathlib import Path as _RepoPath
_REPO_ROOT = _RepoPath(__file__).resolve().parents[3]
for _path in (_REPO_ROOT, _REPO_ROOT / "extensions/legacy_5g/tools", _REPO_ROOT / "archive/legacy_5g/tools"):
    if str(_path) not in _repo_sys.path:
        _repo_sys.path.insert(0, str(_path))
from extensions.legacy_5g.paths import tool_path

from pathlib import Path

import pypdfium2 as pdfium

ROOT = Path(__file__).resolve().parents[3]
PDF = ROOT / "archive" / "paper_versions" / (
    "A_Joint_Flow_Scheduling_Scheme_for_the_Uplink_of_5G-TSN_in_"
    "Industrial_Internet_of_Things_Systems.pdf"
)
OUT = ROOT / "artifacts/legacy_5g/logs"

# PDF pt 坐标 (page 12, 右栏 Fig.10 区域, 含刻度标签外沿)
ZONE = (308, 32, 578, 300)  # x0, top, x1, bottom


def main() -> int:
    pdf = pdfium.PdfDocument(PDF)
    page = pdf[12]
    scale = 8.0  # 高分辨率
    bmp = page.render(scale=scale)
    img = bmp.to_pil()
    x0, top, x1, bottom = ZONE
    box = (int(x0 * scale), int(top * scale), int(x1 * scale), int(bottom * scale))
    crop = img.crop(box)
    crop.save(OUT / "p70_fig10_full.png")
    print("full zone saved:", crop.size)

    # 每个面板单独裁剪 (含周边标签): 面板框 + 左侧 25pt + 下侧 30pt + 上侧 18pt
    panels = {
        "a": (333.7, 54.0, 431.7, 127.0),
        "b": (454.8, 54.2, 552.7, 127.2),
        "c": (335.3, 171.6, 433.2, 244.6),
        "d": (456.2, 171.6, 554.1, 244.6),
    }
    for name, (px0, ptop, px1, pbottom) in panels.items():
        bx0 = max(int((px0 - 30) * scale), 0)
        btop = max(int((ptop - 16) * scale), 0)
        bx1 = int((px1 + 12) * scale)
        bbot = int((pbottom + 34) * scale)
        pc = img.crop((bx0, btop, bx1, bbot))
        pc.save(OUT / f"p70_fig10_panel_{name}.png")
        print(f"panel {name} saved:", pc.size)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
