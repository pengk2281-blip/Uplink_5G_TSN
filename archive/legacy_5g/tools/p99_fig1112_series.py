"""P99b: Fig.11/12 曲线序列化 + 图例识别 + 与复现对照."""
from __future__ import annotations

import sys as _repo_sys
from pathlib import Path as _RepoPath
_REPO_ROOT = _RepoPath(__file__).resolve().parents[3]
for _path in (_REPO_ROOT, _REPO_ROOT / "extensions/legacy_5g/tools", _REPO_ROOT / "archive/legacy_5g/tools"):
    if str(_path) not in _repo_sys.path:
        _repo_sys.path.insert(0, str(_path))
from extensions.legacy_5g.paths import tool_path

import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pytesseract
from PIL import Image

pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
SCALE = 16.0
Image.MAX_IMAGE_PIXELS = None

# 标定 (来自 OCR)
# fig11: x: 0@100.556, 20@133.025 -> 1.6235 pt/ep; y: 0@181.094, 2@154.063 -> 13.5155 pt/unit
# fig12: x: 0@102.256, 20@134.725 -> 1.6235 pt/ep; y: 0@364.663, 5@337.256 -> 5.4815 pt/unit
CALIB = {
    "fig11_light": {"x0": 100.556, "x_per_ep": (133.025 - 100.556) / 20,
                    "y0": 181.094, "y_per_unit": (181.094 - 154.063) / 2},
    "fig12_heavy": {"x0": 102.256, "x_per_ep": (134.725 - 102.256) / 20,
                    "y0": 364.663, "y_per_unit": (364.663 - 337.256) / 5},
}


def to_series(pts, calib):
    eps = [(p[0] - calib["x0"]) / calib["x_per_ep"] for p in pts]
    vals = [(calib["y0"] - p[1]) / calib["y_per_unit"] for p in pts]
    return eps, vals


def binned(eps, vals, bins=20):
    """按 episode 分箱取均值, 返回 (bin_center, mean, max, min)."""
    out = []
    lo, hi = 0, 100
    edges = np.linspace(lo, hi, bins + 1)
    for i in range(bins):
        m = [(e, v) for e, v in zip(eps, vals) if edges[i] <= e < edges[i + 1]]
        if m:
            vs = [v for _, v in m]
            out.append((round((edges[i] + edges[i + 1]) / 2),
                        round(float(np.mean(vs)), 2),
                        round(float(np.max(vs)), 2),
                        round(float(np.min(vs)), 2)))
    return out


def main() -> int:
    with open(ROOT / "artifacts/legacy_5g/logs" / "p99_fig1112_raw.json") as f:
        raw = json.load(f)

    img = Image.open(ROOT / "artifacts/legacy_5g/logs" / "p99_fig1112_full.png")
    # 图例 OCR: 整个图区域 psm 11
    for name, (x0, top, x1, bottom) in {
        "fig11_light": (92.4, 54.0, 271.0, 187.1),
        "fig12_heavy": (94.1, 237.6, 272.7, 370.6),
    }.items():
        box = (int(x0 * SCALE), int(top * SCALE), int(x1 * SCALE), int(bottom * SCALE))
        sub = img.crop(box)
        sub = sub.resize((sub.width * 2, sub.height * 2), Image.LANCZOS)
        txt = pytesseract.image_to_string(sub, config="--psm 11").strip()
        print(f"--- {name} psm11 text ---")
        print(txt[:400])
        print()

    result = {}
    for name, calib in CALIB.items():
        print(f"===== {name} =====")
        for color_key in ("black_pts", "red_pts"):
            pts = raw[name][color_key]
            if not pts:
                continue
            eps, vals = to_series(pts, calib)
            series = binned(eps, vals)
            tag = "PPO?" if color_key == "black_pts" else "DDQN?"
            print(f"  {tag} ({color_key}, n={len(pts)}): "
                  f"x_range=[{min(eps):.0f},{max(eps):.0f}] "
                  f"val_range=[{min(vals):.2f},{max(vals):.2f}]")
            print(f"    binned (ep, mean, max, min): {series}")
            result[f"{name}_{color_key}"] = {
                "x_range": [float(min(eps)), float(max(eps))],
                "val_range": [float(min(vals)), float(max(vals))],
                "binned": series,
            }

    # 复现对照: 取前 100 episodes
    print("\n===== REPRO (first 100 episodes) =====")
    for pkl, tag in [("paper_figures_results.pkl", "CAL"),
                     ("paper_figures_results_fidelity.pkl", "FID")]:
        with open(ROOT / "artifacts/legacy_5g/results" / pkl, "rb") as f:
            d = pickle.load(f)
        for scen in ("light", "heavy"):
            for dist in ("beta", "poisson"):
                s = d["fig11_12"][scen][dist]
                ppo = np.asarray(s["cmappo_rewards"], float)
                ddqn = np.asarray(s["ddqn_rewards"], float)
                n = min(100, len(ppo))
                bins = np.array_split(np.arange(n), 10)
                ppo_b = [round(float(ppo[b].mean()), 0) for b in bins]
                ddqn_b = [round(float(ddqn[:len(ddqn)][b].mean()), 0)
                          for b in bins if b.max() < len(ddqn)]
                print(f"{tag} {scen}-{dist}: PPO100 final10bin={ppo_b[-1]:.0f} "
                      f"(bins: {ppo_b})")
                print(f"{'':18}DDQN final10bin={ddqn_b[-1] if ddqn_b else 'NA'}")

    with open(ROOT / "artifacts/legacy_5g/logs" / "p99_fig1112_series.json", "w") as f:
        json.dump(result, f, indent=1)
    print("saved artifacts/legacy_5g/logs/p99_fig1112_series.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
