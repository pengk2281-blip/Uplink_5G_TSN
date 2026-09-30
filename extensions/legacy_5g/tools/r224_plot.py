# -*- coding: utf-8 -*-
"""R224 A 设计结果作图：机制臂 A1 相对对照 A0 的配对增益 vs 重放可见份额 sigma-hat。

输入：artifacts/legacy_5g/logs/r224pa_runs_aggregate.json（由 extensions/legacy_5g/tools/r224_aggregate.py 产出）
输出：开题汇报/fig_r224_gain_vs_sigma.png

读图纪律（必须与图同时呈现；与 assumptions.py 的 amendment3_2026_09_18_design_A 一致）：
  ① 每个点是**同一 φ 内的配对差**（A1−A0：同种子内对评测场景取均值，再跨种子配对）
     ⇒ 点内可比。
  ② **跨 φ 不可比**：φ 是场景旋钮（实测单步可解码到达数随 φ 变，φ=0 约 9.4/步、φ=1 约 5.1/步）
     ⇒ 横轴 σ̂ 与工况同时变化，趋势只能读作「描述性映射」，
     ⛔ 不得读作「增益随信息份额的因果曲线」。
  ③ σ̂ ≥ 0.75 区间机制已实质关闭（重放可见的到达太少 ⇒ 队列不过载）⇒ 灰带标注，
     ⛔ 不作曲线端点、不参与单调性判词。
  ④ 必须并列报重放侧可见拥塞 waste 随 φ 的塌陷（它是机制本身，不得隐去）。

⛔ 字形坑：σ̂ 的组合抑扬符 U+0302 在微软雅黑**无字形**（渲染成方框）⇒ 轴标签一律走
   mathtext（`$\hat{\sigma}$`）；挂 DejaVu Sans 回退链在本环境**不起作用**（实测仍告警）。
"""
from __future__ import annotations

import sys as _repo_sys
from pathlib import Path as _RepoPath
_REPO_ROOT = _RepoPath(__file__).resolve().parents[3]
for _path in (_REPO_ROOT, _REPO_ROOT / "extensions/legacy_5g/tools", _REPO_ROOT / "archive/legacy_5g/tools"):
    if str(_path) not in _repo_sys.path:
        _repo_sys.path.insert(0, str(_path))
from extensions.legacy_5g.paths import tool_path

import io
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]
plt.rcParams["axes.unicode_minus"] = False

RED, GREEN, BLUE, DARK, GREY = "#C0392B", "#1E7A46", "#1E4FA8", "#1A2230", "#9AA6B5"
SHAT = r"$\hat{\sigma}$"


def _find_root(start: Path) -> Path:
    """向上找到含 `reproduction/assumptions.py` 的仓库根。"""
    p = start.resolve()
    for cand in [p, *p.parents]:
        if (cand / "reproduction" / "assumptions.py").is_file():
            return cand
    raise SystemExit("  ❌ 未找到仓库根（缺 reproduction/assumptions.py）")


ROOT = _find_root(Path(__file__).parent)
AGG = ROOT / "artifacts/legacy_5g/logs" / "r224pa_runs_aggregate.json"
OUT = ROOT / "开题汇报" / "fig_r224_gain_vs_sigma.png"


def main() -> None:
    d = json.load(io.open(AGG, encoding="utf-8"))
    pp = d["per_point"]

    pts = []
    for k, v in pp.items():
        shat = v.get("realized_sigma_mean")
        g = v.get("gain_seedlevel_B")
        if shat is None or not g:
            continue
        pts.append({
            "phi": float(k),
            "shat": float(shat),
            "gain": float(g["mean"]),
            "ci": g["ci"],
            "nseeds": v.get("seeds_available"),
            "a0": v.get("a0_e2e_mean"),
            "waste": v.get("waste_mean_A1"),
            "rel": (v.get("rel_gain_seedlevel") or {}).get("mean"),
            "gap": (v.get("capture_gap_seedlevel") or {}).get("mean"),
        })
    pts.sort(key=lambda p: p["shat"])
    if not pts:
        raise SystemExit("  ❌ 汇总里没有可作图的点（检查 --runs-dir 是否指到 r224pa_runs）")

    xs = [p["shat"] for p in pts]
    xmax = max(0.95, max(xs) + 0.05)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.9), dpi=200)

    # ── 左：绝对增益（B）与 95% CI ──
    ys = [p["gain"] for p in pts]
    lo = [p["gain"] - p["ci"][0] for p in pts]
    hi = [p["ci"][1] - p["gain"] for p in pts]
    cols = [RED if p["gain"] > 0 else GREEN for p in pts]
    ax1.axvspan(0.75, xmax, color="#F0F0F0", zorder=0)
    ax1.errorbar(xs, ys, yerr=[lo, hi], fmt="none", ecolor=DARK, elinewidth=1.1,
                 capsize=3.5, zorder=2)
    ax1.scatter(xs, ys, s=78, c=cols, edgecolors="white", linewidths=1.4, zorder=3)
    ax1.axhline(0, color=GREY, lw=1.0, ls="--", zorder=1)
    for p in pts:
        ax1.annotate("φ=%.2f\nn=%d" % (p["phi"], p["nseeds"]),
                     (p["shat"], p["gain"]), textcoords="offset points",
                     xytext=(-6, 15), ha="right" if p["shat"] > 0.6 else "center",
                     fontsize=8, color=DARK)
    ax1.set_xlabel("%s ＝ 实测「重放可见的到达」份额（事件流占比）" % SHAT,
                   fontsize=10, color=DARK)
    ax1.set_ylabel("端到端成功数增益（相对同 φ 的 A0，B）", fontsize=10, color=DARK)
    ax1.set_title("每个点＝同 φ 内的配对差（95% CI）", fontsize=10.5, color=DARK, pad=8)
    ax1.grid(alpha=0.25, ls=":")
    ax1.set_xlim(-0.03, xmax)
    ax1.annotate("%s ≥ 0.75：机制实质关闭\n（可见到达过少，队列不过载）" % SHAT,
                 xy=(0.985, 0.03), xycoords="axes fraction", ha="right", va="bottom",
                 fontsize=8.2, color="#666666")

    # ── 右：相对提升 % 与缺口捕获率 ──
    ax2.axvspan(0.75, xmax, color="#F0F0F0", zorder=0)
    r_pts = [p for p in pts if p["rel"] is not None]
    if r_pts:
        ax2.plot([p["shat"] for p in r_pts], [100 * p["rel"] for p in r_pts],
                 "-o", color=BLUE, lw=1.8, ms=6.5, mfc="white", mew=1.6,
                 label="相对提升 rel%（同 R221/R222 口径）", zorder=3)
    g_pts = [p for p in pts if p["gap"] is not None]
    if g_pts:
        ax2.plot([p["shat"] for p in g_pts], [100 * p["gap"] for p in g_pts],
                 "--s", color="#C77A00", lw=1.6, ms=6, mfc="white", mew=1.4,
                 label="缺口捕获率 capture_gap%", zorder=3)
    ax2.axhline(0, color=GREY, lw=1.0, ls="--", zorder=1)
    ax2.set_xlabel("%s ＝ 实测「重放可见的到达」份额" % SHAT, fontsize=10, color=DARK)
    ax2.set_ylabel("比例（%）", fontsize=10, color=DARK)
    ax2.set_title("归一化口径（分母恒正）", fontsize=10.5, color=DARK, pad=8)
    ax2.grid(alpha=0.25, ls=":")
    ax2.set_xlim(-0.03, xmax)
    ax2.legend(fontsize=8.4, loc="upper center", framealpha=0.92)

    v = d.get("verdicts", {})
    ax2.annotate("ρ(gain)=%s ｜ ρ(gap)=%s ｜ ρ(rel)=%s\n（趋势仅描述性：φ 同时改工况）"
                 % (v.get("rho_gain"), v.get("rho_capture_gap"), v.get("rho_rel_gain")),
                 xy=(0.02, 0.03), xycoords="axes fraction", ha="left", va="bottom",
                 fontsize=8.2, color=DARK)

    fig.suptitle("R224（A 设计：φ＝周期设备占比）——机制臂 A1 相对对照 A0 的配对增益",
                 fontsize=11.5, color=DARK, y=1.005)
    fig.tight_layout(pad=0.6)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=200, facecolor="white", bbox_inches="tight")
    plt.close(fig)

    print("  ✓ %s" % OUT)
    for p in pts:
        print("    φ=%.2f  sigma^=%.3f  n=%d  gain=%+.1f [%+.1f, %+.1f]  rel=%s%%"
              "  gap=%s  A0=%.0f  waste=%.0f"
              % (p["phi"], p["shat"], p["nseeds"], p["gain"], p["ci"][0], p["ci"][1],
                 ("%+.2f" % (100 * p["rel"])) if p["rel"] is not None else "n/a",
                 ("%.4f" % p["gap"]) if p["gap"] is not None else "n/a",
                 p["a0"] or -1, p["waste"] or 0))


if __name__ == "__main__":
    main()
