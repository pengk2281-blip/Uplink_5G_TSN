"""R68d 后续 (2026-08-17): 忠实轨 Fig.6/7 AGENT 轨对照实验.

目的: 验证登记册 R68c 预判 —— 统一字面物理轨下 light 侧静态过冲
(BeL +25.6 vs 13.71, PoL +11.0 vs 8.68) 应由 CMA-PPO agent 关闭.
此前忠实轨 agent 从未用"真正学习"的模型评估过 (R68d 前 Eq.20 字面
读法训练平坦). 现用 R68d return-baseline 重训的 4 个 _fidelity 模型
(300ep, 曲线全部上升) 评估 agent 轨 peak improvement.

口径与 extensions/legacy_5g/tools/fidelity_track_control.py 完全一致 (paper_peak), 仅跑
fidelity 单轨以省时.

R68e 口径注 (2026-08-17): 判分映射为 beta=peak / poisson=overall; 本工具
保留 paper_peak 双口径输出 (peak+overall 均打印)。其结论 (agent 不关闭
light 侧过冲, NormL1≈静态) 在两种口径下均成立, 数值作为 R68e 登记证据
原样保留。

用法:
  C:/Users/KPP/miniconda3/envs/myenv/python.exe archive/legacy_5g/tools/r68d_fig67_agent_track.py \
      --subframes 1000 --runs 3
"""
from __future__ import annotations

import sys as _repo_sys
from pathlib import Path as _RepoPath
_REPO_ROOT = _RepoPath(__file__).resolve().parents[3]
for _path in (_REPO_ROOT, _REPO_ROOT / "extensions/legacy_5g/tools", _REPO_ROOT / "archive/legacy_5g/tools"):
    if str(_path) not in _repo_sys.path:
        _repo_sys.path.insert(0, str(_path))
from extensions.legacy_5g.paths import tool_path

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from reproduction.entrypoints.generate_paper_figures_v2 import run_5g_for_figure  # noqa: E402
from reproduction.scoring import improvement_metrics, normalized_abs_error  # noqa: E402

COMBOS = [
    ("beta", "light"),
    ("poisson", "light"),
    ("beta", "heavy"),
    ("poisson", "heavy"),
]

# 论文 Fig.6/7 定量目标 (与 fidelity_track_control.py 同源)
PAPER_TARGETS = {
    "beta_light": 13.71,
    "poisson_light": 8.68,
    "poisson_heavy": 40.13,
    "beta_heavy": None,  # 定性 "~one time"
}

# P1 静态轨基线 (2026-08-15, 1000sf x 10runs, paper_peak)
STATIC_BASELINE = {
    "beta_light": 25.60,
    "poisson_light": 10.99,
    "poisson_heavy": 50.53,
    "beta_heavy": 84.44,
}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--subframes", type=int, default=1000)
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--track", default="agent", choices=["agent", "static"])
    ap.add_argument("--only", default=None)
    ap.add_argument("--out",
                    default=str(ROOT / "artifacts/legacy_5g/logs" / "r68d_fig67_agent.json"))
    args = ap.parse_args()

    combos = COMBOS
    if args.only:
        combos = [c for c in COMBOS if f"{c[0]}_{c[1]}" == args.only]
        if not combos:
            print(f"未知组合 {args.only}")
            return 2

    results = {}
    for distribution, scenario in combos:
        key = f"{distribution}_{scenario}"
        print(f"\n[fidelity/{args.track}] {key}: "
              f"{args.subframes}sf x {args.runs}runs")
        res = run_5g_for_figure(
            distribution=distribution,
            scenario=scenario,
            num_subframes=args.subframes,
            num_runs=args.runs,
            track=args.track,
            config_track="fidelity",
        )
        m = improvement_metrics(res["raw"], peak_window_mode="paper_peak")
        results[key] = {
            "peak_improvement_vs_mcg": m["peak"],
            "overall_improvement_vs_mcg": m["overall"],
            "paper_target": PAPER_TARGETS[key],
            "static_baseline_10runs": STATIC_BASELINE.get(key),
        }
        tgt = PAPER_TARGETS[key]
        tgt_txt = f"{tgt:.2f}" if tgt is not None else "~100 (qualitative)"
        print(f"  peak={m['peak']:.2f}% (paper {tgt_txt}, "
              f"static {STATIC_BASELINE.get(key)}%)  "
              f"overall={m['overall']:.2f}%")

    norm = 0.0
    n = 0
    for key, tgt in PAPER_TARGETS.items():
        if tgt is None or key not in results:
            continue
        norm += normalized_abs_error(
            results[key]["peak_improvement_vs_mcg"], tgt)
        n += 1
    results["norm_l1_3q"] = norm / n if n else float("nan")

    print("\n" + "=" * 68)
    print(f"汇总 (fidelity/{args.track}, {args.subframes}sf x "
          f"{args.runs}runs, paper_peak)")
    print(f"{'combo':<15}{'agent%':>9}{'static%':>9}{'paper%':>9}")
    for distribution, scenario in COMBOS:
        key = f"{distribution}_{scenario}"
        r = results.get(key)
        if not r:
            continue
        tgt = PAPER_TARGETS[key]
        print(f"{key:<15}"
              f"{r['peak_improvement_vs_mcg']:>9.2f}"
              f"{(STATIC_BASELINE.get(key) or float('nan')):>9.2f}"
              f"{(f'{tgt:.2f}' if tgt else '~100q'):>9}")
    print(f"NormL1(3q) = {results['norm_l1_3q']:.4f}")

    out = Path(args.out)
    out.parent.mkdir(exist_ok=True, parents=True)
    out.write_text(
        json.dumps({
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            "subframes": args.subframes,
            "runs": args.runs,
            "track": args.track,
            "config_track": "fidelity",
            'results': results,
        }, indent=2, ensure_ascii=False),
        encoding="utf-8")
    print(f"\n结果已保存: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
