"""Fidelity-track control experiment (2026-08-03 fidelity audit).

对照实验: 在同一评估口径 (paper_peak, GB-vs-MCG peak improvement) 下比较
  - calibration track: R59 场景自适应五参数分叉 (T 类旋钮, 当前生产配置)
  - fidelity track:    论文字面统一配置 (paper_eta d^-4 / fc=2.5GHz(R76),
                       all_fail, full_sic, collision_only(R68e), polling=4.0,
                       不分场景; 2026-08-15 前的 paper_fspl/filter=all 描述
                       已被 R68d/R68e 推翻, 勿回退)

用途: 定量确认"方法忠实与结果忠实不可兼得", 为双轨报告提供忠实轨基线。
默认小规模 (80sf x 1run) 用于沙箱快速验证; 生产对照请在桌面运行:
  C:/Users/KPP/miniconda3/envs/myenv/python.exe extensions/legacy_5g/tools/fidelity_track_control.py --subframes 1000 --runs 3

评估口径固定为 paper_peak (scoring.py 中最忠实口径), 禁用 oracle_improvement。

R68e 口径修正 (2026-08-17): 论文 Fig.6 (Beta) 引 "at the flow peak" (peak),
Fig.7 (Poisson) 引 "for all the subframes" (overall) — 判分口径现按
beta=peak / poisson=overall (PAPER_TARGETS 的 metric 映射), 与
archive/legacy_5g/tools/r68d_fidelity_summary.py / reproduction/entrypoints/verify_results.py 一致。peak 与 overall
两个原始值仍同时输出备查。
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

# 论文 Fig.6/7 定量目标 (peak improvement at flow peak, GB vs MCG).
# BeH 论文为定性描述 ("more than about one time"), 不计入 3q NormL1.
PAPER_TARGETS = {
    "beta_light": 13.71,
    "poisson_light": 8.68,
    "poisson_heavy": 40.13,
    "beta_heavy": None,
}


def combo_key(distribution: str, scenario: str) -> str:
    return f"{distribution}_{scenario}"


# R68e (2026-08-17): 论文口径映射 — Beta 引 peak, Poisson 引 overall。
PAPER_METRIC = {
    "beta_light": "peak",
    "beta_heavy": "peak",
    "poisson_light": "overall",
    "poisson_heavy": "overall",
}


def norm_l1_3q(metrics_by_combo: dict) -> float:
    total = 0.0
    n = 0
    for key, target in PAPER_TARGETS.items():
        if target is None or key not in metrics_by_combo:
            continue
        total += normalized_abs_error(
            metrics_by_combo[key]["scored_improvement_vs_mcg"], target)
        n += 1
    return total / n if n else float("nan")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--subframes", type=int, default=80)
    ap.add_argument("--runs", type=int, default=1)
    ap.add_argument("--track", default="static", choices=["static", "agent"],
                    help="agent/static 训练轨; 对照实验默认 static 以隔离机制差异")
    ap.add_argument("--only", default=None,
                    help="仅跑单个组合, 如 beta_light")
    ap.add_argument("--out", default=str(ROOT / "artifacts/legacy_5g/logs" / "fidelity_track_control.json"))
    args = ap.parse_args()

    combos = COMBOS
    if args.only:
        combos = [c for c in COMBOS if combo_key(*c) == args.only]
        if not combos:
            print(f"未知组合 {args.only}; 可选: {[combo_key(*c) for c in COMBOS]}")
            return 2

    all_results: dict = {}
    for config_track in ("calibration", "fidelity"):
        track_results = {}
        for distribution, scenario in combos:
            key = combo_key(distribution, scenario)
            print(f"\n[{config_track}] {key}: {args.subframes}sf x {args.runs}runs "
                  f"(track={args.track})")
            res = run_5g_for_figure(
                distribution=distribution,
                scenario=scenario,
                num_subframes=args.subframes,
                num_runs=args.runs,
                track=args.track,
                config_track=config_track,
            )
            m = improvement_metrics(res["raw"], peak_window_mode="paper_peak")
            scored = (m["peak"] if PAPER_METRIC[key] == "peak"
                      else m["overall"])
            entry = {
                "peak_improvement_vs_mcg": m["peak"],
                "overall_improvement_vs_mcg": m["overall"],
                "scored_improvement_vs_mcg": scored,
                "scored_metric": PAPER_METRIC[key],
                "peak_improvement_vs_scg": m.get("peak_scg"),
                "peak_window": [m["peak_window_lo"], m["peak_window_hi"]],
                "paper_target": PAPER_TARGETS[key],
            }
            track_results[key] = entry
            tgt = PAPER_TARGETS[key]
            tgt_txt = f"{tgt:.2f}" if tgt is not None else "~100 (qualitative)"
            print(f"  {PAPER_METRIC[key]}={scored:.2f}%  "
                  f"(paper target {tgt_txt}%)  "
                  f"peak={m['peak']:.2f}%  overall={m['overall']:.2f}%")
        track_results["norm_l1_3q"] = norm_l1_3q(track_results)
        all_results[config_track] = track_results

    print("\n" + "=" * 72)
    print(f"汇总 (track={args.track}, {args.subframes}sf x {args.runs}runs, "
          f"判分口径 beta=peak / poisson=overall, R68e)")
    header = f"{'combo':<16}{'metric':>8}{'calib%':>10}{'fidelity%':>12}{'paper%':>10}"
    print(header)
    for distribution, scenario in combos:
        key = combo_key(distribution, scenario)
        cal = all_results["calibration"].get(key, {}).get("scored_improvement_vs_mcg")
        fid = all_results["fidelity"].get(key, {}).get("scored_improvement_vs_mcg")
        tgt = PAPER_TARGETS[key]
        print(f"{key:<16}"
              f"{PAPER_METRIC[key]:>8}"
              f"{(f'{cal:.2f}' if cal is not None else '-'):>10}"
              f"{(f'{fid:.2f}' if fid is not None else '-'):>12}"
              f"{(f'{tgt:.2f}' if tgt is not None else '~100q'):>10}")
    print(f"NormL1(3q) calibration = {all_results['calibration']['norm_l1_3q']:.4f}")
    print(f"NormL1(3q) fidelity    = {all_results['fidelity']['norm_l1_3q']:.4f}")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "subframes": args.subframes,
        "runs": args.runs,
        "track": args.track,
        "peak_window_mode": "paper_peak",
        "scored_metric_mapping": PAPER_METRIC,
        "scoring_note": (
            "R68e (2026-08-17): Fig.6 Beta = peak, Fig.7 Poisson = overall. "
            "scored_improvement_vs_mcg follows this mapping; the raw "
            "peak/overall values are kept for reference."),
        'results': all_results,
    }
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False),
                        encoding="utf-8")
    print(f"\n结果已保存: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
