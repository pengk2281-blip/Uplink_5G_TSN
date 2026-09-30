"""P5.4 探针 (2026-08-17): gb_failure_filter 两读法 A/B — 统一字面物理轨.

背景: 忠实轨现取 gb_failure_filter="all" (Algorithm 1 "not successfully
transmitted" 字面). 但论文 L2151-2154 明确说 GB 重传 "the flows with
collision, which are more common in the Poisson distribution scenario"
— 支持竞争读法 collision_only.

分解证据 (P1 静态轨 pkl diagnostics, 2026-08-17): light 侧失败以 SINR
为主 (BeL: sinr 29514 vs collision 18966, 61%), 'all' 把 SINR 失败也
喂给 GB → light 侧 GB 增益过冲 (BeL +25.6 vs 论文 13.71) 的候选根因.

协议: 统一字面物理轨 (fidelity 六键), static track, 1000sf x 3runs,
seed 固定, 两读法成对跑, paper_peak 口径 + 论文口径映射
(beta=peak, poisson=overall, P5.4 修正).

用法:
  C:/Users/KPP/miniconda3/envs/myenv/python.exe -u archive/legacy_5g/tools/p54_gbfail_filter_ab.py \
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
import random
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
import sys
sys.path.insert(0, str(ROOT))

from reproduction.entrypoints.generate_paper_figures_v2 import make_sim, paper_t_sub  # noqa: E402
from reproduction.fig67 import scenario_devices  # noqa: E402
from reproduction.scoring import improvement_metrics, normalized_abs_error  # noqa: E402

COMBOS = [
    ("beta", "light"),
    ("poisson", "light"),
    ("beta", "heavy"),
    ("poisson", "heavy"),
]

# P5.4 口径映射: Fig.6 Beta "at the flow peak", Fig.7 Poisson "for all
# the subframes" (paper L2084-2087 / L2110-2122).
PAPER_TARGETS = {
    "beta_light": ("peak", 13.71),
    "beta_heavy": ("peak", 100.0),      # "about one time", 定性
    "poisson_light": ("overall", 8.68),
    "poisson_heavy": ("overall", 40.13),
}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--subframes", type=int, default=1000)
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out",
                    default=str(ROOT / "artifacts/legacy_5g/logs" / "p54_gbfail_filter_ab.json"))
    args = ap.parse_args()

    results = {}
    for filt in ("all", "collision_only"):
        for distribution, scenario in COMBOS:
            key = f"{distribution}_{scenario}"
            random.seed(args.seed)
            np.random.seed(args.seed)
            sim = make_sim(
                num_devices=scenario_devices(scenario),
                num_subframes=args.subframes,
                distribution=distribution,
                scenario=scenario,
                t_sub=paper_t_sub(distribution, scenario),
                config_track="fidelity",
            )
            sim.params.gb_failure_filter = filt
            raw = sim.run_5g_side_comparison(num_runs=args.runs)
            res = {
                "gb_enhanced_avg": raw["gb_enhanced_avg"],
                "mcg_no_gb_avg": raw["mcg_no_gb_avg"],
                "scg_avg": raw["scg_avg"],
                "flow_counts_avg": raw["flow_counts_avg"],
            }
            m = improvement_metrics(res, peak_window_mode="paper_peak")
            metric, tgt = PAPER_TARGETS[key]
            val = m[metric]
            entry = {
                "metric": metric,
                "value": val,
                "paper": tgt,
                "norm_err": normalized_abs_error(val, tgt),
                "peak": m["peak"],
                "overall": m["overall"],
                "peak_scg": m.get("peak_scg"),
                "overall_scg": m.get("overall_scg"),
            }
            results.setdefault(filt, {})[key] = entry
            print("[%s] %-13s %s %+0.2f%% (paper %0.2f, err %0.1f%%) "
                  "| peak %+0.2f overall %+0.2f"
                  % (filt, key, metric, val, tgt,
                     entry["norm_err"] * 100, m["peak"], m["overall"]))
        sub = results[filt]
        n3 = [v["norm_err"] for k, v in sub.items() if k != "beta_heavy"]
        results[filt]["norm_l1_3q"] = float(np.mean(n3))
        print("[%s] NormL1(3q) = %0.4f" % (filt, results[filt]["norm_l1_3q"]))

    print("\n" + "=" * 70)
    print("A/B 汇总 (统一字面物理轨, static, %dsf x %druns)"
          % (args.subframes, args.runs))
    print("%-15s%12s%12s%10s" % ("combo", "all", "col_only", "paper"))
    for distribution, scenario in COMBOS:
        key = f"{distribution}_{scenario}"
        a = results["all"][key]["value"]
        c = results["collision_only"][key]["value"]
        tgt = PAPER_TARGETS[key][1]
        print("%-15s%11.2f%%%11.2f%%%9.2f" % (key, a, c, tgt))
    print("NormL1(3q): all %.4f vs collision_only %.4f"
          % (results["all"]["norm_l1_3q"],
             results["collision_only"]["norm_l1_3q"]))

    out = Path(args.out)
    out.write_text(
        json.dumps({
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            "subframes": args.subframes,
            "runs": args.runs,
            "seed": args.seed,
            "config_track": "fidelity",
            "gb_track": "static",
            'results': results,
        }, indent=2, ensure_ascii=False),
        encoding="utf-8")
    print(f"\n结果已保存: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
