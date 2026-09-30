"""R67c2 Pipeline-level variant test: CAP_FIRST (Round 18 旧顺序) vs 生产。

在不修改生产代码的前提下, 用已验证等价的带计数器副本 (r67c) monkeypatch
reproduction.fig910._simulate_tsn_scheduler, 跑完整生产 run_tsn_per_flow_type
链路 (两组场景 × 两分布 × 12 注入点), 输出与生产 pkl 同口径的指标, 检查:

  1. cl_la (Fig.9a / Fig.10a,c): AoS≈CQF "nearly identical" 是否保持
  2. es_cl Fig.9b: Beta > Poisson 方向与论文 82.22 / 70.29 的距离
  3. es_cl Fig.10(d): psfp_metered 利用率改善形状 (递减, AoS>CQF)

r67c 的副本在 CAP_FIRST=False 时已与生产逐位等价 (Part A 验证), 因此
CAP_FIRST=True 的管线输出即为 "若 P2.3 顺序回退" 的精确反事实。
仅诊断, 不改生产代码。输出 artifacts/legacy_5g/logs/r67c2_pipeline_variant.json。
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

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "extensions/legacy_5g/tools"))

import r67c_fig9b_decomposition as r67c  # noqa: E402
from reproduction.entrypoints.generate_paper_figures_v2 import create_system  # noqa: E402
from reproduction import fig910  # noqa: E402


def patched_scheduler(params, arrivals, scheduler,
                      preserve_arrival_slot=False,
                      carry_gateway_pending=False,
                      aos_priority_order=False,
                      gateway_capacity_multiplier=1,
                      gateway_capacity_override=None,
                      psfp_metering_alpha=0.1):
    assert preserve_arrival_slot and carry_gateway_pending, (
        "pipeline variant only supports the production carry path")
    assert not aos_priority_order, "production uses aos_priority_order=False"
    result = r67c.simulate_with_counters(
        params, arrivals, scheduler,
        gateway_capacity_multiplier=gateway_capacity_multiplier,
        gateway_capacity_override=gateway_capacity_override,
        psfp_metering_alpha=psfp_metering_alpha)
    # 生产字段子集 (run_tsn_per_flow_type 仅消费这些键)
    return {
        "success": result["success"],
        "latency_us": result["latency_us"],
        "utilization": result["utilization"],
        "utilization_modes": result["utilization_modes"],
        "injected": result["injected"],
        "attempted": result["attempted"],
        "arrived": result["arrived"],
        "discarded": result["discarded"],
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--trials", type=int, default=2)
    ap.add_argument("--subframes", type=int, default=1000)
    ap.add_argument("--out",
                    default=str(ROOT / "artifacts/legacy_5g/logs" / "r67c2_pipeline_variant.json"))
    args = ap.parse_args()

    r67c.CAP_FIRST = True
    fig910._simulate_tsn_scheduler = patched_scheduler
    print("[variant] CAP_FIRST=True monkeypatched into fig910 pipeline")

    params, _, _, _ = create_system()
    injection_counts = list(range(5000, 60001, 5000))
    results = fig910.run_tsn_per_flow_type(
        params, injection_counts, args.subframes, args.trials)

    print("\n" + "=" * 78)
    summary = {}
    for group in ("cl_la", "es_cl"):
        g = results[group]
        summary[group] = {}
        for dist in ("beta", "poisson"):
            d = g[dist]
            aos = d["aos_cqf_success"]
            cqf = d["cqf_success"]
            imp = [(a - c) / c * 100.0 if c else 0.0
                   for a, c in zip(aos, cqf)]
            util_aos = d["aos_cqf_utilization_modes"]["psfp_metered"]
            util_cqf = d["cqf_utilization_modes"]["psfp_metered"]
            util_imp = [(a - c) / c * 100.0 if c else 0.0
                        for a, c in zip(util_aos, util_cqf)]
            summary[group][dist] = {
                "improvement_pct": imp,
                "util_improvement_psfp_pct": util_imp,
                "aos_success": aos,
                "cqf_success": cqf,
            }
            print(f"\n[{group}/{dist}] improvement% by injection count:")
            print("  " + " ".join(f"{x:7.2f}" for x in imp))
            print(f"  psfp_metered util improvement% @30k={util_imp[5]:.2f} "
                  f"@60k={util_imp[-1]:.2f}  (max={max(util_imp):.2f})")

    payload = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "variant": "CAP_FIRST=True (Round 18 order: cap before stale)",
        "config": {"trials": args.trials, "subframes": args.subframes,
                   "injection_counts": injection_counts},
        "paper_targets": {"es_cl_beta_60k": 82.22, "es_cl_poisson_60k": 70.29,
                          "cl_la": "nearly identical (0.00)"},
        "summary": summary,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False),
                        encoding="utf-8")
    print(f"\n结果已保存: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
