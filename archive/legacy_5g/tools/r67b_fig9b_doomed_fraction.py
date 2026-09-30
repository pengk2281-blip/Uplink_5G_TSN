"""R67b diagnosis: Fig.9(b) Beta 缺口 — CQF/AoS 过期流注入比例测量.

背景 (R66): Fig.9(b) es_cl @60k AoS-vs-CQF 改进 Beta=+71.85% (论文 82.22%),
Poisson=+73.58% (论文 70.29%)。我方 Beta<Poisson 与论文 Beta>Poisson 方向相反。
假设: CQF 对过期流的丢弃不够激进 (注入了过多注定超时的流), 或 AoS gate
过滤强度不对。

本脚本在生产 Fig.9/10 相同配置 (fig910_public: stratified_frame, 无容量
override, preserve_arrival_slot+carry_gateway_pending) 下, 逐注入量测量:
  - CQF / AoS+CQF 的 success / injected / arrived / discarded
  - doomed_fraction_of_injected = (injected - success) / injected
    (注入时已注定超时的流占比 — "过期流丢弃激进程度"的直接度量)
诊断性测量, 不修改生产配置。运行约 1-3 分钟, 沙箱内直接跑。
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
import time
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from reproduction.core.system_model_v3 import create_system  # noqa: E402
from reproduction.fig910 import (  # noqa: E402
    TSN_GROUPS,
    _build_tsn_arrivals,
    _simulate_tsn_scheduler,
)

GATEWAY_AOS_MODEL = "stratified_frame"  # fig910_public 生产配置
SCHEDULERS = ("cqf", "aos_cqf")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--counts", default="30000,60000")
    ap.add_argument("--subframes", type=int, default=1000)
    ap.add_argument("--trials", type=int, default=2)
    ap.add_argument("--groups", default="es_cl")
    ap.add_argument("--out",
                    default=str(ROOT / "artifacts/legacy_5g/logs" / "r67b_fig9b_diagnosis.json"))
    args = ap.parse_args()

    params, _, _, _ = create_system()
    results = {}
    t0 = time.time()
    for group in args.groups.split(","):
        flow_types = TSN_GROUPS[group.strip()]
        group_results = {}
        for count in [int(c) for c in args.counts.split(",")]:
            count_results = {}
            for distribution in ("beta", "poisson"):
                agg = {s: {k: [] for k in
                           ("success", "injected", "arrived", "discarded")}
                       for s in SCHEDULERS}
                for _ in range(args.trials):
                    arrivals = _build_tsn_arrivals(
                        params, count, distribution, flow_types,
                        args.subframes, GATEWAY_AOS_MODEL)
                    for scheduler in SCHEDULERS:
                        r = _simulate_tsn_scheduler(
                            params, arrivals, scheduler,
                            preserve_arrival_slot=True,
                            carry_gateway_pending=True,
                            aos_priority_order=False)
                        for k in agg[scheduler]:
                            agg[scheduler][k].append(float(r[k]))
                entry = {}
                for scheduler in SCHEDULERS:
                    s = float(np.mean(agg[scheduler]["success"]))
                    inj = float(np.mean(agg[scheduler]["injected"]))
                    entry[scheduler] = {
                        "success": s,
                        "injected": inj,
                        "arrived": float(np.mean(agg[scheduler]["arrived"])),
                        "discarded": float(np.mean(agg[scheduler]["discarded"])),
                        "doomed_fraction_of_injected":
                            (inj - s) / inj if inj else float("nan"),
                    }
                cqf_s = entry["cqf"]["success"]
                aos_s = entry["aos_cqf"]["success"]
                entry["aos_gain_pct"] = (
                    (aos_s - cqf_s) / cqf_s * 100.0 if cqf_s else float("nan"))
                count_results[distribution] = entry
            group_results[str(count)] = count_results
            b = count_results["beta"]
            p = count_results["poisson"]
            print(f"{group} @{count}: Beta gain={b['aos_gain_pct']:.2f}% "
                  f"(cqf doomed={b['cqf']['doomed_fraction_of_injected']:.3f}, "
                  f"aos doomed={b['aos_cqf']['doomed_fraction_of_injected']:.3f})"
                  f" | Poisson gain={p['aos_gain_pct']:.2f}% "
                  f"(cqf doomed={p['cqf']['doomed_fraction_of_injected']:.3f}, "
                  f"aos doomed={p['aos_cqf']['doomed_fraction_of_injected']:.3f})",
                  flush=True)
        results[group] = group_results

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "config": {
            "gateway_aos_model": GATEWAY_AOS_MODEL,
            "subframes": args.subframes,
            "trials": args.trials,
            "note": "diagnostic only; production config unchanged",
        },
        'results': results,
        "elapsed_s": time.time() - t0,
    }
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False),
                        encoding="utf-8")
    print(f"\n结果已保存: {out_path} ({time.time() - t0:.0f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
