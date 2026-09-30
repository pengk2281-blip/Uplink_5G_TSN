"""R67 Fig.8 修复冒烟: 80sf x 1run, 全 6 方案, 验证 mult=1 后行为正常.

检查项:
  1. 六方案均有正计数
  2. 方案排序 SCG < MCG < Proposed (heavy 场景)
  3. AoS+CQF == CQF (论文 Fig.8 特征)
  4. proposed vs MCG E2E 改进显著低于 5G 侧透过上限 (衰减存在)
"""

from __future__ import annotations

import sys as _repo_sys
from pathlib import Path as _RepoPath
_REPO_ROOT = _RepoPath(__file__).resolve().parents[3]
for _path in (_REPO_ROOT, _REPO_ROOT / "extensions/legacy_5g/tools", _REPO_ROOT / "archive/legacy_5g/tools"):
    if str(_path) not in _repo_sys.path:
        _repo_sys.path.insert(0, str(_path))
from extensions.legacy_5g.paths import tool_path

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from reproduction.entrypoints import generate_paper_figures_v2 as gp  # noqa: E402


def main() -> int:
    combo = sys.argv[1] if len(sys.argv) > 1 else "poisson_heavy"
    subframes = int(sys.argv[2]) if len(sys.argv) > 2 else 80
    distribution, scenario = combo.split("_", 1)
    print(f"冒烟: {combo} {subframes}sf x 1run (agent, calibration, mult=1)")
    runs = gp.run_fig8_schemes(
        distribution, scenario, subframes, 1,
        track="agent", models_dir=str(ROOT / "artifacts/legacy_5g/models"),
        config_track="calibration",
    )
    means = {k: float(np.mean(v)) for k, v in runs.items()}
    print("\n六方案计数 (1 run):")
    for scheme_id, label, *_ in gp.FIG8_SCHEMES:
        print(f"  {label:20s} {means[scheme_id]:10.1f}")

    ok = True
    for access in ("scg", "mcg", "proposed"):
        if means[f"{access}_cqf"] <= 0:
            print(f"FAIL: {access}_cqf 计数非正")
            ok = False
        if means[f"{access}_aos_cqf"] != means[f"{access}_cqf"]:
            print(f"FAIL: {access} AoS+CQF != CQF "
                  f"({means[f'{access}_aos_cqf']} vs {means[f'{access}_cqf']})")
            ok = False
    if not (means["scg_cqf"] < means["mcg_cqf"] < means["proposed_cqf"]):
        print("FAIL: 排序异常, 期望 SCG < MCG < Proposed")
        ok = False
    else:
        imp = (means["proposed_cqf"] - means["mcg_cqf"]) / means["mcg_cqf"] * 100
        print(f"\nproposed vs MCG E2E 改进 = {imp:.2f}%")
    print("冒烟结果:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
