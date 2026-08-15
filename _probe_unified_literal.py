"""方向性探针：三个"论文公开信息统一配置"候选 vs 论文目标（静态轨, 500sf x 2runs）。

背景：
- 论文 L1954-1955 "in each stage, the BS decodes with SIC decoding"（GF 与 GB 阶段均 SIC）
- 论文 Algorithm 2：按序 SIC 解码、失败即 break（waterfall）
- 论文 Eq.7-8 引入 eta 作为参数（eta=1 则引入无意义, 登记读法 eta=2, assumptions.py L145）
- 现行忠实轨: gf=all_fail + fspl(d^-2) + gb full_sic + all + polling 4.0
  → light 过冲 / heavy 欠冲 (PoH 15.38 vs 40.13)

候选（全部统一配置、无论文未公开的场景自适应旋钮）:
A fidelity_ref : 现行忠实轨基线 (d^-2, GF all_fail)
B eta2         : A + eta=2 (d^-4, 登记的论文一致读法)
C max_literal  : B + GF full_sic (Algorithm 2 + L1954 字面)
"""
from __future__ import annotations

import contextlib
import io
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from reproduction.assumptions import PAPER_TARGETS
from reproduction.fig67 import make_sim_from_profile, paper_t_sub, scenario_devices
from reproduction.scoring import improvement_metrics

NUM_SF = 500
RUNS = 2
SEED = 42


def run_one(distribution, scenario, variant):
    np.random.seed(SEED)
    sim = make_sim_from_profile(
        scenario_devices(scenario), NUM_SF, distribution, scenario,
        paper_t_sub(distribution, scenario), "paper_public",
    )
    p = sim.params
    # 统一忠实基线（无论哪种变体, GB 侧均为论文 Algorithm 2 字面 full_sic）
    p.gf_collision_mode = "all_fail"
    p.gf_collision_sinr_margin_db = 0.0
    p.gb_sic_mode = "full_sic"
    p.gb_failure_filter = "all"
    p.gb_polling_ctus_per_reserved_slot = 4.0
    p.gb_assignment_mode = "noma_round_robin"
    if variant == "A_fidelity_ref":
        p.path_loss_model = "paper_fspl"
    elif variant == "B_eta2":
        p.path_loss_model = "paper_eta"  # paper_public profile 默认 eta=2 (d^-4)
    elif variant == "C_max_literal":
        p.path_loss_model = "paper_eta"
        p.gf_collision_mode = "full_sic"  # Algorithm 2 + L1954 字面
    with contextlib.redirect_stdout(io.StringIO()):
        results = sim.run_5g_side_comparison(
            num_runs=RUNS, success_metric="deadline_satisfied",
            paired_framework_randomness=False,
        )
    return improvement_metrics(results, "default", 5)


def main():
    print("=" * 110)
    print(f"统一字面配置探针 ({NUM_SF}sf x {RUNS}runs, static, seed={SEED}) — 方向性证据, 非生产口径")
    print("=" * 110)
    for variant in ("A_fidelity_ref", "B_eta2", "C_max_literal"):
        values = {}
        for (distribution, scenario), spec in PAPER_TARGETS.items():
            m = run_one(distribution, scenario, variant)
            values[f"{distribution}_{scenario}"] = (
                float(m[str(spec["metric"])]), float(spec["target"])
            )
        row = "  ".join(
            f"{k}={v[0]:.2f}/{v[1]:.1f}" for k, v in values.items()
        )
        n3 = sum(abs(v[0] - v[1]) / abs(v[1]) for k, v in values.items()
                 if not PAPER_TARGETS[(k.split('_')[0], k.split('_')[1])].get("qualitative")) / 3
        print(f"{variant:<15} {row}   NormL1(3q)={n3:.4f}", flush=True)


if __name__ == "__main__":
    main()
