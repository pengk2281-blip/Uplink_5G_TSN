"""Train CMA-PPO agents with profile-aligned configuration.

This script ensures training uses the same profile settings (gb_polling,
ctu_allocation_mode, path_loss_exponent, flow_type_probabilities) as the
evaluation path (make_sim_from_profile), eliminating train-eval config
mismatch that previously destabilised agent performance.
"""
from __future__ import annotations

import argparse
import json
import os
import random
from datetime import datetime
from pathlib import Path

import numpy as np

from reproduction.assumptions import DEFAULT_FIG67_ASSUMPTION_PROFILE, fig67_profile_metadata
from reproduction.fig67 import make_sim_from_profile, paper_t_sub, scenario_devices
from reproduction.core.simulation_v4 import FullSimulationV4


def train_one_model(
    distribution: str,
    scenario: str,
    num_episodes: int,
    total_subframes: int,
    profile: str,
    seed: int,
    early_stop_patience: int = 3,
    eval_window: int = 50,
    fidelity_rl: bool = False,
) -> str:
    """Train and save a CMA-PPO agent for one (distribution, scenario) pair.

    fidelity_rl=False (默认, 校准轨): 场景自适应物理层 (Full SIC) + 当前 PPO 配置
        (GAE/全局critic/50步批量), 模型存至 artifacts/legacy_5g/models/cmappo_{scenario}_{dist}.pt.
    fidelity_rl=True (忠实轨): 论文字面统一物理层 (paper_eta d^-4(R71 Table III
        η=4)/all_fail/full_sic/collision_only(R68e)/polling=4.0, 不分场景) +
        Algorithm 4 字面 RL (per-agent V^i, Eq.20 return-baseline 优势(R68d),
        per-step 更新), 模型存至 artifacts/legacy_5g/models/cmappo_{scenario}_{dist}_fidelity.pt,
        不覆盖生产模型. PPO 超参 (lr=1e-3/ξ=0.9/clip=0.1) 为 Table III 公开值
        (R71 采纳).
    """
    random.seed(seed)
    np.random.seed(seed)
    # R136 (2026-08-29): 补 torch seed —— 此前仅 seed random/np.random,
    # torch 网络初始权重为进程熵随机, 同命令重跑得到不同模型 (图8数值统计内
    # 漂移), 违反 R74A "RL 探针必须 torch.manual_seed" 纪律 (该纪律此前只
    # 覆盖探针工具, 未覆盖本生产训练入口). 与 generate_paper_figures_v2.
    # seed_all 语义对齐; 零影响现有模型/pkl (仅影响未来重训). 登记
    # reproduction/assumptions.py::R136_TRAIN_ENTRY_TORCH_SEED_GAP.
    try:
        import torch

        torch.manual_seed(seed)
    except ImportError:
        pass
    # Build sim with the SAME profile as evaluation (fixes train-eval mismatch)
    sim = make_sim_from_profile(
        scenario_devices(scenario),
        total_subframes,
        distribution,
        scenario,
        paper_t_sub(distribution, scenario),
        profile,
    )
    ppo_config_overrides = None
    model_suffix = ""
    if fidelity_rl:
        from reproduction.entrypoints.generate_paper_figures_v2 import _set_fidelity_params
        _set_fidelity_params(sim.params)
        ppo_config_overrides = {
            "critic_mode": "per_agent",
            # P2b (2026-08-15): Eq.20 return-baseline 读法 A = r̂(s,a) − V(s).
            # A/B 验证 (archive/legacy_5g/tools/p2b_eq20_rb_validation.py, beta_light, seed=42):
            #   literal  1340.5→1334.4 (-0.46%, 平坦, adv_mean≈-4 恒负)
            #   rb       1340.5→1511.0 (+6.60%, 上升, adv_mean≈0.2 居零)
            # 字面概率读法 π̃(a|s)∈(0,1) vs V 拟合回报 → A≈−V 与动作无关
            # (P2a adv_pi_corr≈0.04), 结构性无法学习.
            "advantage_mode": "paper_eq20_return_baseline",
            "update_window": 1,
            "batch_size": 1,
            "n_epochs": 1,
            "update_interval": 1,
            # D5 条件性 lr 衰减阈值 5.0 按 GAE 批量尺度设计; per-step 单样本
            # rb 优势 |adv_mean|≈0.2 每步触发 → ~100 步塌到 lr_min 再冻结
            # (P2a 发现). lr 调度属论文未公开细节, 忠实轨关闭.
            "adaptive_lr": False,
        }
        model_suffix = "_fidelity"
    else:
        from reproduction.entrypoints.generate_paper_figures_v2 import _set_calibration_params
        _set_calibration_params(sim.params, scenario)

    sim.params.cmappo_action_projection_mode = "paper_dynamic_repetition"

    print(f"\n{'='*60}")
    print(f"Training CMA-PPO: {distribution}/{scenario}, profile={profile}")
    print(f"  episodes={num_episodes}, subframes={total_subframes}")
    print(f"  early_stop_patience={early_stop_patience}, eval_window={eval_window}")
    print(f"  fidelity_rl={fidelity_rl}")
    print(f"  gb_polling={sim.params.gb_polling_ctus_per_reserved_slot}, "
          f"ctu_allocation={sim.params.ctu_allocation_mode}, "
          f"path_loss={sim.params.path_loss_model}, "
          f"gf_collision={sim.params.gf_collision_mode}, "
          f"gb_sic={sim.params.gb_sic_mode}")
    print(f"  action_projection_mode=paper_dynamic_repetition (3D action space)")
    print(f"{'='*60}")

    sim.run_cma_ppo_training(
        num_episodes=num_episodes,
        total_subframes=total_subframes,
        auto_evaluate=False,
        reward_mode="paper_e2e_deadline",
        action_projection_mode="paper_dynamic_repetition",
        early_stop_patience=early_stop_patience,
        eval_window=eval_window,
        skip_ddqn=True,
        ppo_config_overrides=ppo_config_overrides,
        model_suffix=model_suffix,
    )
    save_path = f"artifacts/legacy_5g/models/cmappo_{scenario}_{distribution}{model_suffix}.pt"
    print(f"\nModel saved: {save_path}")
    metadata_path = Path(f"{save_path}.metadata.json")
    metadata_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "model_path": save_path,
                "distribution": distribution,
                "scenario": scenario,
                "config_track": "fidelity" if fidelity_rl else "calibration",
                "fidelity_rl": fidelity_rl,
                "training_episodes": num_episodes,
                "subframes": total_subframes,
                "seed": seed,
                "reward_mode": "paper_e2e_deadline",
                "action_projection_mode": "paper_dynamic_repetition",
                "generated_at": datetime.now().isoformat(timespec="seconds"),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Training metadata saved: {metadata_path}")
    return save_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Train CMA-PPO with profile alignment")
    parser.add_argument("--episodes", type=int, default=300,
                        help="Training episodes per model (default 300)")
    parser.add_argument("--subframes", type=int, default=1000,
                        help="Subframes per episode (default 1000)")
    parser.add_argument("--profile", default=DEFAULT_FIG67_ASSUMPTION_PROFILE)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--scenarios", nargs="+", default=["light", "heavy"])
    parser.add_argument("--distributions", nargs="+", default=["beta", "poisson"])
    parser.add_argument("--early-stop-patience", type=int, default=3,
                        help="Early stop after N windows without improvement (0=disabled, default 3)")
    parser.add_argument("--eval-window", type=int, default=50,
                        help="Early stop evaluation window in episodes (default 50)")
    parser.add_argument("--fidelity-rl", action="store_true",
                        help="忠实轨 RL 预设: 论文字面统一物理层 (paper_eta d^-4/all_fail/"
                             "full_sic/collision_only/polling=4.0) + Algorithm 4 字面 PPO "
                             "(per-agent V^i, Eq.20 return-baseline 优势, per-step 更新); "
                             "模型存 _fidelity 后缀, 不覆盖生产模型")
    args = parser.parse_args()

    os.makedirs("artifacts/legacy_5g/models", exist_ok=True)

    for distribution in args.distributions:
        for scenario in args.scenarios:
            train_one_model(
                distribution=distribution,
                scenario=scenario,
                num_episodes=args.episodes,
                total_subframes=args.subframes,
                profile=args.profile,
                seed=args.seed,
                early_stop_patience=args.early_stop_patience,
                eval_window=args.eval_window,
                fidelity_rl=args.fidelity_rl,
            )

    print(f"\n{'='*60}")
    print("All models trained. Run evaluation:")
    print("  python reproduction/entrypoints/generate_paper_figures_v2.py --mode all --figures 5-12")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
