"""P2b 验证 (2026-08-15): Eq.20 return-baseline 读法能否让字面 per-step
CMA-PPO 真正学习.

A/B 同规模对照 (除 advantage_mode 外全部相同, 忠实六键 per-step):
  arm literal: advantage_mode="paper_eq20"                (概率读法, 病理)
  arm rb:      advantage_mode="paper_eq20_return_baseline" (回报读法, P2b)

判据:
  1. rb 的 episode 奖励曲线上升 (后1/3 均值 > 前1/3 均值), literal 平坦
  2. rb 的 diag: adv_std>0, ratio 有方向性漂移, 熵下降
  3. 环境与更新管线不变 → 差异全部来自 Eq.20 读法

运行: C:/Users/KPP/miniconda3/envs/myenv/python.exe archive/legacy_5g/tools/p2b_eq20_rb_validation.py
输出: artifacts/legacy_5g/logs/p2b_eq20_rb_validation.json
"""
from __future__ import annotations

import sys as _repo_sys
from pathlib import Path as _RepoPath
_REPO_ROOT = _RepoPath(__file__).resolve().parents[3]
for _path in (_REPO_ROOT, _REPO_ROOT / "extensions/legacy_5g/tools", _REPO_ROOT / "archive/legacy_5g/tools"):
    if str(_path) not in _repo_sys.path:
        _repo_sys.path.insert(0, str(_path))
from extensions.legacy_5g.paths import tool_path

import json
import random
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from reproduction.assumptions import DEFAULT_FIG67_ASSUMPTION_PROFILE
from reproduction.fig67 import make_sim_from_profile, paper_t_sub, scenario_devices

EPISODES = 30
SUBFRAMES = 300
SEED = 42
SCENARIO = "light"
DISTRIBUTION = "beta"

FIDELITY_KEYS = {
    "critic_mode": "per_agent",
    "update_window": 1,
    "batch_size": 1,
    "n_epochs": 1,
    "update_interval": 1,
    # P2a 发现 (2026-08-15): D5 条件性 lr 衰减 (|adv_mean|<5 → *0.95) 在
    # per-step 单样本模式下每步触发, ~100 步后 lr 塌缩到 lr_min, 两臂同被
    # 冻结. lr 调度属论文未公开细节 (自由选择), 此处两臂同关以隔离
    # "Eq.20 读法" 这唯一变量.
    "adaptive_lr": False,
}


def run_arm(advantage_mode: str) -> dict:
    from reproduction.entrypoints.generate_paper_figures_v2 import _set_fidelity_params

    random.seed(SEED)
    np.random.seed(SEED)
    sim = make_sim_from_profile(
        scenario_devices(SCENARIO), SUBFRAMES, DISTRIBUTION, SCENARIO,
        paper_t_sub(DISTRIBUTION, SCENARIO),
        DEFAULT_FIG67_ASSUMPTION_PROFILE,
    )
    _set_fidelity_params(sim.params)
    sim.params.cmappo_action_projection_mode = "paper_dynamic_repetition"

    diag: list = []
    overrides = dict(FIDELITY_KEYS)
    overrides["advantage_mode"] = advantage_mode
    overrides["diag_log"] = diag

    result = sim.run_cma_ppo_training(
        num_episodes=EPISODES,
        total_subframes=SUBFRAMES,
        auto_evaluate=False,
        reward_mode="paper_e2e_deadline",
        action_projection_mode="paper_dynamic_repetition",
        early_stop_patience=0,
        skip_ddqn=True,
        ppo_config_overrides=overrides,
        model_suffix=f"_p2b_{advantage_mode}",
    )
    return {
        "rewards": list(result.get("cmappo_rewards", [])),
        "diag": diag,
    }


def curve_summary(rewards: list) -> dict:
    if not rewards:
        return {}
    k = max(1, len(rewards) // 3)
    first = float(np.mean(rewards[:k]))
    last = float(np.mean(rewards[-k:]))
    return {
        "n_episodes": len(rewards),
        "first_third": first,
        "last_third": last,
        "delta": last - first,
        "delta_pct": (last - first) / abs(first) * 100 if first else None,
        "max": float(np.max(rewards)),
    }


def diag_summary(diag: list) -> dict:
    if not diag:
        return {}
    k = max(1, len(diag) // 3)
    out = {}
    for key in ("adv_std", "adv_mean", "ratio0", "grad_norm0"):
        vals = [d[key] for d in diag if d.get(key) is not None]
        if vals:
            out[key] = {
                "first_third": float(np.mean(vals[:k])),
                "last_third": float(np.mean(vals[-k:])),
            }
    entropy_ratio = [d for d in diag]
    return out


def main() -> int:
    print("=" * 72)
    print(f"P2b Eq.20 return-baseline validation: {EPISODES}ep x "
          f"{SUBFRAMES}sf, {DISTRIBUTION}_{SCENARIO}, seed={SEED}")
    print("=" * 72)
    payload = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "episodes": EPISODES,
        "subframes": SUBFRAMES,
        "seed": SEED,
        "scenario": f"{DISTRIBUTION}_{SCENARIO}",
        "arms": {},
    }
    for mode in ("paper_eq20", "paper_eq20_return_baseline"):
        print(f"\n----- arm: {mode} -----", flush=True)
        arm = run_arm(mode)
        payload["arms"][mode] = {
            "rewards": arm["rewards"],
            "curve": curve_summary(arm["rewards"]),
            "diag": diag_summary(arm["diag"]),
        }

    out = ROOT / "artifacts/legacy_5g/logs" / "p2b_eq20_rb_validation.json"
    out.write_text(json.dumps(payload, indent=1, ensure_ascii=False),
                   encoding="utf-8")

    print("\n" + "=" * 72)
    for mode, arm in payload["arms"].items():
        c = arm["curve"]
        print(f"[{mode}] {c.get('first_third'):.1f} -> {c.get('last_third'):.1f} "
              f"(delta {c.get('delta'):+.1f}, {c.get('delta_pct'):+.2f}%)")
        print(f"  diag: {arm['diag']}")
    print(f"\nsaved: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
