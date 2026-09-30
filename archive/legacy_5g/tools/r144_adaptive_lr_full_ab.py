"""R144 (2026-08-31): R74a full-scale paired A/B — windowed adaptive-lr on
the fidelity track, torch.manual_seed pinned in BOTH arms (R136 纪律).

TENSION (R74/R134): paper L2331-2339 公开 CMA-PPO 学习率机制（每迭代调整、
接近局部最优时降低学习率）。忠实轨 per-step 模式下 D5 阈值 5.0 与 |adv|
尺度（P95 实测窗口均值 1.15-2.08）不匹配（P2a），每步触发 -> ~100 步塌到
lr_min（P2a 插桩发现），故忠实轨 adaptive_lr=False（R68d 登记）。R74a
队列：按 per-step 优势尺度重新设计条件衰减（P95 窗口规则），做
torch.manual_seed 双臂全尺度配对 A/B（300ep x 1000sf）。

ARM CONTROL : 生产忠实轨配置 adaptive_lr=False（reproduction/entrypoints/train_cmappo_aligned.py
              --fidelity-rl 六键 + R71 Table III 超参 lr=1e-3/gamma=0.9/clip=0.1）。
ARM WINDOWED: 同配置 + adaptive_lr=True + P95 窗口规则（rolling 200-update
              |adv| mean < 0.5x 早期 500-update 参考 -> lr x0.95，下限 lr_min）。

PAIRING: 每臂独立 seed_all(SEED)（random/np/torch，R136 语义，先于 make_sim），
窗口规则零 RNG 消耗 -> 两臂环境/初始权重/前 500 次更新逐位一致。配对自检：
两臂 training_stats actor_loss/critic_loss/entropy 前 500 项逐位相等 +
两臂 episode rewards 首次分叉点报告。

PRE-REGISTERED CRITERIA (beta_light, 300ep x 1000sf, seed=42):
  C1 mechanism active: windowed decay_events >= 1 AND final_lr <= 0.9e-3
                        AND final_lr > 5 x lr_min (已衰减且未塌缩)
  C2 no harm:           windowed final10 >= 0.9 x control final10
  C3 paper direction:   windowed final10 >= control final10 (论文: 收敛后
                        reward 更大); 附加参考 C3_relaxed (>= 0.98x)
  OVERALL = C1 and C2 and C3

Run:    python archive/legacy_5g/tools/r144_adaptive_lr_full_ab.py [--smoke]
Output: artifacts/legacy_5g/logs/r144_adaptive_lr_full_ab.json / artifacts/legacy_5g/logs/r144_smoke.json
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
import sys
from collections import deque
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from reproduction.assumptions import DEFAULT_FIG67_ASSUMPTION_PROFILE
from reproduction.fig67 import make_sim_from_profile, paper_t_sub, scenario_devices

SCENARIO = "light"
DISTRIBUTION = "beta"
SEED = 42

WINDOW = 200          # per-update |adv_mean| rolling window
REF_UPDATES = 500     # early-training reference scale
REF_RATIO = 0.5       # decay when window mean < 50% of reference
DECAY = 0.95

# 生产忠实轨六键 (reproduction/entrypoints/train_cmappo_aligned.py L74-90), adaptive_lr 按臂覆盖
FIDELITY_KEYS = {
    "critic_mode": "per_agent",
    "advantage_mode": "paper_eq20_return_baseline",
    "update_window": 1,
    "batch_size": 1,
    "n_epochs": 1,
    "update_interval": 1,
}


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
    except ImportError:
        pass


def build_windowed_class():
    from reproduction.core.cmappo_v3 import CMAPPOAgent

    class WindowedAdaptiveAgent(CMAPPOAgent):
        """R74a candidate: windowed conditional lr decay (probe only)."""

        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            self._r144_win = deque(maxlen=WINDOW)
            self._r144_ref_sum = 0.0
            self._r144_ref_n = 0
            self._r144_calls = 0
            self._r144_decays = 0
            self._r144_first_decay_update = None
            self._r144_lr_hist = []
            self._r144_adv_hist = []

        def _apply_adaptive_lr(self, gae_advantages) -> None:
            import torch
            with torch.no_grad():
                adv_mean = float(gae_advantages.abs().mean().item())
            self._r144_calls += 1
            self._r144_win.append(adv_mean)
            if self._r144_ref_n < REF_UPDATES:
                self._r144_ref_sum += adv_mean
                self._r144_ref_n += 1
                reference = None  # warm-up: never decay before reference is set
            else:
                reference = self._r144_ref_sum / self._r144_ref_n

            if (reference is not None
                    and self._r144_calls % WINDOW == 0
                    and len(self._r144_win) == WINDOW):
                if float(np.mean(self._r144_win)) < REF_RATIO * reference:
                    self._current_lr = max(self.config.lr_min,
                                           self._current_lr * DECAY)
                    self._r144_decays += 1
                    if self._r144_first_decay_update is None:
                        self._r144_first_decay_update = self._r144_calls

            self._r144_lr_hist.append(self._current_lr)
            if self._r144_calls % 100 == 0:
                self._r144_adv_hist.append(round(float(np.mean(self._r144_win)), 4))

            for opt in self.actor_optimizers:
                for pg in opt.param_groups:
                    pg["lr"] = self._current_lr
            critic_opts = (self.critic_optimizers if self.critics is not None
                           else [self.critic_optimizer])
            for opt in critic_opts:
                for pg in opt.param_groups:
                    pg["lr"] = self._current_lr

    return WindowedAdaptiveAgent


def run_arm(arm_name: str, episodes: int, subframes: int,
            windowed_class) -> dict:
    from reproduction.core import simulation_v4
    from reproduction.entrypoints.generate_paper_figures_v2 import _set_fidelity_params

    original = simulation_v4.CMAPPOAgent
    simulation_v4.CMAPPOAgent = windowed_class if windowed_class is not None \
        else original

    seed_all(SEED)  # R136: torch seed 先于 make_sim 与 agent 构造
    sim = make_sim_from_profile(
        scenario_devices(SCENARIO), subframes, DISTRIBUTION, SCENARIO,
        paper_t_sub(DISTRIBUTION, SCENARIO),
        DEFAULT_FIG67_ASSUMPTION_PROFILE,  # = "paper_public" (R124 同源)
    )
    _set_fidelity_params(sim.params)
    sim.params.cmappo_action_projection_mode = "paper_dynamic_repetition"

    keys = dict(FIDELITY_KEYS)
    keys["adaptive_lr"] = windowed_class is not None

    result = sim.run_cma_ppo_training(
        num_episodes=episodes,
        total_subframes=subframes,
        auto_evaluate=False,
        reward_mode="paper_e2e_deadline",
        action_projection_mode="paper_dynamic_repetition",
        early_stop_patience=0,  # 双臂禁用早停，避免截断窗口规则表达
        skip_ddqn=True,
        ppo_config_overrides=keys,
        model_suffix=f"_r144_{arm_name}",
    )
    return {
        "rewards": [float(r) for r in result["cmappo_rewards"]],
        "stats": result.get("training_stats", {}),
        "agent": result["cmappo_agent"],
    }


def summarize(rewards: list[float]) -> dict:
    n = len(rewards)
    third = max(n // 3, 1)
    return {
        "episodes": n,
        "early_third_mean": round(float(np.mean(rewards[:third])), 1),
        "late_third_mean": round(float(np.mean(rewards[-third:])), 1),
        "rise": round(float(np.mean(rewards[-third:]) - np.mean(rewards[:third])), 1),
        "final10_mean": round(float(np.mean(rewards[-10:])), 1),
        "best": round(float(np.max(rewards)), 1),
    }


def pairing_check(ctrl_stats: dict, win_stats: dict,
                  ctrl_rewards: list, win_rewards: list, prefix: int) -> dict:
    keys = ["actor_loss", "critic_loss", "entropy"]
    identical = True
    mismatches = {}
    for key in keys:
        a = ctrl_stats.get(key, [])[:prefix]
        b = win_stats.get(key, [])[:prefix]
        if len(a) != len(b):
            identical = False
            mismatches[key] = {"len_a": len(a), "len_b": len(b)}
            continue
        n_diff = sum(1 for x, y in zip(a, b) if x != y)
        if n_diff:
            identical = False
            mismatches[key] = {"n_diff_prefix": n_diff, "first_diff_idx": next(
                i for i, (x, y) in enumerate(zip(a, b)) if x != y)}
    first_div_ep = None
    for i, (x, y) in enumerate(zip(ctrl_rewards, win_rewards)):
        if x != y:
            first_div_ep = i
            break
    return {
        "keys": keys,
        "prefix": prefix,
        "identical": bool(identical),
        "mismatches": mismatches,
        "first_divergence_episode": first_div_ep,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    episodes = 5 if args.smoke else 300
    subframes = 300 if args.smoke else 1000
    out_name = "r144_smoke.json" if args.smoke else "r144_adaptive_lr_full_ab.json"

    print(f"R144 A/B: {DISTRIBUTION}/{SCENARIO}, {episodes}ep x {subframes}sf, "
          f"seed={SEED}, arms=control(windowed-off) vs windowed-on")
    win_cls = build_windowed_class()

    ctrl = run_arm("control", episodes, subframes, None)
    print(f"[control] done: final10={summarize(ctrl['rewards'])['final10_mean']}")
    win = run_arm("windowed", episodes, subframes, win_cls)
    print(f"[windowed] done: final10={summarize(win['rewards'])['final10_mean']}")

    pair = pairing_check(ctrl["stats"], win["stats"], ctrl["rewards"],
                         win["rewards"], prefix=min(500, episodes * subframes))

    ctrl_sum = summarize(ctrl["rewards"])
    win_sum = summarize(win["rewards"])
    agent = win["agent"]
    decays = agent._r144_decays
    final_lr = agent._r144_lr_hist[-1] if agent._r144_lr_hist else None
    first_decay = agent._r144_first_decay_update

    c1 = decays >= 1 and final_lr is not None and \
        final_lr <= 0.9 * 1e-3 and final_lr > 5 * 1e-5
    c2 = win_sum["final10_mean"] >= 0.9 * ctrl_sum["final10_mean"]
    c3 = win_sum["final10_mean"] >= ctrl_sum["final10_mean"]
    c3_relaxed = win_sum["final10_mean"] >= 0.98 * ctrl_sum["final10_mean"]
    criteria = {
        "C1_mechanism_active": bool(c1),
        "C2_no_harm(final10 >= 0.9x ctrl)": bool(c2),
        "C3_paper_direction(final10 >= ctrl)": bool(c3),
        "C3_relaxed(final10 >= 0.98x ctrl)": bool(c3_relaxed),
        "OVERALL": bool(c1 and c2 and c3),
    }

    out = {
        "protocol": {
            "episodes": episodes, "subframes": subframes, "seed": SEED,
            "scenario": SCENARIO, "distribution": DISTRIBUTION,
            "profile": DEFAULT_FIG67_ASSUMPTION_PROFILE,
            "base_keys": FIDELITY_KEYS,
            "window_rule": {"WINDOW": WINDOW, "REF_UPDATES": REF_UPDATES,
                            "REF_RATIO": REF_RATIO, "DECAY": DECAY,
                            "lr_min": 1e-5},
            "control": "fidelity production config, adaptive_lr=False",
            "smoke": bool(args.smoke),
        },
        "pairing_check": pair,
        "control": {"summary": ctrl_sum,
                    "episode_rewards": ctrl["rewards"]},
        "windowed": {
            "summary": win_sum,
            "episode_rewards": win["rewards"],
            "adaptive_diagnostics": {
                "lr_calls": agent._r144_calls,
                "decay_events": decays,
                "first_decay_update": first_decay,
                "final_lr": final_lr,
                "initial_lr": agent._r144_lr_hist[0] if agent._r144_lr_hist else None,
                "adv_window_means_sample": agent._r144_adv_hist[:60],
            },
        },
        "criteria": criteria,
        "generated_at": datetime.now().isoformat(timespec="seconds"),
    }
    dest = ROOT / "artifacts/legacy_5g/logs" / out_name
    dest.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps({"control": ctrl_sum, "windowed": win_sum,
                      "pairing": {k: pair[k] for k in ("identical", "first_divergence_episode")},
                      "adaptive": out["windowed"]["adaptive_diagnostics"],
                      "criteria": criteria}, indent=1))
    print(f"saved {dest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
