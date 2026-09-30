"""P95 (2026-08-22): R74a probe — windowed adaptive-lr for the per-step
fidelity track, without touching production code.

TENSION (R74): paper L2332-2338 explicitly credits CMA-PPO's faster
convergence with adjusting the learning rate at each iteration
("decreasing the learning rate when the updated policy approximates the
local optimal solution"). The fidelity track disables adaptive_lr because
P2a showed the D5 per-update threshold (5.0, designed for GAE batch
scale) triggers every step in per-step return-baseline mode (|adv|~0.2),
collapsing lr to lr_min in ~100 steps.

This probe implements the paper's CONDITIONAL semantics at the right
SCALE via a subclass (production code untouched, simulation_v4.CMAPPOAgent
monkeypatched in-process only):

  WindowedAdaptiveAgent._apply_adaptive_lr:
    - accumulate per-update |adv_mean| into a rolling window (200 updates)
    - reference scale = mean of the first 500 updates (early-training)
    - at each window boundary: if window_mean < 0.5 x reference
      ("policy approximates the local optimum": advantage signal halved)
      -> lr *= 0.95 (floor lr_min); else keep lr
    - never checks single samples -> no per-step noise collapse

CONTROL ARM: p92b_table3 from artifacts/legacy_5g/logs/p92_rl_hyperparam_ab.json — identical
protocol (30ep x 300sf, seed=42, light/beta, six literal keys + rb
reading + lr=1e-3/gamma=0.9/clip=0.1, adaptive off). Only this arm's
adaptive rule differs.

Pre-registered criteria:
  C1 learnability: rise (late3rd - early3rd) > 0
  C2 no harm:      final10 >= 0.9 x control final10 (1398.0)
  C3 mechanism active: >= 1 decay event AND final_lr <= 0.9 x 1e-3
                      AND final_lr > 5 x lr_min (decayed, not collapsed)

Run:    python archive/legacy_5g/tools/p95_adaptive_lr_windowed.py
Output: artifacts/legacy_5g/logs/p95_adaptive_lr_windowed.json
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
from collections import deque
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

WINDOW = 200          # per-update |adv_mean| rolling window
REF_UPDATES = 500     # early-training reference scale
REF_RATIO = 0.5       # decay when window mean < 50% of reference
DECAY = 0.95

BASE_KEYS = {
    "critic_mode": "per_agent",
    "advantage_mode": "paper_eq20_return_baseline",
    "update_window": 1,
    "batch_size": 1,
    "n_epochs": 1,
    "update_interval": 1,
    # lr/gamma/epsilon now come from the R71 Table III defaults (1e-3/0.9/0.1)
    "adaptive_lr": True,  # handled by the subclass below (windowed rule)
}


def build_subclass():
    from reproduction.core.cmappo_v3 import CMAPPOAgent

    class WindowedAdaptiveAgent(CMAPPOAgent):
        """R74a candidate: episode-scale conditional lr decay (probe only)."""

        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            self._p95_win = deque(maxlen=WINDOW)
            self._p95_ref_sum = 0.0
            self._p95_ref_n = 0
            self._p95_calls = 0
            self._p95_decays = 0
            self._p95_lr_hist = []
            self._p95_adv_hist = []

        def _apply_adaptive_lr(self, gae_advantages) -> None:
            import torch
            with torch.no_grad():
                adv_mean = float(gae_advantages.abs().mean().item())
            self._p95_calls += 1
            self._p95_win.append(adv_mean)
            if self._p95_ref_n < REF_UPDATES:
                self._p95_ref_sum += adv_mean
                self._p95_ref_n += 1
                reference = None  # warm-up: never decay before reference is set
            else:
                reference = self._p95_ref_sum / self._p95_ref_n

            if (reference is not None
                    and self._p95_calls % WINDOW == 0
                    and len(self._p95_win) == WINDOW):
                if float(np.mean(self._p95_win)) < REF_RATIO * reference:
                    self._current_lr = max(self.config.lr_min,
                                           self._current_lr * DECAY)
                    self._p95_decays += 1

            self._p95_lr_hist.append(self._current_lr)
            if self._p95_calls % 100 == 0:
                self._p95_adv_hist.append(round(float(np.mean(self._p95_win)), 4))

            for opt in self.actor_optimizers:
                for pg in opt.param_groups:
                    pg["lr"] = self._current_lr
            critic_opts = (self.critic_optimizers if self.critics is not None
                           else [self.critic_optimizer])
            for opt in critic_opts:
                for pg in opt.param_groups:
                    pg["lr"] = self._current_lr

    return WindowedAdaptiveAgent


def main() -> int:
    from reproduction.core import simulation_v4
    simulation_v4.CMAPPOAgent = build_subclass()  # in-process patch only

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

    result = sim.run_cma_ppo_training(
        num_episodes=EPISODES,
        total_subframes=SUBFRAMES,
        auto_evaluate=False,
        reward_mode="paper_e2e_deadline",
        action_projection_mode="paper_dynamic_repetition",
        early_stop_patience=0,
        skip_ddqn=True,
        ppo_config_overrides=dict(BASE_KEYS),
        model_suffix="_p95_windowed_adaptive",
    )
    rewards = [float(r) for r in result["cmappo_rewards"]]
    agent = result["cmappo_agent"]

    n = len(rewards)
    third = max(n // 3, 1)
    summary = {
        "episodes": n,
        "early_third_mean": round(float(np.mean(rewards[:third])), 1),
        "late_third_mean": round(float(np.mean(rewards[-third:])), 1),
        "rise": round(float(np.mean(rewards[-third:]) - np.mean(rewards[:third])), 1),
        "final10_mean": round(float(np.mean(rewards[-10:])), 1),
        "best": round(float(np.max(rewards)), 1),
    }

    ctrl = json.load(open(ROOT / "artifacts/legacy_5g/logs" / "p92_rl_hyperparam_ab.json",
                          encoding="utf-8"))["arms"]["p92b_table3"]["summary"]
    decays = agent._p95_decays
    final_lr = agent._p95_lr_hist[-1] if agent._p95_lr_hist else None
    c1 = summary["rise"] > 0
    c2 = summary["final10_mean"] >= 0.9 * ctrl["final10_mean"]
    c3 = decays >= 1 and final_lr is not None and \
        final_lr <= 0.9 * 1e-3 and final_lr > 5 * 1e-5

    out = {
        "protocol": {
            "episodes": EPISODES, "subframes": SUBFRAMES, "seed": SEED,
            "scenario": SCENARIO, "distribution": DISTRIBUTION,
            "base_keys": BASE_KEYS,
            "window_rule": {"WINDOW": WINDOW, "REF_UPDATES": REF_UPDATES,
                            "REF_RATIO": REF_RATIO, "DECAY": DECAY},
            "control": "p92b_table3 (same protocol, adaptive off)",
        },
        "summary": summary,
        "adaptive_diagnostics": {
            "lr_calls": agent._p95_calls,
            "decay_events": decays,
            "final_lr": final_lr,
            "initial_lr": agent._p95_lr_hist[0] if agent._p95_lr_hist else None,
            "adv_window_means_sample": agent._p95_adv_hist[:30],
        },
        "control_p92b": ctrl,
        "criteria": {
            "C1_learnability": bool(c1),
            "C2_no_harm(final10 >= 0.9x ctrl)": bool(c2),
            "C3_mechanism_active": bool(c3),
            "OVERALL": bool(c1 and c2 and c3),
        },
        "generated_at": datetime.now().isoformat(timespec="seconds"),
    }
    dest = ROOT / "artifacts/legacy_5g/logs" / "p95_adaptive_lr_windowed.json"
    dest.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps({"summary": summary,
                      "adaptive": out["adaptive_diagnostics"],
                      "criteria": out["criteria"]}, indent=1))
    print(f"saved {dest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
