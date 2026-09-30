"""P92 (2026-08-22): Table III RL hyperparameters A/B probe.

R71 registered a KNOWN deviation: Table III publishes learning rate
0.001, discount factor xi 0.9, PPO clip epsilon 0.1, while reproduction/core/cmappo_v3.py
defaults are 3e-4 / 0.99 / 0.2. Before any adoption (which would require
retraining all 4 calibration + 4 fidelity agents), run a P2b-protocol
A/B at probe scale to check whether the published values remain
learnable under the R68d return-baseline reading of Eq.20.

Protocol (mirrors archive/legacy_5g/tools/p2b_eq20_rb_validation.py exactly except the
varied keys): 30 episodes x 300 subframes, seed=42, light/beta,
fidelity six literal keys + adaptive_lr=False, BOTH arms use
advantage_mode="paper_eq20_return_baseline" (current production
fidelity reading). The ONLY varied variables are lr / gamma / epsilon:

  arm p92a_current : lr=3e-4, gamma=0.99, clip epsilon=0.2  (repro defaults)
  arm p92b_table3  : lr=1e-3,  gamma=0.9,  clip epsilon=0.1  (Table III)

Pre-registered criteria:
  C1 (learnability): arm B late-third episode-reward mean > early-third
     mean (rising curve), i.e. the R68d reading still learns with the
     published hyperparameters at probe scale.
  C2 (no collapse):  arm B final-10 mean >= 0.5 x arm A final-10 mean
     (lr 3.3x larger must not destabilize per-step updates).
  C3 (comparison):   report rise (late-early) and final-10 for both arms;
     adoption candidate only if C1 AND C2 hold and B is not clearly worse.

Note: probe scale follows the P2b precedent; a full adoption decision
requires the full-scale retrain (300ep x 1000sf x 8 models).

Run:    python archive/legacy_5g/tools/p92_rl_hyperparam_ab.py
Output: artifacts/legacy_5g/logs/p92_rl_hyperparam_ab.json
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

# Current production fidelity RL config (R68d reading, six literal keys).
BASE_KEYS = {
    "critic_mode": "per_agent",
    "advantage_mode": "paper_eq20_return_baseline",
    "update_window": 1,
    "batch_size": 1,
    "n_epochs": 1,
    "update_interval": 1,
    "adaptive_lr": False,  # lr schedule is unpublished; held OFF in both arms
}

ARMS = {
    "p92a_current": {  # reproduction defaults (reproduction/core/cmappo_v3.py:36-38)
        "learning_rate": 3e-4,
        "gamma": 0.99,
        "epsilon": 0.2,
    },
    "p92b_table3": {  # Table III published values (R71)
        "learning_rate": 1e-3,
        "gamma": 0.9,
        "epsilon": 0.1,
    },
}


def run_arm(arm_name: str, hyper: dict) -> dict:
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

    overrides = dict(BASE_KEYS)
    overrides.update(hyper)

    result = sim.run_cma_ppo_training(
        num_episodes=EPISODES,
        total_subframes=SUBFRAMES,
        auto_evaluate=False,
        reward_mode="paper_e2e_deadline",
        action_projection_mode="paper_dynamic_repetition",
        early_stop_patience=0,
        skip_ddqn=True,
        ppo_config_overrides=overrides,
        model_suffix=f"_{arm_name}",
    )
    rewards = [float(r) for r in result["cmappo_rewards"]]

    n = len(rewards)
    third = max(n // 3, 1)
    early = float(np.mean(rewards[:third]))
    late = float(np.mean(rewards[-third:]))
    first10 = float(np.mean(rewards[:10]))
    final10 = float(np.mean(rewards[-10:]))
    return {
        "hyperparams": hyper,
        "rewards": rewards,
        "summary": {
            "episodes": n,
            "early_third_mean": early,
            "late_third_mean": late,
            "rise_late_minus_early": late - early,
            "first10_mean": first10,
            "final10_mean": final10,
            "final10_std": float(np.std(rewards[-10:])),
            "best": float(np.max(rewards)),
        },
    }


def main() -> int:
    out = {
        "protocol": {
            "episodes": EPISODES,
            "subframes": SUBFRAMES,
            "seed": SEED,
            "scenario": SCENARIO,
            "distribution": DISTRIBUTION,
            "base_keys": BASE_KEYS,
            "note": (
                "P2b-protocol A/B; both arms share the R68d "
                "return-baseline reading; only lr/gamma/epsilon vary"
            ),
        },
        "arms": {},
        "criteria": {},
        "generated_at": datetime.now().isoformat(timespec="seconds"),
    }

    for arm_name, hyper in ARMS.items():
        print(f"\n########## {arm_name}: {hyper} ##########", flush=True)
        out["arms"][arm_name] = run_arm(arm_name, hyper)
        s = out["arms"][arm_name]["summary"]
        print(f"[{arm_name}] early3rd={s['early_third_mean']:.1f} "
              f"late3rd={s['late_third_mean']:.1f} "
              f"rise={s['rise_late_minus_early']:.1f} "
              f"final10={s['final10_mean']:.1f}", flush=True)

    a = out["arms"]["p92a_current"]["summary"]
    b = out["arms"]["p92b_table3"]["summary"]
    c1 = b["rise_late_minus_early"] > 0
    c2 = b["final10_mean"] >= 0.5 * a["final10_mean"]
    out["criteria"] = {
        "C1_learnability(B rises)": bool(c1),
        "C2_no_collapse(B >= 0.5*A final10)": bool(c2),
        "C3_comparison": {
            "rise_A": a["rise_late_minus_early"],
            "rise_B": b["rise_late_minus_early"],
            "final10_A": a["final10_mean"],
            "final10_B": b["final10_mean"],
            "adoption_candidate": bool(c1 and c2),
        },
    }

    dest = ROOT / "artifacts/legacy_5g/logs" / "p92_rl_hyperparam_ab.json"
    dest.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"\nsaved {dest}")
    print(json.dumps(out["criteria"], indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
