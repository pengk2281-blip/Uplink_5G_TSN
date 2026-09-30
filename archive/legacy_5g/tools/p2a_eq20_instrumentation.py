"""P2a 诊断 (2026-08-15): Eq.20 字面优势的尺度病理插桩.

假设 (待验证): 论文 Eq.20 字面 A = π̃(a|s) − V(s) 中 π̃ ∈ (0,1) 是动作概率,
而 V 拟合折扣回报 (量级 >> 1), 故 A ≈ −V(s) 与动作无关 → per-step 模式
(batch_size=1) 下策略无差分梯度 → 训练曲线平坦 (fidelity stage2 实测
ep1 25035 → ep250 24507).

对照设计 (除优势计算外全部相同, 忠实六键: per_agent critic / per-step
update_window=1 / batch_size=1 / n_epochs=1 / update_interval=1):
  arm A: advantage_mode="paper_eq20"  (字面, 病理候选)
  arm B: advantage_mode="gae"          (标准优势, 学习信号对照)

判据:
  1. arm A 的 |adv_std|/|adv_mean| 与 adv_pi_corr≈0 → A 与动作无关
  2. arm A 的 ratio0 漂移无方向性 / 熵无下降 → 无学习
  3. arm B 曲线上升 → 环境本身可学习, 病灶在 Eq.20 读法

运行: C:/Users/KPP/miniconda3/envs/myenv/python.exe archive/legacy_5g/tools/p2a_eq20_instrumentation.py
输出: artifacts/legacy_5g/logs/p2a_eq20_instrumentation.json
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

EPISODES = 8
SUBFRAMES = 200
SEED = 42
SCENARIO = "light"
DISTRIBUTION = "beta"

FIDELITY_KEYS = {
    "critic_mode": "per_agent",
    "update_window": 1,
    "batch_size": 1,
    "n_epochs": 1,
    "update_interval": 1,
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
        model_suffix=f"_p2a_{advantage_mode}",
    )
    rewards = list(result.get("cmappo_rewards", []))
    return {"advantage_mode": advantage_mode, "rewards": rewards, "diag": diag}


def summarize(arm: dict) -> dict:
    diag = arm["diag"]
    rewards = arm["rewards"]
    n = len(diag)
    if n == 0:
        return {"error": "no diag entries"}

    def col(key):
        vals = [d[key] for d in diag if d.get(key) is not None]
        return vals

    v = col("v_mean")
    pi = col("pi_mean")
    adv_mean = col("adv_mean")
    adv_std = col("adv_std")
    corr = col("adv_pi_corr")
    grad = col("grad_norm0")
    ratio = col("ratio0")

    def stats(vals):
        if not vals:
            return None
        k = max(1, len(vals) // 4)
        return {
            "first_quartile": float(np.mean(vals[:k])),
            "mean": float(np.mean(vals)),
            "last_quartile": float(np.mean(vals[-k:])),
            "min": float(np.min(vals)),
            "max": float(np.max(vals)),
        }

    first_ep = float(np.mean(rewards[:2])) if len(rewards) >= 2 else None
    last_ep = float(np.mean(rewards[-2:])) if len(rewards) >= 2 else None
    return {
        "n_updates": n,
        "v_mean": stats(v),
        "pi_mean": stats(pi),
        "adv_mean": stats(adv_mean),
        "adv_std": stats(adv_std),
        "adv_pi_corr": stats(corr),
        "grad_norm0": stats(grad),
        "ratio0": stats(ratio),
        "reward_first2": first_ep,
        "reward_last2": last_ep,
        "reward_delta": (last_ep - first_ep) if first_ep is not None else None,
    }


def main() -> int:
    print("=" * 72)
    print(f"P2a Eq.20 instrumentation: {EPISODES}ep x {SUBFRAMES}sf, "
          f"{DISTRIBUTION}_{SCENARIO}, seed={SEED}")
    print("=" * 72)
    payload = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "episodes": EPISODES,
        "subframes": SUBFRAMES,
        "seed": SEED,
        "scenario": f"{DISTRIBUTION}_{SCENARIO}",
        "arms": {},
    }
    for mode in ("paper_eq20", "gae"):
        print(f"\n----- arm: {mode} -----", flush=True)
        arm = run_arm(mode)
        payload["arms"][mode] = {
            "rewards": arm["rewards"],
            "summary": summarize(arm),
        }

    out = ROOT / "artifacts/legacy_5g/logs" / "p2a_eq20_instrumentation.json"
    out.write_text(json.dumps(payload, indent=1, ensure_ascii=False),
                   encoding="utf-8")

    print("\n" + "=" * 72)
    for mode, arm in payload["arms"].items():
        s = arm["summary"]
        print(f"[{mode}] reward {s.get('reward_first2')} -> "
              f"{s.get('reward_last2')} (delta {s.get('reward_delta')})")
        print(f"  v_mean={s.get('v_mean')}")
        print(f"  pi_mean={s.get('pi_mean')}")
        print(f"  adv_mean={s.get('adv_mean')}")
        print(f"  adv_std={s.get('adv_std')}")
        print(f"  adv_pi_corr={s.get('adv_pi_corr')}")
        print(f"  grad_norm0={s.get('grad_norm0')}")
        print(f"  ratio0={s.get('ratio0')}")
    print(f"\nsaved: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
