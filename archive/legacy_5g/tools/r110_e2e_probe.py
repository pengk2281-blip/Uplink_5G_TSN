"""R110 end-to-end probe: legacy obs order + original model vs paper obs
order + migrated model, same seed, real CMAEnvironment loop.

Path A: monkeypatch CMAEnvironment._compute_observations to emit the
        LEGACY order (cc, ic, sc, suc, fail) and load the pre-migration
        backup checkpoint.
Path B: run the current (paper-order) code and load the migrated
        checkpoint.

Both paths share identical RNG seeding and identical agent call pattern.
If per-subframe rewards and per-subframe success counts are bitwise
identical, the migration provably does not change experiment results.
"""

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

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from reproduction.core import simulation_v4 as sim4  # noqa: E402
from reproduction.core.simulation_v4 import CMAEnvironment  # noqa: E402
from reproduction.core.system_model_v3 import SystemParameters, ChannelModel, FrameStructure, SICDecoder  # noqa: E402
from reproduction.core.cmappo_v3 import CMAPPOAgent, PPOConfig  # noqa: E402

BACKUP = ROOT / "artifacts/legacy_5g/models" / "backup_pre_r110_obs_order"
MIGRATED = ROOT / "artifacts/legacy_5g/models"

N_SUBFRAMES = 300


def run_track(model_path: Path, legacy_order: bool, deterministic: bool) -> dict:
    np.random.seed(42)

    orig = CMAEnvironment._compute_observations

    if legacy_order:
        def legacy_obs(self, stats_5g, success_count, total_flows, cg_stats=None):
            obs = orig(self, stats_5g, success_count, total_flows, cg_stats)
            # paper (cc, sc, ic, ...) -> legacy (cc, ic, sc, ...): swap idx 1/2
            return [o[[0, 2, 1, 3, 4]].copy() for o in obs]
        CMAEnvironment._compute_observations = legacy_obs

    try:
        params = SystemParameters()
        params.num_devices = 10000
        channel = ChannelModel(params)
        frame = FrameStructure(params)
        sic = SICDecoder(params, channel)
        env = CMAEnvironment(
            params, channel, frame, sic,
            num_devices=10000, distribution="beta",
            total_subframes=N_SUBFRAMES, t_sub=1000,
            reward_mode="paper_e2e_deadline",
        )
        agent = CMAPPOAgent(PPOConfig())
        agent.load(str(model_path))

        obs = env.reset()
        rewards, successes = [], []
        done = False
        while not done:
            actions, _, _ = agent.select_actions(obs, deterministic=deterministic)
            action_dicts = agent.decode_actions(actions)
            obs, reward, done, info = env.step(action_dicts)
            rewards.append(reward)
            successes.append(int(info.get("success_5g", -1)) if info else -1)
        return {"rewards": rewards, "successes": successes}
    finally:
        CMAEnvironment._compute_observations = orig


def compare(deterministic: bool) -> bool:
    a = run_track(BACKUP / "cmappo_light_beta.pt", legacy_order=True,
                  deterministic=deterministic)
    b = run_track(MIGRATED / "cmappo_light_beta.pt", legacy_order=False,
                  deterministic=deterministic)

    ra, rb = np.array(a["rewards"]), np.array(b["rewards"])
    sa, sb = np.array(a["successes"]), np.array(b["successes"])
    mode = "DETERMINISTIC (production eval mode)" if deterministic else "STOCHASTIC (training mode)"
    print(f"--- {mode} ---")
    print(f"subframes: {len(ra)} vs {len(rb)}")
    print(f"reward  identical: {np.array_equal(ra, rb)}  max|diff|={np.abs(ra - rb).max():.3e}")
    print(f"success identical: {np.array_equal(sa, sb)}  max|diff|={np.abs(sa - sb).max():.3e}")
    print(f"total reward A={ra.sum():.6f}  B={rb.sum():.6f}  rel={abs(ra.sum()-rb.sum())/max(ra.sum(),1):.2e}")
    n_diff = int((ra != rb).sum())
    print(f"per-subframe reward mismatches: {n_diff}/{len(ra)}")
    return bool(np.array_equal(ra, rb) and np.array_equal(sa, sb))


def main():
    ok_det = compare(deterministic=True)
    ok_sto = compare(deterministic=False)
    print()
    print("VERDICT deterministic:", "BITWISE_IDENTICAL" if ok_det else "DRIFT")
    print("VERDICT stochastic   :", "BITWISE_IDENTICAL" if ok_sto else "DRIFT")
    return 0 if ok_det else 1


if __name__ == "__main__":
    sys.exit(main())
