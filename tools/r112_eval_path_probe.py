"""R112 probe: measure action-flip rate on REAL simulated observations.

A = legacy model + legacy obs order (pre-R110 production state, self-consistent)
B = migrated model + legacy obs order (current eval path state, MISMATCHED)
C = migrated model + paper obs order (correct post-R110 state)

Collects real observation frames from CMAEnvironment.step (which now emits
paper order), inverts to legacy order for A/B, and compares per-agent
argmax actions and logits.
"""
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from simulation_v4 import CMAEnvironment  # noqa: E402
from system_model_v3 import SystemParameters, ChannelModel, FrameStructure, SICDecoder  # noqa: E402
from cmappo_v3 import CMAPPOAgent, PPOConfig  # noqa: E402

BACKUP = ROOT / "models" / "backup_pre_r110_obs_order"
N_SUBFRAMES = 500


def collect_real_obs():
    """Run the real env; _compute_observations now emits PAPER order."""
    np.random.seed(42)
    params = SystemParameters()
    params.num_devices = 50000  # heavy: idle/singleton conditional split strongest
    channel = ChannelModel(params)
    frame = FrameStructure(params)
    sic = SICDecoder(params, channel)
    env = CMAEnvironment(params, channel, frame, sic,
                         num_devices=50000, distribution="poisson",
                         total_subframes=N_SUBFRAMES, t_sub=1000,
                         reward_mode="paper_e2e_deadline")
    agent = CMAPPOAgent(PPOConfig())
    agent.load(str(ROOT / "models" / "cmappo_heavy_poisson.pt"))
    obs = env.reset()
    paper_obs = []
    done = False
    while not done:
        paper_obs.append([o.copy() for o in obs])
        actions, _, _ = agent.select_actions(obs, deterministic=True)
        action_dicts = agent.decode_actions(actions)
        obs, reward, done, info = env.step(action_dicts)
    return paper_obs


def to_legacy(o):
    # paper (cc, sc, ic, ...) -> legacy (cc, ic, sc, ...): swap idx 1/2 per 5-block
    perm = np.arange(20)
    for b in range(0, 20, 5):
        perm[b + 1], perm[b + 2] = perm[b + 2], perm[b + 1]
    return o[perm].copy()


def main():
    paper_obs = collect_real_obs()
    agent_old = CMAPPOAgent(PPOConfig())
    agent_old.load(str(BACKUP / "cmappo_heavy_poisson.pt"))
    agent_new = CMAPPOAgent(PPOConfig())
    agent_new.load(str(ROOT / "models" / "cmappo_heavy_poisson.pt"))

    flips_B = 0  # A vs B (current mismatched production state)
    flips_C = 0  # A vs C (correct state)
    total = 0
    logit_diff_B = []
    with torch.no_grad():
        for obs_list in paper_obs:
            for i, o_paper in enumerate(obs_list):
                o_legacy = to_legacy(o_paper)
                t_paper = torch.tensor(o_paper).unsqueeze(0)
                t_legacy = torch.tensor(o_legacy).unsqueeze(0)
                a_A = int(agent_old.actors[i](t_legacy).argmax())
                a_B = int(agent_new.actors[i](t_legacy).argmax())
                a_C = int(agent_new.actors[i](t_paper).argmax())
                flips_B += int(a_A != a_B)
                flips_C += int(a_A != a_C)
                lb = float((agent_old.actors[i](t_legacy) -
                            agent_new.actors[i](t_legacy)).abs().max())
                logit_diff_B.append(lb)
                total += 1
    ld = np.array(logit_diff_B)
    print(f"observations compared: {total} (4 agents x {len(paper_obs)} subframes)")
    print(f"A vs B (mismatched, current eval state): {flips_B}/{total} = {100*flips_B/total:.1f}%")
    print(f"A vs C (correct paper-order state)     : {flips_C}/{total} = {100*flips_C/total:.1f}%")
    print(f"logit diff A-B: p50={np.median(ld):.3f} max={ld.max():.3f}")


if __name__ == "__main__":
    main()
