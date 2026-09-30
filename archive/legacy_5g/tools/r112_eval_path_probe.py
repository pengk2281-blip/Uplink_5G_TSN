"""R112 probe: measure action-flip rate on REAL simulated observations.

A = legacy model + legacy obs order (pre-R110 production state, self-consistent)
B = migrated model + legacy obs order (current eval path state, MISMATCHED)
C = migrated model + paper obs order (correct post-R110 state)

Collects real observation frames from CMAEnvironment.step (which now emits
paper order), inverts to legacy order for A/B, and compares per-agent
argmax actions and logits.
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
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from reproduction.core.simulation_v4 import CMAEnvironment  # noqa: E402
from reproduction.core.system_model_v3 import SystemParameters, ChannelModel, FrameStructure, SICDecoder  # noqa: E402
from reproduction.core.cmappo_v3 import CMAPPOAgent, PPOConfig  # noqa: E402

BACKUP = ROOT / "artifacts/legacy_5g/models" / "backup_pre_r110_obs_order"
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
    agent.load(str(ROOT / "artifacts/legacy_5g/models" / "cmappo_heavy_poisson.pt"))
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


def static_code_site_check():
    """R113: verify every LIVE observation-construction code site builds
    the PAPER order (cc, sc, ic, suc, fail).

    Scans all non-archive .py files for np.array observation blocks that
    reference both 'singleton_ctus' and 'idle_ctus' (and 'collision_ctus'),
    and asserts singleton appears before idle within each block. This
    checks the CODE ITSELF, complementing the model-equivalence probe.
    """
    sites = []
    for py in ROOT.rglob("*.py"):
        rel = py.relative_to(ROOT).as_posix()
        if rel.startswith(("archive/", "extensions/legacy_5g/tools/r110_")) or "backup" in rel:
            continue
        try:
            lines = py.read_text(encoding="utf-8").splitlines()
        except UnicodeDecodeError:
            continue
        for i, line in enumerate(lines):
            if "np.array([" in line:
                block = "\n".join(lines[i:i + 10])
                if ("singleton_ctus" in block and "idle_ctus" in block
                        and "collision_ctus" in block
                        and "failed_flows" in block):
                    order = [k for k in ("collision_ctus", "singleton_ctus",
                                         "idle_ctus", "success_flows",
                                         "failed_flows")
                             if k in block]
                    sites.append((rel, i + 1, order))
    ok = True
    print(f"--- static code-site check (R113): {len(sites)} live obs sites ---")
    for rel, ln, order in sites:
        good = order.index("singleton_ctus") < order.index("idle_ctus")
        ok &= good
        print(f"  {'OK ' if good else 'BAD'} {rel}:{ln}  {' -> '.join(order)}")
    print("STATIC CHECK:", "ALL_PAPER_ORDER" if ok else "LEGACY_ORDER_FOUND")
    return ok


def _obs_perm_matrix():
    # paper (cc, sc, ic, ...) -> legacy (cc, ic, sc, ...): swap idx 1/2 per 5-block
    perm = np.arange(20)
    for b in range(0, 20, 5):
        perm[b + 1], perm[b + 2] = perm[b + 2], perm[b + 1]
    return perm


def _is_permuted_migration(agent_old, agent_new) -> bool:
    """True if agent_new is still the column-permuted migration of agent_old
    (R110 era): first-layer weights of every actor equal the old weights with
    the obs-order permutation applied. False once models were retrained
    (R124/R125) — weights then differ beyond any permutation."""
    perm = torch.tensor(_obs_perm_matrix(), dtype=torch.long)
    with torch.no_grad():
        for a_old, a_new in zip(agent_old.actors, agent_new.actors):
            w_old = a_old.feature_net[0].weight
            w_new = a_new.feature_net[0].weight
            if not torch.equal(w_new[:, perm], w_old):
                return False
    return True


def main():
    static_ok = static_code_site_check()
    paper_obs = collect_real_obs()
    agent_old = CMAPPOAgent(PPOConfig())
    agent_old.load(str(BACKUP / "cmappo_heavy_poisson.pt"))
    agent_new = CMAPPOAgent(PPOConfig())
    agent_new.load(str(ROOT / "artifacts/legacy_5g/models" / "cmappo_heavy_poisson.pt"))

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
    print(f"A vs B (legacy obs on migrated model, BAD state): {flips_B}/{total} = {100*flips_B/total:.1f}%")
    print(f"A vs C (paper obs on migrated model, good state): {flips_C}/{total} = {100*flips_C/total:.1f}%")
    print(f"logit diff A-B: p50={np.median(ld):.3f} max={ld.max():.3f}")
    print()
    # R112-era criterion (flips_C == 0) assumed agent_new was the column-
    # permuted migration of agent_old — bit-equal by construction. Since
    # R124/R125 the production model is RETRAINED from scratch: its argmax
    # actions are unrelated to the pre-R110 backup (independent training
    # runs on a 256-way joint action space), so A-vs-C flips are expected
    # and carry NO obs-order information. Post-retrain, order correctness
    # rests on the static check (all live obs sites, training AND eval,
    # emit paper order). B-vs-C is reported as the order-mismatch impact
    # on the production model (informational).
    retrain_era = not _is_permuted_migration(agent_old, agent_new)
    if retrain_era:
        print("[retrain era] production model is a retrain: A-vs-C vs "
              "pre-R110 backup is informational only (independent runs)")
        print("OVERALL:", "PASS" if static_ok else "FAIL")
    else:
        print("OVERALL:", "PASS" if (static_ok and flips_C == 0) else "FAIL")


if __name__ == "__main__":
    main()
