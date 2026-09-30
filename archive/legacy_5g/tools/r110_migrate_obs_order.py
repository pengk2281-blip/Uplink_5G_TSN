"""R110: migrate trained CMA-PPO checkpoints to the paper observation order.

Background (R109 audit issue 5, adjudicated against the original PDF p.9):
    paper state  s_tau = {N_cc, N_sc, N_ic, N_suc, N_fail}
    legacy code  obs   = (cc, ic, sc, suc, fail)   # N_ic/N_sc swapped

R110 changed _compute_observations to the paper order. The 8 trained
checkpoints in artifacts/legacy_5g/models/ were trained on the legacy order, so their first
Linear layer input columns must be permuted to stay consistent.

Math: y = W x + b. With the new input x_new = P x_old (P swaps indices 1
and 2 inside every 5-dim block), the identical function is obtained by
W_new = W_old @ P^T (swap the corresponding input *columns* of the first
layer weight). Biases and all deeper layers are permutation-invariant.
This is an EXACT mathematical equivalence, not an approximation — no
retraining is required.

Usage:
    python archive/legacy_5g/tools/r110_migrate_obs_order.py           # migrate + verify
    python archive/legacy_5g/tools/r110_migrate_obs_order.py --verify-only
"""

import sys as _repo_sys
from pathlib import Path as _RepoPath
_REPO_ROOT = _RepoPath(__file__).resolve().parents[3]
for _path in (_REPO_ROOT, _REPO_ROOT / "extensions/legacy_5g/tools", _REPO_ROOT / "archive/legacy_5g/tools"):
    if str(_path) not in _repo_sys.path:
        _repo_sys.path.insert(0, str(_path))
from extensions.legacy_5g.paths import tool_path
import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from reproduction.core.cmappo_v3 import (  # noqa: E402
    CMAPPOAgent, CriticNetwork, LocalCriticNetwork, PPOConfig,
)

MODELS_DIR = ROOT / "artifacts/legacy_5g/models"
BACKUP_DIR = MODELS_DIR / "backup_pre_r110_obs_order"
OBS_ORDER_NEW = "paper_cc_sc_ic_suc_fail"


def build_block_permutation(input_dim: int) -> np.ndarray:
    """Column permutation for one first-layer weight matrix.

    Input layout: blocks of 5 features (per history frame / per agent
    slice). Within every block, swap indices 1 (legacy idle) and 2
    (legacy singleton) so the network consumes the paper order
    (cc, sc, ic, suc, fail).
    """
    if input_dim % 5 != 0:
        raise ValueError(f"input_dim {input_dim} not a multiple of 5")
    perm = np.arange(input_dim)
    for base in range(0, input_dim, 5):
        perm[base + 1], perm[base + 2] = perm[base + 2], perm[base + 1]
    return perm


def permute_state_dict(sd: dict) -> dict:
    """Return a copy of the state dict with feature_net.0.weight columns permuted."""
    key = "feature_net.0.weight"
    if key not in sd:
        raise KeyError(f"expected '{key}' in state dict (keys: {list(sd)[:5]}...)")
    w = sd[key]  # [out, in]
    perm = build_block_permutation(w.shape[1])
    new_sd = dict(sd)
    new_sd[key] = w[:, perm].clone()
    return new_sd


def load_checkpoint(path: Path) -> dict:
    try:
        from torch.serialization import safe_globals
        with safe_globals([PPOConfig]):
            return torch.load(path, map_location="cpu")
    except (ImportError, TypeError):
        return torch.load(path, map_location="cpu", weights_only=False)


def migrate_file(path: Path, do_backup: bool = True) -> dict:
    ckpt = load_checkpoint(path)
    if ckpt.get("obs_order") == OBS_ORDER_NEW:
        return {"file": path.name, "status": "already_migrated"}

    if do_backup:
        BACKUP_DIR.mkdir(exist_ok=True)
        backup_path = BACKUP_DIR / path.name
        if not backup_path.exists():
            shutil.copy2(path, backup_path)

    new_ckpt = {
        "actors": [permute_state_dict(sd) for sd in ckpt["actors"]],
        "config": ckpt["config"],
        "obs_order": OBS_ORDER_NEW,
    }
    if "critics" in ckpt:
        new_ckpt["critics"] = [permute_state_dict(sd) for sd in ckpt["critics"]]
    if "critic" in ckpt:
        new_ckpt["critic"] = permute_state_dict(ckpt["critic"])
    torch.save(new_ckpt, path)

    meta_path = path.with_suffix(".pt.metadata.json")
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        meta["obs_order"] = OBS_ORDER_NEW
        meta["obs_order_migrated_at"] = "2026-08-27"
        meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n",
                             encoding="utf-8")
    return {"file": path.name, "status": "migrated"}


def verify_file(path: Path) -> dict:
    """Exact-equivalence verification: original (legacy order) vs migrated
    (paper order) must produce identical outputs.

    For each actor: logits(legacy_obs) == logits_migrated(permuted_obs).
    For critic(s): V(legacy_obs) == V_migrated(permuted_obs).
    Deterministic actions and stochastic samples (fixed seed) must match.
    """
    from reproduction.core.cmappo_v3 import ActorNetwork

    backup_path = BACKUP_DIR / path.name
    if not backup_path.exists():
        return {"file": path.name, "status": "NO_BACKUP_TO_COMPARE"}
    legacy_ckpt = load_checkpoint(backup_path)
    new_ckpt = load_checkpoint(path)

    config = legacy_ckpt["config"]
    rng = np.random.default_rng(42)
    # Realistic magnitudes: CTU counts 0-26, flow counts 0-3000
    def rand_obs():
        frames = [np.stack([
            rng.integers(0, 27), rng.integers(0, 27),
            rng.integers(0, 27), rng.integers(0, 3000),
            rng.integers(0, 3000)]) for _ in range(4)]
        return np.concatenate(frames).astype(np.float32)

    n_agents = config.num_agents
    legacy_local = [torch.tensor(rand_obs()) for _ in range(n_agents)]
    # paper order = swap idx 1/2 within each 5-block of the legacy vector
    perm = build_block_permutation(20)
    new_local = [l[perm].contiguous() for l in legacy_local]

    report = {"file": path.name, "max_logit_diff": 0.0, "max_value_diff": 0.0,
              "det_action_mismatch": 0, "stoch_action_mismatch": 0}

    with torch.no_grad():
        for i in range(n_agents):
            actor = ActorNetwork(config)
            actor.load_state_dict(legacy_ckpt["actors"][i])
            lo = actor(legacy_local[i].unsqueeze(0))[0]
            actor.load_state_dict(new_ckpt["actors"][i])
            ln = actor(new_local[i].unsqueeze(0))[0]
            report["max_logit_diff"] = max(
                report["max_logit_diff"], float((lo - ln).abs().max()))
            report["det_action_mismatch"] += int(
                lo.argmax().item() != ln.argmax().item())
            g1 = torch.Generator().manual_seed(1234 + i)
            s_old = torch.multinomial(torch.softmax(lo, -1), 1, generator=g1)
            g2 = torch.Generator().manual_seed(1234 + i)
            s_new = torch.multinomial(torch.softmax(ln, -1), 1, generator=g2)
            report["stoch_action_mismatch"] += int(
                s_old.item() != s_new.item())

        if "critic" in legacy_ckpt:
            critic = CriticNetwork(config)
            critic.load_state_dict(legacy_ckpt["critic"])
            v_old = critic(torch.cat(legacy_local).unsqueeze(0))
            critic.load_state_dict(new_ckpt["critic"])
            v_new = critic(torch.cat(new_local).unsqueeze(0))
            report["max_value_diff"] = float((v_old - v_new).abs().max())
        if "critics" in legacy_ckpt:
            for i in range(len(legacy_ckpt["critics"])):
                critic = LocalCriticNetwork(config)
                critic.load_state_dict(legacy_ckpt["critics"][i])
                v_old = critic(legacy_local[i].unsqueeze(0))
                critic.load_state_dict(new_ckpt["critics"][i])
                v_new = critic(new_local[i].unsqueeze(0))
                report["max_value_diff"] = max(
                    report["max_value_diff"],
                    float((v_old - v_new).abs().max()))

    # End-to-end check through the real agent class
    agent_legacy = CMAPPOAgent(config)
    agent_legacy.load(str(backup_path))
    agent_new = CMAPPOAgent(config)
    agent_new.load(str(path))
    with torch.no_grad():
        a_old, _ = agent_legacy.actors[0].get_action(
            legacy_local[0].unsqueeze(0), deterministic=True)
        a_new, _ = agent_new.actors[0].get_action(
            new_local[0].unsqueeze(0), deterministic=True)
        if not torch.equal(a_old, a_new):
            report["det_action_mismatch"] += 1
    report["status"] = "verified"
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()

    targets = sorted(MODELS_DIR.glob("cmappo_*.pt"))
    print(f"Found {len(targets)} checkpoints in artifacts/legacy_5g/models/")
    results = []
    for path in targets:
        if not args.verify_only:
            r = migrate_file(path)
            print(f"  migrate: {r['file']}: {r['status']}")
        v = verify_file(path)
        print(f"  verify : {v['file']}: {v.get('status')} "
              f"logit_diff={v.get('max_logit_diff', float('nan')):.2e} "
              f"value_diff={v.get('max_value_diff', float('nan')):.2e} "
              f"det_mismatch={v.get('det_action_mismatch')} "
              f"stoch_mismatch={v.get('stoch_action_mismatch')}")
        results.append(v)

    out = ROOT / "artifacts/legacy_5g/logs" / "r110_obs_order_migration.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Report written to {out}")


if __name__ == "__main__":
    main()
