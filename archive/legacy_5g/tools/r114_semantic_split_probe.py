"""R114 probe: quantify the train-eval observation SEMANTIC split.

POST-R114 (2026-08-28) STATUS NOTE: R114 fixed the semantic split --
_apply_e2e_observation_override (reproduction/core/simulation_v4.py) is now the SINGLE
shared implementation called by the training path, the Fig.6/7 eval
path, and the Fig.8 eval path, so train/eval observation semantics are
identical (end-to-end per paper L1363-1373). This probe is retained to
document the override's magnitude: it snapshots the raw GF-phase decode
counts (pre-override, via _reward_from_results) and compares them with
the overridden e2e values -- the reported "semantic split" is now the
INTENDED override effect, not a train-eval inconsistency.

Pre-fix background (historical): the training path overrode cg_stats
with _paper_e2e_successful_flows (end-to-end, incl. orphan GB flows),
while the eval paths read cg_stats directly from process_subframe =
GF-phase decode counts only (GB phase does not update cg_stats).

Instrumentation: _reward_from_results is called INSIDE step() BEFORE the
override, so snapshotting its stats_5g.cg_stats captures the GF-only
values; info['stats_5g'].cg_stats after step() carries the overridden
e2e values.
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

from reproduction.core.simulation_v4 import CMAEnvironment
from reproduction.core.system_model_v3 import SystemParameters, ChannelModel, FrameStructure, SICDecoder
from reproduction.core.cmappo_v3 import CMAPPOAgent, PPOConfig

N_SUBFRAMES = 300


def main():
    np.random.seed(42)
    params = SystemParameters()
    params.num_devices = 50000
    channel = ChannelModel(params)
    frame = FrameStructure(params)
    sic = SICDecoder(params, channel)
    env = CMAEnvironment(params, channel, frame, sic,
                         num_devices=50000, distribution="poisson",
                         total_subframes=N_SUBFRAMES, t_sub=1000,
                         reward_mode="paper_e2e_deadline")
    agent = CMAPPOAgent(PPOConfig())
    agent.load(str(ROOT / "artifacts/legacy_5g/models" / "cmappo_heavy_poisson.pt"))

    gf_only_snapshots = []
    orig_reward = env._reward_from_results

    def spy_reward(flows, results_5g, stats_5g=None):
        if stats_5g:
            gf_only_snapshots.append(
                {cg: (v.get('success_flows', 0), v.get('failed_flows', 0))
                 for cg, v in stats_5g.get('cg_stats', {}).items()}
            )
        return orig_reward(flows, results_5g, stats_5g)

    env._reward_from_results = spy_reward

    obs = env.reset()
    cg_subframes = 0
    sem_split = 0
    neg_failed = 0
    max_neg = 0
    orphan_inflow = 0
    done = False
    while not done:
        actions, _, _ = agent.select_actions(obs, deterministic=True)
        obs, reward, done, info = env.step(agent.decode_actions(actions))
        stats = info.get('stats_5g', {})
        cg_stats = stats.get('cg_stats', {})
        gf_only = gf_only_snapshots[-1] if gf_only_snapshots else {}
        for cg_id, cg in cg_stats.items():
            cg_subframes += 1
            e2e_s, e2e_f = cg.get('success_flows', 0), cg.get('failed_flows', 0)
            gf_s, gf_f = gf_only.get(cg_id, (None, None))
            if gf_s is not None and (e2e_s != gf_s or e2e_f != gf_f):
                sem_split += 1
            if e2e_f < 0:
                neg_failed += 1
                max_neg = min(max_neg, e2e_f)
            if gf_s is not None and e2e_s > gf_s:
                orphan_inflow += 1

    print(f"CG-subframes: {cg_subframes} ({N_SUBFRAMES} sf x 4 CG)")
    print(f"semantic split (GF-only != e2e, success or failed): {sem_split} "
          f"({100*sem_split/max(cg_subframes,1):.1f}%)")
    print(f"negative failed_flows (training override): {neg_failed} "
          f"({100*neg_failed/max(cg_subframes,1):.1f}%), worst={max_neg}")
    print(f"e2e success > GF-only success (orphan inflow): {orphan_inflow} "
          f"({100*orphan_inflow/max(cg_subframes,1):.1f}%)")


if __name__ == "__main__":
    main()
