"""Stage8 reference pins, not new policy code or virtual queues."""
import json
from .stage7_integrity import ROOT, WORKSPACE, PACK, sha, write
from ..baselines.fdrs_contract import CONFIG_PATH as FDRS_CONFIG
from ..rl.interfaces import CONFIG_PATH as PPO_CONFIG
from ..experiments.stage7_suite import CONFIG, TRACE


def create_freeze():
    paths = {'r20_6g_tsn/configs/study_profile.json',
        'r20_6g_tsn/configs/source_registry.json', 'r20_6g_tsn/env.py',
        'r20_6g_tsn/rl/interfaces.py', 'rl_training/ppo_runtime.py', 'rl_training/train_ppo.py',
        'r20_6g_tsn/artifacts/stage6/training/dataset.json',
        'r20_6g_tsn/artifacts/stage6/training/seed42/last.pt',
        'r20_6g_tsn/artifacts/stage6/training/seed7/last.pt',
        'r20_6g_tsn/artifacts/stage7/training/seed19/last.pt',
        'r20_6g_tsn/experiments/stage7_suite.py', 'r20_6g_tsn/experiments/run_stage7.py',
        'r20_6g_tsn/verification/stage7_bounds.py',
        'r20_6g_tsn/scenarios/stage5_deterministic.json'}
    paths.update(str(p.relative_to(ROOT)).replace('\\','/') for p in
        (PPO_CONFIG, FDRS_CONFIG, CONFIG, TRACE))
    for directory in ('model', 'adapters', 'baselines', 'evaluation'):
        paths.update(p.relative_to(ROOT).as_posix() for p in (WORKSPACE/directory).glob('*.py'))
    manifest = json.loads((WORKSPACE/'artifacts/stage5/fidelity_semantics/entry/manifest.json').read_text(encoding='utf-8'))
    paths.update(manifest['frozen_algorithm_files'])
    paths.update(p for p in manifest['files'] if '/core_fidelity/training/' in p)
    frozen = {'id': 'G7-BASELINE-FREEZE-v1', 'files': {p: sha(ROOT/p) for p in sorted(paths)},
        'PPO': {'label': 'PPO+GAE without virtual queue + R20 adapter',
            'observation_dim': 31, 'action_dim': 5, 'max_candidates': 4,
            'reward': 'new_actual_on_time_deliveries', 'clock': 'every_UL_opportunity_including_empty',
            'checkpoint_selection': 'seed42 last, fixed before suite evaluation; not best',
            'contract_including_network_GAE_optimizer_mask': PPO_CONFIG.relative_to(ROOT).as_posix()},
        'FDRS': {'label': 'FDRS (paper-level reimplementation; R20 adapter; R1 timing assumption)',
            'interpretations': ['A','B'], 'author_fidelity': False},
        'evaluation_suite': {'config': CONFIG.relative_to(ROOT).as_posix(),
            'trace': TRACE.relative_to(ROOT).as_posix(), 'scenario_count': 83, 'seed_count': 3},
        'scope': 'Finite frozen validation suite; no calibrated 6G channel, large-sample reliability or algorithm-ranking claim.',
        'stage8_rule': 'Preserve without-VQ branch byte-exact. Innovation branch changes must be explicitly identified, separately trained and evaluated on this same suite.',
        'virtual_queue_implemented': False}
    path = PACK/'baseline_freeze.json'
    if path.exists() and json.loads(path.read_text(encoding='utf-8')) != frozen:
        raise ValueError('baseline freeze changed; new explicit freeze version required')
    if not path.exists():
        write(path, frozen)
    return frozen


def verify_freeze(frozen=None):
    frozen = frozen or json.loads((PACK/'baseline_freeze.json').read_text(encoding='utf-8'))
    checks = {}
    for relative, expected in frozen['files'].items():
        path = (ROOT/relative).resolve()
        checks[relative] = ROOT.resolve() in path.parents and path.is_file() and sha(path) == expected
    return {'passed': bool(checks) and all(checks.values()), 'checks': checks,
            'PPO_without_VQ_frozen': all(checks.values()) and frozen['PPO']['reward'] == 'new_actual_on_time_deliveries'}


if __name__ == '__main__':
    create_freeze()
    print(json.dumps(verify_freeze(), indent=2))
