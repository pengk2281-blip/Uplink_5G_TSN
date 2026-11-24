"""Fixed-trace availability evaluation; no baseline ranking or random resampling."""
import hashlib
import json
from pathlib import Path
from rl_training.ppo_runtime import PPO
from rl_training.train_ppo import TRAINING, bindings
from ..env import R20Environment
from ..model.config import load_model_config
from ..scenarios.scenario_trace import load_scenarios
from ..rl.interfaces import load_rl_config

WORKSPACE = Path(__file__).resolve().parents[1]
PACK = WORKSPACE / 'artifacts/stage6'


def evaluate():
    c = load_rl_config(); config = load_model_config()
    scenarios, trace_hash = load_scenarios(config)
    directory = TRAINING/f"seed{c['training_seeds'][0]}"
    manifest = json.loads((directory/'manifest.json').read_text(encoding='utf-8'))
    checkpoint = directory/'last.pt'
    if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != manifest['last_sha256']:
        raise ValueError('checkpoint changed after training')
    actor = PPO.load(checkpoint, expected_bindings=bindings())
    reference_path = WORKSPACE/'artifacts/stage5/fidelity_semantics/shared_trace_replay.json'
    reference = json.loads(reference_path.read_text(encoding='utf-8'))
    reports = {}; checks = {}; metrics = {}
    for scenario in scenarios:
        env = R20Environment(config, c); obs, info = env.reset(scenario, seed=c['evaluation_seed'])
        while not info['terminated']:
            action, _, _ = actor.act(obs, deterministic=True)
            obs, _, done, truncated, _ = env.step(action)
            if truncated:
                raise RuntimeError('fairness evaluation must fully drain')
            info = {'terminated': done}
        report = json.loads(json.dumps(env.report(), ensure_ascii=False))
        report.update(scenario=scenario.name, scenario_scope=scenario.scope,
            scenario_trace_sha256=trace_hash, checkpoint_sha256=manifest['last_sha256'],
            contract='G6-PPO-v1', evaluation_policy='greedy_masked_argmax',
            old_CMA_or_FDRS_weights_used=False, gateway_offset=0)
        reports[scenario.name] = report
        old = reference['reports'][scenario.name]
        metrics[scenario.name] = {name: r['metrics'] for name, r in old.items()}
        metrics[scenario.name]['PPO_without_VQ'] = report['metrics']
        m = report['metrics']
        checks[scenario.name] = {
            'same_profile': all(r['profile_sha256'] == report['profile_sha256'] for r in old.values()),
            'same_trace': all(r['scenario_trace_sha256'] == trace_hash for r in old.values()),
            'same_integer_config': all(r['effective_integer_config'] == report['effective_integer_config'] for r in old.values()),
            'same_TB_outcome_mapping': report['outcome_mode'] == 'deterministic_replay'
                and all(r['outcome_mode'] == report['outcome_mode'] for r in old.values())
                and env._sim.outcomes._outcomes == scenario.outcome_mapping(),
            'generated_denominator': m['generated'] == len(scenario.packets)
                and m['on_time_fraction'] == [m['on_time'], len(scenario.packets)],
            'all_finalized': m['pending'] == 0 and m['finalized'],
            'actual_reward_count': report['rl_reward_sum'] == m['on_time'],
            'all_actions_masked_legal': not report['invalid_rl_actions']
                and all(s['mask'][s['action']] for s in report['rl_steps']),
            'integer_events': all(type(e['tick']) is int for e in report['events']),
            'exclusive_whole_TB': all(len(d['decision']['packet_ids']) <= 1 for d in report['decisions']),
            'same_gateway_authority_fixed_zero_choice': m['invalid_gateway_actions'] == 0,
            'no_virtual_queue': report['virtual_queue'] is False}
    return {'passed': all(all(v.values()) for v in checks.values()),
        'scenario_count': len(scenarios), 'PPO_replay_count': len(reports),
        'policy_labels': ['FIFO', 'EDF', 'FDRS_A', 'FDRS_B', 'PPO_without_VQ'],
        'checks': checks, 'reports': reports, 'metrics': metrics,
        'profile_sha256': config.profile_sha256, 'scenario_trace_sha256': trace_hash,
        'checkpoint_sha256': manifest['last_sha256'], 'evaluation_seed': c['evaluation_seed'],
        'baseline_reference': str(reference_path.relative_to(WORKSPACE)).replace('\\', '/'),
        'baseline_reference_sha256': hashlib.sha256(reference_path.read_bytes()).hexdigest(),
        'FDRS_label': 'paper-level reimplementation; R20 adapter; R1 timing assumption',
        'control_scope_difference': 'PPO selects UL candidate; FDRS chooses gateway offset with FIFO radio. No claim of identical native action spaces.',
        'performance_conclusions': False, 'virtual_queue': False}


def write_evaluation(result):
    out = PACK/'evaluation'; out.mkdir(parents=True, exist_ok=True)
    for name, report in result['reports'].items():
        (out/(name+'_PPO.json')).write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    summary = {k: v for k, v in result.items() if k != 'reports'}
    (out/'review.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')


def main():
    result = evaluate(); write_evaluation(result)
    print(json.dumps({k: v for k, v in result.items() if k not in ('reports', 'checks', 'metrics')}, ensure_ascii=False, indent=2))
    return 0 if result['passed'] else 2


if __name__ == '__main__':
    raise SystemExit(main())
