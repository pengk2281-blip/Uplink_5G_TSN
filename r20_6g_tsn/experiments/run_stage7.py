"""Same precommitted environment/trace for five labels; repeat every replay."""
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
from .stage7_suite import load_suite, CONFIG, TRACE
from .run_core_baseline import trained_policy
from ..adapters.gateway_offset_adapter import GatewayScheduledSimulator
from ..baselines.fifo import FIFO
from ..baselines.edf import EDF
from ..env import R20Environment
from ..verification.stage7_bounds import audit_report
from ..verification.stage7_integrity import PACK, WORKSPACE, sha, write
from rl_training.ppo_runtime import PPO
from rl_training.train_ppo import bindings


def portable(value):
    return json.loads(json.dumps(value, ensure_ascii=False, default=str))


def semantic_value(value):
    if isinstance(value, dict):
        return {k: semantic_value(v) for k,v in value.items()
                if k not in ('cpu_ns', 'decision_cost', 'gateway_decision_cost')}
    if isinstance(value, list):
        return [semantic_value(v) for v in value]
    return value


def digest(value):
    return hashlib.sha256(json.dumps(portable(value), ensure_ascii=False, sort_keys=True,
                                    separators=(',', ':')).encode('utf-8')).hexdigest()


def replay(scenario, c, label, checkpoint, seed):
    if label == 'PPO_without_VQ':
        actor = PPO.load(checkpoint, expected_bindings=bindings())
        env = R20Environment(c)
        obs, info = env.reset(scenario, seed=seed)
        while not info['terminated']:
            action, _, _ = actor.act(obs, deterministic=True)
            obs, _, done, truncated, _ = env.step(action)
            if truncated:
                raise ValueError('full drain required')
            info = {'terminated': done}
        report = env.report(); sim = env._sim
    else:
        factory = {'FIFO': FIFO, 'EDF': EDF,
            'FDRS_A': lambda: trained_policy('interpretation_A'),
            'FDRS_B': lambda: trained_policy('interpretation_B')}[label]
        policy = factory()
        sim = GatewayScheduledSimulator(c, policy, scenario.outcome_mapping())
        if scenario.gateway_entries:
            sim.add_gateway_trace(scenario.packets, dict(scenario.gateway_entries))
        else:
            sim.add_trace(scenario.packets)
        sim.run(); report = sim.report()
        if hasattr(policy, 'samples'):
            report['policy_samples'] = policy.samples
    report = portable(report)
    actual = {'packet_specs': [asdict(sim._specs[p.packet_id]) for p in scenario.packets],
              'TB_outcomes': sim.outcomes._outcomes,
              'gateway_entries': sim._gateway_entries,
              'integer_model': report['effective_integer_config'],
              'evaluation_seed': seed}
    expected = {'packet_specs': [asdict(p) for p in scenario.packets],
              'TB_outcomes': scenario.outcome_mapping(), 'gateway_entries': dict(scenario.gateway_entries),
              'integer_model': report['effective_integer_config'], 'evaluation_seed': seed}
    if portable(actual) != portable(expected):
        raise ValueError('actual kernel inputs differ from common trace')
    report['shared_actual_environment_sha256'] = digest(actual)
    return report


def evaluate(*, write_reports=False):
    recipe, cases = load_suite()
    checkpoint = WORKSPACE/recipe['PPO_checkpoint']
    if sha(checkpoint) != recipe['PPO_checkpoint_sha256']:
        raise ValueError('precommitted checkpoint changed')
    checks = {}; summary = {}; replay_hashes = {}; fingerprints = {}
    for scenario, config, definition, trace_seed, overlay in cases:
        checks[scenario.name] = {}; summary[scenario.name] = {}; replay_hashes[scenario.name] = {}
        fingerprints[scenario.name] = {}
        for label in recipe['methods']:
            report = replay(scenario, config, label, checkpoint, recipe['evaluation_seed'])
            repeated = replay(scenario, config, label, checkpoint, recipe['evaluation_seed'])
            audit = audit_report(report, scenario, config)
            stable = semantic_value(report) == semantic_value(repeated)
            audit['checks']['exact_repeated_semantic_trace'] = stable
            audit['passed'] = audit['passed'] and stable
            report.update(scenario=scenario.name, definition=definition, trace_seed=trace_seed,
                overlay=overlay, scenario_trace_sha256=sha(TRACE), experiment_config_sha256=sha(CONFIG),
                FDRS_identity=recipe['FDRS_label'] if label.startswith('FDRS') else None,
                FDRS_matrix_interpretation=label[-1] if label.startswith('FDRS') else None,
                virtual_queue=False, performance_conclusions=False, sanity_review=audit)
            checks[scenario.name][label] = audit
            replay_hashes[scenario.name][label] = digest(semantic_value(report))
            fingerprints[scenario.name][label] = report['shared_actual_environment_sha256']
            summary[scenario.name][label] = dict(metrics=report['metrics'], descriptive=audit['statistics'],
                decision_CPU=report['decision_cost'], gateway_CPU=report['gateway_decision_cost'])
            if write_reports:
                write(PACK/'evaluation/replays'/(scenario.name+'_'+label+'.json'), report)
        if write_reports:
            print('validated '+scenario.name, flush=True)
    fairness = {name: len(set(values.values())) == 1 for name,values in fingerprints.items()}
    return {'passed': all(fairness.values()) and all(a['passed'] for by_method in checks.values() for a in by_method.values()),
        'scenario_count': len(cases), 'extended_scenarios': len(cases)-11,
        'policy_replays': len(cases)*len(recipe['methods']), 'each_replayed_twice': True,
        'fairness_checks': fairness, 'checks': checks, 'descriptive_metrics': summary,
        'semantic_replay_hashes': replay_hashes, 'shared_environment_fingerprints': fingerprints,
        'recipe_sha256': sha(CONFIG), 'trace_sha256': sha(TRACE),
        'checkpoint_sha256': sha(checkpoint), 'performance_conclusions': False,
        'action_space_limitation': 'Uniform physics and resource/metrics inputs, not identical action spaces: FDRS gateway offset + FIFO radio versus UL selectors.'}


if __name__ == '__main__':
    result = evaluate(write_reports=True)
    write(PACK/'evaluation/review.json', result)
    print(json.dumps({k:v for k,v in result.items() if k not in ('checks','descriptive_metrics','semantic_replay_hashes','shared_environment_fingerprints','fairness_checks')}, indent=2))
    raise SystemExit(0 if result['passed'] else 2)
