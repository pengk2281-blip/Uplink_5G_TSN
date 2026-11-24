"""One additional initialization seed and exact repeat; frozen PPO recipe."""
import json
import math
from .stage7_suite import load_suite
from ..env import R20Environment
from ..verification.stage7_integrity import PACK, WORKSPACE, write, sha
from rl_training.train_ppo import train_once, TRAINING, bindings
from rl_training.ppo_runtime import PPO


def run():
    output = PACK/'training'
    # Never overwrite or continue Stage6 checkpoints. Identical 24-episode
    # recipe/dataset; new seed was chosen before examining policy metrics.
    for name in ('seed19', 'seed19_repeat'):
        directory = output/name
        if not (directory/'manifest.json').exists():
            train_once(19, directory)
    recipe, cases = load_suite()
    chosen = next(case for case in cases if case[2] == 'multiflow_mixed_deadline')
    scenario, config, _, _, _ = chosen
    results = {}
    for seed in (42, 7, 19):
        directory = (TRAINING if seed in (42,7) else output)/f'seed{seed}'
        manifest = json.loads((directory/'manifest.json').read_text(encoding='utf-8'))
        logs = json.loads((directory/'logs.json').read_text(encoding='utf-8'))
        checkpoint = directory/'last.pt'
        actor = PPO.load(checkpoint, expected_bindings=bindings())
        env = R20Environment(config)
        obs, info = env.reset(scenario, seed=recipe['evaluation_seed'])
        choices = []; entropies = []; stochastic_idle = []
        while not info['terminated']:
            probabilities = actor.probabilities(obs)
            action, _, _ = actor.act(obs, deterministic=True)
            if sum(obs.action_mask) > 1:
                entropies.append(-sum(p*math.log(p) for p in probabilities if p > 0))
                stochastic_idle.append(probabilities[0])
                choices.append(action)
            obs, _, done, _, _ = env.step(action)
            info = {'terminated': done}
        first = env.report()
        # Fresh loading must preserve every event, action and result, not only return.
        second_env = R20Environment(config)
        loaded = PPO.load(checkpoint, expected_bindings=bindings())
        obs, info = second_env.reset(scenario, seed=recipe['evaluation_seed'])
        while not info['terminated']:
            action, _, _ = loaded.act(obs, deterministic=True)
            obs, _, done, _, _ = second_env.step(action)
            info = {'terminated': done}
        from .run_stage7 import semantic_value, portable
        consistent = semantic_value(portable(first)) == semantic_value(portable(second_env.report()))
        update_rows = [u for row in logs for u in row['update_log']]
        checks = {'hashes_match': sha(checkpoint) == manifest['last_sha256'] and sha(directory/'logs.json') == manifest['logs_sha256'],
            'finite_all_update_losses_and_gradients': bool(update_rows) and all(all(math.isfinite(v) for v in u.values()) for u in update_rows),
            'parameters_updated': manifest['parameters_changed'],
            'all_training_episodes_complete': manifest['all_episodes_drained'],
            'all_training_actions_legal': manifest['all_actions_legal'],
            'all_training_rewards_actual': manifest['all_reward_counts_match'],
            'not_all_idle_when_choice_exists': bool(choices) and any(a != 0 for a in choices),
            'nonforced_entropy_not_completely_collapsed': bool(entropies) and sum(entropies)/len(entropies) > 1e-6,
            'checkpoint_reload_exact_replay': consistent,
            'evaluation_actions_legal': not first['invalid_rl_actions']}
        results[str(seed)] = {'checks': checks, 'passed': all(checks.values()),
            'episodes': manifest['episodes'], 'updates': manifest['updates'], 'decision_steps': manifest['decision_steps'],
            'checkpoint_sha256': sha(checkpoint), 'mean_nonforced_entropy': sum(entropies)/len(entropies),
            'mean_nonforced_idle_probability': sum(stochastic_idle)/len(stochastic_idle),
            'greedy_nonforced_action_histogram': {str(a): choices.count(a) for a in set(choices)},
            'training_reward_sums': [row['reward_sum'] for row in logs],
            'loss_range': [min(u['loss'] for u in update_rows), max(u['loss'] for u in update_rows)]}
    same_seed = all(sha(output/'seed19'/filename) == sha(output/'seed19_repeat'/filename)
                    for filename in ('initial.pt','last.pt','logs.json','manifest.json'))
    result = {'passed': same_seed and all(r['passed'] for r in results.values()),
        'seeds': [42,7,19], 'results': results, 'seed19_repeat_byte_identical': same_seed,
        'training_recipe_changed': False, 'old_training_artifacts_modified': False,
        'dataset_sha256': sha(TRAINING/'dataset.json'),
        'evaluation_scenario': scenario.name, 'scope': 'Basic finite stability, not convergence or algorithm ranking.',
        'entropy_definition': 'Evaluate only states with a choice; forced idle entropy zero is legitimate.',
        'reward_trend_limitation': 'Episodes have different traffic/outcomes; return trend alone cannot establish learning gains.'}
    write(PACK/'training/stability_review.json', result)
    return result


if __name__ == '__main__':
    result = run()
    print(json.dumps(result, ensure_ascii=False, indent=2))
    raise SystemExit(0 if result['passed'] else 2)
