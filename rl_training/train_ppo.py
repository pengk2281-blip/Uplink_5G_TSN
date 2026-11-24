"""Small reproducible Stage6 training; run via python -m rl_training.train_ppo.

Two initialization seeds plus a fresh repeat of seed42, not a performance sweep.
Training fixtures and evaluation trace have separate identities/randomness.
"""
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import random
from r20_6g_tsn.env import R20Environment
from r20_6g_tsn.model.config import load_model_config
from r20_6g_tsn.model.traffic import PacketSpec
from r20_6g_tsn.scenarios.scenario_trace import Scenario, DEFAULT_TRACE
from r20_6g_tsn.rl.interfaces import CONFIG_PATH, load_rl_config
from .ppo_runtime import PPO

ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = ROOT / 'r20_6g_tsn'
PACK = WORKSPACE / 'artifacts/stage6'
TRAINING = PACK / 'training'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2)+'\n', encoding='utf-8', newline='\n')


def generate_dataset(config, c):
    rng = random.Random(c['trace_seed'])
    episodes = []
    for index in range(c['episodes']):
        packets = [PacketSpec(f'train{index}:p{i}', i*config.traffic_period_ticks,
                   config.deadline_ticks, config.payload_bytes)
                   for i in range(c['packets_per_episode'])]
        competition = index % 4 == 3
        if competition:
            packets.append(PacketSpec(f'train{index}:z_competitor', 0,
                2*config.deadline_ticks, config.payload_bytes, 'counterexample_flow', 'ue1'))
        outcomes = {p.packet_id: [rng.random() >= float(config.tb_failure_probability)
                    for _ in range(config.max_attempts)] for p in packets}
        episodes.append({'name': f'train_{index}', 'scope':
            'finite two-flow/deadline counterexample; not frozen single-flow profile' if competition
            else 'frozen periodic profile; four packets; new packet IDs and private iid outcomes',
            'packets': [asdict(p) for p in packets], 'outcomes': outcomes})
    return {'contract_sha256': sha(CONFIG_PATH), 'profile_sha256': config.profile_sha256,
            'trace_seed': c['trace_seed'], 'evaluation_trace_used_for_training': False,
            'sampling': 'pre-generated packet_attempt_iid_p0.1', 'episodes': episodes}


def load_training_scenarios(path):
    data = json.loads(path.read_text(encoding='utf-8'))
    return tuple(Scenario(item['name'], item['scope'],
        tuple(PacketSpec(**p) for p in item['packets']),
        tuple((pid, tuple(seq)) for pid, seq in sorted(item['outcomes'].items())))
        for item in data['episodes'])


def bindings(dataset_path=TRAINING/'dataset.json'):
    paths = ['r20_6g_tsn/env.py', 'r20_6g_tsn/rl/interfaces.py',
             'rl_training/ppo_runtime.py', 'rl_training/train_ppo.py']
    return {'contract_sha256': sha(CONFIG_PATH),
            'profile_sha256': sha(WORKSPACE/'configs/study_profile.json'),
            'training_dataset_sha256': sha(dataset_path),
            'evaluation_trace_sha256': sha(DEFAULT_TRACE),
            'runtime_source_hashes': {p: sha(ROOT/p) for p in paths}}


def train_once(seed, output, dataset_path=TRAINING/'dataset.json'):
    output.mkdir(parents=True, exist_ok=True)
    c = load_rl_config(); config = load_model_config()
    data = json.loads(dataset_path.read_text(encoding='utf-8'))
    if data['contract_sha256'] != sha(CONFIG_PATH) or data['profile_sha256'] != config.profile_sha256:
        raise ValueError('training trace belongs to another profile/contract')
    scenarios = load_training_scenarios(dataset_path)
    agent = PPO(c, seed=seed); env = R20Environment(config, c); bound = bindings(dataset_path)
    initial_parameters = agent.parameter_digest()
    initial_hash = agent.save(output/'initial.pt', bound)
    records = []
    for index, scenario in enumerate(scenarios):
        observation, info = env.reset(scenario, seed=c['trace_seed'])
        trajectory = []; action_trace = []
        while not info['terminated']:
            action, log_prob, value = agent.act(observation)
            nxt, reward, done, truncated, step_info = env.step(action)
            trajectory.append({'observation': observation, 'action': action,
                'log_prob': log_prob, 'value': value, 'reward': reward, 'terminated': done})
            action_trace.append({'tick': observation.tick, 'action': action, 'reward': reward,
                'features': list(observation.features), 'old_log_probability': log_prob,
                'old_value': value, 'terminated': done,
                'candidate_ids': list(observation.candidate_ids), 'mask': list(observation.action_mask),
                'next_tick': step_info['next_tick']})
            observation = nxt; info = {'terminated': done}
            if truncated:
                raise RuntimeError('this full-episode recipe must not truncate')
        result = env.report()
        update_log = agent.update(trajectory) if trajectory else []
        records.append({'episode': index, 'scope': scenario.scope,
            'decision_steps': len(trajectory), 'reward_sum': result['rl_reward_sum'],
            'metrics': result['metrics'], 'invalid_actions': result['invalid_rl_actions'],
            'action_trace': action_trace, 'update_log': update_log})
    checkpoint_hash = agent.save(output/'last.pt', bound)
    write(output/'logs.json', records)
    manifest = {'contract': 'G6-PPO-v1', 'seed': seed, 'episodes': len(records),
        'decision_steps': sum(r['decision_steps'] for r in records), 'updates': agent.updates,
        'initial_sha256': initial_hash, 'last_sha256': checkpoint_hash,
        'logs_sha256': sha(output/'logs.json'), 'bindings': bound,
        'initial_parameter_sha256': initial_parameters, 'final_parameter_sha256': agent.parameter_digest(),
        'parameters_changed': initial_parameters != agent.parameter_digest(),
        'first_six_mean_reward': sum(r['reward_sum'] for r in records[:6])/6,
        'last_six_mean_reward': sum(r['reward_sum'] for r in records[-6:])/6,
        'all_reward_counts_match': all(r['reward_sum'] == r['metrics']['on_time'] for r in records),
        'all_episodes_drained': all(r['metrics']['pending'] == 0 for r in records),
        'all_actions_legal': all(not r['invalid_actions'] for r in records),
        'checkpoint_selection': 'last_not_best', 'old_weights_used': False,
        'virtual_queue': False, 'performance_conclusions': False,
        'resume_scope': 'episode-boundary optimizer/RNG state saved; mid-episode resume not implemented'}
    write(output/'manifest.json', manifest)
    return manifest


def main():
    TRAINING.mkdir(parents=True, exist_ok=True)
    c = load_rl_config(); data = generate_dataset(load_model_config(), c)
    dataset = TRAINING/'dataset.json'
    if dataset.exists():
        if json.loads(dataset.read_text(encoding='utf-8')) != data:
            raise ValueError('existing training dataset differs; do not overwrite silently')
    else:
        write(dataset, data)
    results = [train_once(seed, TRAINING/f'seed{seed}') for seed in c['training_seeds']]
    repeat = train_once(c['training_seeds'][0], TRAINING/'seed42_repeat')
    repeated = all(results[0][key] == repeat[key] for key in
        ('initial_sha256', 'last_sha256', 'logs_sha256', 'final_parameter_sha256'))
    summary = {'results': results, 'repeat': repeat, 'same_seed_byte_reproducible': repeated,
        'same_training_dataset_all_runs': True, 'virtual_queue': False,
        'evaluation_trace_not_used_for_training': True, 'baseline_label': 'PPO without virtual queue (R20 adapter)',
        'passed': repeated and all(r['parameters_changed'] and r['all_reward_counts_match']
            and r['all_episodes_drained'] and r['all_actions_legal'] and r['updates'] > 0
            for r in results)}
    write(TRAINING/'summary.json', summary)
    print(json.dumps({'passed': summary['passed'], 'seeds': c['training_seeds'],
        'episodes_per_run': c['episodes'], 'same_seed_byte_reproducible': repeated,
        'runs': [{k: r[k] for k in ('seed', 'updates', 'decision_steps',
            'first_six_mean_reward', 'last_six_mean_reward')} for r in results]}, indent=2))
    return 0 if summary['passed'] else 2


if __name__ == '__main__':
    raise SystemExit(main())
