"""Precommitted finite validation suite; no policy-dependent scenario selection."""
from dataclasses import asdict, replace
from fractions import Fraction
import json
import random
from pathlib import Path
from ..model.config import load_model_config
from ..model.traffic import PacketSpec
from ..scenarios.scenario_trace import Scenario, load_scenarios
from ..verification.stage7_integrity import PACK, sha, write

WORKSPACE = Path(__file__).resolve().parents[1]
CONFIG = WORKSPACE/'configs/stage7_experiment.json'
TRACE = WORKSPACE/'scenarios/stage7_evaluation.json'


def definitions():
    # Declared before evaluating any scheduler. 16 ms generation horizon,
    # followed by complete drain. No best-seed or best-scenario selection.
    return [
        dict(name='low_load', spacing=122880, p='0.1'),
        dict(name='medium_load', spacing=30720, p='0.1'),
        dict(name='near_attempt_capacity', spacing=17067, p='0.1'),
        dict(name='overload', spacing=12800, p='0.1'),
        dict(name='no_failures', spacing=30720, p='0'),
        dict(name='low_failures', spacing=30720, p='0.01'),
        dict(name='high_failures', spacing=30720, p='0.3'),
        dict(name='all_failures', spacing=30720, p='1'),
        dict(name='multiflow_equal_deadline', spacing=30720, flows=2, p='0.1'),
        dict(name='multiflow_mixed_deadline', spacing=30720, flows=2, mixed_deadline=True, p='0.1'),
        dict(name='arrival_phase_shift', spacing=30720, phase=768, p='0.1'),
        dict(name='CQF_favorable', spacing=30720, cqf_phase_ticks=976, p='0.1'),
        dict(name='CQF_entry_boundary', spacing=30720, cqf_phase_ticks=2640, force_retry=True, p='0.1'),
        dict(name='CQF_unfavorable', spacing=30720, cqf_phase_ticks=2639, force_retry=True, p='0.1'),
        dict(name='retry_pressure', spacing=30720, force_retry=True, p='0.1'),
        dict(name='deadline_tight', spacing=30720, deadline=19200, p='0.1'),
        dict(name='forwarding_plus_1us', spacing=30720, forwarding_delta=31, force_retry=True, p='0.1'),
        dict(name='feedback_plus_25us', spacing=30720, feedback_delta=768, force_retry=True, p='0.1'),
        dict(name='capacity_11PRB', spacing=30720, prbs=11, p='0.1'),
        dict(name='capacity_8PRB', spacing=30720, prbs=8, p='0.1'),
        dict(name='arrival_sync_plus_1us', spacing=30720, phase=31, force_retry=True, p='0.1'),
        dict(name='correlated_attempt_errors', spacing=30720, correlated=True, p='0.3'),
        dict(name='CQF_background_burst', gateway=True, burst=2, p='0'),
        dict(name='CQF_background_separated', gateway=True, burst=1, p='0')]


def create_suite():
    base = load_model_config()
    specs = definitions()
    config = {'id': 'G7-EVALUATION-v1', 'profile_sha256': base.profile_sha256,
        'generation_horizon_ticks': 16*base.ticks_per_ms, 'termination': 'complete_event_drain',
        'trace_seeds': [101, 202, 303], 'evaluation_seed': 0,
        'methods': ['FIFO', 'EDF', 'FDRS_A', 'FDRS_B', 'PPO_without_VQ'],
        'definitions': specs, 'legacy_suite': 'scenarios/stage5_deterministic.json',
        'legacy_suite_sha256': sha(WORKSPACE/'scenarios/stage5_deterministic.json'),
        'PPO_checkpoint': 'artifacts/stage6/training/seed42/last.pt',
        'PPO_checkpoint_sha256': sha(WORKSPACE/'artifacts/stage6/training/seed42/last.pt'),
        'PPO_contract': 'configs/stage6_ppo.json',
        'PPO_contract_sha256': sha(WORKSPACE/'configs/stage6_ppo.json'),
        'FDRS_label': 'FDRS (paper-level reimplementation; R20 adapter; R1 timing assumption)',
        'source_classification': 'finite research counterexamples, not replacement standard parameters',
        'failure_probability_definition': 'Probability to pre-generate a failed TB attempt; not post-hoc empirical BLER.',
        'correlation_definition': 'same Bernoulli draw reused for both attempts; explicit counterexample, not iid.',
        'deadline_variation': '19200 ticks only as a labelled counterexample; study baseline remains 1 ms.',
        'background_scope': 'CQF-only ingress counterexamples, not simultaneous radio plus hidden background traffic',
        'sync_scope': 'arrival timestamp phase perturbation; no hidden clock-observation errors',
        'capacity_scope': 'same two-symbol/Qm/R/overhead abstraction, PRB reduction; single whole-TB reservation unchanged',
        'PPO_scope': 'registered max four current legal candidates; overflow must raise, never silent top-k',
        'CPU_time_reproducibility_exclusions': ['cpu_ns', 'decision_cost', 'gateway_decision_cost'],
        'virtual_queue': False, 'performance_conclusions': False}
    cases = []
    for spec in specs:
        for seed in config['trace_seeds']:
            rng = random.Random(seed)
            name = spec['name']+'_'+str(seed)
            packets = []
            entries = {}
            if spec.get('gateway'):
                for cycle in range(8):
                    for j in range(spec['burst']):
                        pid = name+f':{cycle}:{j}'
                        tick = cycle*2*base.cqf_cycle_ticks
                        packets.append(PacketSpec(pid, tick, base.deadline_ticks, 20, f'bg{j}', f'ue{j}'))
                        entries[pid] = tick+1
            else:
                for i, tick in enumerate(range(spec.get('phase', 0), config['generation_horizon_ticks'], spec['spacing'])):
                    for flow in range(spec.get('flows', 1)):
                        duration = spec.get('deadline', base.deadline_ticks)
                        if spec.get('mixed_deadline') and flow == 1:
                            duration = 2*base.deadline_ticks
                        packets.append(PacketSpec(name+f':{i}:{flow}', tick, duration, 20, f'flow{flow}', f'ue{flow}'))
            outcomes = {}
            if not entries:
                for p in packets:
                    seq = [rng.random() >= float(Fraction(spec['p'])) for _ in range(base.max_attempts)]
                    if spec.get('force_retry'):
                        seq = [False, True]
                    elif spec.get('correlated'):
                        seq = [seq[0], seq[0]]
                    outcomes[p.packet_id] = seq
            cases.append({'name': name, 'definition': spec['name'], 'seed': seed,
                'scope': config['source_classification'], 'overlay': overlay(spec, base),
                'packets': [asdict(p) for p in packets], 'outcomes': outcomes, 'gateway_entries': entries,
                'forced_outcomes_override_probability': spec.get('force_retry', False)})
    data = {'id': config['id'], 'profile_sha256': base.profile_sha256, 'cases': cases}
    for path, value in ((CONFIG, config), (TRACE, data)):
        if path.exists():
            if json.loads(path.read_text(encoding='utf-8')) != value:
                raise ValueError('frozen suite differs; explicit version revision required')
        else:
            write(path, value)
    write(PACK/'suite_precommit.json', {'config_sha256': sha(CONFIG), 'trace_sha256': sha(TRACE),
        'definitions': len(specs), 'extended_scenarios': len(cases), 'legacy_scenarios': 11,
        'selected_before_policy_evaluation': True, 'algorithm_results_used_for_selection': False})


def overlay(spec, base):
    result = {'tb_failure_probability': spec['p'], 'cqf_phase_ticks': spec.get('cqf_phase_ticks', 0),
              'forwarding_ticks': base.forwarding_ticks+spec.get('forwarding_delta', 0),
              'feedback_ticks': base.feedback_ticks+spec.get('feedback_delta', 0)}
    if 'prbs' in spec:
        n = spec['prbs']
        # floor(N_PRB*(24-6)*4*(434/1024))-16 CRC. No call to g2_models.
        result['prbs'] = n
        result['budget_bits'] = (n*18*4*434)//1024-16
    return result


def effective_config(base, values):
    changes = {k: v for k, v in values.items() if k in ('cqf_phase_ticks', 'forwarding_ticks', 'feedback_ticks')}
    changes['tb_failure_probability'] = Fraction(values['tb_failure_probability'])
    if 'prbs' in values:
        changes['windows'] = tuple(replace(w, rb_indices=tuple(range(values['prbs'])), budget_bits=values['budget_bits']) for w in base.windows)
    return replace(base, **changes)


def load_suite():
    base = load_model_config()
    config = json.loads(CONFIG.read_text(encoding='utf-8'))
    data = json.loads(TRACE.read_text(encoding='utf-8'))
    precommit = json.loads((PACK/'suite_precommit.json').read_text(encoding='utf-8'))
    if sha(CONFIG) != precommit['config_sha256'] or sha(TRACE) != precommit['trace_sha256']:
        raise ValueError('precommitted suite changed')
    if data['profile_sha256'] != base.profile_sha256 or config['profile_sha256'] != base.profile_sha256:
        raise ValueError('foreign frozen study profile')
    legacy, _ = load_scenarios(base)
    result = [(s, base, 'legacy_G5', 0, {}) for s in legacy]
    for case in data['cases']:
        scenario = Scenario(case['name'], case['scope'], tuple(PacketSpec(**p) for p in case['packets']),
            tuple((pid, tuple(seq)) for pid, seq in sorted(case['outcomes'].items())),
            tuple(sorted(case['gateway_entries'].items())))
        result.append((scenario, effective_config(base, case['overlay']), case['definition'], case['seed'], case['overlay']))
    return config, tuple(result)


if __name__ == '__main__':
    create_suite()
