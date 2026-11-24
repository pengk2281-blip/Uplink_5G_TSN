"""Evidence-only mechanism diagnosis; never train or alter frozen gates."""
from collections import Counter, defaultdict
from dataclasses import asdict, replace
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import random

from .stage8_protocol import PACK, settings
from .run_stage8 import load_actor, normalized, mechanism_audit
from .run_stage7 import portable
from ..model.config import load_model_config
from ..model.traffic import PacketSpec
from ..scenarios.scenario_trace import Scenario
from ..mechanisms.vq_environment import VQEnvironment
from ..verification.stage7_integrity import ROOT, WORKSPACE, sha, write
from ..verification.stage7_readiness import verified_stage7

OUT = WORKSPACE / 'artifacts/stage8_diagnostics'
CONFIG = WORKSPACE / 'configs/stage8_diagnostics.json'


def capture():
    path = OUT / 'entry.json'
    if path.exists():
        entry = json.loads(path.read_text(encoding='utf-8'))
    else:
        old = json.loads((PACK / 'entry/manifest.json').read_text(encoding='utf-8'))
        hashes = dict(old['root_hashes'])
        for f in PACK.rglob('*'):
            if f.is_file():
                hashes[f.relative_to(ROOT).as_posix()] = sha(f)
        for p in ('docs/execution_20260930/stage_status.json',
                  'verification/validate_stage8.py', 'docs/STAGE8_RESULTS.md'):
            hashes['r20_6g_tsn/' + p] = sha(WORKSPACE / p)
        entry = {'hashes': hashes, 'config_sha256': sha(CONFIG),
                 'G1_G7_verified': verified_stage7(), 'new_training': False}
        write(path, entry)
    if entry['config_sha256'] != sha(CONFIG):
        raise ValueError('diagnostic protocol changed')
    changes = [p for p, h in entry['hashes'].items() if sha(ROOT / p) != h]
    if changes or not verified_stage7():
        raise ValueError('frozen evidence changed: ' + repr(changes))
    return entry


def diagnostic_cases(recipe):
    base = load_model_config()
    result = []
    for d in recipe['definitions']:
        c = replace(base, cqf_phase_ticks=d.get('cqf_phase_ticks', base.cqf_phase_ticks))
        for seed in recipe['trace_seeds']:
            rng = random.Random(seed)
            packets = []
            outcomes = []
            for i in range(recipe['batches']):
                for f in range(d['flows']):
                    pid = f'b{i:03d}:f{f}'
                    p = PacketSpec(pid, i*d['period_ms']*c.ticks_per_ms,
                                   d['deadlines_ticks'][f], 20, f'flow{f}', f'ue{f}')
                    branch = tuple(rng.random() >= d['p'] for _ in range(2))
                    if d.get('forced_retry'):
                        branch = (False, True)
                    packets.append(p)
                    outcomes.append((pid, branch))
            name = d['name'] + '_' + str(seed)
            s = Scenario(name, 'separate diagnostic counterexample', tuple(packets), tuple(outcomes))
            result.append((s, c, d, seed))
    return result


def run_episode(scenario, config, actor=None, variant='C', selector=None, history=False):
    env = VQEnvironment(config, variant, settings())
    obs, info = env.reset(scenario)
    probes = []
    while not info['terminated']:
        if selector is None:
            probabilities = actor.probabilities(obs)
            action, _, _ = actor.act(obs, deterministic=True)
        else:
            action = selector(env, obs)
            probabilities = None
        if history:
            probes.append({'tick': obs.tick, 'features': obs.features,
                           'mask': obs.action_mask, 'ids': obs.candidate_ids,
                           'action': action, 'probabilities': probabilities})
        obs, _, done, truncated, _ = env.step(action)
        if truncated:
            raise ValueError('no truncation allowed')
        info = {'terminated': done}
    report = env.report()
    report['probe_actions'] = probes
    return report


def compact(report, scenario):
    per_flow = defaultdict(lambda: {'generated': 0, 'missed': 0})
    flow_map = {p.packet_id: p.flow_id for p in scenario.packets}
    for pid, packet in report['packets'].items():
        flow = flow_map[pid]
        per_flow[flow]['generated'] += 1
        per_flow[flow]['missed'] += not packet['on_time']
    for values in per_flow.values():
        values['miss_ratio'] = values['missed']/values['generated']
    z = report['vq_trajectory'][-1]['Z'] if report['vq_trajectory'] else {}
    end = {f: float(Fraction(v)) for f, v in z.items()}
    return {'metrics': report['metrics'], 'per_flow': dict(per_flow),
            'worst_flow_miss_ratio': max(v['miss_ratio'] for v in per_flow.values()),
            'debt_end': end, 'maximum_debt_end': max(end.values(), default=0),
            'squared_debt_end': sum(v*v for v in end.values()),
            'proxy_misses': report['proxy_miss_count'], 'proxy_packets': report['proxy_packet_count'],
            'nonidle': sum(v['action'] != 0 for v in report['rl_steps']),
            'decisions': len(report['rl_steps'])}


def debt_priority(env, obs):
    if not obs.candidate_ids:
        return 0
    context = env.base._context
    index, _ = min(enumerate(context.candidates), key=lambda item:
        (-env.vq.debts.get(item[1].flow_id, Fraction(0)), item[1].deadline_tick, item[1].packet_id))
    return index + 1


def first_legal(env, obs):
    return 1 if obs.candidate_ids else 0


def training_audit():
    result = {}
    for variant in ('A', 'A_pad', 'B', 'C', 'C_calibrated'):
        for seed in (42, 7, 19):
            logs = json.loads((PACK/f'training/{variant}/seed{seed}/logs.json').read_text(encoding='utf-8'))
            rows = [r for episode in logs for r in episode['action_trace']]
            choice = [r for r in rows if sum(r['mask']) >= 3]
            active = [r for r in rows if len(r['features']) == 45 and r['features'][32] > 0]
            active_choice = [r for r in choice if len(r['features']) == 45 and r['features'][32] > 0]
            unequal_debt_choice = [r for r in choice if len(r['features']) == 45 and
                len({r['features'][33+3*i] for i in range(sum(r['mask'])-1)}) > 1]
            components = [r for e in logs for r in e['reward_components']]
            settlements = [r for e in logs for r in e['settlements']]
            at_zero = [r for r in settlements if r['M'] > 0 and Fraction(r['Z_before']) == 0]
            pressure = [float(Fraction(r['pressure'])) for r in components]
            lags = [r['reported_at_tick']-r['deadline_tick'] for r in settlements]
            result[f'{variant}:{seed}'] = {
                'episodes': len(logs), 'actions': len(rows), 'empty': sum(sum(r['mask']) == 1 for r in rows),
                'multiple_candidate_choices': len(choice), 'positive_debt_steps': len(active),
                'positive_debt_choices': len(active_choice), 'unequal_candidate_debt_choices': len(unequal_debt_choice),
                'shadow_nonzero_observations': sum(len(r['features']) == 45 and r['features'][31] != 0 for r in rows),
                'positive_miss_settlements': sum(r['M'] > 0 for r in settlements),
                'misses_with_zero_prior_debt': len(at_zero),
                'nonzero_pressure_steps': sum(p != 0 for p in pressure),
                'max_abs_pressure': max(map(abs, pressure), default=0),
                'total_abs_pressure': sum(map(abs, pressure)),
                'total_base_reward': sum(r['base_reward'] for r in components),
                'settlement_lag_ticks_min_max': [min(lags), max(lags)] if lags else None,
                'max_flow_packets_per_episode': max(Counter(f for r in e['settlements'] for f in [r['flow_id']] for _ in r['packet_ids']).most_common(1)[0][1] for e in logs),
                'reset_per_episode': True}
    return result


def prediction_features_from_base(features, mask, config):
    """Independent reconstruction of static features from original 31 values."""
    tick_mod = round(features[0]*config.calendar_period_ticks)
    # Deadline/age input lets us use a congruent origin. Static model is periodic.
    end = tick_mod + round(features[2]*config.deadline_ticks)
    output = []
    for i in range(sum(mask)-1):
        deadline = tick_mod + round(features[8+6*i]*config.deadline_ticks)
        last_gate = config.cqf_phase_ticks + ((deadline-config.cqf_cycle_ticks-config.cqf_phase_ticks)//config.cqf_cycle_ticks)*config.cqf_cycle_ticks
        slack = (last_gate-1-end-config.decode_ticks-config.forwarding_ticks)/config.deadline_ticks
        ready = end+config.decode_ticks+config.feedback_ticks+config.preparation_ticks
        n = ready//config.calendar_period_ticks
        spans = [((n+j)*config.calendar_period_ticks+w.start_tick,(n+j)*config.calendar_period_ticks+w.end_tick)
                 for j in (0, 1) for w in config.windows]
        _, retry_end = min((a, b) for a, b in spans if a >= ready)
        entry = retry_end+config.decode_ticks+config.forwarding_ticks
        gate = config.cqf_phase_ticks+((entry-config.cqf_phase_ticks)//config.cqf_cycle_ticks+1)*config.cqf_cycle_ticks
        possible = gate+config.cqf_cycle_ticks <= deadline
        attempts = round(features[11+6*i]*config.max_attempts)
        retry = possible and attempts+1 < config.max_attempts
        output.append((slack, float(retry)))
    return output


def feature_audit():
    c = load_model_config()
    total = 0
    mismatch = []
    for seed in (42, 7, 19):
        logs = json.loads((PACK/f'training/C/seed{seed}/logs.json').read_text(encoding='utf-8'))
        for e in logs:
            for r in e['action_trace']:
                for i, (slack, retry) in enumerate(prediction_features_from_base(r['features'], r['mask'], c)):
                    total += 1
                    if abs(slack-r['features'][34+3*i]) > 1e-10 or retry != r['features'][35+3*i]:
                        mismatch.append([seed, e['scenario'], r['tick'], i])
    return {'candidate_checks': total, 'mismatches': mismatch,
            'derived_slack_retry_redundant': not mismatch,
            'flow_identity_in_base_numeric_observation': False,
            'debt_deterministic_function_of_entire_causal_history': True,
            'debt_deterministic_function_of_instantaneous_31_values': False}


def history_scenario(left):
    c = load_model_config()
    packets = (PacketSpec('warm_a', 0, 30720, 20, 'a', 'ua'),
               PacketSpec('warm_b', 4*30720, 30720, 20, 'b', 'ub'),
               PacketSpec('common', 8*30720, 30720, 20, 'common', 'uc'),
               PacketSpec('probe_a', 12*30720, 23040, 20, 'a', 'ua'),
               PacketSpec('probe_b', 12*30720, 23040, 20, 'b', 'ub'))
    outcomes = (('warm_a', (False, False) if left else (True, True)),
                ('warm_b', (True, True) if left else (False, False)),
                ('common', (True, True)), ('probe_a', (True, True)), ('probe_b', (True, True)))
    return Scenario('same_instant_left' if left else 'same_instant_right', 'identifiability', packets, outcomes)


def pause_at_probe(left):
    c = load_model_config()
    env = VQEnvironment(c, 'C', settings())
    obs, info = env.reset(history_scenario(left))
    while not obs.candidate_ids or 'probe_a' not in obs.candidate_ids:
        obs, _, done, _, _ = env.step(1 if obs.candidate_ids else 0)
        if done:
            raise ValueError('probe was not reached')
    return env, obs


def identifiability():
    output = {}
    observations = []
    for left in (True, False):
        env, obs = pause_at_probe(left)
        observations.append(obs)
        branches = {}
        for action in (0, 1, 2):
            e, o = pause_at_probe(left)
            o, _, done, _, _ = e.step(action)
            while not done:
                o, _, done, _, _ = e.step(0)
            r = e.report()
            branches[str(action)] = {'on_time_probe': sum(r['packets'][p]['on_time'] for p in ('probe_a', 'probe_b')),
                'final_debt': {f: str(e.vq.debts[f]) for f in ('a', 'b')},
                'worst_debt': float(max(e.vq.debts[f] for f in ('a', 'b')))}
        output['left' if left else 'right'] = {'tick': obs.tick, 'base': obs.features[:31],
            'extra': obs.features[31:], 'mask': obs.action_mask, 'candidate_ids': obs.candidate_ids,
            'prior_debt': {f: str(env.vq.debts[f]) for f in ('a', 'b')}, 'branches': branches,
            'best_total_on_time_actions': [int(a) for a, v in branches.items() if v['on_time_probe'] == max(vv['on_time_probe'] for vv in branches.values())],
            'best_worst_debt_actions': [int(a) for a, v in branches.items() if v['worst_debt'] == min(vv['worst_debt'] for vv in branches.values())]}
    output['identical_instantaneous_31_mask_ids_tick'] = all(
        a == b for a, b in ((observations[0].features[:31], observations[1].features[:31]),
        (observations[0].action_mask, observations[1].action_mask),
        (observations[0].candidate_ids, observations[1].candidate_ids), (observations[0].tick, observations[1].tick)))
    output['different_optimal_action_for_worst_debt'] = output['left']['best_worst_debt_actions'] != output['right']['best_worst_debt_actions']
    output['different_optimal_action_for_base_reward'] = output['left']['best_total_on_time_actions'] != output['right']['best_total_on_time_actions']
    output['scope'] = 'Same instantaneous state in shared kernel; objective-specific, not a general optimal RL claim. .75 ms is a labelled diagnostic.'
    return output


def intervene(obs, z_a, z_b):
    values = list(obs.features)
    values[32] = max(z_a, z_b)/(1+max(z_a, z_b))
    values[33] = z_a/(1+z_a)
    values[36] = z_b/(1+z_b)
    return replace(obs, features=tuple(values))


def counterfactual():
    _, original = pause_at_probe(True)
    output = {}
    for variant in ('B', 'C', 'C_calibrated'):
        for seed in (42, 7, 19):
            actor, _ = load_actor(PACK/f'training/{variant}/seed{seed}')
            base = actor.probabilities(intervene(original, 0, 0))
            rows = []
            for z in (0, 2, 14.4):
                for a, b in ((z, 0), (0, z), (z, z)):
                    obs = intervene(original, a, b)
                    probs = actor.probabilities(obs)
                    rows.append({'debt': [a, b], 'probabilities': probs,
                        'argmax': max(range(len(probs)), key=lambda i: probs[i]),
                        'TV_from_zero': .5*sum(abs(p-q) for p, q in zip(probs, base)),
                        'higher_debt_choice': None if a == b else 1 if a > b else 2})
            output[f'{variant}:{seed}'] = rows
    return {'state_tick': original.tick, 'base_features': original.features[:31],
            'mask': original.action_mask, 'cases': output,
            'scope': 'Feature intervention only: does not assert these histories were trained or establish downstream gain.'}


def diagnostic_replays(cases, recipe):
    actors = {(v, seed): load_actor(PACK/f'training/{v}/seed{seed}')[0]
              for v in recipe['variants'] for seed in recipe['policy_seeds']}
    result = {}
    for s, c, d, trace_seed in cases:
        rows = {}
        for (v, seed), actor in actors.items():
            report = run_episode(s, c, actor=actor, variant=v, history=True)
            audit = mechanism_audit(report, s, c, v)
            if not audit['passed']:
                raise ValueError('diagnostic replay failed physical/causal audit')
            write(OUT/'replays'/f'{s.name}_{v}_{seed}.json', portable(report))
            rows[f'{v}:{seed}'] = compact(report, s)
        for name, selector in (('first_legal', first_legal), ('debt_priority_prototype', debt_priority)):
            report = run_episode(s, c, variant='B', selector=selector, history=True)
            audit = mechanism_audit(report, s, c, 'B')
            if not audit['passed']:
                raise ValueError('prototype physical/causal audit failed')
            write(OUT/'replays'/f'{s.name}_{name}.json', portable(report))
            rows[name] = compact(report, s)
        result[s.name] = {'definition': d, 'trace_seed': trace_seed, 'results': rows,
            'attempt_rate_lower_bound_per_second': d['flows']/(d['period_ms']/1000),
            'maximum_UL_attempts_per_second': 2000,
            'unavoidable_structure': ('both attempts fail always' if d['p'] == 1 else
                'forced retry crosses CQF deadline boundary' if d.get('forced_retry') else
                'at most one of two .75ms packets per burst is reachable' if d['name'] == 'sustained_slot_contention' else
                'at most two of three packets can use the two 1ms opportunities' if d['name'] in ('burst_three_flows', 'sustained_overload') else
                'p=.7 implies iid two-failure floor .49 even with both attempts' if d['p'] == .7 else
                'no structural infeasibility conclusion from average capacity alone')}
        print('diagnosed '+s.name, flush=True)
    return result


def main():
    capture()
    recipe = json.loads(CONFIG.read_text(encoding='utf-8'))
    cases = diagnostic_cases(recipe)
    write(OUT/'suite.json', {'config_sha256': sha(CONFIG), 'frozen_83_case_suite_modified': False,
        'cases': [{'scenario': asdict(s), 'config': portable(asdict(c)), 'definition': d} for s, c, d, _ in cases]})
    result = {'training_audit': training_audit(), 'feature_audit': feature_audit(),
              'identifiability': identifiability(), 'counterfactual': counterfactual(),
              'diagnostic_replays': diagnostic_replays(cases, recipe),
              'new_training': False, 'G8_rule_modified': False, 'G8_passed': False}
    entry = capture()
    result['frozen_hashes_preserved'] = len(entry['hashes'])
    result['G1_G7_verified_after'] = verified_stage7()
    write(OUT/'review.json', result)
    print(json.dumps({'cases': len(cases), 'actor_replays': len(cases)*15,
        'prototype_replays': len(cases)*2, 'frozen_hashes': len(entry['hashes']),
        'identifiability': result['identifiability']['identical_instantaneous_31_mask_ids_tick'],
        'feature_audit': result['feature_audit'], 'G8_passed': False}, indent=2))


if __name__ == '__main__':
    main()
