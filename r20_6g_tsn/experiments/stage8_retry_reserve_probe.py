"""Predeclared retry-reserve mechanism evidence, no PPO updates or gate writes."""
from dataclasses import asdict
from fractions import Fraction
import json

from .stage8_reachability_debt_probe import (OUT as PRIOR, CONFIG as PRIOR_CONFIG,
    metric_summary, trace_oracle, missed_attribution)
from .stage8_diagnostics import (CONFIG as DIAG_CONFIG, OUT as DIAG_OUT, diagnostic_cases, first_legal)
from .stage8_protocol import settings
from .run_stage8 import mechanism_audit
from .run_stage7 import portable, digest
from ..mechanisms.vq_environment import VQEnvironment
from ..mechanisms.reachability_debt import CausalHistory, select as old_select
from ..mechanisms.retry_reserve import RULES, select, required_attempts
from ..model.config import load_model_config
from ..model.traffic import PacketSpec
from ..scenarios.scenario_trace import Scenario
from ..verification.stage7_integrity import ROOT, WORKSPACE, sha, write
from ..verification.stage7_readiness import verified_stage7

OUT = WORKSPACE/'artifacts/stage8_retry_reserve'
CONFIG = WORKSPACE/'configs/stage8_retry_reserve_probe.json'
LEGACY = ('reproduction/assumptions.py',
          'extensions/legacy_5g/tools/r222_gateway_vq_shaping_probe.py',
          'artifacts/legacy_5g/logs/r222_gateway_vq_shaping_probe.json',
          'artifacts/legacy_5g/logs/r224_aggregate.json',
          'docs/reports/FDRS与JointFlow对照及虚拟队列创新评估_20260928.md')


def capture():
    path = OUT/'entry.json'
    if not path.exists():
        old = json.loads((PRIOR/'entry.json').read_text(encoding='utf-8'))
        receipt_path = PRIOR/'prototype_review.json'
        receipt = json.loads(receipt_path.read_text(encoding='utf-8'))
        if not receipt['prototype_evidence_valid']:
            raise ValueError('prior mechanism evidence must be valid')
        hashes = dict(old['hashes'])
        hashes.update(receipt['input_hashes'])
        hashes[receipt_path.relative_to(ROOT).as_posix()] = sha(receipt_path)
        hashes.update({p: sha(ROOT/p) for p in LEGACY})
        write(path, {'hashes': hashes, 'protocol_sha256': sha(CONFIG), 'new_training': False})
    entry = json.loads(path.read_text(encoding='utf-8'))
    changes = [p for p, h in entry['hashes'].items() if sha(ROOT/p) != h]
    if changes or sha(CONFIG) != entry['protocol_sha256'] or not verified_stage7():
        raise ValueError('frozen inputs/protocol changed: '+repr(changes))
    return entry


def run_rule(scenario, config, rule):
    env = VQEnvironment(config, 'B', settings())
    obs, info = env.reset(scenario)
    history, decisions = CausalHistory(), []
    while not info['terminated']:
        context = env.base._context
        history.ingest(env.vq.settlements, context.tick)
        action, detail = select(context, config, rule, env.vq.debts, history)
        if not obs.action_mask[action]:
            raise ValueError('new rule cannot alter/escape the frozen action mask')
        decisions.append(detail)
        obs, _, done, truncated, _ = env.step(action)
        if truncated:
            raise ValueError('must completely drain the episode')
        info = {'terminated': done}
    report = env.report()
    report['retry_reserve_rule'] = rule
    report['retry_reserve_decisions'] = decisions
    report['scenario_inputs_sha256'] = digest(portable({'scenario': asdict(scenario), 'config': asdict(config)}))
    report['audit'] = mechanism_audit(report, scenario, config, 'B')
    if not report['audit']['passed']:
        raise ValueError('new prototype violated shared kernel semantics')
    return report


def extra_cases(config):
    definitions = (
        ('retry_vs_new_packet', (('old', 0, 61440, 'a'), ('new', 30720, 34560, 'b')),
         (('old', (False, True)), ('new', (True, True)))),
        ('last_success_over_retry_reserve', (('old', 0, 61439, 'a'), ('new', 30720, 34560, 'b')),
         (('old', (False, True)), ('new', (True, True)))),
        ('two_retry_demands_one_resource', (('old', 0, 61440, 'a'), ('new', 0, 61440, 'b')),
         (('old', (False, True)), ('new', (False, True)))))
    return [Scenario(name, 'predeclared causal guard counterexample',
                tuple(PacketSpec(pid, gen, deadline, 20, f, 'u'+f) for pid, gen, deadline, f in packets), outcomes)
            for name, packets, outcomes in definitions]


def pause_extra(scenario, config):
    """Public prefix deliberately defers the old retry, same for every branch.

    First current candidate is sent at 7688, then idle until 38408. This is an
    explanatory reachable state, not one of the formal evaluation policies.
    """
    env = VQEnvironment(config, 'B', settings())
    obs, _ = env.reset(scenario)
    while obs.tick < 38408:
        # Prefix names its packet explicitly; candidate order is not a policy.
        action = obs.candidate_ids.index('old')+1 if obs.tick == 7688 and 'old' in obs.candidate_ids else 0
        obs, _, done, _, _ = env.step(action)
        if done:
            raise ValueError('counterexample state not reached')
    h = CausalHistory()
    h.ingest(env.vq.settlements, obs.tick)
    return env, obs, h


def extra_counterexamples(config):
    result = {}
    for s in extra_cases(config):
        e, o, h = pause_extra(s, config)
        decisions = {}
        for rule in ('EDF', 'P1_reachability', 'P2_debt', *RULES):
            fn = select if rule in RULES else old_select
            action, detail = fn(e.base._context, config, rule, e.vq.debts, h)
            decisions[rule] = {'action': action, 'selected_id': o.candidate_ids[action-1] if action else None,
                               'detail': detail}
        branches = {}
        for action in range(sum(o.action_mask)):
            env, obs, _ = pause_extra(s, config)
            obs, _, done, _, _ = env.step(action)
            while not done:
                hist = CausalHistory()
                hist.ingest(env.vq.settlements, obs.tick)
                selected, _ = select(env.base._context, config, 'P1R', env.vq.debts, hist)
                obs, _, done, _, _ = env.step(selected)
            report = env.report()
            if not mechanism_audit(report, s, config, 'B')['passed']:
                raise ValueError('extra branch violated kernel')
            write(OUT/'extra_replays'/f'{s.name}_action{action}.json', portable(report))
            branches[str(action)] = metric_summary(report, s)
        result[s.name] = {'tick': o.tick, 'base_31': o.features[:31], 'mask': o.action_mask,
                          'ids': o.candidate_ids, 'decisions': decisions, 'branches': branches}
    return result


def history_scenario(patterns, left, name):
    config = load_model_config()
    packets, outcomes, cycle = [], [], 0
    # Different packet counts are allowed; swapping histories keeps total elapsed
    # time/last neutral feedback/current two candidates exactly unchanged.
    for f, sequence in zip(('a', 'b'), patterns if left else tuple(reversed(patterns))):
        for i, success in enumerate(sequence):
            pid = f'h:{f}:{i}'
            packets.append(PacketSpec(pid, cycle*4*config.ticks_per_ms, config.deadline_ticks, 20, f, 'u'+f))
            outcomes.append((pid, (success, success)))
            cycle += 1
    packets.append(PacketSpec('common', cycle*4*config.ticks_per_ms, config.deadline_ticks, 20, 'common', 'uc'))
    outcomes.append(('common', (True, True)))
    cycle += 1
    for f in ('a', 'b'):
        packets.append(PacketSpec('probe_'+f, cycle*4*config.ticks_per_ms, 23040, 20, f, 'u'+f))
        outcomes.append(('probe_'+f, (True, True)))
    return Scenario(name+'_'+str(left), 'predeclared historical objective counterexample', tuple(packets), tuple(outcomes))


def pause_history(scenario, config):
    e = VQEnvironment(config, 'B', settings())
    o, _ = e.reset(scenario)
    while 'probe_a' not in o.candidate_ids:
        o, _, done, _, _ = e.step(first_legal(e, o))
        if done:
            raise ValueError('history probe unavailable')
    h = CausalHistory()
    h.ingest(e.vq.settlements, o.tick)
    return e, o, h


HISTORY_PATTERNS = {
    'one_miss': ([False], [True]),
    'three_misses': ([False]*3, [True]*3),
    'mixed_history': ([False, True, False], [True]*3),
    'long_memory': ([False]*8+[True]*8, [True]*14+[False]*2),
    'same_counts_different_order': ([False]*2+[True]*18, [True]*18+[False]*2),
    'unequal_flow_packet_counts': ([True]*17+[False]*3, [True, False])}


def history_counterexamples(config):
    result = {}
    for name, patterns in HISTORY_PATTERNS.items():
        sides, states = {}, []
        for left in (True, False):
            s = history_scenario(patterns, left, name)
            e, o, h = pause_history(s, config)
            states.append((o.features[:31], o.tick, o.action_mask, o.candidate_ids))
            decisions = {rule: select(e.base._context, config, rule, e.vq.debts, h)[0] for rule in RULES}
            branches = {}
            for action in (0, 1, 2):
                env, obs, _ = pause_history(s, config)
                obs, _, done, _, _ = env.step(action)
                while not done:
                    obs, _, done, _, _ = env.step(0)
                report = env.report()
                per = metric_summary(report, s)['per_flow']
                branches[str(action)] = {
                    'on_time_probe': sum(report['packets']['probe_'+f]['on_time'] for f in ('a', 'b')),
                    'worst_cumulative_miss_ratio': max(per[f]['miss_ratio'] for f in ('a', 'b')),
                    'worst_proxy_debt': float(max(env.vq.debts[f] for f in ('a', 'b')))}
            sides['left' if left else 'right'] = {
                'debts': {f: str(e.vq.debts[f]) for f in ('a', 'b')},
                'EWMA': {f: str(h.score(f, 'ewma')) for f in ('a', 'b')},
                'cumulative': {f: str(h.score(f, 'cumulative')) for f in ('a', 'b')},
                'decisions': decisions, 'branches': branches,
                'throughput_optimal_actions': [int(a) for a, b in branches.items() if b['on_time_probe'] == max(v['on_time_probe'] for v in branches.values())],
                'fairness_optimal_actions': [int(a) for a, b in branches.items() if b['worst_cumulative_miss_ratio'] == min(v['worst_cumulative_miss_ratio'] for v in branches.values())]}
        result[name] = {'identical_instantaneous_31_tick_ids_mask': states[0] == states[1], 'sides': sides}
    return result


def main():
    entry = capture()
    recipe = json.loads(CONFIG.read_text(encoding='utf-8'))
    cases = diagnostic_cases(json.loads(DIAG_CONFIG.read_text(encoding='utf-8')))
    config = load_model_config()
    # Commit all diagnostic/counterexample inputs before executing any new rule.
    write(OUT/'suite_precommit.json', {'protocol_sha256': sha(CONFIG),
        'cases': portable([{'scenario': asdict(s), 'config': asdict(c)} for s, c, _, _ in cases]),
        'extra_cases': portable([asdict(s) for s in extra_cases(config)]),
        'history_cases': portable([asdict(history_scenario(p, left, n)) for n, p in HISTORY_PATTERNS.items() for left in (True, False)])})
    result = {}
    for s, c, definition, seed in cases:
        oracle, rows = trace_oracle(s, c), {}
        for key in recipe['reused_controls']:
            path = (DIAG_OUT/'replays'/f'{s.name}_A_{key.split(":")[1]}.json' if key.startswith('P0:')
                    else PRIOR/'replays'/f'{s.name}_{key}.json')
            report = json.loads(path.read_text(encoding='utf-8'))
            rows[key] = {**metric_summary(report, s), 'source_path': path.relative_to(ROOT).as_posix(), 'source_sha256': sha(path)}
        for rule in RULES:
            report = run_rule(s, c, rule)
            if report['metrics']['on_time'] > oracle['trace_oracle_max_on_time']:
                raise ValueError('offline physical bound exceeded')
            write(OUT/'replays'/f'{s.name}_{rule}.json', portable(report))
            rows[rule] = {**metric_summary(report, s), 'attribution': missed_attribution(report, oracle)}
        result[s.name] = {'definition': definition, 'trace_seed': seed, 'oracle': oracle, 'results': rows}
        print('reserve-probed '+s.name, flush=True)
    history = history_counterexamples(config)
    extras = extra_counterexamples(config)
    capture()
    write(OUT/'review.json', {'cases': result, 'history_counterexamples': history,
        'extra_counterexamples': extras, 'new_main_replays': len(cases)*len(RULES),
        'reused_control_references': len(cases)*len(recipe['reused_controls']),
        'old_bound_files': len(entry['hashes']), 'G1_G7_verified': verified_stage7(),
        'new_training': False, 'G8_passed': False,
        'nominal_iid_examples_not_guarantees': {
            'p=.1_rho=.9_required_attempts': required_attempts('.1', '.9'),
            'p=.1_rho=.99_required_attempts': required_attempts('.1', '.99'),
            'p=.7_rho=.99_required_attempts': required_attempts('.7', '.99')}})
    print('96 new main replays; no training or gate change.', flush=True)


if __name__ == '__main__':
    main()
