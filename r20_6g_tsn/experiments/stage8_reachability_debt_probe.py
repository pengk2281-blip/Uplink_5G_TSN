"""Limited untrained mechanism probe over the old, protected 24-case suite."""
from collections import Counter, defaultdict
from dataclasses import asdict
from fractions import Fraction
import json

from .stage8_diagnostics import (OUT as PRIOR, CONFIG as PRIOR_CONFIG, diagnostic_cases,
                                compact, first_legal, history_scenario)
from .stage8_protocol import settings
from .run_stage8 import mechanism_audit
from .run_stage7 import portable, digest
from ..mechanisms.reachability_debt import RULES, CausalHistory, future_windows, select
from ..mechanisms.vq_environment import VQEnvironment
from ..model.config import load_model_config
from ..model.traffic import PacketSpec
from ..scenarios.scenario_trace import Scenario
from ..verification.stage7_integrity import ROOT, WORKSPACE, sha, write
from ..verification.stage7_readiness import verified_stage7

OUT = WORKSPACE / 'artifacts/stage8_reachability_debt'
CONFIG = WORKSPACE / 'configs/stage8_reachability_debt_probe.json'


def capture():
    path = OUT/'entry.json'
    if not path.exists():
        old = json.loads((PRIOR/'entry.json').read_text(encoding='utf-8'))
        receipt = json.loads((PRIOR/'diagnostic_review.json').read_text(encoding='utf-8'))
        hashes = dict(old['hashes'])
        hashes.update(receipt['input_hashes'])
        hashes[(PRIOR/'diagnostic_review.json').relative_to(ROOT).as_posix()] = sha(PRIOR/'diagnostic_review.json')
        if not receipt['diagnosis_evidence_valid']:
            raise ValueError('prior diagnostic evidence must be valid')
        write(path, {'hashes': hashes, 'protocol_sha256': sha(CONFIG), 'new_training': False})
    entry = json.loads(path.read_text(encoding='utf-8'))
    changed = [p for p, h in entry['hashes'].items() if sha(ROOT/p) != h]
    if changed or entry['protocol_sha256'] != sha(CONFIG) or not verified_stage7():
        raise ValueError('protected evidence/protocol changed: '+repr(changed))
    return entry


def run_rule(scenario, config, rule):
    # B supplies the frozen causal proxy ledger; no C reward/penalty is used.
    env = VQEnvironment(config, 'B', settings())
    obs, info = env.reset(scenario)
    history, decisions = CausalHistory(), []
    while not info['terminated']:
        context = env.base._context
        history.ingest(env.vq.settlements, context.tick)
        action, detail = select(context, config, rule, env.vq.debts, history)
        if not obs.action_mask[action]:
            raise ValueError('prototype selected an invalid original action')
        decisions.append(detail)
        obs, _, done, truncated, _ = env.step(action)
        if truncated:
            raise ValueError('complete drain required')
        info = {'terminated': done}
    report = env.report()
    report['prototype_rule'] = rule
    report['prototype_decisions'] = decisions
    report['online_policy_inputs'] = 'immutable current Context, public calendar/config, past causal proxy settlements/debt only'
    audit = mechanism_audit(report, scenario, config, 'B')
    if not audit['passed']:
        raise ValueError('shared-kernel audit failed: '+repr(audit))
    report['audit'] = audit
    return report


def metric_summary(report, scenario):
    result = compact(report, scenario)
    ratios = [1-v['miss_ratio'] for v in result['per_flow'].values()]
    result['jain_on_time_fraction'] = sum(ratios)**2/(len(ratios)*sum(x*x for x in ratios)) if any(ratios) else None
    return result


def individual_paths(scenario, config):
    """OFFLINE outcomes may be used here, never by select/run_rule.

    Paths account for preparation, feedback, retry preparation and strict CQF.
    This is a frozen-trace oracle, NOT an online policy or a reliability bound.
    """
    outcomes = scenario.outcome_mapping()
    paths, types = {}, {}
    for p in scenario.packets:
        deadline = p.generation_tick+p.deadline_duration_ticks
        pdu = config.pdu_bits(p.payload_bytes)
        windows = [(a, b) for a, b, bits in future_windows(config, p.generation_tick+config.preparation_ticks, deadline)
                   if pdu <= bits]
        nominal = [(a, b) for a, b in windows if config.optimistic_delivery(b) <= deadline]
        branch = outcomes[p.packet_id]
        options = []
        if branch[0]:
            options = [(a,) for a, _ in nominal]
        elif config.max_attempts > 1 and branch[1]:
            for a, b in windows:
                ready = b+config.decode_ticks+config.feedback_ticks+config.preparation_ticks
                options += [(a, r) for r, end in windows
                            if r >= ready and config.optimistic_delivery(end) <= deadline]
        paths[p.packet_id] = sorted(set(options))
        types[p.packet_id] = ('timing_infeasible' if not nominal else
                             'channel_all_attempts_failed' if not any(branch) else
                             'channel_timing_coupled_no_retry_path' if not options else
                             'individually_feasible')
    return paths, types


def trace_oracle(scenario, config):
    paths, types = individual_paths(scenario, config)
    # Exact resource-packing only for this small, non-overlapping-UL suite.
    # Distinct successful UL ends must feed distinct CQF service batches.
    span = {a: b for p in scenario.packets for a, b, _ in
            future_windows(config, p.generation_tick+config.preparation_ticks,
                           p.generation_tick+p.deadline_duration_ticks)}
    ends = sorted(span.values())
    if len({config.cqf_boundary(b+config.decode_ticks+config.forwarding_ticks) for b in ends}) != len(ends):
        raise ValueError('oracle would need CQF joint-buffer constraints')
    slots = {pid: {slot for option in options for slot in option} for pid, options in paths.items()}
    todo, components = {pid for pid, v in slots.items() if v}, []
    while todo:
        component = {min(todo)}
        while True:
            occupied = set().union(*(slots[p] for p in component))
            more = {p for p in todo if slots[p] & occupied}
            if more <= component:
                break
            component |= more
        todo -= component
        components.append(sorted(component))
    if any(len(c) > 3 for c in components):
        raise ValueError('probe oracle intentionally limited to <=3-packet conflict components')

    def solve(ids, used=frozenset()):
        if not ids:
            return 0
        pid = ids[0]
        best = solve(ids[1:], used)
        for option in paths[pid]:
            if not used.intersection(option):
                best = max(best, 1+solve(ids[1:], used.union(option)))
        return best

    maximum = sum(solve(c) for c in components)
    feasible = sum(bool(v) for v in paths.values())
    return {'trace_oracle_max_on_time': maximum, 'individual_infeasible': len(paths)-feasible,
            'minimum_additional_capacity_losses': feasible-maximum,
            'packet_classification': types, 'classification_counts': dict(Counter(types.values())),
            'largest_conflict_component': max(map(len, components), default=0),
            'all_first_attempts_successful': all(b[0] for b in scenario.outcome_mapping().values()),
            'scope': 'offline trace-oracle; random outcomes known only here; a stochastic gap is not an online scheduler-fault proof'}


def missed_attribution(report, oracle):
    counts = Counter()
    for pid, packet in report['packets'].items():
        if not packet['on_time']:
            category = oracle['packet_classification'][pid]
            counts[category if category != 'individually_feasible' else 'contention_or_policy_not_uniquely_assigned'] += 1
    total = report['metrics']['on_time']
    return {'actual_missed_categories': dict(counts),
            'oracle_gap': oracle['trace_oracle_max_on_time']-total,
            'certified_deterministic_scheduling_deficit': oracle['trace_oracle_max_on_time']-total
             if oracle['all_first_attempts_successful'] else None}


def probe_scenario(patterns, left):
    """Opposite histories, then an identical current pair and last feedback."""
    c = load_model_config()
    packets, outcomes, cycle = [], [], 0
    for i, (a_success, b_success) in enumerate(zip(*patterns)):
        for flow, success in (('a', a_success), ('b', b_success)):
            pid = f'h{i:02d}:{flow}'
            if not left:
                success = b_success if flow == 'a' else a_success
            packets.append(PacketSpec(pid, cycle*4*c.ticks_per_ms, c.deadline_ticks, 20, flow, 'u'+flow))
            outcomes.append((pid, (success, success)))
            cycle += 1
    packets.append(PacketSpec('common', cycle*4*c.ticks_per_ms, c.deadline_ticks, 20, 'common', 'uc'))
    outcomes.append(('common', (True, True)))
    cycle += 1
    for flow in ('a', 'b'):
        pid = 'probe_'+flow
        packets.append(PacketSpec(pid, cycle*4*c.ticks_per_ms, 23040, 20, flow, 'u'+flow))
        outcomes.append((pid, (True, True)))
    return Scenario('identical_state_'+str(left), 'history objective identification, not training', tuple(packets), tuple(outcomes))


def paused_probe(scenario, config):
    env = VQEnvironment(config, 'B', settings())
    obs, _ = env.reset(scenario)
    while 'probe_a' not in obs.candidate_ids:
        obs, _, done, _, _ = env.step(first_legal(env, obs))
        if done:
            raise ValueError('probe did not become available')
    history = CausalHistory()
    history.ingest(env.vq.settlements, obs.tick)
    return env, obs, history


def identifiability_cases():
    patterns = {'one_miss': ([False], [True]),
                'three_misses': ([False]*3, [True]*3),
                'mixed_history': ([False, True, False], [True]*3),
                'long_memory': ([False]*8+[True]*8, [True]*14+[False]*2)}
    c, result = load_model_config(), {}
    for name, pattern in patterns.items():
        sides, instants = {}, []
        for left in (True, False):
            scenario = probe_scenario(pattern, left)
            env, obs, history = paused_probe(scenario, c)
            instants.append((obs.features[:31], obs.action_mask, obs.candidate_ids, obs.tick))
            actions = {rule: select(env.base._context, c, rule, env.vq.debts, history)[0] for rule in RULES}
            branches = {}
            for action in (0, 1, 2):
                e, o, _ = paused_probe(scenario, c)
                o, _, done, _, _ = e.step(action)
                while not done:
                    o, _, done, _, _ = e.step(0)
                r = e.report()
                # Exclude neutral common flow from the fairness objective.
                per = metric_summary(r, scenario)['per_flow']
                branches[str(action)] = {
                    'on_time_probe': sum(r['packets']['probe_'+f]['on_time'] for f in ('a', 'b')),
                    'worst_actual_cumulative_miss': max(per[f]['miss_ratio'] for f in ('a', 'b')),
                    'worst_proxy_debt': float(max(e.vq.debts[f] for f in ('a', 'b')))}
            sides['left' if left else 'right'] = {
                'instantaneous_31': obs.features[:31], 'tick': obs.tick, 'mask': obs.action_mask,
                'debts': {f: str(env.vq.debts[f]) for f in ('a', 'b')}, 'rule_actions': actions,
                'recent': {f: str(history.score(f, 'recent')) for f in ('a', 'b')},
                'cumulative': {f: str(history.score(f, 'cumulative')) for f in ('a', 'b')},
                'branches': branches,
                'throughput_optimal_actions': [int(a) for a, v in branches.items() if v['on_time_probe'] == max(b['on_time_probe'] for b in branches.values())],
                'cumulative_fairness_optimal_actions': [int(a) for a, v in branches.items() if v['worst_actual_cumulative_miss'] == min(b['worst_actual_cumulative_miss'] for b in branches.values())]}
        result[name] = {'sides': sides, 'instantaneous_31_ids_mask_tick_equal': instants[0] == instants[1],
                        'throughput_optimal_set_equal': sides['left']['throughput_optimal_actions'] == sides['right']['throughput_optimal_actions'],
                        'fairness_optimal_set_differs': sides['left']['cumulative_fairness_optimal_actions'] != sides['right']['cumulative_fairness_optimal_actions']}
    return result


def main():
    entry = capture()
    recipe = json.loads(PRIOR_CONFIG.read_text(encoding='utf-8'))
    cases, result = diagnostic_cases(recipe), {}
    write(OUT/'suite.json', {'protocol_sha256': sha(CONFIG), 'prior_suite_sha256': sha(PRIOR_CONFIG),
                            'cases': portable([{'scenario': asdict(s), 'config': asdict(c)} for s, c, _, _ in cases])})
    for scenario, config, definition, trace_seed in cases:
        oracle, rows = trace_oracle(scenario, config), {}
        for seed in (42, 7, 19):
            path = PRIOR/'replays'/f'{scenario.name}_A_{seed}.json'
            report = json.loads(path.read_text(encoding='utf-8'))
            if not mechanism_audit(report, scenario, config, 'A')['passed']:
                raise ValueError('old PPO report invalid')
            rows['P0:'+str(seed)] = {**metric_summary(report, scenario),
                'attribution': missed_attribution(report, oracle),
                'reused_frozen_report': path.relative_to(ROOT).as_posix(), 'sha256': sha(path)}
        reports = {}
        for rule in RULES:
            report = run_rule(scenario, config, rule)
            report['scenario_inputs_sha256'] = digest(portable({'scenario': asdict(scenario), 'config': asdict(config)}))
            reports[rule] = report
            if report['metrics']['on_time'] > oracle['trace_oracle_max_on_time']:
                raise ValueError('simulation exceeded exact offline resource bound')
            write(OUT/'replays'/f'{scenario.name}_{rule}.json', portable(report))
            rows[rule] = {**metric_summary(report, scenario), 'attribution': missed_attribution(report, oracle)}
        old_debt = json.loads((PRIOR/'replays'/f'{scenario.name}_debt_priority_prototype.json').read_text(encoding='utf-8'))
        reproduced = portable(reports['P2_debt']['packets']) == old_debt['packets']
        if not reproduced:
            raise ValueError('P2 changed the previous debt-only control')
        result[scenario.name] = {'definition': definition, 'trace_seed': trace_seed, 'oracle': oracle,
                                 'P2_matches_prior_packet_records': reproduced, 'results': rows}
        print('probed '+scenario.name, flush=True)
    id_cases = identifiability_cases()
    capture()
    write(OUT/'review.json', {'cases': result, 'identifiability': id_cases,
                             'new_kernel_replays': len(cases)*len(RULES), 'reused_frozen_PPO_replays': len(cases)*3,
                             'old_bound_files': len(entry['hashes']), 'G1_G7_verified': verified_stage7(),
                             'new_training': False, 'G8_passed': False, 'G8_rule_changed': False})
    print('Completed 168 untrained replays and 72 certified PPO references; G8 remains false.', flush=True)


if __name__ == '__main__':
    main()
