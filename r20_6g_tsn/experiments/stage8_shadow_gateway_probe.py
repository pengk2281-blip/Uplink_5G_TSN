"""Frozen-actor reward replay; no updates, speculative policy rollout or gate write."""
import ast
from collections import Counter
from dataclasses import asdict, replace
from fractions import Fraction
import json
from types import SimpleNamespace

from .stage7_suite import load_suite
from .stage8_protocol import settings
from .run_stage8 import mechanism_audit
from .run_stage7 import portable, semantic_value, digest
from .stage8_retry_reserve_probe import OUT as PRIOR
from ..mechanisms.vq_environment import VQEnvironment
from ..mechanisms.virtual_service import local_snapshot, KnownPacket, CausalSnapshot
from ..mechanisms.reachability_debt import CausalHistory
from ..mechanisms.shadow_gateway import ShadowGateway, ShadowJob, project_jobs, preference, PREFERENCES
from ..baselines.base_scheduler import Candidate, Context, FeedbackObservation
from ..model.config import load_model_config
from ..verification.stage7_integrity import ROOT, WORKSPACE, sha, write
from ..verification.stage7_readiness import verified_stage7
from rl_training.ppo_runtime import PPO
from rl_training.train_ppo import bindings

OUT = WORKSPACE/'artifacts/stage8_shadow_gateway'
CONFIG = WORKSPACE/'configs/stage8_shadow_gateway_probe.json'
CHECKPOINTS = {42: 'artifacts/stage6/training/seed42/last.pt',
               7: 'artifacts/stage6/training/seed7/last.pt',
               19: 'artifacts/stage7/training/seed19/last.pt'}
LEGACY = ('extensions/legacy_5g/tools/r222_gateway_vq_shaping_probe.py',
          'extensions/legacy_5g/tools/perturb_p1b_retrain_budget.py',
          'extensions/legacy_5g/tools/perturb_p1b_agent_budget_regate.py',
          'extensions/legacy_5g/tools/d13_e2e_agent_gate.py',
          'extensions/legacy_5g/tools/perturb_d6_mixed_retrain.py',
          'extensions/legacy_5g/tools/r224_regime_sweep_probe.py',
          'reproduction/core/cmappo_v3.py', 'reproduction/core/simulation_v4.py',
          'artifacts/legacy_5g/logs/r222_gateway_vq_shaping_probe.json',
          'artifacts/legacy_5g/logs/r224_aggregate.json',
          'docs/design/legacy_5g/shadow_queue_conditions_R223.md')
PLAN = WORKSPACE/'docs/STAGE8_SHADOW_GATEWAY_PLAN.md'


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def capture():
    path = OUT/'entry.json'
    if not path.exists():
        receipt_path = PRIOR/'prototype_review.json'
        receipt = read(receipt_path)
        if not receipt['prototype_evidence_valid']:
            raise ValueError('valid preceding evidence required')
        hashes = dict(read(PRIOR/'entry.json')['hashes'])
        hashes.update(receipt['input_hashes'])
        hashes[receipt_path.relative_to(ROOT).as_posix()] = sha(receipt_path)
        hashes.update({p: sha(ROOT/p) for p in LEGACY})
        write(path, {'hashes': hashes, 'protocol_sha256': sha(CONFIG), 'plan_sha256': sha(PLAN),
                     'new_training': False, 'G8_change': False})
    entry = read(path)
    changes = [p for p, h in entry['hashes'].items() if sha(ROOT/p) != h]
    if changes or sha(CONFIG) != entry['protocol_sha256'] or sha(PLAN) != entry['plan_sha256'] or not verified_stage7():
        raise ValueError('protected evidence/protocol changed: '+repr(changes))
    return entry


def replay(actor, scenario, config, *, evaluation_seed=0):
    env = VQEnvironment(config, 'A', settings())  # ledger only; original 31-input actor/reward.
    observation, info = env.reset(scenario, seed=evaluation_seed)
    shadow, history = ShadowGateway(config), CausalHistory()
    shadow.advance(local_snapshot(env.base))
    decisions, rewards = [], []
    history.ingest(env.vq.settlements, observation.tick)
    while not info['terminated']:
        context = env.base._context
        snapshot = local_snapshot(env.base)
        shadow.advance(snapshot)
        probabilities = actor.probabilities(observation)
        rows = shadow.actions(context, env.vq.debts, history, probabilities)
        action, _, _ = actor.act(observation, deterministic=True)
        if action != preference(rows, 'base'):
            raise ValueError('cost probe changed the base PPO tie rule')
        decisions.append({'snapshot': asdict(snapshot), 'context': asdict(context),
                          'debts': {f: str(z) for f, z in env.vq.debts.items()},
                          'rows': rows, 'preferences': {r: preference(rows, r) for r in PREFERENCES},
                          'executed_original_action': action})
        before = shadow.state()
        observation, raw, done, truncated, step_info = env.step(action)
        if truncated:
            raise ValueError('complete drain required')
        shadow.advance(local_snapshot(env.base))
        after = shadow.state()
        penalties = {r: Fraction(0) for r in ('Z', 'EWMA', 'cumulative')}
        # Use the statistic BEFORE each settlement, including simultaneous batches.
        while history.cursor < len(env.vq.settlements):
            row = env.vq.settlements[history.cursor]
            delta = Fraction(row['delta'])
            penalties['Z'] += Fraction(row['pressure'])
            penalties['EWMA'] += history.score(row['flow_id'], 'ewma')*delta
            penalties['cumulative'] += history.score(row['flow_id'], 'cumulative')*delta
            history.ingest(env.vq.settlements[:history.cursor+1], observation.tick)
        shadow_penalty = after['loss_count']-before['loss_count']
        chosen = rows[action]
        guard_penalty = chosen['S2_new_path_loss_lower']+chosen['retry_reserve_loss']
        values = {'base': raw, 'Z': raw-float(penalties['Z']), 'shadow_S1': raw-shadow_penalty,
                  'EWMA': raw-float(penalties['EWMA']), 'cumulative': raw-float(penalties['cumulative']),
                  'guard_shadow': raw-guard_penalty-shadow_penalty,
                  'guard_Z': raw-guard_penalty-float(penalties['Z']),
                  'guard_shadow_Z': raw-guard_penalty-shadow_penalty-float(penalties['Z'])}
        rewards.append({'decision_tick': context.tick, 'reported_at_tick': observation.tick,
                        'base_reward': raw, 'penalties': {k: str(v) for k, v in penalties.items()},
                        'new_confirmed_shadow_losses': shadow_penalty,
                        'guard_path_and_reserve_cost': guard_penalty, 'values': values})
        info = {'terminated': done}
    report = portable(env.report())
    report.update(shadow_decisions=portable(decisions), shadow_reward_replays=rewards,
                  shadow_confirmed_projection=shadow.state(), online_true_CQF_or_delivery_read=False,
                  scenario_inputs_sha256=digest(portable({'scenario': asdict(scenario), 'config': asdict(config)})))
    report['audit'] = mechanism_audit(report, scenario, config, 'A')
    if not report['audit']['passed']:
        raise ValueError('frozen kernel/reward/causality audit failed')
    return report


def structural_bound(config):
    ends = [cycle*config.calendar_period_ticks+w.end_tick for cycle in (0, 1) for w in config.windows]
    gap = min(b-a for a, b in zip(ends, ends[1:]))
    return {'minimum_radio_release_gap_ticks': gap, 'two_CQF_cycles_ticks': 2*config.cqf_cycle_ticks,
            'at_most_one_packet_per_legal_TB': all(w.budget_bits < 2*config.pdu_bits(20) for w in config.windows),
            'radio_only_no_gate_congestion': gap > 2*config.cqf_cycle_ticks,
            'radio_attempts_per_second': len(config.windows)*config.ticks_per_ms*1000/config.calendar_period_ticks,
            'CQF_gate_packets_per_second': config.ticks_per_ms*1000/config.cqf_cycle_ticks}


def probe_state(config, *, deadlines=(30720, 61440), debt=(0, 0), feedback=()):
    packets = tuple(KnownPacket(pid, flow, 0, d, 20) for pid, flow, d in zip(('a', 'b'), ('fa', 'fb'), deadlines))
    snapshot = CausalSnapshot(7688, packets, feedback)
    cands = tuple(Candidate(p.packet_id, p.flow_id, p.flow_id, 0, p.deadline_tick,
                            config.preparation_ticks, 0, 256) for p in packets
                  if config.optimistic_delivery(9880) <= p.deadline_tick)
    context = Context(7688, '0:0', 9880, tuple(range(12)), 350, cands, feedback, 2, ())
    s = ShadowGateway(config); s.advance(snapshot)
    h = CausalHistory()
    rows = s.actions(context, dict(zip(('fa', 'fb'), debt)), h, [0.01, 0.39, 0.60])
    return {'rows': rows, 'preferences': {r: preference(rows, r) for r in PREFERENCES}}


def counterfactuals():
    c = load_model_config()
    standard = probe_state(c)
    phase1 = probe_state(replace(c, cqf_phase_ticks=1))
    feedback1 = probe_state(replace(c, feedback_ticks=c.feedback_ticks+565))
    histories = {'zero': probe_state(c, debt=(0, 0)), 'a_high': probe_state(c, debt=(9, 1)),
                 'b_high': probe_state(c, debt=(1, 9))}
    two_jobs = (ShadowJob('j1', 'f1', 1, 30720, 672), ShadowJob('j2', 'f2', 2, 30720, 672))
    # Standalone gateway ingress verifies the projection; not reachable via frozen UL.
    from ..model.event_engine import Simulator
    from ..model.traffic import PacketSpec
    sim = Simulator(c)
    sim.add_gateway_trace((PacketSpec('j1', 0, 30720, 20), PacketSpec('j2', 0, 30720, 20)), {'j1': 1, 'j2': 2})
    sim.run()
    gateway_report = portable(sim.export())
    # Same local known packet/returned ACK, hidden background changes actual service.
    projections = [project_jobs((two_jobs[1],), c)]*2
    actual = []
    for background in (False, True):
        sim = Simulator(c)
        specs = [PacketSpec('j2', 0, 30720, 20)]
        entries = {'j2': 2}
        if background:
            specs.append(PacketSpec('j1', 0, 30720, 20)); entries['j1'] = 1
        sim.add_gateway_trace(tuple(specs), entries); sim.run()
        actual.append(portable(sim.export()))
    return {'equal_history_different_CQF_phase': {'phase0': standard, 'phase1': phase1},
            'equal_history_different_retry_timing': {'base': standard, 'feedback_plus565_ticks': feedback1},
            'equal_history_different_deadlines': {'long': probe_state(c, deadlines=(61440, 61440)), 'mixed': standard},
            'equal_shadow_different_history': histories,
            'standalone_same_batch_gateway': {'projection': project_jobs(two_jobs, c), 'actual': gateway_report,
                'reachable_from_frozen_UL': False},
            'hidden_gateway_occupancy_indistinguishability': {'same_legal_prediction': projections,
                'offline_actual_reports': actual, 'hidden_background_not_a_formal_radio_scenario': True}}


def old_mechanism_audit():
    path = ROOT/LEGACY[0]
    tree = ast.parse(path.read_text(encoding='utf-8'))
    node = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == '_VirtualGateway')
    ns = {'FRESHNESS_W': 2}
    # Execute only the archived pure queue class; import no old runtime/train code.
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), 'exec'), ns)
    gateway = ns['_VirtualGateway'](SimpleNamespace(tsn_queue_size=3, T_frame=8, slot_duration_ms=.125))
    gateway.future = [(0, i) for i in range(30)]
    waste = gateway.advance(8)
    log = read(ROOT/'artifacts/legacy_5g/logs/r222_gateway_vq_shaping_probe.json')
    model_files = [p.relative_to(ROOT).as_posix() for p in (ROOT/'artifacts/legacy_5g').rglob('*.pt')
                   if 'r222' in str(p) or 'r221' in str(p)]
    return {'source_sha256': sha(path), 'standalone_30_arrivals_at_slot0_waste': waste,
            'clock': gateway.clock, 'pending': gateway.pending, 'capacity': gateway.cap,
            'holding_state_not_Lyapunov_debt': True, 'recorded_R222_log': log,
            'locally_available_R221_R222_checkpoints': model_files,
            'old_checkpoint_replay_possible': bool(model_files),
            'R224_sigma_meaning': 'unaccounted_arrival_fraction_not_measurement_error',
            'R224_log': read(ROOT/'artifacts/legacy_5g/logs/r224_aggregate.json')}


def summary(report):
    decisions = report['shadow_decisions']
    rows = [r for d in decisions for r in d['rows']]
    return {'metrics': report['metrics'], 'decisions': len(decisions), 'action_rows': len(rows),
            'S1_nonzero_loss_upper_rows': sum(r['S1_loss_delta_upper'] != 0 for r in rows),
            'S1_nonzero_drop_upper_rows': sum(r['S1_drop_upper'] != 0 for r in rows),
            'S3_nonzero_pressure_upper_rows': sum(r['S3_gate_excess_upper'] != 0 for r in rows),
            'S2_nonzero_new_path_loss_rows': sum(r['S2_new_path_loss_lower'] != 0 for r in rows),
            'retry_reserve_nonzero_loss_rows': sum(r['retry_reserve_loss'] != 0 for r in rows),
            'preference_changes_vs_base': {r: sum(d['preferences'][r] != d['preferences']['base'] for d in decisions) for r in PREFERENCES},
            'shadow_added_changes_vs_guard_only': sum(d['preferences']['guard_shadow'] != d['preferences']['guard_only'] for d in decisions),
            'shadow_added_changes_vs_guard_Z': sum(d['preferences']['guard_shadow_Z'] != d['preferences']['guard_Z'] for d in decisions),
            'reward_sequence_shadow_equals_base': all(r['values']['shadow_S1'] == r['values']['base'] for r in report['shadow_reward_replays']),
            'reward_totals': {key: sum(r['values'][key] for r in report['shadow_reward_replays']) for key in read(CONFIG)['reward_replays']},
            'maximum_absolute_reward': max((abs(v) for r in report['shadow_reward_replays'] for v in r['values'].values()), default=0)}


def main():
    entry = capture()
    _, cases = load_suite()
    precommit = {'protocol_sha256': sha(CONFIG), 'plan_sha256': sha(PLAN),
                 'cases': portable([{'scenario': asdict(s), 'config': asdict(c)} for s, c, *_ in cases]),
                 'checkpoint_hashes': {str(seed): sha(WORKSPACE/p) for seed, p in CHECKPOINTS.items()},
                 'counterfactual_config': 'fixed definitions in source, no outcome-based selection',
                 'probe_source_sha256': sha(__file__)}
    if (OUT/'suite_precommit.json').exists() and read(OUT/'suite_precommit.json') != precommit:
        raise ValueError('precommitted diagnostic inputs changed')
    write(OUT/'suite_precommit.json', precommit)
    result = {}
    for seed, path in CHECKPOINTS.items():
        actor = PPO.load(WORKSPACE/path, expected_bindings=bindings())
        before = actor.parameter_digest(), actor.updates
        for s, c, definition, trace_seed, overlay in cases:
            report = replay(actor, s, c)
            if seed == 42:
                old = read(WORKSPACE/'artifacts/stage7/evaluation/replays'/f'{s.name}_PPO_without_VQ.json')
                keys = ('packets', 'events', 'metrics', 'rl_steps', 'effective_integer_config')
                matches = {k: semantic_value(report[k]) == semantic_value(old[k]) for k in keys}
                if not all(matches.values()):
                    raise ValueError('frozen PPO Stage7 semantics changed: '+repr(matches))
                report['matches_frozen_stage7'] = matches
            write(OUT/'replays'/f'{s.name}_seed{seed}.json', report)
            result[s.name+':'+str(seed)] = dict(summary(report), policy_seed=seed, trace_seed=trace_seed, definition=definition)
        if before != (actor.parameter_digest(), actor.updates):
            raise ValueError('weights/optimizer update count changed')
        print('frozen seed '+str(seed)+': 83 counterfactual reward replays', flush=True)
    write(OUT/'counterfactuals.json', portable(counterfactuals()))
    write(OUT/'legacy_audit.json', old_mechanism_audit())
    capture()
    write(OUT/'review.json', {'cases': result, 'main_replays': len(result),
        'bound': structural_bound(load_model_config()), 'protected_files': len(entry['hashes']),
        'G1_G7_verified': verified_stage7(), 'new_training': False, 'G8_passed': False})


if __name__ == '__main__':
    main()
