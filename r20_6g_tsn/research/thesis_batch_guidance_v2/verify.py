"""Charged deterministic integration only. No training path or optimizer."""
import time
PROCESS_START = time.monotonic()
from dataclasses import asdict, replace
from fractions import Fraction as F
from itertools import product, permutations
from io import BytesIO
from pathlib import Path
from threading import Timer
import hashlib
import json
import os
import traceback

import numpy as np
import torch

from .runtime import (ROOT, SPEC_PATH, spec, flows, make_config, fixture, legal_actions,
                      edf, BatchSimulator, BatchEnvironment, ServiceVQ, project,
                      PublicPacket, Observation, terminal_reward)
from .controls import rule, sample, public_forecast
from .interfaces import (Policy, features, policy_action, parameter_sha, FLOW_IDS,
                         terminal_signals, multiplier_step, presence_probability)
from ...model.traffic import PacketSpec

OUT = ROOT/'artifacts/thesis_batch_guidance_v2_integration'
PROTOCOL = ROOT/'docs/THESIS_BATCH_GUIDANCE_V2_INTEGRATION_PROTOCOL.md'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def portable(value):
    if isinstance(value, F):
        return str(value)
    if hasattr(value, '__dataclass_fields__'):
        return portable(asdict(value))
    if isinstance(value, dict):
        return {str(k): portable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [portable(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as stream:
        json.dump(portable(value), stream, ensure_ascii=False, indent=2, allow_nan=False)


class Budget:
    def __init__(self):
        OUT.mkdir(parents=True, exist_ok=False)
        self.started = self.completed = self.expected_rejections = 0
        self.active = None
        self.constructed = False
        self.ledger = (OUT/'executions.jsonl').open('x', encoding='utf-8', buffering=1)
        self.timer = Timer(max(.001, spec()['integration']['wall_seconds']-(time.monotonic()-PROCESS_START)), self.timeout)
        self.timer.daemon = True
        self.timer.start()

    def state(self):
        return {'started': self.started, 'completed': self.completed,
                'expected_rejections': self.expected_rejections, 'training_updates': 0,
                'optimizer_constructions': 0, 'random_scenario_materializations': 0,
                'elapsed_seconds': time.monotonic()-PROCESS_START,
                'active': self.active, 'pid': os.getpid()}

    def timeout(self):
        try:
            write(OUT/'watchdog_stop.json', {'reason': '900-second hard stop', 'budget': self.state()})
        finally:
            os._exit(124)

    def check(self):
        if time.monotonic()-PROCESS_START >= spec()['integration']['wall_seconds']:
            raise RuntimeError('technical wall budget reached')

    def begin(self, name):
        self.check()
        if self.started >= spec()['integration']['start_cap_including_failures']:
            raise RuntimeError('technical start budget reached')
        if self.active is not None:
            raise RuntimeError('previous charged job unfinished')
        self.started += 1
        self.active, self.constructed = name, False
        self.ledger.write(json.dumps({'event': 'begin', **self.state()}, ensure_ascii=False)+'\n')

    def factory(self, config, outcomes, policy=edf):
        self.check()
        if self.active is None or self.constructed:
            raise RuntimeError('exactly one simulator per charged execution')
        self.constructed = True
        return BatchSimulator(config, outcomes, policy)

    def done(self, rejected=False):
        self.check()
        if rejected:
            self.expected_rejections += 1
        else:
            self.completed += 1
        self.ledger.write(json.dumps({'event': 'expected_rejection' if rejected else 'complete',
                                     **self.state()}, ensure_ascii=False)+'\n')
        self.active = None


def run():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    budget = Budget()
    protected = [ROOT.parent/'CURRENT_DELIVERY.md', ROOT/'configs/study_profile.json',
                 ROOT/'configs/thesis_batch_service_v1.json', ROOT/'configs/thesis_batch_learning_v1.json',
                 ROOT/'artifacts/thesis_batch_learning_v1/result.json',
                 ROOT/'artifacts/thesis_batch_learning_v1/budget.json',
                 ROOT/'artifacts/thesis_batch_learning_v1/development_gate.json']
    for folder in ('model', 'research/thesis_batch_service_v1', 'research/thesis_batch_learning_v1'):
        protected += list((ROOT/folder).glob('*.py'))
    before = {str(p.relative_to(ROOT.parent)): sha(p) for p in protected}
    write(OUT/'freeze.json', {'protocol_sha256': sha(PROTOCOL), 'spec_sha256': sha(SPEC_PATH),
                            'source_sha256': {p.name: sha(p) for p in Path(__file__).parent.glob('*.py')},
                            'old_files_sha256': before, 'budget': budget.state()})
    checks, records, pipeline_times = {}, [], {arm: [] for arm in spec()['arms']}
    def check(name, ok, detail=None):
        checks[name] = {'passed': bool(ok), 'detail': portable(detail)}
        write(OUT/'checks'/f'{len(checks):03d}.json', {'name': name, **checks[name]})
        if not ok:
            raise AssertionError(name)
        budget.check()

    def finish(name, sim, started):
        obs, reward = sim.finish_reports()
        check(name+':public_terminal', reward == F(sum(p.on_time for p in sim.packets.values()), len(sim.packets))
              and len(obs.reports) == len(sim.packets) and len({r.packet_id for r in obs.reports}) == len(sim.packets))
        record = {'name': name, 'P_s': reward, 'generated': len(obs.packets),
                  'delivered': sum(r.on_time for r in obs.reports),
                  'flow_D_N': {f: [sum(r.on_time for r in obs.reports if r.flow_id == f),
                                   sum(r.flow_id == f for r in obs.reports)] for f in FLOW_IDS},
                  'attempts': len(obs.sent), 'report_bytes': 24*len(obs.reports),
                  'RB_symbols': sum(len(r.opportunity.rb_indices)*r.opportunity.symbols for r in sim.resources.reservations),
                  'max_action_count': max(len(d['actions']) for d in sim.decisions),
                  'max_ready_distinct_packets': max(len(set(x for a in d['actions'] for x in a if x is not None)) for d in sim.decisions),
                  'elapsed_seconds': time.perf_counter()-started,
                  'terminal_tick': obs.tick}
        write(OUT/'records'/f'{name}.json', {'summary': record, 'reports': obs.reports,
                                          'packets': [asdict(p) for p in sim.packets.values()],
                                          'decisions': sim.decisions})
        records.append(record)
        budget.done()
        return obs, reward, record

    def execute(name, config, packets, outcomes, policy):
        budget.begin(name)
        start = time.perf_counter()
        sim = budget.factory(config, outcomes, policy)
        sim.add_trace(packets)
        return sim, start

    try:
        cfg = make_config()
        check('normalized_resource', len(flows()) == 10 and len({f['ue'] for f in flows()}) == 8
              and len(cfg.windows) == 8 and cfg.cqf_gate_packets == 2
              and max(max(o.rb_indices) for o in cfg.windows) == 47
              and F(48*12*30,1000) < 20 and min(o.budget_bits for o in cfg.windows) >= 320,
              {'occupied_MHz': F(432,25), 'periodic_packets': 192, 'same_load_per_lane': True})
        four = tuple(PacketSpec(f'{f["id"]}:0000',0,30720,20,f['id'],f['ue'])
                     for f in flows() if f['kind_id'] in ('A0','B0'))
        first_obs = None
        def first_only(obs, actions):
            return edf(obs, actions) if not obs.sent else (None,)*len(obs.opportunities)
        for profile in ('main','capacity_control'):
            config = make_config(profile)
            mean, vector = F(0), {f['id']: F(0) for f in flows()}
            for bits in product((False,True), repeat=4):
                name = profile+'_branch_'+''.join(map(lambda b: str(int(b)), bits))
                outcomes = {p.packet_id: (bit, False) for p,bit in zip(four,bits)}
                sim, started = execute(name, config, four, outcomes, first_only)
                sim.run(until_tick=config.windows[0].start_tick)
                decision = sim.decisions[0]
                obs, action = decision['observation'], decision['chosen']
                first_obs = obs if profile == 'main' else first_obs
                pred = ServiceVQ(config).vector(obs, action)
                end, _, record = finish(name, sim, started)
                weight = F(1)
                for bit in bits:
                    weight *= F(9,10) if bit else F(1,10)
                mean += weight*record['delivered']
                for report in end.reports:
                    vector[report.flow_id] += weight*report.on_time
                jobs = [(p.packet_id, config.windows[0].end_tick+config.decode_ticks+config.forwarding_ticks,
                         p.generation_tick+p.deadline_duration_ticks, config.wire_bits(20))
                        for p,bit in zip(four,bits) if bit]
                check(name+':projection', set(project(config,jobs)['delivered']) == {r.packet_id for r in end.reports if r.on_time})
            check(profile+':VQ_physical_exact', mean == sum(pred.values(), F(0))
                  and all(pred.get(f,F(0)) == v for f,v in vector.items()),
                  {'physical_mean': mean, 'VQ': pred, 'per_flow': vector})

        reference = make_config('reference')
        pair = four[:2]
        pair_mean = F(0)
        for bits in product((False,True), repeat=2):
            name = 'reference_pair_'+''.join(str(int(b)) for b in bits)
            sim, started = execute(name, reference, pair,
                                   {p.packet_id: (b,False) for p,b in zip(pair,bits)}, first_only)
            _, _, record = finish(name,sim,started)
            weight = F(1)
            for bit in bits:
                weight *= F(9,10) if bit else F(1,10)
            pair_mean += weight*record['delivered']
        check('reference_pair_unchanged', pair_mean == F(99,100))
        sim, started = execute('retry', cfg, pair[:1], {pair[0].packet_id: (False,True)}, edf)
        end, value, _ = finish('retry',sim,started)
        check('retry_after_ACK', value == 1 and len(end.sent) == 2
              and end.sent[1].start >= end.acks[0].tick+cfg.preparation_ticks)

        twins = []
        for success in (False,True):
            for future in (False,True):
                packets = pair[:1]+(replace(pair[1], generation_tick=50000),) if future else pair[:1]
                name = f'causal_{int(success)}_{int(future)}'
                sim, started = execute(name,cfg,packets,{p.packet_id:(success,True) for p in packets},edf)
                sim.run(until_tick=cfg.windows[0].end_tick+cfg.decode_ticks)
                twins.append(sim.public_observation(sim.now))
                finish(name,sim,started)
        check('unreleased_outcome_future_noninterference', all(obs == twins[0] for obs in twins))
        check('pending_probability_retained', ServiceVQ(cfg).value(twins[0]) == F(9,10))

        sim, started = execute('report_serial',reference,pair,{p.packet_id:(True,True) for p in pair},first_only)
        sim.run(until_tick=30720+3840+59-1)
        check('no_report_early', not sim.public_observation(sim.now).reports)
        try:
            terminal_reward(sim.public_observation(sim.now),1966080)
            raise AssertionError('premature report accepted')
        except ValueError:
            check('premature_reward_rejected',True)
        sim.run(until_tick=30720+3840+59)
        check('one_report_first',len(sim.public_observation(sim.now).reports) == 1)
        end,_,_ = finish('report_serial',sim,started)
        check('serial_failed_packet_in_denominator',len(end.reports) == 2 and sum(r.on_time for r in end.reports) == 1
              and end.reports[1].release-end.reports[0].release == 59)

        sim, started = execute('illegal_atomic',cfg,four,{p.packet_id:(True,True) for p in four},
                               lambda obs,actions:(four[0].packet_id,)*4)
        try:
            sim.run()
            raise AssertionError('illegal action accepted')
        except ValueError as error:
            check('illegal_rejected_before_commit',not sim.resources.reservations and not sim.outcomes.consumed,str(error))
            budget.done(rejected=True)

        actions = legal_actions(first_obs,cfg)
        sets = tuple(tuple(sorted(x for x in a if x is not None)) for a in actions)
        check('canonical_four_packet_count',len(actions) == 16 and len(set(sets)) == len(actions))
        orbit = set()
        for action in actions:
            orbit.update(permutations(action))
        check('lane_permutations_collapsed',len(orbit) == 209 and all(tuple(sorted(x for x in a if x is not None)) in sets for a in orbit),
              {'unique':len(actions),'labeled_lane_assignments':len(orbit)})
        same = replace(first_obs,packets=tuple(replace(p,ue_id='same') for p in first_obs.packets))
        check('same_UE_single_per_set',all(sum(x is not None for x in a) <= 1 for a in legal_actions(same,cfg)))
        marginal = ServiceVQ(cfg).marginal_table(first_obs,actions)
        check('marginal_affected_batch_identity',all(sum(m.values(),F(0)) == ServiceVQ(cfg).value(first_obs,a)-ServiceVQ(cfg).value(first_obs)
                                                   for a,m in zip(actions,marginal)))
        for action,m in zip(actions,marginal):
            chosen = [(p,yes) for p in four if p.packet_id in action for yes in (True,)]
            exact = F(0)
            for bits in product((False,True),repeat=len(chosen)):
                probability = F(1)
                for bit in bits:
                    probability *= F(9,10) if bit else F(1,10)
                exact += probability*min(2,sum(bits))
            check('marginal_bruteforce_'+str(actions.index(action)),sum(m.values(),F(0)) == exact)

        counts, initial = [], []
        models = {}
        for arm in spec()['arms']:
            model = Policy(42)
            models[arm] = model
            counts.append(sum(p.numel() for p in model.parameters()))
            initial.append(parameter_sha(model))
        check('same_capacity_initialization', len(set(counts)) == 1 and len(set(initial)) == 1,counts)
        data_plain = features(first_obs,actions,cfg,'VQ_plain')
        data_guided = features(first_obs,actions,cfg,'VQ_guided')
        check('same_VQ_network_inputs',all(torch.equal(a,b) for a,b in zip(data_plain[:3],data_guided[:3])))
        with torch.no_grad():
            plain_logits,_ = models['VQ_plain'](data_plain)
            guided_logits,_ = models['VQ_guided'](data_guided)
        check('exact_action_guidance_channel',torch.allclose(guided_logits-plain_logits,
              data_guided[3]*spec()['guidance']['eta']/spec()['guidance']['temperature'],atol=1e-12,rtol=0))
        for u in spec()['integration']['fixed_quantile_grid']:
            check('same_collection_deployment_'+str(u),policy_action(models['VQ_guided'],data_guided,actions,u) ==
                  actions[sample(guided_logits.numpy(),u)])
        buffer = BytesIO()
        torch.save(models['history'].state_dict(),buffer)
        buffer.seek(0)
        restored = Policy(44)
        restored.load_state_dict(torch.load(buffer,weights_only=True))
        check('checkpoint_io',parameter_sha(restored) == initial[0])
        # A finite-logit near-point-mass rule exists in policy probability space.
        target = actions.index(edf(first_obs,actions,2))
        desired = np.full(len(actions), 1e-6/len(actions))
        desired[target] += 1-1e-6
        residual = spec()['guidance']['temperature']*np.log(desired)-data_guided[3].numpy()
        reconstructed = np.exp((residual+data_guided[3].numpy())/spec()['guidance']['temperature'])
        check('score_probability_space_can_override_prior',np.allclose(reconstructed,desired,atol=1e-14),
              'algebraic policy-space witness only; not neural all-history realizability')

        main_packets = fixture()
        outcomes = {p.packet_id:(i%10 != 0,i%10 != 1) for i,p in enumerate(main_packets)}
        check('fixed_main_population',len(main_packets) == 198 and len({p.ue_id for p in main_packets}) == 8)
        baseline_timings = {}
        for name in spec()['rules']:
            durations = []
            controller = rule(name,cfg)
            def measured(obs,actions):
                budget.check()
                stamp = time.perf_counter()
                action = controller(obs,actions)
                durations.append(time.perf_counter()-stamp)
                return action
            job = 'mixed_'+name
            sim,started = execute(job,cfg,main_packets,outcomes,measured)
            final,_,record = finish(job,sim,started)
            baseline_timings[name] = {'mean_pipeline': float(np.mean(durations)),
                                      'max_pipeline': max(durations),'execution_seconds':record['elapsed_seconds']}
            if name == 'paced_EDF':
                signals = terminal_signals(final,{f:.9 for f in FLOW_IDS},{f:1. for f in FLOW_IDS})
                check('terminal_constraints_all_ten',len(signals['flow']) == 10 and all(v is not None for v in signals['flow'].values())
                      and signals['raw'] == float(terminal_reward(final,1966080)))
                no_event = replace(final,reports=tuple(r for r in final.reports if not r.flow_id.endswith('/E1')),
                                   packets=tuple(p for p in final.packets if not p.flow_id.endswith('/E1')))
                absent = terminal_signals(no_event,{f:.9 for f in FLOW_IDS},{f:1. for f in FLOW_IDS})
                check('zero_event_NA_not_zero',all(absent['flow'][f] is None and absent['constraint_components'][f] == 0
                      for f in FLOW_IDS if f.endswith('/E1')))
                multipliers = multiplier_step({f:0. for f in FLOW_IDS},{f:.8 for f in FLOW_IDS},{f:.9 for f in FLOW_IDS})
                check('constraint_shortfall_increases_multiplier',all(abs(v-.0045) < 1e-12 for v in multipliers.values()))
                check('event_conditional_presence_weight',abs(presence_probability('g0/E1')-(-math_expm1())) < 1e-15)
        small = fixture(1)
        sim,started = execute('reference_mixed_paced',reference,small,
                              {p.packet_id:(i%10 != 0,i%10 != 1) for i,p in enumerate(small)},rule('paced_EDF',reference,1))
        finish('reference_mixed_paced',sim,started)

        for arm in spec()['arms']:
            budget.begin('forward_'+arm)
            started = time.perf_counter()
            env = BatchEnvironment(cfg,main_packets,outcomes,budget.factory)
            obs,actions = env.reset()
            reward_sum, index = F(0), 0
            while not env.done:
                budget.check()
                stamp = time.perf_counter()
                encoded = features(obs,actions,cfg,arm)
                u = spec()['integration']['fixed_quantile_grid'][index%4]
                action = policy_action(models[arm],encoded,actions,u)
                pipeline_times[arm].append(time.perf_counter()-stamp)
                obs,reward,_,info = env.step(action)
                reward_sum += reward
                check(f'{arm}_step_{index}:raw_only',info['shaping'] == 0)
                actions = info['actions']
                index += 1
            check(arm+':raw_terminal_return',reward_sum == terminal_reward(obs,1966080))
            finish('forward_'+arm,env.sim,started)
            check(arm+':zero_updates',parameter_sha(models[arm]) == initial[0])
        control = make_config('capacity_control')
        for name in ('batch_EDF','paced_EDF'):
            job = 'control4_'+name
            sim,started = execute(job,control,main_packets,outcomes,rule(name,control))
            finish(job,sim,started)

        after = {str(p.relative_to(ROOT.parent)): sha(p) for p in protected}
        check('all_old_files_unchanged',before == after)
        check('planned_start_accounting',budget.started == 54 and budget.completed == 53 and budget.expected_rejections == 1)
        write(OUT/'result.json', {'passed':True,'checks':checks,'records':records,'budget':budget.state(),
                                 'baseline_timings':baseline_timings,
                                 'forward_pipeline':{a:{'mean':float(np.mean(t)),'max':max(t)} for a,t in pipeline_times.items()},
                                 'parameter_count':counts[0], 'training_permission':False,
                                 'conclusions':'technical integration only, no random performance or learning evidence'})
        print(json.dumps({'passed':True,'budget':budget.state(),'parameter_count':counts[0],
                          'timings':baseline_timings},ensure_ascii=False))
    except BaseException as error:
        write(OUT/'stop.json',{'passed':False,'error':repr(error),'traceback':traceback.format_exc(),
                               'budget':budget.state(),'checks':checks})
        raise
    finally:
        budget.timer.cancel()
        budget.ledger.close()


def math_expm1():
    import math
    return math.expm1(-(1966080-307200-1)/307200)


if __name__ == '__main__':
    run()
