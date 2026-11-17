"""Finite deterministic integration verification, never a training experiment."""
from dataclasses import asdict, replace
from fractions import Fraction as F
from itertools import product
from pathlib import Path
import hashlib
import json
import time
import traceback

from .runtime import (ROOT, SPEC_PATH, BatchSimulator, BatchEnvironment, ServiceVQ,
                      PublicPacket, Sent, Ack, Observation, eligible, legal_actions,
                      make_config, periodic_fixture, project, settings, terminal_reward,
                      edf, paced_edf, value_greedy, select_action)
from ...model.traffic import PacketSpec
from ...model.resources import ResourceBook
from ...g2_models import radio_capacity

OUT = ROOT / 'artifacts/thesis_batch_service_v1'
PROTOCOL = ROOT / 'docs/THESIS_BATCH_SERVICE_V1_PROTOCOL.md'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def portable(x):
    if isinstance(x, F):
        return str(x)
    if hasattr(x, '__dataclass_fields__'):
        return portable(asdict(x))
    if isinstance(x, dict):
        return {str(k): portable(v) for k, v in x.items()}
    if isinstance(x, (tuple, list)):
        return [portable(v) for v in x]
    return x


def save(path, obj):
    path.write_text(json.dumps(portable(obj), ensure_ascii=False, indent=2), encoding='utf-8')


class Budget:
    def __init__(self):
        OUT.mkdir(parents=True, exist_ok=True)
        self.path = OUT / 'budget.json'
        self.state = json.loads(self.path.read_text(encoding='utf-8')) if self.path.exists() else {
            'environment_starts': 0, 'completed': 0, 'expected_rejections': 0,
            'failed_cases': 0, 'wall_seconds': 0, 'attempts': 0,
            'training_updates': 0, 'random_trajectories': 0}
        self.prior_wall = self.state['wall_seconds']
        self.start = time.perf_counter()
        self.state['attempts'] += 1
        self.attempt = self.state['attempts']
        self.persist()

    def persist(self):
        self.state['wall_seconds'] = self.prior_wall + time.perf_counter() - self.start
        save(self.path, self.state)

    def check(self):
        self.persist()
        cap = settings()['integration_budget']
        if self.state['wall_seconds'] >= cap['wall_seconds']:
            raise RuntimeError('wall-time budget stop')

    def create(self, config, outcomes, policy=edf):
        self.check()
        if self.state['environment_starts'] >= settings()['integration_budget']['environment_starts_including_failures']:
            raise RuntimeError('execution budget stop')
        self.state['environment_starts'] += 1
        self.persist()  # Charge before construction, including failure.
        return BatchSimulator(config, outcomes, policy)

    def complete(self):
        self.state['completed'] += 1
        self.persist()


def run():
    budget = Budget()
    suffix = f'attempt_{budget.attempt}'
    # Freeze BEFORE the first environment construction; old hashes are read-only.
    protected = [ROOT/'configs/study_profile.json', ROOT/'model/config.py',
                 ROOT/'model/event_engine.py', ROOT/'model/cqf_service.py', ROOT/'model/resources.py',
                 ROOT/'mechanisms/shadow_gateway.py', ROOT/'configs/stage8c3c.json',
                 ROOT/'artifacts/thesis_research_direction_selection_20261016/accounting_and_mechanism_checks.json',
                 ROOT.parent/'CURRENT_DELIVERY.md']
    before = {str(p.relative_to(ROOT.parent)): sha(p) for p in protected}
    manifest = {'config_sha256': sha(SPEC_PATH), 'protocol_sha256': sha(PROTOCOL),
                'code_sha256': {p.name: sha(p) for p in Path(__file__).parent.glob('*.py')},
                'old_files_sha256': before, 'budget_before': dict(budget.state),
                'fixed_fixtures': ['two-packet four exact decode branches at K=1 and K=2',
                                  'paced same pair', 'two-attempt retry', 'ACK/future-generation twins',
                                  'same UE', 'illegal atomic rejection', 'idle denominator',
                                  'CQF boundary -1/equal/+1', '64ms mixed three fixed event times',
                                  'reset-step greedy/categorical fixed quantiles']}
    save(OUT/f'{suffix}_freeze.json', manifest)
    checks, cases = {}, []

    def check(name, condition, detail=None):
        checks[name] = {'pass': bool(condition), 'detail': detail}
        if not condition:
            raise AssertionError(name)
        budget.check()

    def finish(name, sim):
        obs, reward = sim.finish_reports()
        budget.complete()
        metrics = sim.metrics()
        check(name+':report_reconstruction',
              reward == F(sum(p.on_time for p in sim.packets.values()), len(sim.packets))
              and len(obs.reports) == len(sim.packets)
              and set(r.packet_id for r in obs.reports) == set(sim.packets))
        by_flow = {}
        for report in obs.reports:
            d, n = by_flow.get(report.flow_id, (0, 0))
            by_flow[report.flow_id] = (d+int(report.on_time), n+1)
        record = {'name': name, 'P_s': reward, 'per_flow_D_N': by_flow,
                  'report_payload_bytes': 24*len(obs.reports),
                  'report_link_bits': 24*8*len(obs.reports),
                  'report_serialized_ticks': 59*len(obs.reports),
                  'final_tick': sim.now, 'physical_metrics': metrics,
                  'attempts': len(sim.resources.reservations),
                  'RB_symbols': sum(len(r.opportunity.rb_indices)*r.opportunity.symbols for r in sim.resources.reservations),
                  'terminal_reports': obs.reports}
        save(OUT/f'{suffix}_{name}.json', record)
        cases.append({k:v for k,v in record.items() if k not in ('terminal_reports','physical_metrics')})
        return obs, reward

    def pair():
        return (PacketSpec('A0:0000',0,30720,flow_id='A0',ue_id='ueA0'),
                PacketSpec('B0:0000',0,30720,flow_id='B0',ue_id='ueB0'))

    def first_batch_only(obs, actions):
        return edf(obs, actions) if not obs.sent else tuple(None for _ in obs.opportunities)

    try:
        spec = settings()
        c = make_config(1)
        raw = json.loads((ROOT/'configs/study_profile.json').read_text(encoding='utf-8'))
        p = {k:v['value'] for k,v in raw['parameters'].items()}
        cap = radio_capacity(rbs=12,symbols=2,subcarriers_per_rb=p['subcarriers_per_rb'],
                modulation_order=p['modulation_order'],target_code_rate=p['target_code_rate'],
                overhead_re_per_rb=p['overhead_re_per_rb'],tb_crc_bits=p['tb_crc_bits'],
                l2_overhead_bytes=p['l2_overhead_bytes'],packet_size_bytes=p['packet_size_bytes'])
        check('new_resource_accounting', cap.payload_budget_bits == 350
              and cap.payload_budget_bits >= 320 and F(24*12*30,1000) < 20
              and c.wire_bits(20)*2 <= c.cqf_cycle_bits,
              {'TB_budget': cap.payload_budget_bits,'occupied_MHz':F(216,25),
               'K1_share':F(672,12500),'K2_share':F(1344,12500),
               'scope':'new RE-budget abstraction only; no inherited G2/G3 or full NR certificate'})
        check('report_serialization_rounding',59 == -(-(24*8*30720)//100000))
        for quota in (1,2):
            c = make_config(quota)
            physical_mean, drop_mean = F(0), F(0)
            prediction = None
            for bits in product((False,True),repeat=2):
                outcomes = {p.packet_id:(bit,False) for p,bit in zip(pair(),bits)}
                sim = budget.create(c,outcomes,first_batch_only)
                sim.add_trace(pair())
                sim.run(until_tick=c.windows[0].start_tick)
                dec = sim.decisions[0]
                vq = ServiceVQ(c)
                prediction = vq.value(dec['observation'],dec['chosen'])
                obs, reward = finish(f'K{quota}_pair_{int(bits[0])}{int(bits[1])}',sim)
                weight = F(1)
                for bit in bits:
                    weight *= F(9,10) if bit else F(1,10)
                physical_mean += weight*sum(r.on_time for r in obs.reports)
                drop_mean += weight*sum(p.failure_reason=='cqf_buffer_overflow' for p in sim.packets.values())
                jobs = [(packet.packet_id,c.windows[0].end_tick+c.decode_ticks+c.forwarding_ticks,
                         packet.generation_tick+packet.deadline_duration_ticks,c.wire_bits(20))
                        for packet,yes in zip(pair(),bits) if yes]
                projected = project(c,jobs)
                check(f'K{quota}_branch_{bits}:projection',
                      set(projected['delivered']) == {p.packet_id for p in sim.packets.values() if p.on_time}
                      and set(projected['dropped']) == {p.packet_id for p in sim.packets.values() if p.failure_reason=='cqf_buffer_overflow'})
            check(f'K{quota}_exact_effective_value',prediction == physical_mean
                  and physical_mean == (F(99,100) if quota==1 else F(9,5)),
                  {'VQ':prediction,'physical_expectation':physical_mean,'overflow_expectation':drop_mean})
        c = make_config(1)
        sim = budget.create(c,{p.packet_id:(True,True) for p in pair()},paced_edf)
        sim.add_trace(pair())
        finish('pair_separate_windows',sim)
        check('actual_controllable_batch_coupling',sum(p.on_time for p in sim.packets.values())==2,
              'same two packets: burst both successes delivers 1; separated windows deliver 2; deterministic mechanism, not RL gain')

        solo = pair()[:1]
        sim = budget.create(c,{solo[0].packet_id:(False,True)},edf)
        sim.add_trace(solo)
        obs,reward = finish('retry_after_ACK',sim)
        check('retry_limit_and_preparation',reward==1 and len(obs.sent)==2
              and obs.sent[1].start >= obs.acks[0].tick+c.preparation_ticks)

        # Independent twins: future outcomes and future arrivals cannot alter a prefix.
        twins = []
        checkpoint = c.windows[0].end_tick+c.decode_ticks
        for yes in (False,True):
            for future in (False,True):
                extras = (PacketSpec('future',307200,122880,flow_id='E1',ue_id='ueA1'),) if future else ()
                sim = budget.create(c,{solo[0].packet_id:(yes,True),'future':(True,True)},edf)
                sim.add_trace(solo+extras)
                sim.run(until_tick=checkpoint)
                prefix = sim.public_observation(checkpoint)
                check(f'prefix_{yes}_{future}:no_hidden_field',not prefix.acks and not prefix.reports
                      and len(prefix.packets)==1 and len(prefix.sent)==1)
                check(f'prefix_{yes}_{future}:no_unacked_retry',not eligible(prefix,c))
                twins.append(prefix)
                finish(f'causal_{int(yes)}_{int(future)}',sim)
        check('hidden_outcome_and_future_arrival_noninterference',all(t==twins[0] for t in twins))
        vq = ServiceVQ(c)
        check('pending_keeps_time_and_probability',vq.value(twins[0])==F(9,10)
              and vq.jobs(twins[0])[0][0][1] == c.windows[0].end_tick+c.decode_ticks+c.forwarding_ticks)

        sim = budget.create(c,{p.packet_id:(True,True) for p in pair()},edf)
        sim.add_trace(pair())
        deadline, delay, serial = 30720,3840,59
        sim.run(until_tick=deadline+delay+serial-1)
        pre = sim.public_observation(sim.now)
        check('report_not_released_early',not pre.reports)
        try:
            terminal_reward(pre,deadline)
            raise AssertionError('premature terminal reward accepted')
        except ValueError:
            pass
        sim.run(until_tick=deadline+delay+serial)
        one = sim.public_observation(sim.now)
        check('report_serial_queue_one_released',len(one.reports)==1)
        final,_=finish('report_delay_and_serialization',sim)
        check('report_covers_failed_packet',len(final.reports)==2 and sum(r.on_time for r in final.reports)==1
              and final.reports[1].release-final.reports[0].release==59)

        same_ue = tuple(replace(p,ue_id='one_UE') for p in pair())
        sim=budget.create(c,{p.packet_id:(True,True) for p in same_ue},edf)
        sim.add_trace(same_ue)
        finish('same_UE_serial_only',sim)
        check('same_UE_common_action_mask',all(sum(x is not None for x in a)<=1
              for d in sim.decisions for a in d['actions']))
        sim=budget.create(c,{p.packet_id:(True,True) for p in pair()},lambda obs,actions:('A0:0000','A0:0000'))
        sim.add_trace(pair())
        try:
            sim.run()
            raise AssertionError('illegal action accepted')
        except ValueError as exc:
            check('illegal_action_atomic',not sim.resources.reservations and not sim.outcomes.consumed,
                  str(exc))
            budget.state['expected_rejections']+=1
            budget.persist()
        sim=budget.create(c,{p.packet_id:(True,True) for p in pair()},lambda obs,actions:tuple(None for _ in obs.opportunities))
        sim.add_trace(pair())
        obs,reward=finish('all_idle_full_denominator',sim)
        check('unscheduled_packets_count_as_failures',reward==0 and len(obs.reports)==2)

        for delta in (-1,0,1):
            packet=PacketSpec('edge',0,19200)
            sim=budget.create(c,{})
            sim.add_gateway_trace((packet,),{'edge':15360+delta})
            obs,reward=finish(f'CQF_boundary_{delta+1}',sim)
            check(f'CQF_boundary_{delta}:strict_next',sim.packets['edge'].delivery_tick == (19200 if delta<0 else 23040)
                  and reward == int(delta<0))

        # Entire finite mixed cohort: fixed legitimate event times, not random draws.
        mixed=periodic_fixture(event_ticks=(307200,921600,1536000))
        check('mixed_fixture_generation_budget',len(mixed)==99
              and sum(p.flow_id=='E1' for p in mixed)==3)
        for quota in (1,2):
            cfg=make_config(quota)
            for name,policy in (('EDF',edf),('paced',paced_edf),('VQ_myopic',value_greedy(cfg))):
                sim=budget.create(cfg,{p.packet_id:(True,True) for p in mixed},policy)
                sim.add_trace(mixed)
                obs,reward=finish(f'K{quota}_mixed_{name}',sim)
                check(f'K{quota}_{name}:causal_population',all(
                    p.generation<=d['tick'] for d in sim.decisions for p in d['observation'].packets))
                check(f'K{quota}_{name}:terminal_replay_exact',ServiceVQ(cfg).value(obs)==sum(r.on_time for r in obs.reports))
                check(f'K{quota}_{name}:tail_drained',not sim.queue and not sim.cqf.active and not sim.cqf.collecting)
                save(OUT/f'{suffix}_K{quota}_{name}_decisions.json',sim.decisions)
            sim=budget.create(cfg,{p.packet_id:(False,False) for p in mixed},edf)
            sim.add_trace(mixed)
            obs,reward=finish(f'K{quota}_mixed_all_radio_fail',sim)
            check(f'K{quota}:all_fail_public_reward',reward==0 and len(obs.reports)==99)

        # A real step path, one fixed greedy and one fixed categorical quantile path.
        for guided,greedy in ((False,True),(True,True),(True,False)):
            env=BatchEnvironment(c,mixed,{p.packet_id:(True,True) for p in mixed},
                                 guided=guided,simulator_factory=budget.create)
            obs,actions=env.reset()
            shaped_total,raw_total,deltas=F(0),F(0),[]
            while not env.done:
                budget.check()
                preferred=edf(obs,actions)
                weights=[F(2) if a==preferred else F(1) for a in actions]
                action=select_action(actions,weights,greedy=greedy,uniform=F(3,7))
                obs,reward,done,info=env.step(action)
                shaped_total+=reward
                raw_total+=info['raw_reward']
                deltas.append(info['shaping'])
                actions=info['actions']
            budget.complete()
            check(f'step_{guided}_{greedy}:potential_telescope',sum(deltas)==-env.initial_potential
                  and shaped_total==raw_total-env.initial_potential and raw_total==env.raw_terminal_reward)
            check(f'step_{guided}_{greedy}:no_physical_reward_read',raw_total==F(sum(r.on_time for r in obs.reports),len(obs.packets)))
            cases.append({'name':f'step_guided_{guided}_greedy_{greedy}',
                          'P_s':raw_total,'reward_sum':shaped_total,'steps':len(deltas)})
        # Negative API inputs: no new environments or hidden model rollouts.
        future_ack=replace(twins[0],acks=(Ack(solo[0].packet_id,1,twins[0].tick+1,True),))
        try:
            vq.value(future_ack)
            raise AssertionError('future ACK accepted')
        except ValueError:
            checks['future_ACK_rejected']={'pass':True}
        first_obs=Observation(c.windows[0].start_tick,tuple(PublicPacket(p.packet_id,p.flow_id,p.ue_id,p.generation_tick,p.generation_tick+p.deadline_duration_ticks,p.payload_bytes) for p in pair()),(),(),(),tuple(c.opportunities(c.windows[0].start_tick)))
        actions=legal_actions(first_obs,c)
        check('greedy_sampling_common_set',all(select_action(actions,[1]*len(actions),greedy=False,uniform=F(q,17)) in actions for q in range(17))
              and select_action(actions,[1]*len(actions),greedy=True) in actions)
        after={str(p.relative_to(ROOT.parent)):sha(p) for p in protected}
        check('all_old_files_unchanged',after==before)
        check('frozen_protocol_and_config_unchanged',sha(SPEC_PATH)==manifest['config_sha256']
              and sha(PROTOCOL)==manifest['protocol_sha256'])
        budget.check()
        result={'status':'technical_checks_passed','checks':checks,'cases':cases,
                'budget':budget.state,'stop_reason':'planned finite integration suite completed; no training launched',
                'legacy_G2_G3_recertified':False,'old_stops_preserved':True,
                'RL_advantage':'unknown','VQ_learning_increment':'unknown',
                'technical_learning_interface_ready':True,
                'finite_learning_execution_admitted':False,
                'remaining_before_training':['public short planner and matched control encoding integration',
                                             'freeze exact learning/data/CI implementation and budget using measured cost'],
                'interpretation':'deterministic fixture differences are integration evidence, not generalization/performance estimates'}
        save(OUT/f'{suffix}_result.json',result)
        save(OUT/'result.json',result)
        print(json.dumps({'status':result['status'],'checks':len(checks),'budget':budget.state},ensure_ascii=False))
    except Exception:
        budget.state['failed_cases']+=1
        budget.persist()
        result={'status':'stopped_on_failure','error':traceback.format_exc(),'checks':checks,
                'cases':cases,'budget':budget.state,'training_admitted':False}
        save(OUT/f'{suffix}_result.json',result)
        save(OUT/'result.json',result)
        print(json.dumps({'status':result['status'],'error':result['error'],'budget':budget.state},ensure_ascii=False))
        raise
    finally:
        budget.persist()


if __name__=='__main__':
    run()
