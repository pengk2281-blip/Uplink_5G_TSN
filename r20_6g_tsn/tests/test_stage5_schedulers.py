import copy
from dataclasses import FrozenInstanceError, asdict
import json
from pathlib import Path
import tempfile
import unittest
from r20_6g_tsn.adapters.scheduler_adapter import ScheduledSimulator
from r20_6g_tsn.baselines.base_scheduler import Candidate, Context, Decision
from r20_6g_tsn.baselines.fifo import FIFO
from r20_6g_tsn.baselines.edf import EDF
from r20_6g_tsn.experiments.run_baselines import replay, run_all
from r20_6g_tsn.model.config import load_model_config
from r20_6g_tsn.model.event_engine import Simulator
from r20_6g_tsn.model.traffic import PacketSpec
from r20_6g_tsn.scenarios.scenario_trace import DEFAULT_TRACE, load_scenarios


class RecordingFIFO(FIFO):
    def __init__(self):
        self.observations = []

    def select(self, context):
        self.observations.append(context)
        return super().select(context)


class Invalid(FIFO):
    def __init__(self, change):
        self.change = change

    def select(self, context):
        decision = asdict(super().select(context))
        decision.update(self.change)
        return Decision(**decision)


class SchedulerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = load_model_config()
        cls.scenarios, cls.trace_hash = load_scenarios(cls.config)
        cls.cases = {s.name: s for s in cls.scenarios}

    def context(self):
        a = Candidate('a', 'f0', 'ue0', 0, 61440, 7124, 0, 256)
        b = Candidate('b', 'f1', 'ue1', 564, 31284, 7688, 0, 256)
        return Context(7688, '0:0', 9880, tuple(range(12)), 350, (a, b), (), 2, ())

    def test_fifo_order(self):
        self.assertEqual(FIFO().select(self.context()).packet_ids, ('a',))

    def test_edf_absolute_deadline(self):
        self.assertEqual(EDF().select(self.context()).packet_ids, ('b',))

    def test_stable_tie_break_and_no_mutation(self):
        context = self.context()
        a, b = context.candidates
        b = Candidate('b', b.flow_id, b.ue_id, 0, a.deadline_tick, b.ready_tick, 1, b.pdu_bits)
        context = Context(7688, '0:0', 9880, tuple(range(12)), 350, (b, a), (), 2, ())
        for policy in (FIFO(), EDF()):
            self.assertEqual(policy.select(context).packet_ids, ('a',))
            self.assertEqual(context.candidates, (b, a))

    def test_empty_queue(self):
        c = self.context()
        c = Context(c.tick, c.opportunity_id, c.end_tick, c.rb_indices, c.budget_bits, (), (), 0, ())
        self.assertEqual(FIFO().select(c).packet_ids, ())
        self.assertEqual(EDF().select(c).packet_ids, ())

    def test_observations_immutable(self):
        c = self.context()
        with self.assertRaises(FrozenInstanceError):
            c.tick = 0
        with self.assertRaises(FrozenInstanceError):
            c.candidates[0].deadline_tick = 0

    def test_no_private_or_future_fields(self):
        record = asdict(self.context())
        self.assertEqual(set(record), {'tick','opportunity_id','end_tick','rb_indices','budget_bits',
                                      'candidates','feedback_history','local_queue_packets','service_history'})
        forbidden = {'outcomes', 'success', 'delivery_tick', 'cqf_enqueue_tick', 'cqf_collecting', 'future_packets'}
        self.assertFalse(forbidden.intersection(asdict(self.context().candidates[0])))

    def assert_invalid(self, change):
        sim = ScheduledSimulator(self.config, Invalid(change), {'a': (True, True), 'b': (True, True)})
        sim.add_trace([PacketSpec('a', 0, 30720), PacketSpec('b', 0, 30720)])
        with self.assertRaises(ValueError):
            sim.run()
        self.assertEqual(sim.resources.reservations, [])
        self.assertEqual(sum(p.attempt_count for p in sim.packets.values()), 0)

    def test_reject_nonexistent_packet(self):
        self.assert_invalid({'packet_ids': ('missing',)})

    def test_reject_double_allocation(self):
        self.assert_invalid({'packet_ids': ('a','b')})

    def test_reject_other_opportunity(self):
        self.assert_invalid({'opportunity_id': 'future:0'})

    def test_reject_extra_resource(self):
        self.assert_invalid({'rb_indices': tuple(range(13))})

    def test_reject_resource_subset(self):
        self.assert_invalid({'rb_indices': (0,)})

    def test_unprepared_packet_never_observed(self):
        policy = RecordingFIFO()
        sim = ScheduledSimulator(self.config, policy, {'a': (True, True)})
        sim.add_trace([PacketSpec('a', 6000, 30720)])
        sim.run()
        self.assertEqual(policy.observations[0].candidates, ())
        self.assertEqual(sim.packets['a'].first_tx_tick, 20856)

    def test_no_future_generation_leak(self):
        policies = [RecordingFIFO(), RecordingFIFO()]
        for i, policy in enumerate(policies):
            sim = ScheduledSimulator(self.config, policy, {'a': (True, True), 'later': (False, False)})
            specs = [PacketSpec('a', 0, 30720)]
            if i:
                specs.append(PacketSpec('later', 122880, 30720))
            sim.add_trace(specs)
            sim.run(until_tick=7688)
        self.assertEqual(policies[0].observations, policies[1].observations)

    def test_future_failure_trace_cannot_change_initial_observation(self):
        policies = [RecordingFIFO(), RecordingFIFO()]
        for success, policy in zip((True, False), policies):
            sim = ScheduledSimulator(self.config, policy, {'a': (success, True)})
            sim.add_trace([PacketSpec('a', 0, 30720)])
            sim.run(until_tick=10976)
        self.assertEqual(policies[0].observations, policies[1].observations)
        self.assertEqual(policies[0].observations[0].feedback_history, ())

    def test_feedback_visibility_is_causal(self):
        policy = RecordingFIFO()
        sim = replay(self.config, self.cases['retry_competition'], policy)
        second = next(o for o in policy.observations if o.tick == 20856)
        self.assertEqual([(f.packet_id,f.tick,f.success) for f in second.feedback_history], [('a',13168,False)])
        self.assertTrue(all(f.tick <= second.tick for f in second.feedback_history))
        self.assertEqual(sim.packets['a'].retransmission_tick, 20856)

    def test_fifo_preserves_stage4_packet_results(self):
        for case in self.scenarios:
            scheduled = replay(self.config, case, FIFO())
            original = Simulator(self.config, case.outcome_mapping())
            if case.gateway_entries:
                original.add_gateway_trace(case.packets, dict(case.gateway_entries))
            else:
                original.add_trace(case.packets)
            original.run()
            for pid in original.packets:
                old, new = asdict(original.packets[pid]), asdict(scheduled.packets[pid])
                # G4 scans all READY packets and logs physical rejection after
                # the first grant. G5 submits only the selected packet; policy
                # deferral is not an attempted allocation or a radio failure.
                old.pop('last_rejection')
                new.pop('last_rejection')
                self.assertEqual(old, new, case.name)
            self.assertEqual(original.metrics(), scheduled.metrics(), case.name)

    def test_different_deadline_decisions(self):
        case = self.cases['different_deadlines']
        self.assertEqual(replay(self.config, case, FIFO()).decisions[0]['decision']['packet_ids'], ('a',))
        self.assertEqual(replay(self.config, case, EDF()).decisions[0]['decision']['packet_ids'], ('b',))

    def test_competition_cannot_double_occupy(self):
        for policy in (FIFO(), EDF()):
            sim = replay(self.config, self.cases['competition'], policy)
            self.assertEqual([r.opportunity.start_tick for r in sim.resources.reservations], [7688,20856])
            self.assertEqual(sim.metrics()['generated'], 2)

    def test_retry_full_timing(self):
        for policy in (FIFO(), EDF()):
            p = replay(self.config, self.cases['retry_competition'], policy).packets['a']
            self.assertEqual([a.tx_start_tick for a in p.attempts], [7688,20856])
            self.assertEqual([a.decode_tick for a in p.attempts], [10976,24144])
            self.assertEqual(p.cqf_enqueue_tick,25680)
            self.assertEqual(p.delivery_tick,30720)
            self.assertTrue(p.on_time)

    def test_fail_fail_denominator(self):
        sim = replay(self.config, self.cases['two_failures'], EDF())
        self.assertEqual(sim.metrics()['on_time_fraction'], [0,1])
        self.assertEqual(sim.metrics()['undelivered'],1)
        self.assertEqual(sim.report()['metrics']['retransmission_count'],1)

    def test_capacity_insufficient_packet_stays_denominator(self):
        sim = replay(self.config,self.cases['capacity_insufficient'],FIFO())
        self.assertEqual(sim.packets['b'].attempt_count,0)
        self.assertEqual(sim.packets['b'].failure_reason,'radio_capacity_insufficient')
        self.assertEqual(sim.metrics()['on_time_fraction'],[1,2])

    def test_cqf_boundary_and_late_delivery(self):
        for name, delivery, on_time in [('cqf_before',30720,True),('cqf_equal',34560,False),('cqf_after',34560,False)]:
            for policy in (FIFO(),EDF()):
                sim = replay(self.config,self.cases[name],policy)
                self.assertEqual((sim.packets['a'].delivery_tick,sim.packets['a'].on_time),(delivery,on_time))
                self.assertEqual(sim.metrics()['generated'],1)

    def test_cqf_overflow_metrics(self):
        sim = replay(self.config,self.cases['cqf_overflow'],EDF())
        self.assertEqual(sim.report()['metrics']['cqf_overflow'],1)
        self.assertEqual(sim.metrics()['on_time_fraction'],[1,2])

    def test_pending_tail_cannot_disappear(self):
        sim = ScheduledSimulator(self.config,EDF(),self.cases['periodic_tail'].outcome_mapping())
        sim.add_trace(self.cases['periodic_tail'].packets)
        sim.run(until_tick=123000)
        self.assertEqual(sim.metrics()['generated'],2)
        self.assertEqual(sim.metrics()['pending'],1)
        sim.run()
        self.assertEqual(sim.metrics()['on_time_fraction'],[0,2])

    def test_shared_trace_and_metrics(self):
        result = run_all(self.config)
        self.assertEqual(result['scenario_trace_sha256'],self.trace_hash)
        for case, reports in result['reports'].items():
            self.assertEqual(reports['FIFO']['scenario_trace_sha256'],reports['EDF']['scenario_trace_sha256'])
            for report in reports.values():
                m = report['metrics']
                self.assertEqual(m['on_time_fraction'],[m['on_time'],m['generated']])
                self.assertEqual(m['on_time']+m['not_on_time'],m['generated'])

    def test_replay_repeatable_except_cpu(self):
        case = self.cases['retry_competition']
        a,b = [replay(self.config,case,EDF()).report() for _ in range(2)]
        for report in (a,b):
            report['decision_cost'].pop('mean_cpu_ns')
            for decision in report['decisions']:
                decision.pop('cpu_ns')
        self.assertEqual(a,b)

    def test_cpu_diagnostics_do_not_change_ticks(self):
        sim = replay(self.config,self.cases['single'],FIFO())
        report = sim.report()
        self.assertEqual(report['decision_cost']['calls'],len(sim.decisions))
        self.assertTrue(all(d['cpu_ns'] >= 0 for d in sim.decisions))
        self.assertEqual(report['metrics']['mean_delivery_delay_ticks'],{'numerator':19200,'denominator':1})
        self.assertEqual(report['metrics']['maximum_delivery_delay_ticks'],19200)

    def invalid_trace(self, mutate):
        data=json.loads(DEFAULT_TRACE.read_text(encoding='utf-8'))
        mutate(data)
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'trace.json'
            path.write_text(json.dumps(data),encoding='utf-8')
            with self.assertRaises(ValueError):
                load_scenarios(self.config,path)

    def test_trace_profile_binding(self):
        self.invalid_trace(lambda d:d.update(profile_sha256='wrong'))

    def test_trace_timebase_binding(self):
        self.invalid_trace(lambda d:d.update(ticks_per_ms=1000))

    def test_trace_outcome_type(self):
        self.invalid_trace(lambda d:d['scenarios'][0]['outcomes'].update(a=[1,0]))

    def test_trace_outcome_missing(self):
        self.invalid_trace(lambda d:d['scenarios'][0]['outcomes'].clear())

    def test_trace_gateway_cannot_fake_radio(self):
        self.invalid_trace(lambda d:d['scenarios'][7].update(outcomes={'a':[True,True]}))

    def test_trace_duplicate_packet(self):
        self.invalid_trace(lambda d:d['scenarios'][0]['packets'].append(copy.deepcopy(d['scenarios'][0]['packets'][0])))


if __name__ == '__main__':
    unittest.main()
