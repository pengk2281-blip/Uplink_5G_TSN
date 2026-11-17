"""Independent event equivalence and causal counterfactuals for Stage6."""
from dataclasses import replace
import json
import unittest
from r20_6g_tsn.env import R20Environment
from r20_6g_tsn.model.config import load_model_config
from r20_6g_tsn.model.traffic import PacketSpec
from r20_6g_tsn.scenarios.scenario_trace import Scenario, load_scenarios
from r20_6g_tsn.rl.interfaces import load_rl_config, observe, to_decision, gae
from r20_6g_tsn.adapters.gateway_offset_adapter import GatewayScheduledSimulator
from r20_6g_tsn.baselines.fifo import FIFO


def run_first(scenario, config=None):
    env = R20Environment(config)
    observation, info = env.reset(scenario, seed=0)
    while not info['terminated']:
        action = next((i for i, legal in enumerate(observation.action_mask) if i and legal), 0)
        observation, _, done, _, _ = env.step(action)
        info = {'terminated': done}
    return env, json.loads(json.dumps(env.report()))


class EnvironmentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = load_model_config()
        cls.scenarios, cls.trace_hash = load_scenarios(cls.config)
        cls.by_name = {s.name: s for s in cls.scenarios}
        cls.reference = json.loads((__import__('pathlib').Path(__file__).resolve().parents[1]
            / 'artifacts/stage5/fidelity_semantics/shared_trace_replay.json').read_text(encoding='utf-8'))

    def test_all_11_cases_match_frozen_FIFO_physics_tick_for_tick(self):
        for scenario in self.scenarios:
            with self.subTest(scenario=scenario.name):
                env, report = run_first(scenario, self.config)
                old = self.reference['reports'][scenario.name]['FIFO']
                for key in ('events', 'packets', 'metrics', 'peak_cqf_buffer_packets'):
                    self.assertEqual(report[key], old[key])
                self.assertEqual(report['rl_reward_sum'], report['metrics']['on_time'])

    def test_single_packet_first_delivery_19200(self):
        _, r = run_first(self.by_name['single'], self.config)
        self.assertEqual(r['packets']['a']['delivery_tick'], 19200)

    def test_retry_feedback_then_preparation_then_opportunity(self):
        env = R20Environment(self.config)
        scenario = Scenario('retry', 'diagnostic', (PacketSpec('p', 0, 30720),), (('p', (False, True)),))
        o, _ = env.reset(scenario); o, reward, done, _, _ = env.step(1)
        self.assertEqual(reward, 0); self.assertFalse(done)
        self.assertEqual(o.tick, 20856)
        self.assertEqual(env._context.candidates[0].attempt_count, 1)
        self.assertEqual(env._context.candidates[0].ready_tick, 20292)
        _, reward, done, _, _ = env.step(1)
        self.assertTrue(done); self.assertEqual(reward, 1)
        self.assertEqual(env.report()['packets']['p']['delivery_tick'], 30720)

    def test_two_failures_remain_in_reward_denominator(self):
        _, report = run_first(self.by_name['two_failures'], self.config)
        self.assertEqual(report['metrics']['generated'], 1)
        self.assertEqual(report['metrics']['undelivered'], 1)
        self.assertEqual(report['rl_reward_sum'], 0)

    def test_two_packets_cannot_share_one_resource(self):
        env, report = run_first(self.by_name['competition'], self.config)
        self.assertTrue(all(len(d['decision']['packet_ids']) <= 1 for d in env._sim.decisions))
        self.assertEqual(report['metrics']['generated'], 2)

    def test_deadline_ordering_is_a_policy_choice_not_hidden_sort(self):
        env = R20Environment(self.config)
        o, _ = env.reset(self.by_name['different_deadlines'])
        ids = tuple(p.packet_id for p in env._context.candidates)
        self.assertEqual(o.candidate_ids, ids)
        d = to_decision(env._context, o, len(ids))
        self.assertEqual(d.packet_ids, (ids[-1],))

    def test_CQF_boundary_cases_need_no_UL_action(self):
        results = {}
        for name in ('cqf_before', 'cqf_equal', 'cqf_after'):
            env, report = run_first(self.by_name[name], self.config)
            self.assertEqual(len(env.steps), 0)
            results[name] = list(report['metrics']['delivery_delays_ticks'].values())
        self.assertNotEqual(results['cqf_before'], results['cqf_equal'])
        self.assertEqual(results['cqf_equal'], results['cqf_after'])

    def test_capacity_insufficient_packet_excluded_legal_packet_retained(self):
        env = R20Environment(self.config)
        o, _ = env.reset(self.by_name['capacity_insufficient'])
        self.assertEqual(o.candidate_ids, ('a',))
        self.assertEqual(o.action_mask, (True, True, False, False, False))

    def test_no_legal_packet_has_idle_only_mask(self):
        env = R20Environment(self.config)
        s = Scenario('oversize_only', 'diagnostic', (PacketSpec('p', 0, 30720, 32),),
                     (('p', (True, True)),))
        o, _ = env.reset(s)
        self.assertEqual(o.action_mask, (True, False, False, False, False))

    def test_not_prepared_packet_masked(self):
        env = R20Environment(self.config)
        s = Scenario('unready', 'diagnostic', (PacketSpec('p', 5000, 30720),), (('p', (True, True)),))
        o, _ = env.reset(s)
        self.assertEqual(o.tick, 7688); self.assertFalse(any(o.action_mask[1:]))

    def test_known_optimistic_deadline_infeasibility_masked(self):
        env = R20Environment(self.config)
        s = Scenario('too_late', 'diagnostic', (PacketSpec('p', 0, 19199),), (('p', (True, True)),))
        o, _ = env.reset(s)
        self.assertFalse(any(o.action_mask[1:]))

    def test_illegal_action_recorded_without_consuming_event(self):
        env = R20Environment(self.config); o, _ = env.reset(self.by_name['single'])
        event = env._paused; before = len(env._sim.log)
        for raw in (4, -1, True, 1.0):
            with self.assertRaises(ValueError): env.step(raw)
        self.assertEqual(len(env.invalid_actions), 4)
        self.assertEqual(env._paused, event); self.assertEqual(len(env._sim.log), before)
        self.assertEqual(len(env._sim.resources.reservations), 0)
        env.step(1)

    def test_same_UE_and_RB_reservations_remove_eligibility(self):
        for ue in ('ue0', 'other'):
            env = R20Environment(self.config); env.reset(self.by_name['single'])
            op = env._paused.detail['opportunity']
            self.assertIsNone(env._sim.resources.admit(op, 'busy', ue, 256))
            context, rejected = env._sim._context(env._paused)
            o = observe(context, self.config, env.rl_config)
            self.assertFalse(any(o.action_mask[1:]))
            self.assertEqual(rejected[0][1], 'same_UE_overlap' if ue == 'ue0' else 'shared_RB_overlap')

    def test_episode_terminal_step_and_mid_episode_reset_rejected(self):
        env = R20Environment(self.config); env.reset(self.by_name['single'])
        with self.assertRaises(ValueError): env.reset(self.by_name['single'])
        with self.assertRaises(ValueError): env.report()
        env.step(1); o, _, done, trunc, _ = env.step(0)
        self.assertTrue(done); self.assertFalse(trunc); self.assertGreaterEqual(o.tick, 20856)
        with self.assertRaises(ValueError): env.step(0)
        env.reset(self.by_name['single'])

    def test_fixed_seed_and_actions_repeat_full_event_trace(self):
        _, a = run_first(self.by_name['retry_competition'], self.config)
        _, b = run_first(self.by_name['retry_competition'], self.config)
        for key in ('events', 'packets', 'metrics', 'rl_steps', 'rl_reward_sum'):
            self.assertEqual(a[key], b[key])

    def test_observation_dimension_and_integer_clock_stable(self):
        env, report = run_first(self.by_name['periodic_tail'], self.config)
        self.assertEqual(len(env._observation.features), 31)
        self.assertTrue(all(type(s['tick']) is int and type(s['next_tick']) is int
                            and s['next_tick'] >= s['tick'] for s in report['rl_steps']))

    def test_future_TB_outcome_does_not_change_current_observation(self):
        observations = []
        for outcome in ((True, True), (False, False)):
            s = Scenario('hidden_radio', 'diagnostic', (PacketSpec('p', 0, 30720),), (('p', outcome),))
            o, _ = R20Environment(self.config).reset(s); observations.append(o)
        self.assertEqual(*observations)

    def test_future_arrival_does_not_change_current_observation(self):
        s = self.by_name['single']; env = R20Environment(self.config); o1, _ = env.reset(s)
        future = PacketSpec('future', 100000, 30720)
        s2 = replace(s, packets=s.packets+(future,), outcomes=s.outcomes+(('future', (False, True)),))
        o2, _ = R20Environment(self.config).reset(s2)
        self.assertEqual(o1, o2)

    def test_unreported_CQF_state_not_in_actor_or_critic(self):
        env = R20Environment(self.config); o1, _ = env.reset(self.by_name['single'])
        env._sim.cqf.collecting[999] = [('hidden', 672, 0)]
        env._sim.cqf.active[998] = ('hidden_old',)
        c, _ = env._sim._context(env._paused)
        self.assertEqual(o1, observe(c, self.config, env.rl_config))

    def test_decode_result_hidden_until_feedback(self):
        observations = []
        for outcome in ((True, True), (False, True)):
            sim = GatewayScheduledSimulator(self.config, FIFO(), {'p': outcome})
            sim.add_trace((PacketSpec('p', 0, 30720),)); sim.run(until_tick=12000)
            # Synthetic observation probe between decode10976 and feedback13168;
            # not an executed/nonstandard UL resource or a changed profile.
            event = next(e for e in sim.queue._heap if e.kind.value == 'ul_opportunity')
            context, _ = sim._context(replace(event, tick=12000))
            observations.append(observe(context, self.config, load_rl_config()))
        self.assertEqual(*observations)

    def test_candidate_overflow_is_not_silent_top_k_selection(self):
        specs = tuple(PacketSpec(str(i), 0, 30720) for i in range(5))
        s = Scenario('overflow_interface', 'diagnostic', specs, tuple((p.packet_id, (True, True)) for p in specs))
        with self.assertRaisesRegex(ValueError, 'candidate count'):
            R20Environment(self.config).reset(s)

    def test_RL_configuration_does_not_enable_VQ_or_change_dimensions(self):
        c = load_rl_config()
        self.assertIs(c['virtual_queue'], False)
        self.assertEqual(c['action_dim'], 5); self.assertEqual(c['observation_dim'], 31)

    def test_scalar_GAE_matches_independent_two_step_arithmetic(self):
        a, r = gae([0, 1], [.5, .25], [False, True], .9, .95)
        self.assertAlmostEqual(a[0], -.275+.855*.75)
        self.assertAlmostEqual(r[0], .86625); self.assertEqual(r[1], 1)

    def test_terminal_stops_bootstrap_and_episode_credit(self):
        a, r = gae([1, 0], [.2, .5], [True, True], .9, .95, bootstrap_value=999)
        self.assertEqual(r, [1, 0]); self.assertAlmostEqual(a[0], .8)

    def test_empty_trajectory_and_length_mismatch(self):
        self.assertEqual(gae([], [], [], .9, .95), ([], []))
        with self.assertRaises(ValueError): gae([1], [], [], .9, .95)
