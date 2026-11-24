"""Pause the unchanged G4/G5 event kernel at UL decisions; never emulate physics.

Actor and critic get Observation only. Rewards use actual delivered events as
training labels, never put unreported downstream state into Observation.
"""
from .adapters.gateway_offset_adapter import GatewayScheduledSimulator
from .model.event_engine import EventType
from .model.config import load_model_config
from .rl.interfaces import load_rl_config, observe, to_decision


class _DecisionBridge:
    name = 'PPO_without_virtual_queue'
    complexity = 'O(K) observation + fixed MLP'

    def __init__(self):
        self.pending = None

    def select(self, context):
        if self.pending is None:
            raise RuntimeError('UL executed without an explicit RL decision')
        decision, self.pending = self.pending, None
        return decision


class R20Environment:
    def __init__(self, config=None, rl_config=None):
        self.config = config or load_model_config()
        self.rl_config = rl_config or load_rl_config()
        self._sim = None
        self._paused = None
        self._context = None
        self._observation = None
        self.terminated = True
        self.invalid_actions = []
        self.reward_sum = 0
        self.initial_reward = 0
        self.steps = []

    def reset(self, scenario, *, seed=0):
        if not self.terminated:
            raise ValueError('drain the existing episode before reset; no discarded denominators')
        if type(seed) is not int or seed < 0:
            raise ValueError('seed must be a nonnegative integer')
        self.seed = seed  # identity only; all environment randomness is pre-generated.
        self.scenario_name = scenario.name
        self._bridge = _DecisionBridge()
        self._sim = GatewayScheduledSimulator(self.config, self._bridge, scenario.outcome_mapping())
        if scenario.gateway_entries:
            self._sim.add_gateway_trace(scenario.packets, dict(scenario.gateway_entries))
        else:
            self._sim.add_trace(scenario.packets)
        self.invalid_actions = []; self.steps = []; self.reward_sum = 0
        self._sim.run(until_tick=0)  # kernel initializes its own resource calendar.
        self._advance()
        self.initial_reward = self._sim.metrics()['on_time']
        self.reward_sum = self.initial_reward
        self._last_on_time = self.initial_reward
        return self._observation, {'terminated': self.terminated, 'truncated': False,
            'initial_reward': self.initial_reward, 'seed': seed,
            'decision_clock': self.rl_config['decision_clock']}

    def _advance(self):
        self._paused = None
        while self._sim.queue:
            # Evaluator-only peek: no future queue/outcome data reaches the actor.
            event = self._sim.queue._heap[0]
            if event.kind == EventType.UL_OPPORTUNITY:
                self._sim.now = event.tick
                self._paused = event
                self._context, _ = self._sim._context(event)
                self._observation = observe(self._context, self.config, self.rl_config)
                self.terminated = False
                return
            event = self._sim.queue.pop()
            self._sim.now = event.tick
            self._sim._handle(event)
        self.terminated = True
        self._context = None
        self._observation = observe(None, self.config, self.rl_config, terminal_tick=self._sim.now)

    def step(self, action):
        if self.terminated or self._paused is None:
            raise ValueError('episode has no pending decision')
        before = self._observation
        try:
            decision = to_decision(self._context, before, action)
            self._sim._validate(self._context, decision)
        except ValueError as exc:
            self.invalid_actions.append({'tick': before.tick, 'raw_action': repr(action),
                                         'reason': str(exc), 'execution': 'rejected_atomically'})
            raise  # no fallback, clipping, resampling or silent repair.
        self._bridge.pending = decision
        event = self._sim.queue.pop()
        if event != self._paused:
            raise RuntimeError('event queue changed outside the environment')
        self._sim._handle(event)
        self._advance()
        on_time = self._sim.metrics()['on_time']
        reward = on_time-self._last_on_time
        self._last_on_time = on_time
        self.reward_sum += reward
        self.steps.append({'decision_index': len(self.steps), 'tick': before.tick,
            'next_tick': self._sim.now, 'action': action,
            'candidate_ids': list(before.candidate_ids), 'mask': list(before.action_mask),
            'reward': reward, 'terminated': self.terminated, 'truncated': False})
        return self._observation, reward, self.terminated, False, {
            'decision_tick': before.tick, 'next_tick': self._sim.now,
            'duration_ticks': self._sim.now-before.tick, 'invalid_actions': len(self.invalid_actions)}

    def report(self):
        if not self.terminated:
            raise ValueError('evaluation report available only after complete drain')
        result = self._sim.report()
        result.update(rl_steps=self.steps, rl_reward_sum=self.reward_sum,
            initial_reward=self.initial_reward, invalid_rl_actions=self.invalid_actions,
            rl_seed=self.seed, virtual_queue=False)
        if self.reward_sum != result['metrics']['on_time']:
            raise RuntimeError('reward accounting differs from actual on-time deliveries')
        return result
