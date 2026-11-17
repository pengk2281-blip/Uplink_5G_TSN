"""Same-authority K-J1 rules and a bounded contingent two-ms planner.

Only the shared public predictive model supplies actions, transitions, endpoint
rewards, and terminal continuation.  A grant commits an action at the current
occasion; only ``advance``/``wait``/``idle``/``close`` may reveal later reports.
No controller can query a UE queue, application generation/deadline, or CQF truth.

The rule rankings are explicit research algorithms, not 3GPP defaults.  P2
enumerates the entire supplied action menu: it has no hidden top-K/beam pruning.
Budget exhaustion produces an incomplete quality reference, never an optimality,
business-value, or deployment claim. The primary P2 is root-complete contingent
rollout with a shared R-E continuation; exhaustive P2 remains a small-case quality
reference. Technical cases below are finite algebra fixtures, not the registered
10000-UE traffic experiment.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
import math
import time
import tracemalloc
from typing import Any, Iterable, Protocol

from r20_6g_tsn.research.jf_r20_vq_stagea_service_contract_v1_2 import (
    beta_subframe_probabilities,
)

HORIZON_TICKS = 61440
ADVANCE_KINDS = frozenset(('advance', 'wait', 'idle', 'close'))


@dataclass(frozen=True)
class Action:
    action_id: str
    kind: str
    ue_ids: tuple[int, ...] = ()
    payload: tuple = ()


@dataclass(frozen=True)
class PublicSnapshot:
    tick: int
    cohorts: tuple = ()
    commitments: tuple = ()
    token: tuple = ()


@dataclass(frozen=True)
class Branch:
    probability: float
    next_state: PublicSnapshot
    reward: float = 0.0
    label: str = ''


@dataclass(frozen=True)
class ActionFeatures:
    # All benefit/pressure/control-cost fields have units of expected complete
    # timely messages. resource_fraction is the model's shared charged fraction.
    expected_timely: float
    resource_fraction: float = 0.0
    expiry_pressure: float = 0.0
    future_control_cost: float = 0.0


@dataclass(frozen=True)
class PublicUE:
    ue_id: int
    history_key: tuple
    future_qualification_key: tuple
    harq_key: tuple
    sr_phase_key: tuple
    capability_key: tuple


@dataclass(frozen=True)
class PublicCohort:
    ue_ids: tuple[int, ...]
    history_key: tuple
    future_qualification_key: tuple
    harq_key: tuple
    sr_phase_key: tuple
    capability_key: tuple


def public_cohorts(contexts: Iterable[PublicUE]) -> tuple[PublicCohort, ...]:
    """Group only equality of every supplied public equivalence key.

    The adapter must populate complete lawful history and future qualification;
    this routine does not assert that omitting a PHY/state distinction is safe.
    UE order is public, deterministic, and independent of hidden arrivals.
    """
    groups: dict[tuple, list[int]] = defaultdict(list)
    seen: set[int] = set()
    for ctx in contexts:
        if ctx.ue_id in seen or not 0 <= ctx.ue_id < 10000:
            raise ValueError('duplicate or out-of-range public UE identity')
        seen.add(ctx.ue_id)
        key = (ctx.history_key, ctx.future_qualification_key, ctx.harq_key,
               ctx.sr_phase_key, ctx.capability_key)
        groups[key].append(ctx.ue_id)
    result = [PublicCohort(tuple(sorted(ids)), *key) for key, ids in groups.items()]
    return tuple(sorted(result, key=lambda cohort: cohort.ue_ids[0]))


def beta_grid_prior() -> tuple[float, ...]:
    """Reuse the actual frozen float-grid law; this function draws no traffic."""
    return beta_subframe_probabilities(3, 4, 1000)


def condition_prior(prior: tuple[float, ...], public_likelihood_vectors: Iterable[tuple[float, ...]]) -> tuple[float, ...]:
    """Bayes update using adapter-supplied lawful observation likelihoods.

    In particular an ambiguous CRC-failure/DTX is not implicitly an empty queue.
    No actual generation epoch is an argument. Each likelihood must be justified
    by the registered observation model and available by the decision time.
    """
    values = list(prior)
    if not values or any(not math.isfinite(x) or x < 0 for x in values):
        raise ValueError('invalid prior')
    for vector in public_likelihood_vectors:
        if len(vector) != len(values) or any(not math.isfinite(x) or not 0 <= x <= 1 for x in vector):
            raise ValueError('invalid public observation likelihood')
        values = [x*y for x, y in zip(values, vector)]
    mass = math.fsum(values)
    if mass <= 0:
        raise ValueError('public observation contradicts registered prior/model')
    return tuple(x/mass for x in values)


class PredictiveModel(Protocol):
    def actions(self, state: PublicSnapshot, end_tick: int) -> tuple[Action, ...]: ...
    def branches(self, state: PublicSnapshot, action: Action, end_tick: int) -> tuple[Branch, ...]: ...
    def terminal_value(self, state: PublicSnapshot, end_tick: int) -> float: ...
    def describe(self, state: PublicSnapshot, action: Action, end_tick: int) -> ActionFeatures: ...


@dataclass(frozen=True)
class SearchBudget:
    max_transitions: int = 100000
    wall_seconds: float = 60.0
    extra_memory_bytes: int = 128*1024*1024


@dataclass(frozen=True)
class Decision:
    action: Action | None
    expected_value: float | None
    complete: bool
    status: str
    statistics: dict[str, Any]
    policy: tuple = ()


class ModelContractError(ValueError):
    pass


class BudgetExhausted(RuntimeError):
    pass


@dataclass
class _Meter:
    budget: SearchBudget
    started: float = field(default_factory=time.perf_counter)
    calls: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    seconds: dict[str, float] = field(default_factory=lambda: defaultdict(float))
    transitions: int = 0
    action_count: int = 0
    peak_extra_live_bytes: int = 0
    owns_trace: bool = False
    baseline_bytes: int = 0

    def __post_init__(self):
        if self.budget.max_transitions < 1 or self.budget.wall_seconds <= 0 or self.budget.extra_memory_bytes <= 0:
            raise ValueError('positive engineering limits required')
        self.owns_trace = not tracemalloc.is_tracing()
        if self.owns_trace:
            tracemalloc.start()
        self.baseline_bytes = tracemalloc.get_traced_memory()[0]

    def check(self):
        if time.perf_counter()-self.started > self.budget.wall_seconds:
            raise BudgetExhausted('wall_seconds')
        current, peak = tracemalloc.get_traced_memory()
        extra = max(0, (peak if self.owns_trace else current)-self.baseline_bytes)
        self.peak_extra_live_bytes = max(self.peak_extra_live_bytes, extra)
        if extra > self.budget.extra_memory_bytes:
            raise BudgetExhausted('extra_memory_bytes')

    def invoke(self, name, function, *args):
        self.check()
        started = time.perf_counter()
        try:
            return function(*args)
        finally:
            self.calls[name] += 1
            self.seconds[name] += time.perf_counter()-started
            self.check()

    def transition(self):
        self.check()
        if self.transitions >= self.budget.max_transitions:
            raise BudgetExhausted('max_transitions')
        self.transitions += 1

    def finish(self, **extra):
        self.check()
        result = {'calls': dict(self.calls), 'call_seconds': dict(self.seconds),
                  'expanded_transitions': self.transitions, 'enumerated_actions': self.action_count,
                  'elapsed_seconds': time.perf_counter()-self.started,
                  'peak_extra_live_traced_bytes': self.peak_extra_live_bytes,
                  'memory_guard': 'own peak when owning trace; live increment otherwise; external harness owns whole-path peak',
                  'horizon_ticks': HORIZON_TICKS, 'topK_or_beam_pruning': False,
                  'includes_external_snapshot_construction': False,
                  'business_or_deployment_claim': False}
        result.update(extra)
        if self.owns_trace:
            tracemalloc.stop()
        return result


def _action_order(action: Action):
    return action.action_id, action.kind, action.ue_ids, repr(action.payload)


def _end(state, end_tick):
    end = state.tick+HORIZON_TICKS if end_tick is None else end_tick
    if type(state.tick) is not int or type(end) is not int or end-state.tick != HORIZON_TICKS:
        raise ValueError('fixed two-ms horizon must equal tau+61440 integer ticks')
    return end


def _actions(model, state, end, meter):
    raw = tuple(meter.invoke('actions', model.actions, state, end))
    if any(not isinstance(a, Action) or not a.action_id for a in raw):
        raise ModelContractError('actions must be identified public Action objects')
    if len({a.action_id for a in raw}) != len(raw):
        raise ModelContractError('duplicate action identity in one menu')
    if state.tick < end and not raw:
        raise ModelContractError('nonterminal state needs a legal advance or grant action')
    meter.action_count += len(raw)
    return tuple(sorted(raw, key=_action_order))


def _branches(model, state, action, end, meter):
    branches = tuple(meter.invoke('branches', model.branches, state, action, end))
    if not branches or any(not isinstance(b, Branch) for b in branches):
        raise ModelContractError('nonempty public Branch sequence required')
    if any(not math.isfinite(b.probability) or b.probability < 0 or not math.isfinite(b.reward) for b in branches):
        raise ModelContractError('invalid branch probability/reward')
    if abs(math.fsum(b.probability for b in branches)-1.0) > 1e-10:
        raise ModelContractError('branch probabilities must sum to one')
    for branch in branches:
        child = branch.next_state
        if not isinstance(child, PublicSnapshot) or not state.tick <= child.tick <= end:
            raise ModelContractError('branch must remain inside fixed public horizon')
        try:
            hash(child)
        except TypeError as error:
            raise ModelContractError('public snapshots must use immutable hashable fields') from error
        if child == state:
            raise ModelContractError('transition cannot leave public state unchanged')
    if action.kind not in ADVANCE_KINDS:
        if len(branches) != 1 or branches[0].probability != 1.0 or branches[0].next_state.tick != state.tick or branches[0].reward != 0:
            raise ModelContractError('grant commits only; future reception must be released by advance')
    return tuple(b for b in branches if b.probability > 0)


def _terminal(model, state, end, meter):
    value = float(meter.invoke('terminal_value', model.terminal_value, state, end))
    if not math.isfinite(value):
        raise ModelContractError('terminal continuation must be finite and public')
    return value


def _features(model, state, action, end, meter):
    value = meter.invoke('describe', model.describe, state, action, end)
    if not isinstance(value, ActionFeatures):
        raise ModelContractError('ActionFeatures required')
    vals = (value.expected_timely, value.resource_fraction, value.expiry_pressure, value.future_control_cost)
    if any(not math.isfinite(x) for x in vals) or any(x < 0 for x in vals[1:]):
        raise ModelContractError('invalid public action features')
    return value


class _Rule:
    name = ''

    def _rank(self, features, one_step):
        raise NotImplementedError

    def select(self, model: PredictiveModel, state: PublicSnapshot, *, end_tick=None, budget=None) -> Decision:
        end = _end(state, end_tick); meter = _Meter(budget or SearchBudget())
        best = None; best_rank = None; best_value = None
        try:
            menu = _actions(model, state, end, meter)
            for action in menu:
                features = _features(model, state, action, end, meter)
                terms = []
                for branch in _branches(model, state, action, end, meter):
                    meter.transition()
                    terms.append(branch.probability*(branch.reward+_terminal(model, branch.next_state, end, meter)))
                one_step = math.fsum(terms)
                rank = self._rank(features, one_step)
                if best_rank is None or rank > best_rank:
                    best, best_rank, best_value = action, rank, one_step
            return Decision(best, best_value, True, 'COMPLETE_SHARED_MENU_RULE_EVALUATION',
                            meter.finish(controller=self.name, ranking=best_rank, optimality_claim=False))
        except BudgetExhausted as error:
            stats = self._incomplete_meter(meter, error, best is not None)
            return Decision(best, best_value, False, 'INCOMPLETE_ENGINEERING_BUDGET', stats)
        except BaseException:
            if meter.owns_trace and tracemalloc.is_tracing():
                tracemalloc.stop()
            raise

    def _incomplete_meter(self, meter, error, has_action):
        # finish.check would rethrow the exhausted budget. Capture and close here.
        stats = {'controller': self.name, 'exhaustion_reason': str(error),
                 'calls': dict(meter.calls), 'call_seconds': dict(meter.seconds),
                 'expanded_transitions': meter.transitions, 'enumerated_actions': meter.action_count,
                 'elapsed_seconds': time.perf_counter()-meter.started,
                 'peak_extra_live_traced_bytes': meter.peak_extra_live_bytes,
                 'legal_candidate_available': has_action, 'topK_or_beam_pruning': False,
                 'complete_decision': False, 'business_or_deployment_claim': False}
        if meter.owns_trace:
            tracemalloc.stop()
        return stats


class RHController(_Rule):
    """Posterior complete-endpoint marginal benefit per charged resource."""
    name = 'R-H'

    def _rank(self, features, one_step):
        efficiency = (features.expected_timely/features.resource_fraction
                      if features.resource_fraction > 0 else features.expected_timely)
        return (efficiency, one_step, features.expected_timely,
                -features.future_control_cost, -features.resource_fraction)


class REController(_Rule):
    """End-window protection and future-control opportunity-cost rule."""
    name = 'R-E'

    def _rank(self, features, one_step):
        return (features.expected_timely+features.expiry_pressure-features.future_control_cost,
                one_step, features.expected_timely, -features.resource_fraction)


class P2Controller:
    """Full finite-menu contingent Bellman search with a fixed two-ms horizon."""
    name = 'P2'

    def select(self, model: PredictiveModel, state: PublicSnapshot, *, end_tick=None, budget=None) -> Decision:
        end = _end(state, end_tick); meter = _Meter(budget or SearchBudget())
        memo: dict[PublicSnapshot, float] = {}; policy: dict[PublicSnapshot, Action] = {}
        active: set[PublicSnapshot] = set()
        best_root = None; best_value = None; fallback = None

        def value(current):
            meter.check()
            if current in memo:
                return memo[current]
            if current.tick == end:
                return _terminal(model, current, end, meter)
            if current in active:
                raise ModelContractError('cyclic public transition graph')
            active.add(current)
            best_action = None; best = -math.inf
            try:
                for action in _actions(model, current, end, meter):
                    terms = []
                    for branch in _branches(model, current, action, end, meter):
                        meter.transition()
                        terms.append(branch.probability*(branch.reward+value(branch.next_state)))
                    candidate = math.fsum(terms)
                    if candidate > best:
                        best, best_action = candidate, action
                memo[current] = best; policy[current] = best_action
                return best
            finally:
                active.remove(current)

        try:
            menu = _actions(model, state, end, meter)
            fallback = menu[0] if menu else None
            for action in menu:
                terms = []
                for branch in _branches(model, state, action, end, meter):
                    meter.transition()
                    terms.append(branch.probability*(branch.reward+value(branch.next_state)))
                candidate = math.fsum(terms)
                if best_value is None or candidate > best_value:
                    best_root, best_value = action, candidate
            policy[state] = best_root
            exported = tuple((s.tick, s.token, a.action_id) for s, a in policy.items() if a is not None)
            return Decision(best_root, best_value, True, 'COMPLETE_FINITE_HORIZON_SHARED_MODEL_SEARCH',
                            meter.finish(controller=self.name, solved_public_states=len(memo),
                                         search_lower_bound=best_value, search_upper_bound=best_value,
                                         bound_scope='registered shared finite-horizon model and common terminal rule only'), exported)
        except BudgetExhausted as error:
            stats = RHController()._incomplete_meter(meter, error, best_root is not None or fallback is not None)
            stats.update(controller=self.name, solved_public_states=len(memo),
                         search_lower_bound=best_value, search_upper_bound=None,
                         fallback_is_solved_policy=False,
                         bound_scope='completed root subtrees only; no full optimum/deployment claim')
            exported = tuple((s.tick, s.token, a.action_id) for s, a in policy.items() if a is not None)
            return Decision(best_root or fallback, best_value, False, 'INCOMPLETE_ENGINEERING_BUDGET', stats, exported)
        except BaseException:
            if meter.owns_trace and tracemalloc.is_tracing():
                tracemalloc.stop()
            raise


class P2RolloutController:
    """All-root-action two-ms rollout, contingent on reports, then R-E policy.

    Every root action is evaluated. Future reported histories follow the same
    full-menu R-E rule, not an oracle and not an open-loop mean path. This is a
    declared policy approximation selected before cost results; ``complete``
    means the specified rollout finished, not that all future policies were
    searched. Common public states/branches are memoized without merging unequal
    histories or removing root candidates.
    """
    name = 'P2'

    def select(self, model: PredictiveModel, state: PublicSnapshot, *, end_tick=None, budget=None) -> Decision:
        end = _end(state, end_tick); meter = _Meter(budget or SearchBudget())
        continuation = REController()
        memo: dict[PublicSnapshot, float] = {}
        policy: dict[PublicSnapshot, Action] = {}
        branch_cache: dict[tuple, tuple[Branch, ...]] = {}
        terminal_cache: dict[PublicSnapshot, float] = {}
        active: set[PublicSnapshot] = set()
        best_root = None; best_value = None; fallback = None

        def terminal(current):
            if current not in terminal_cache:
                terminal_cache[current] = _terminal(model, current, end, meter)
            return terminal_cache[current]

        def branches(current, action):
            key = current, action
            if key not in branch_cache:
                outcomes = _branches(model, current, action, end, meter)
                for _ in outcomes:
                    meter.transition()
                branch_cache[key] = outcomes
            return branch_cache[key]

        def rule_action(current):
            if current in policy:
                return policy[current]
            selected = None; best_rank = None
            for action in _actions(model, current, end, meter):
                feature = _features(model, current, action, end, meter)
                one_step = math.fsum(b.probability*(b.reward+terminal(b.next_state))
                                     for b in branches(current, action))
                rank = continuation._rank(feature, one_step)
                if best_rank is None or rank > best_rank:
                    selected, best_rank = action, rank
            policy[current] = selected
            return selected

        def value(current):
            meter.check()
            if current in memo:
                return memo[current]
            if current.tick == end:
                return terminal(current)
            if current in active:
                raise ModelContractError('cyclic public rollout transition graph')
            active.add(current)
            try:
                selected = rule_action(current)
                result = math.fsum(b.probability*(b.reward+value(b.next_state))
                                   for b in branches(current, selected))
                memo[current] = result
                return result
            finally:
                active.remove(current)

        try:
            menu = _actions(model, state, end, meter)
            fallback = menu[0] if menu else None
            completed_root_actions = 0
            for action in menu:
                candidate = math.fsum(b.probability*(b.reward+value(b.next_state))
                                      for b in branches(state, action))
                completed_root_actions += 1
                if best_value is None or candidate > best_value:
                    best_root, best_value = action, candidate
            policy[state] = best_root
            exported = tuple((s.tick, s.token, a.action_id) for s, a in policy.items() if a is not None)
            stats = meter.finish(controller=self.name, algorithm='all_root_contingent_rollout_R_E_continuation',
                                 completed_root_actions=completed_root_actions, root_action_count=len(menu),
                                 solved_public_states=len(memo), cached_state_action_branches=len(branch_cache),
                                 global_policy_optimality_claim=False, search_lower_bound=best_value,
                                 search_upper_bound=None,
                                 bound_scope='specified shared-model rollout policy and common terminal continuation')
            return Decision(best_root, best_value, True, 'COMPLETE_TWO_MS_CONTINGENT_ROLLOUT', stats, exported)
        except BudgetExhausted as error:
            stats = RHController()._incomplete_meter(meter, error, best_root is not None or fallback is not None)
            stats.update(controller=self.name, algorithm='all_root_contingent_rollout_R_E_continuation',
                         completed_root_actions=locals().get('completed_root_actions', 0),
                         root_action_count=len(locals().get('menu', ())), solved_public_states=len(memo),
                         cached_state_action_branches=len(branch_cache), search_lower_bound=best_value,
                         search_upper_bound=None, global_policy_optimality_claim=False,
                         fallback_is_solved_policy=False)
            exported = tuple((s.tick, s.token, a.action_id) for s, a in policy.items() if a is not None)
            return Decision(best_root or fallback, best_value, False, 'INCOMPLETE_ENGINEERING_BUDGET', stats, exported)
        except BaseException:
            if meter.owns_trace and tracemalloc.is_tracing():
                tracemalloc.stop()
            raise


CONTROLLERS = {'R-H': RHController, 'R-E': REController, 'P2': P2RolloutController}


def technical_cases() -> dict[str, Any]:
    """Finite deterministic controller algebra, never the source business run."""
    class InformationFixture:
        # The two arms are abstract public service choices. Independent .5
        # occupancy and decoded positive/zero reports are technical inputs only.
        def actions(self, state, end):
            tag = state.token[0]
            if state.tick == end:
                return ()
            if tag == 'root':
                return (Action('probe', 'small', (1,)), Action('direct', 'full', (2,)), Action('stop', 'advance'))
            if tag in ('probe_committed', 'direct_committed', 'service_committed'):
                return (Action('release', 'advance'),)
            return (Action('serve1', 'full', (1,)), Action('serve2', 'full', (2,)), Action('stop', 'advance'))

        def branches(self, state, action, end):
            tag = state.token[0]
            if action.kind not in ADVANCE_KINDS:
                if action.action_id == 'probe': token = ('probe_committed',)
                elif action.action_id == 'direct': token = ('direct_committed',)
                else: token = ('service_committed', tag, action.ue_ids[0])
                return (Branch(1.0, PublicSnapshot(state.tick, token=token)),)
            if tag == 'probe_committed':
                return (Branch(.5, PublicSnapshot(10, token=('positive_report',)), label='decoded_positive'),
                        Branch(.5, PublicSnapshot(10, token=('zero_report',)), label='decoded_zero_buffer'))
            reward = 0.0
            if tag == 'direct_committed': reward = .5
            if tag == 'service_committed':
                _, report, ue = state.token
                reward = (1.0 if report == 'positive_report' else 0.0) if ue == 1 else .5
            return (Branch(1.0, PublicSnapshot(end, token=('finished',)), reward),)

        def terminal_value(self, state, end):
            # No private outcome or free post-horizon grant is supplied.
            return 0.0

        def describe(self, state, action, end):
            if action.action_id == 'probe': return ActionFeatures(.75, .25, 0.0, 0.0)
            if action.action_id == 'direct': return ActionFeatures(.5, .5, 0.0, 0.0)
            if action.action_id.startswith('serve'):
                expected = (1.0 if state.token[0] == 'positive_report' else 0.0) if action.ue_ids[0] == 1 else .5
                return ActionFeatures(expected, .5, expected, 0.0)
            return ActionFeatures(0.0, 0.0, 0.0, 0.0)

    model = InformationFixture(); root = PublicSnapshot(0, token=('root',))
    planned = P2Controller().select(model, root)
    assert planned.complete and planned.action.action_id == 'probe' and abs(planned.expected_value-.75) < 1e-12
    continuation = {(tick, token): action for tick, token, action in planned.policy}
    assert continuation[10, ('positive_report',)] == 'serve1'
    assert continuation[10, ('zero_report',)] == 'serve2'
    assert planned.expected_value > .5  # Best action fixed before report, in this algebra fixture only.
    rollout = P2RolloutController().select(model, root)
    assert rollout.complete and rollout.action.action_id == 'probe' and abs(rollout.expected_value-.75) < 1e-12
    assert rollout.statistics['completed_root_actions'] == rollout.statistics['root_action_count'] == 3
    rolled_policy = {(tick, token): action for tick, token, action in rollout.policy}
    assert rolled_policy[10, ('positive_report',)] == 'serve1'
    assert rolled_policy[10, ('zero_report',)] == 'serve2'
    for cls in (RHController, REController):
        result = cls().select(model, root)
        assert result.complete and result.statistics['enumerated_actions'] == 3
        assert result.action.action_id == 'probe'
    limited = P2Controller().select(model, root, budget=SearchBudget(max_transitions=1))
    assert not limited.complete and limited.action is not None and limited.statistics['search_upper_bound'] is None
    prior = beta_grid_prior()
    unchanged = condition_prior(prior, ((1.0,)*1000,))
    assert max(abs(x-y) for x, y in zip(prior, unchanged)) < 1e-15
    cohort = public_cohorts((PublicUE(4, (), ('same',), (), (0,), (2,)),
                             PublicUE(5, (), ('same',), (), (0,), (2,)),
                             PublicUE(6, (), ('different',), (), (0,), (2,))))
    assert cohort[0].ue_ids == (4, 5) and cohort[1].ue_ids == (6,)
    return {'kind':'finite controller algebra, not traffic or a performance comparison',
            'contingent_report_continuation_verified':True,
            'probe_grant_does_not_reveal_future_result':True,
            'same_full_menu_rules_verified':True,
            'all_root_contingent_R_E_rollout_verified':True,
            'primary_P2_is_declared_rollout_not_global_policy_optimum':True,
            'budget_exhaustion_remains_incomplete':True,
            'cohort_qualification_distinctions_preserved':True,
            'registered_beta_prior_reused_without_sampling':True,
            'toy_contingent_value':planned.expected_value,
            'toy_open_loop_value':.5,
            'source_business_or_RL_value_claim':False}
