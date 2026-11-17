from fractions import Fraction as F
from time import perf_counter_ns
from unittest.mock import patch

from ..g8_load_drift_v1 import runtime as old
from ..g8_causal_planning_v1.runtime import Controller as Previous, coin
from ..g8_planning_value_v1.model import Window
from ..g8_planning_value_v1.review import SavedGraph
from ..g8_relation_table_v1_2.run import restore
from ..g8_three_arm_mvp_v1.core import ROOT
from ...baselines.base_scheduler import choose

BASE_SCHEDULER = old.Scheduler


def edf(row):
    deadlines = {q['packet_id']: q['deadline_tick'] for q in row['context']['candidates']}
    return min((a for a, ok in zip(row['actions'], row['legal']) if ok),
               key=lambda a: (deadlines.get(a, 10**30), a))


class Controller:
    name = 'single first action with actual continuation'
    complexity = 'original recent rule plus a frozen finite intervention'

    def __init__(self, observer, model, horizon, spec):
        self.inner = BASE_SCHEDULER(observer, model, 'recent', horizon)
        self.spec, self.rows, self.model, self.horizon = spec, [], model, horizon
        self.plan = None

    # The original replay mapping and rational coin implementation are retained.
    planned = Previous.planned

    def select(self, ctx):
        start = perf_counter_ns()
        self.inner.select(ctx)
        row = self.inner.rows[-1]
        j = len(self.rows)
        root = self.spec['decision']
        action, reason = row['action'], 'actual_recent'
        if j == root:
            for key in ('observation', 'context', 'history'):
                assert row[key] == self.spec['root'][key], ('root mismatch', key)
            if self.spec['kind'] == 'plan':
                raw = self.spec['plan']
                obs, restored = restore(raw['observation'], raw['context'])
                p = Window(self.model, obs, restored, raw['forecasts'], 12, self.horizon)
                g = SavedGraph(ROOT / raw['graph_path'], p)
                probabilities = {int(n): [(a, F(w)) for a, w in aa]
                                 for n, aa in raw['joint']['candidate_policy'].items()}
                self.plan = dict(p=p, g=g, probabilities=probabilities,
                                 plan_id=raw['plan_id'], decision=root)
        if self.spec['kind'] == 'factorial':
            if j == root:
                action, reason = self.spec['first_action'], 'forced_public_legal_first'
            elif root < j < root + 12 and self.spec['tail'] == 'EDF12':
                action, reason = edf(row), 'actual_H_EDF_tail'
        elif root <= j < root + self.spec['length']:
            proposed, reason = self.planned(row, j, coin(self.spec['index'], j))
            if proposed is not None:
                action = proposed
        legal = {a for a, ok in zip(row['actions'], row['legal']) if ok}
        if action not in legal:
            assert self.spec['kind'] == 'plan', 'illegal factorial action'
            action, reason = row['action'], 'actual_H_fallback'
        self.rows.append(dict(row, action=action, baseline_action=row['action'],
                              intervention_reason=reason, online_ns=perf_counter_ns()-start))
        return choose(ctx, next((q for q in ctx.candidates if q.packet_id == action), None), self.name)


def trial(tape, spec):
    controllers = []

    def factory(observer, model, method, horizon, future=None, assignment=None, shadow=False):
        assert future is assignment is None and method == 'recent'
        controller = Controller(observer, model, horizon, spec)
        controllers.append(controller)
        return controller

    assert 'tape' not in factory.__code__.co_freevars
    with patch.object(old, 'Scheduler', factory):
        tr = old.trial(tape, 'recent')
    assert len(controllers) == 1
    tr.update(method=spec['id'], spec={k: v for k, v in spec.items() if k not in ('root', 'plan')},
              controller_has_future_capability=False)
    return tr
