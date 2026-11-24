"""Same-prefix, single-grant interventions on the archived fixed-matched gateway run."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import hashlib
import json

from tools import replay_workcell_service_debt as replay


@dataclass
class Run:
    segment: str
    policy: str
    rows: dict
    costs: dict
    info: dict
    choices: dict
    grants: dict
    source_sha256: str


class TraceController(replay.Controller):
    """Report public state independently of the action; impose at most one change."""

    def __init__(self, policy, expected=None, alternative=None):
        super().__init__('matched', policy)
        self.expected = expected
        self.alternative = alternative
        self.choices = {}
        self.grants = defaultdict(list)
        self.scheduled = []
        self.last_position = None

    def choose(self, cut, pos, last_free, candidates, states, prefix_hash):
        chosen = super().choose(cut, pos, last_free, candidates, states, prefix_hash)
        batch = cut // replay.core.PERIOD
        self.last_position = batch, pos
        if pos == 0:
            self.scheduled = []
        if len(self.scheduled) != pos:
            raise AssertionError('incomplete earlier assignments in the fixed-matched batch')
        is_intervention = self.expected is not None and self.last_position == (
            self.expected['batch'], self.expected['position'])
        if (self.expected is None and self.policy == 'debt') or is_intervention:
            prefix = dict(batch=batch, position=pos, cut_ns=cut, chosen=chosen,
                          candidates=list(candidates), earlier_scheduled=list(self.scheduled),
                          public_sha256=prefix_hash.hexdigest(),
                          booked_capacities_sha256=self.commitment_hash.hexdigest())
            if is_intervention:
                if any(self.expected[k] != value for k, value in prefix.items()):
                    raise AssertionError('source, prior grants, reports or current legal action prefix differs')
                if self.intervened or self.alternative not in candidates or self.alternative == chosen:
                    raise AssertionError('the proposed replacement is not a distinct legal action')
                chosen = self.alternative
                self.intervened = True
            else:
                from tools.workcell_wait_evidence import public_position
                detail = public_position(self, cut, pos, candidates, states, chosen)
                if any(detail[k] != prefix[k] for k in detail.keys() & prefix.keys()):
                    raise AssertionError('conflicting public position and prefix')
                self.choices[self.last_position] = prefix | detail
        self.scheduled.append(chosen)
        return chosen

    def issue(self, gw, serial, start, capacity, due):
        super().issue(gw, serial, start, capacity, due)
        if self.expected is None:
            batch, position = self.last_position
            self.grants[gw].append(dict(batch=batch, position=position, serial=serial,
                                        cut_ns=batch * replay.core.PERIOD, start_ns=start,
                                        ready_ns=due, capacity_B=capacity))


def read_records(segment):
    if segment not in ('q1', 'q3'):
        raise ValueError('only the two archived development segments are in scope')
    source = replay.SOURCE / f'source_{segment}.csv'
    return replay.core.read_source(source), hashlib.sha256(source.read_bytes()).hexdigest()


def trace(segment, policy):
    if policy not in ('debt', 'history', 'round_robin'):
        raise ValueError('unexpected reference policy')
    records, digest = read_records(segment)
    ctrl = TraceController(policy)
    rows, info = replay.core.run(records, 'wide', 'controlled', controller=ctrl)
    archived = json.loads((replay.DEST / 'comparison.json').read_text(encoding='utf8'))
    case, = (case for case in archived['cases'] if case['segment'] == segment
             and case['profile'] == 'matched' and case['background'] is None)
    result = replay.describe(rows, info['costs'])
    result['grants_by_capacity_B'] = {str(k): v for k, v in ctrl.booked_capacities.items()}
    if digest != case['source_sha256'] or result != case['policies'][policy]:
        raise AssertionError(f'{segment}/{policy}: original source or endpoint/cost summary differs')
    return Run(segment, policy, rows, info['costs'], info, ctrl.choices, dict(ctrl.grants), digest)


def fork(segment, baseline_run, batch, position, alternative_gw, target_ids=()):
    if baseline_run.policy != 'debt' or baseline_run.segment != segment:
        raise ValueError('interventions must start from the debt path of the same segment')
    expected = baseline_run.choices[batch, position]
    records, digest = read_records(segment)
    if digest != baseline_run.source_sha256:
        raise AssertionError('different business source for paired replay')
    ctrl = TraceController('debt', expected, alternative_gw)
    rows, info = replay.core.run(records, 'wide', 'controlled', controller=ctrl)
    if not ctrl.intervened:
        raise AssertionError('did not reach the selected legal position')
    base = baseline_run.rows
    flips = replay.residual.paired_endpoints(base, rows)
    target_ids = sorted(set(target_ids))
    checked_ids = set(target_ids)
    for outlet in flips.values():
        for flow in outlet.values():
            checked_ids.update(flow['gained'])
            checked_ids.update(flow['lost'])
    return dict(batch=batch, position=position, chosen=expected['chosen'], alternative_gw=alternative_gw,
                public_sha256=expected['public_sha256'],
                booked_capacities_sha256=expected['booked_capacities_sha256'],
                earlier_scheduled=expected['earlier_scheduled'], candidates=expected['candidates'],
                target_ids=target_ids, flips=flips,
                endpoints={str(i): dict(before=base[i], after=rows[i]) for i in sorted(checked_ids)},
                periodic_by_gateway=replay.residual.periodic_contract(rows),
                cost_delta=replay.delta_cost(baseline_run.costs, info['costs']),
                costs=info['costs'],
                grants_by_gateway=info['grants_by_gateway'],
                positive_SR_by_gateway=info['positive_SR_by_gateway'])
