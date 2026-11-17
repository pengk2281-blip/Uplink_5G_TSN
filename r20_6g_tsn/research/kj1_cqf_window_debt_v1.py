"""Causal pre-grant CQF reservation costs; opt-in, no learned weight reuse.

The reservation assumptions are inherited from PublicState.forecast_finish.
The new quantity is marginal delay imposed on OTHER existing commitments.
This is a prospective workload proxy, not an end-to-end service guarantee.
"""
from dataclasses import dataclass
from types import SimpleNamespace

from r20_6g_tsn.research import kj1_completed_cg_rank_v1 as K

M, R = K.M, K.R
IDENTITY = 'KJ1_CQF_WINDOW_DEBT_V1'
FEATURE_SCHEMA = ('other_reserved_frame_cycles', 'own_wait_cycles',
                  'eligible_window_reserved_backlog_over_capacity')
TARGET = (10001, 4, 0)


@dataclass(frozen=True)
class WindowCost:
    arrival_tick: int
    eligible_tick: int
    finish_tick: int | None
    other_delay_cycles: int | None
    own_wait_cycles: int | None
    backlog_at_eligible: int
    projection_valid: bool
    shifted_frames: tuple

    def features(self, capacity):
        if not self.projection_valid:
            raise ValueError('invalid projection cannot become finite RL features')
        return (float(self.other_delay_cycles), float(self.own_wait_cycles),
                self.backlog_at_eligible / capacity)


class WindowDebt:
    """One immutable decision snapshot, rebuilt after every public update/commit.

    No simulator/source/actor access. Rebuilding replaces observed reservations
    atomically instead of adding actual completions on top of their reservations.
    Only this snapshot's candidate target changes across counterfactual actions.
    """
    def __init__(self, public, latest_end_tick):
        self.tick, self.serial = public.tick, public.serial
        self.cycle = public.shadow.cycle
        self.capacity = min(public.shadow.frame_cap,
                            public.shadow.bit_cap // (84 * 8))
        if self.capacity <= 0:
            raise ValueError('no frame capacity')
        self.phase = public.endpoint.gateway_phase_ticks
        self.latest_target = latest_end_tick + R.DECODE + R.FORWARD
        self.drain_until = self.latest_target + 20 * self.cycle
        self._shadow = public._small_shadow_copy()
        future = list(public.arrivals)
        roles = {key: 'confirmed_pending' for key in self._shadow._pending}
        for _, key in future:
            roles[key] = 'confirmed_forwarding'
        for grant in public.active:
            if grant.width == 12 and grant.grant_id not in public.received:
                key = (grant.ue, 4, 10000 + int(grant.grant_id.split(':')[-1]))
                future.append((grant.interval[1] + R.DECODE + R.FORWARD, key))
                roles[key] = 'unconfirmed_full_grant'
        for epoch in range(max(0, self.tick // R.MS - 1),
                           min(1000, self.latest_target // R.MS + 2)):
            at = R.span(epoch, 1, 2)[1] + R.DECODE + R.FORWARD
            for ue, cls, _ in R.periodic_owner(epoch):
                _, period, _ = M.C.PERIODIC[cls]
                key = (ue, 3, epoch // period)
                if (at > self.tick and at <= self.latest_target + 2 * self.cycle
                        and key not in public.protocol_seen):
                    future.append((at, key))
                    roles[key] = 'unconfirmed_calendar_CG'
        pending = self._shadow._pending
        self.future = tuple((at, key) for at, key in sorted(set(future))
                            if at >= self.tick and key not in pending)
        if len({key for _, key in self.future}) != len(self.future):
            raise ValueError('duplicate public reservation identity')
        self.roles = roles
        self.base = self._project(None)
        self._cache = {}

    def _project(self, target):
        import copy
        gw = copy.copy(self._shadow)
        gw.core = gw
        for name in ('_pending', '_by_key', '_by_token', '_sizes'):
            setattr(gw, name, dict(getattr(self._shadow, name)))
        gw._arrived = set(self._shadow._arrived)
        gw._finishes, gw._drops, gw.service_log = {}, {}, []
        future = list(self.future)
        if target is not None:
            future.append((target, TARGET))
        for at, key in sorted(future):
            token = repr(key)
            gw.bind_decoded(token, key, 20)
            gw.add(SimpleNamespace(message_id=token), at)
        gw.advance_to(self.drain_until)
        return gw

    def cost(self, end_tick):
        target = end_tick + R.DECODE + R.FORWARD
        if target > self.latest_target or target < self.tick:
            raise ValueError('candidate outside common causal projection horizon')
        if end_tick in self._cache:
            return self._cache[end_tick]
        projected = self._project(target)
        eligible = self.phase + ((target - self.phase) // self.cycle + 1) * self.cycle
        valid = not (self.base._drops or projected._drops or self.base._pending
                     or projected._pending)
        finish = projected._finishes.get(TARGET)
        shifted = []
        if valid:
            for key, old_finish in sorted(self.base._finishes.items()):
                new_finish = projected._finishes[key]
                if new_finish < old_finish or (new_finish-old_finish) % self.cycle:
                    raise ValueError('non-monotone or non-cyclic externality')
                if new_finish != old_finish:
                    shifted.append((key, old_finish, new_finish, self.roles[key]))
        # Existing work eligible by this opening and not served at earlier openings.
        arrivals = [(frame.eligible, key) for key, frame in self._shadow._pending.items()]
        arrivals += [(self.phase + ((at-self.phase)//self.cycle+1)*self.cycle, key)
                     for at, key in self.future]
        backlog = sum(at <= eligible and self.base._finishes.get(key, self.drain_until+1)
                      >= eligible+self.cycle for at, key in arrivals)
        cost = WindowCost(target, eligible, finish,
            sum((b-a)//self.cycle for _, a, b, _ in shifted) if valid else None,
            (finish-eligible-self.cycle)//self.cycle if valid and finish is not None else None,
            backlog, bool(valid and finish is not None), tuple(shifted))
        self._cache[end_tick] = cost
        return cost

    def queue_trace(self):
        """Independent scalar backlog recursion; requires no forecast overflow."""
        if self.base._drops or self.base._pending:
            raise ValueError('overflow/unsettled shadow cannot use scalar recurrence')
        from collections import Counter
        eligible = Counter(frame.eligible for frame in self._shadow._pending.values())
        eligible.update(self.phase + ((at-self.phase)//self.cycle+1)*self.cycle
                        for at, _ in self.future)
        if not eligible:
            return ()
        opening = max(min(eligible), self._shadow._last_boundary+self.cycle)
        queued = sum(n for at, n in eligible.items() if at < opening)
        trace = []
        while opening <= self.drain_until and (queued or any(at >= opening for at in eligible)):
            added = eligible.get(opening, 0)
            before = queued+added
            served = min(self.capacity, before)
            queued = before-served
            trace.append((opening, added, before, served, queued))
            opening += self.cycle
        if queued:
            raise ValueError('projection did not drain')
        return tuple(trace)


def same_ue_full_choices(public, original):
    """Original complete-menu order, no source or score pruning."""
    if original is None or original.width != 12:
        return ()
    choices = []
    for row in public.rows():
        if row[4] != 12:
            continue
        grant = public.grant(original.ue, row, pid=original.pid)
        if public.legal(grant):
            choices.append(grant)
    return tuple(choices)


def analyze_choice(public, original, scope):
    """Return the registered deterministic timing guide and its full witness."""
    if (scope != K.FREE_SCOPE or original is None or original.width != 12
            or original.ue < 4):
        return original, None
    choices = same_ue_full_choices(public, original)
    if original not in choices:
        raise ValueError('baseline full choice absent from original legal menu')
    debt = WindowDebt(public, max(g.interval[1] for g in choices))
    old_score = public.score(original)
    old_cost = debt.cost(original.interval[1])
    rows = []
    eligible = []
    for index, grant in enumerate(choices):
        score = public.score(grant)
        cost = debt.cost(grant.interval[1])
        qualifies = (old_score > 0 and score >= old_score and old_cost.projection_valid
                     and cost.projection_valid
                     and cost.other_delay_cycles < old_cost.other_delay_cycles)
        rows.append((grant, score, cost, qualifies))
        if qualifies:
            eligible.append((cost.other_delay_cycles, -score, index, grant))
    chosen = min(eligible, key=lambda x: x[:3])[3] if eligible else original
    return chosen, dict(baseline_score=old_score, baseline_cost=old_cost,
        choices=rows, queue_trace=debt.queue_trace() if old_cost.projection_valid else (),
        future=debt.future, tick=public.tick, serial=public.serial,
        capacity=debt.capacity, phase=debt.phase)


class ModelPolicy(K.ModelPolicy):
    """Fixed inference-only cost probe over the retained common policy.

    Old actor features/weights are untouched. This is NOT a trained window-VQ
    policy and must not collect PPO data under the old behavior probabilities.
    """
    def __init__(self, learner, *, window_enabled=False):
        super().__init__(learner, enabled=True)
        self.window_enabled = window_enabled
        self.window_triggers = []

    def choose(self, public):
        import time
        baseline = super().choose(public)
        current = self.decisions[-1]
        selected, audit = baseline, None
        start = time.perf_counter()
        if self.window_enabled:
            selected, audit = analyze_choice(public, baseline, current['scope'])
        self.metrics['window_cost_seconds'] += time.perf_counter()-start
        self.metrics['window_eligible_decisions'] += audit is not None
        self.metrics['window_changed_decisions'] += selected != baseline
        current['baseline_selected_index'] = current.pop('selected_index')
        current['baseline_grant'] = current['grant']
        current['grant'] = K.asdict(selected) if selected is not None else None
        current['window_changed'] = selected != baseline
        if selected != baseline:
            assert public.legal_reference(selected)
            assert selected.ue == baseline.ue and selected.pid == baseline.pid
            assert selected.ndi == baseline.ndi and selected.width == baseline.width == 12
            self.window_triggers.append(dict(tick=public.tick, serial=public.serial,
                baseline=K.asdict(baseline), selected=K.asdict(selected),
                baseline_score=audit['baseline_score'],
                baseline_cost=K.asdict(audit['baseline_cost']),
                choices=[dict(grant=K.asdict(g), score=s, cost=K.asdict(c), qualifies=q)
                         for g,s,c,q in audit['choices']],
                queue_trace=audit['queue_trace'], future=audit['future']))
        return selected
