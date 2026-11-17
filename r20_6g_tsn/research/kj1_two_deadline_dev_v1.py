"""Paired 2/5 ms development comparison on the registered public device roster."""
import argparse
from bisect import bisect_right
from collections import ChainMap, Counter, defaultdict
import csv
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import platform
import random
import sys
import time

from r20_6g_tsn.research import kj1_mixed_1500_twogrant_v1 as previous

M, B, Q, R, C, S = previous.M, previous.B, previous.Q, previous.R, previous.C, previous.S
ID = 'KJ1_TWO_DEADLINE_1500_DEV_DESIGN_V1'
OUT = previous.OUT.parent / 'kj1_two_deadline_design_20261112'
ROSTER = OUT / 'device_roles.csv'
HORIZON = previous.HORIZON
ROSTER_HASH = '0e03133c64841c4bd36f17fcca8eeaca9c36e3fac1f84be57691ce10f42d8e22'


def load_roles():
    assert previous.digest(ROSTER) == ROSTER_HASH
    with ROSTER.open(encoding='utf-8-sig', newline='') as stream:
        roles = {int(r['ue']): r['configured_role'] for r in csv.DictReader(stream)}
    assert Counter(roles.values()) == {'feedback': 935, 'alarm': 561, 'mixed': 4}
    return roles


@dataclass(frozen=True)
class Source(C.SourceMessage):
    role: str

    @property
    def deadline_tick(self):
        duration = 1 if self.class_id != 'E2' else (5 if self.role == 'alarm' else 2)
        return self.generation_tick + duration * R.MS

    def record(self):
        return [self.token, self.ue, self.class_id, self.role, self.generation_tick,
                self.deadline_tick, self.application.hex()]


def sources(sample, roles):
    seed = hashlib.sha256(f'{ID}/DEV/{sample}/arrivals'.encode()).digest()
    draw = random.Random(int.from_bytes(seed, 'big'))
    rows = []
    for ue in sorted(roles):
        epoch = bisect_right(M.PREFIX, draw.randrange(M.PREFIX[-1])) - 1
        rows.append(Source(ue, 'E2', epoch*R.MS, f'{sample}:E2:{ue}', bytes(range(20)), roles[ue]))
    for cls, (ue, period, offset) in C.PERIODIC.items():
        for epoch in range(offset, 1000, period):
            rows.append(Source(ue, cls, epoch*R.MS, f'{sample}:{cls}:{epoch}', bytes(range(20)), 'periodic'))
    previous.source_receipt(rows, sorted(roles))
    return rows


class Endpoint(S.EndpointContract):
    def __post_init__(self):
        assert self.source_scope == ID
        S.EndpointContract(**dict(asdict(self), source_scope='complete_finite_burst'))


class Runtime(B.IndexedScenarioRuntime):
    """Bind the private source deadline before any availability event is enqueued."""
    def register_sources(self, rows):
        rows = tuple(rows)
        self._declared_deadlines = {s.token: s.deadline_tick for s in rows}
        try:
            super().register_sources(rows)
            assert all(self._messages[s.token].deadline_tick == s.deadline_tick for s in rows)
        finally:
            del self._declared_deadlines

    def _push(self, tick, priority, kind, data):
        if kind == 'available':
            ue, cls, token, payload, msg = data
            deadline = self._declared_deadlines[token]
            if deadline != msg.deadline_tick:
                meta = self._source_meta[ue][-1]
                assert meta['token'] == token and self._messages[token] is msg
                msg = R.spec(token, msg.generation_tick, deadline, cls)
                self._messages[token] = msg
                meta['deadline_tick'] = deadline
                data = ue, cls, token, payload, msg
        super()._push(tick, priority, kind, data)


class RoleDebt:
    def __init__(self, durations):
        self.durations = durations
        self.books = {d: M.PersistentBearerDebt(protocol_bytes=23, deadline_ticks=d*R.MS,
                      source_end_tick=1000*R.MS) for d in (2, 5)}
        self.entries = ChainMap(*(book.entries for book in self.books.values()))

    def observe(self, tick, records):
        by_duration = defaultdict(list)
        for ready, row in records:
            by_duration[self.durations[row['ue']]].append((ready, row))
        for d, book in self.books.items():
            book.observe(tick, by_duration[d])

    def snapshot(self):
        return {str(d): book.snapshot() for d, book in self.books.items()}


class Public(M.PublicState):
    def __init__(self, law, endpoint, horizon, roles):
        super().__init__(law, endpoint, horizon)
        self.durations = {ue: 5 if role == 'alarm' else 2 for ue, role in roles.items()}
        self.debt = RoleDebt(self.durations)

    def score(self, grant):
        state = self.ues[grant.ue]
        if state.completed or grant.width != 12:
            return 0.
        if grant.slot == 0 and any(u == grant.ue for u, _, _ in R.periodic_owner(grant.epoch)):
            return 0.
        duration = self.durations[grant.ue]
        if grant.interval[1]+R.DECODE+R.FORWARD > (state.hi+duration)*R.MS:
            return 0.
        finish = self.forecast_finish(grant.interval[1])
        if finish is None:
            return 0.
        lo = max(state.lo, -((duration*R.MS-finish)//R.MS))
        cutoff = self.law.assembly(grant.interval[0]).tick - dict(self.law.delays)['E2']
        hi = min(state.hi, cutoff//R.MS)
        mass = M.PREFIX[state.hi+1] - M.PREFIX[state.lo]
        return (M.PREFIX[hi+1]-M.PREFIX[lo])/mass if lo <= hi and mass else 0.


class Graph(Q.DemandGraph):
    def __init__(self, public, view):
        super().__init__(public, view)
        # The inherited graph's zero-score explanations assume 2 ms. Its
        # weights, optimizer and candidates already use the bound public score.
        excluded = 'event_excluded_by_public_necessary_bound__maintenance_retained'
        possible = 'event_not_excluded_but_predictor_zero'
        for detail in self.details:
            ue = detail['ue']
            if detail['role'] != excluded or view.durations[ue] != 5:
                continue
            upper = (view.ues[ue].hi+5)*R.MS
            for row in self.rows:
                grant = view.grant(ue, row)
                if view.legal(grant) and Q.D.classify(view, grant)['empty_CQF_finish'] <= upper:
                    detail['role'] = possible
                    self.roles[excluded] -= 1
                    self.roles[possible] += 1
                    break


class Policy:
    def __init__(self, name):
        self.name = name
        self.common = M.CausalPolicy('DEADLINE')
        self.choices = []
        self.latencies = []

    def choose(self, public):
        start = time.perf_counter_ns()
        view = Q.QueryView.from_public(public)
        baseline = self.common.choose(view)
        chosen = baseline
        graph = None
        if baseline is not None and baseline.ue >= 4 and baseline.width == 12:
            candidates = view.candidates()
            forced = any(len(view.ues[u].request_times) >= view.profile['mac_and_bearer']['sr_trans_max']-1
                         for u in candidates)
            if not forced and view.score(baseline) > 0:
                def urgency(u):
                    s = view.ues[u]
                    return s.lo+view.durations[u], s.hi+view.durations[u], s.first_sr, u
                rows = [row for row in view.rows() if row[4] == 12]
                for ue in sorted((u for u in candidates if u >= 4), key=urgency):
                    assert 0 <= view.ues[ue].first_sr < view.tick
                    grants = [view.grant(ue, row) for row in rows]
                    feasible = [(view.score(g), g) for g in grants if view.legal(g)]
                    feasible = [(p, g) for p, g in feasible if p > 0]
                    if feasible:
                        chosen = max(feasible, key=lambda v: (v[0], -v[1].interval[0], -v[1].rb))[1]
                        break
                baseline = chosen
                if self.name == 'WINDOW':
                    graph = Graph(public, view)
                    chosen = graph.choice('WINDOW', baseline)
        self.latencies.append((time.perf_counter_ns()-start, chosen is not None))
        if chosen != baseline:
            self.choices.append(dict(tick=view.tick, serial=view.serial, edf=asdict(baseline),
                window=asdict(chosen), candidates=graph.details, capacities=graph.capacities,
                exit_ticks=graph.groups, weights=graph.weights, event_ues=graph.ues,
                rows=graph.rows, plan=graph.plan('WINDOW')))
        return chosen


class Episode(M.CommonEpisode):
    def __init__(self, rows, roles, phase, policy, *, fixture=False):
        self.phase, self.name, self.horizon = phase, policy.name, HORIZON
        law, standard = M.binding(phase)
        endpoint = Endpoint(**dict(asdict(standard), source_scope=ID, reference=ID))
        self.runtime = Runtime(endpoints=endpoint, law=law, horizon_end_tick=HORIZON,
                               gateway_policy='causal_fifo', mode='IDEAL_STRUCTURE')
        self.runtime._sr_occasion_ues = defaultdict(list)
        B.W.bind_profile(self.runtime)
        self.runtime._rx = M.ActiveTimerRx.promote(self.runtime._rx)
        self.runtime._sr_audit = defaultdict(M.audit_deque)
        self.runtime.register_sources(rows)
        self.runtime._source_receipt = dict(identity=ID, messages=len(rows),
            source_sha256=S.fingerprint([s.record() for s in rows]), technical_fixture=fixture)
        self.port = M.DeltaPort(self.runtime)
        self.public = Public(law, endpoint, HORIZON, roles)
        self.policy, self.points = policy, previous.POINTS
        self.index, self.costs, self.journal, self.grant_log = 0, Counter(), {}, []
        self.complete = False


def preflight(roles):
    results = {}
    for ue in (5, 13):
        s = Source(ue, 'E2', R.MS, 'fixture', bytes(range(20)), roles[ue])
        ep = Episode([s], roles, 0, Policy('EDF'), fixture=True)
        assert not ep.public.candidates()
        tick = 3*R.MS
        ep.runtime.advance(tick)
        ep.public.observe(tick, ep.port.drain())
        state = ep.public.ues[ue]
        assert 0 <= state.first_sr < tick and state.lo <= 1 <= state.hi and state.hi-state.lo <= 1
        view = Q.QueryView.from_public(ep.public)
        grants = [view.grant(ue, row) for row in view.rows() if row[4] == 12]
        g = next(g for g in grants if view.legal(g))
        score = ep.public.score(g)
        assert score == view.score(g) and (score > 0) == (ue == 13)
        graph = Graph(ep.public, view)
        assert (ue in graph.ues) == (ue == 13)
        ep.port.submit(g)
        ep.public.commit(g)
        ep.runtime.advance(6*R.MS)
        ep.settle()
        assert ep.journal.get('fixture', (None, False))[1] == (ue == 13)
        results[roles[ue]] = dict(deadline=s.deadline_tick, choice_at=tick, score=score,
            first_sr=state.first_sr, birth_bounds=[state.lo, state.hi],
            endpoint=ep.journal.get('fixture'), expected_timely=ue == 13)
    law, endpoint = M.binding(0)
    public = Public(law, endpoint, HORIZON, roles)
    tick = 11*R.MS
    records = [(10*R.MS+1, dict(kind='SR', ue=u, epoch_observed=9)) for u in (5,13)]
    public.observe(tick, records)
    bounds = [(public.ues[u].lo, public.ues[u].hi) for u in (5,13)]
    assert bounds == [(8,9),(8,9)]
    public.observe(tick+1, [(tick, dict(kind='SR', ue=13, epoch_observed=11))])
    assert (public.ues[13].lo, public.ues[13].hi) == bounds[1]
    evidence = [(tick+1, dict(kind='PUSCH', ue=u, crc='OK',
                 bsr=[dict(lcg=1,lower_bytes=1)])) for u in (5,13)]
    assert not public.debt.entries
    public.debt.observe(tick+2, evidence)
    public.debt.observe(tick+2+R.MS, [])
    for u, d in ((5,2),(13,5)):
        entry = public.debt.entries[u]
        assert entry.last_possible_deadline == tick+2+d*R.MS and entry.debt*d == 23
    # Both devices are feasible here. The later of the two possible
    # deadlines for feedback is still earlier than the alarm deadline.
    public = Public(law, endpoint, HORIZON, roles)
    tick = R.span(9,0,8)[0]
    public.observe(tick, [(R.span(9,0,3,1)[1], dict(kind='SR', ue=u, epoch_observed=9))
                          for u in (5,13)])
    pick = Policy('EDF').choose(public)
    assert pick is not None and pick.width == 12 and pick.ue == 5
    results['public_checks'] = dict(repeat_sr_bounds=bounds[1], debt_durations=[2,5], edf_ue=pick.ue)
    return results


def immutable(path, data):
    if path.exists():
        assert json.loads(path.read_bytes()) == json.loads(json.dumps(data))
    else:
        previous.save(path, data)


def register(roles):
    checks = preflight(roles)
    inputs = {}
    for sample in (0, 1):
        data = [s.record() for s in sources(sample, roles)]
        path = OUT / f'source_{sample}.json'
        immutable(path, data)
        inputs[str(sample)] = dict(file_sha256=previous.digest(path), source_sha256=S.fingerprint(data))
    files = {Path(__file__).resolve(), OUT/'PROTOCOL.md', ROSTER, OUT/'roles.py'}
    root = Path(__file__).resolve().parents[2]
    for module in tuple(sys.modules.values()):
        path = getattr(module, '__file__', None)
        if path and path.endswith('.py') and Path(path).is_file() and Path(path).resolve().is_relative_to(root):
            files.add(Path(path).resolve())
    files.update([R.PARENT.resolve(), R.PROFILE.resolve()])
    manifest = dict(identity=ID, inputs=inputs, preflight=checks, methods=['EDF','WINDOW'],
        phases=[0,1920], limit_seconds=240, training=False, python=platform.python_version(),
        files={str(p.relative_to(root)):previous.digest(p) for p in sorted(files)})
    immutable(OUT/'registration.json', manifest)
    return manifest


def run(roles):
    reg = register(roles)
    statepath = OUT/'execution.json'
    if statepath.exists():
        raise FileExistsError('existing execution record')
    state = dict(status='running', complete=[])
    start = time.perf_counter()
    previous.save(statepath, state)
    try:
        for sample in (0, 1):
            rows = sources(sample, roles)
            for phase in reg['phases']:
                for name in reg['methods']:
                    key = f'{sample}_{phase}_{name}'
                    state['current'] = key
                    previous.save(statepath, state)
                    policy = Policy(name)
                    lap = time.perf_counter()
                    ep = Episode(rows, roles, phase, policy)
                    assert ep.runtime._source_receipt['source_sha256'] == reg['inputs'][str(sample)]['source_sha256']
                    while not ep.complete:
                        if time.perf_counter()-start >= reg['limit_seconds']:
                            raise TimeoutError('registered business budget')
                        ep.step()
                    result = ep.result()
                    assert result['summary']['complete']
                    assert {k:v['generated'] for k,v in result['summary']['classes'].items()} == previous.COUNTS
                    endpoints = []
                    radio = {}
                    requests = Counter()
                    for tick, row in ep.runtime._public:
                        if row['kind'] == 'SR':
                            requests[row['ue']] += 1
                        for lcid, sn in row.get('complete_protocols', ()):
                            token = ep.runtime._cqf._by_key[row['ue'], lcid, sn]
                            radio[token] = tick, row['grant_id']
                    for s in rows:
                        finish, ok = ep.journal.get(s.token, (None, False))
                        assert ok == (finish is not None and finish <= s.deadline_tick)
                        endpoints.append(dict(token=s.token, ue=s.ue, group=s.role if s.class_id=='E2' else s.class_id,
                            birth=s.generation_tick, deadline=s.deadline_tick, radio=radio.get(s.token),
                            finish=finish, timely=ok, first_sr=ep.public.ues[s.ue].first_sr))
                    assert sum(r['timely'] for r in endpoints) == result['timely']
                    result.pop('timely_tokens')
                    result.update(identity=ID, seconds=time.perf_counter()-lap, positive_sr=sum(requests.values()),
                        decision_median_p95_us=[float(x)/1000 for x in previous.np.percentile(
                            [ns for ns, active in policy.latencies if active], [50,95])])
                    previous.save(OUT/f'{key}.json.gz', dict(result=result, endpoints=endpoints,
                        grants=[asdict(g) for g in ep.public.grants.values()], alternatives=policy.choices))
                    state['complete'].append(key)
                    state['seconds'] = time.perf_counter()-start
                    previous.save(statepath, state)
                    print(key, result['summary']['classes']['E2']['timely'], flush=True)
        state['status'] = 'complete'
    except BaseException as exc:
        state.update(status='stopped', reason=repr(exc), tick=ep.runtime.tick if 'ep' in locals() else None)
        if 'ep' in locals():
            previous.save(OUT/'partial.json', dict(tick=ep.runtime.tick, decisions=ep.index,
                grants=ep.grant_log, flags=ep.runtime.costs, settled=ep.journal,
                diagnostic=getattr(ep.runtime, 'last_scope_exit', None)))
        raise
    finally:
        state['seconds'] = time.perf_counter()-start
        previous.save(statepath, state)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['check','register','run'])
    mode = parser.parse_args().mode
    roles = load_roles()
    if mode == 'check':
        print(preflight(roles))
    elif mode == 'register':
        register(roles)
    else:
        run(roles)
