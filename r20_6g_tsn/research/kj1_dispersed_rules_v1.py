"""Registered complete-episode rule comparison on a fixed-count dispersed source."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import random
import time

from r20_6g_tsn.research import kj1_mixed_1500_twogrant_v1 as base

M, R, S, C, Q, B = base.M, base.R, base.S, base.C, base.Q, base.B
ID = 'KJ1_DISPERSED_10000_RULES_DEV_V1'
OUT = base.OUT.parent / 'kj1_dispersed_10000_rules_v1_20261112'
METHODS = ('EDF', 'WINDOW', 'TWO')
PHASES = (0, 1920)
LIMIT = 600


def sources(sample):
    seed = hashlib.sha256(f'{ID}/DEV/{sample}/arrival'.encode()).digest()
    draw = random.Random(int.from_bytes(seed, 'big'))
    payload = bytes(range(20))
    rows = [C.SourceMessage(u, 'E2', draw.randint(1, 998)*R.MS, f'D{sample}:E2:{u}', payload)
            for u in range(10000)]
    rows.extend(C.SourceMessage(u, cls, e*R.MS, f'D{sample}:{cls}:{e}', payload)
                for cls, (u, period, phase) in C.PERIODIC.items() for e in range(phase, 1000, period))
    assert Counter(r.class_id for r in rows) == S.EXPECTED_COUNTS
    assert len(set(r.token for r in rows)) == 11500
    return rows


def records(rows):
    return [(r.token, r.ue, r.class_id, r.generation_tick, r.deadline_tick) for r in rows]


class Public(M.PublicState):
    def score(self, grant):
        state = self.ues[grant.ue]
        if (state.completed or grant.width != 12 or
                grant.interval[1]+R.DECODE+R.FORWARD > (state.hi+2)*R.MS):
            return 0.
        if grant.slot == 0 and any(u == grant.ue for u, _, _ in R.periodic_owner(grant.epoch)):
            return 0.
        finish = self.forecast_finish(grant.interval[1])
        if finish is None:
            return 0.
        lo = max(state.lo, -((2*R.MS-finish)//R.MS))
        cutoff = self.law.assembly(grant.interval[0]).tick - dict(self.law.delays)['E2']
        hi = min(state.hi, cutoff//R.MS)
        return max(0, hi-lo+1)/(state.hi-state.lo+1)


class Policy(base.Policy):
    def choose(self, public):
        start = time.perf_counter_ns()
        view = Q.QueryView.from_public(public)
        grant = M.CausalPolicy('DEADLINE').choose(view)
        if grant is not None and grant.ue >= 4 and grant.width == 12 and view.score(grant) > 0:
            candidates = view.candidates()
            limit = view.profile['mac_and_bearer']['sr_trans_max']-1
            if all(len(view.ues[u].request_times) < limit for u in candidates):
                def urgency(u):
                    s = view.ues[u]
                    return s.lo+2, s.hi+2, s.first_sr, u
                rows = [row for row in view.rows() if row[4] == 12]
                for ue in sorted((u for u in candidates if u >= 4), key=urgency):
                    gs = [view.grant(ue, row) for row in rows]
                    feasible = [(view.score(g), g) for g in gs if view.legal(g)]
                    positive = [(p,g) for p,g in feasible if p > 0]
                    if positive:
                        grant = max(positive, key=lambda x: (x[0], -x[1].interval[0], -x[1].rb))[1]
                        break
                if self.name != 'EDF':
                    graph = Q.DemandGraph(public, view)
                    grant = graph.choice('WINDOW', grant)
                    if self.name == 'TWO':
                        grant, reason, trace = base.two(public, grant, graph)
                        self.flags[reason] += 1
                        if trace is not None:
                            self.switches.append(trace)
        elapsed = time.perf_counter_ns()-start
        self.latencies.append(elapsed)
        if grant is not None:
            self.active_latencies.append(elapsed)
        return grant


class Endpoint(S.EndpointContract):
    def __post_init__(self):
        assert self.source_scope == ID
        S.EndpointContract(**dict(asdict(self), source_scope='complete_finite_burst'))


class Episode(M.CommonEpisode):
    def __init__(self, rows, phase, policy, receipt):
        self.phase, self.name, self.horizon = phase, policy.name, base.HORIZON
        law, standard = M.binding(phase)
        end = Endpoint(**dict(asdict(standard), source_scope=ID, reference=ID))
        self.runtime = B.IndexedScenarioRuntime(endpoints=end, law=law, horizon_end_tick=self.horizon,
                                                gateway_policy='causal_fifo', mode='IDEAL_STRUCTURE')
        self.runtime._sr_occasion_ues = defaultdict(list)
        B.W.bind_profile(self.runtime)
        self.runtime._rx = M.ActiveTimerRx.promote(self.runtime._rx)
        self.runtime._sr_audit = defaultdict(M.audit_deque)
        self.runtime.register_sources(rows)
        self.runtime._source_receipt = receipt
        self.port = M.DeltaPort(self.runtime)
        self.public = Public(law, end, self.horizon)
        self.policy, self.points, self.index = policy, base.POINTS, 0
        self.costs, self.journal, self.grant_log, self.complete = Counter(), {}, [], False


def register():
    reg = dict(identity=ID, phases=PHASES, methods=METHODS, limit_seconds_per_cell=LIMIT, sources={},
               runner=base.digest(Path(__file__)), protocol=base.digest(OUT/'PROTOCOL.md'))
    for sample in (0, 1):
        data = records(sources(sample))
        path = OUT/f'source_{sample}.json.gz'
        if not path.exists():
            base.save(path, data)
        import gzip
        assert S.fingerprint(json.loads(gzip.decompress(path.read_bytes()))) == S.fingerprint(data)
        reg['sources'][str(sample)] = dict(identity=ID, messages=len(data), source_sha256=S.fingerprint(data))
    path = OUT/'registration.json'
    if path.exists():
        assert json.loads(path.read_bytes()) == json.loads(json.dumps(reg))
    else:
        base.save(path, reg)
    return reg


def run_cell(cell):
    sample, phase, name = cell
    key = f'{sample}_{phase}_{name}'
    path = OUT/f'{key}.json.gz'
    if path.exists():
        raise FileExistsError(path)
    reg = json.loads((OUT/'registration.json').read_bytes())
    start = time.monotonic()
    rows, policy = sources(sample), Policy(name)
    receipt = reg['sources'][str(sample)]
    assert S.fingerprint(records(rows)) == receipt['source_sha256']
    ep = Episode(rows, phase, policy, receipt)
    try:
        while not ep.complete:
            if time.monotonic()-start >= LIMIT:
                raise TimeoutError(key)
            ep.step()
    except (S.SrScopeExit, TimeoutError) as exc:
        status = 'SR_SCOPE_EXIT' if isinstance(exc,S.SrScopeExit) else 'TIME_LIMIT'
        base.save(path, dict(status=status, tick=ep.runtime.tick, diagnostic=getattr(exc,'snapshot',None),
                             costs=dict(ep.runtime.costs), grants=ep.grant_log, settled=ep.journal))
        return key, status
    res = ep.result()
    assert res['summary']['complete'] and {c:v['generated'] for c,v in res['summary']['classes'].items()} == S.EXPECTED_COUNTS
    radio, sr = {}, {}
    for tick, row in ep.runtime._public:
        if row['kind'] == 'SR':
            sr.setdefault(row['ue'],tick)
        for lcid,sn in row.get('complete_protocols',()):
            radio[ep.runtime._cqf._by_key[row['ue'],lcid,sn]] = (tick,row['grant_id'],lcid,sn)
    ends=[]
    for s in rows:
        finish, ok = ep.journal.get(s.token,(None,False))
        assert ok == (finish is not None and finish <= s.deadline_tick)
        rt, gid, lcid, sn = radio.get(s.token,(None,)*4)
        ends.append([s.token,s.ue,s.class_id,s.generation_tick,s.deadline_tick,rt,gid,finish,ok,sr.get(s.ue),lcid,sn])
    assert sum(r[8] for r in ends) == res['timely']
    res.pop('timely_tokens')
    res.update(identity=ID, seconds=time.monotonic()-start, flags=policy.flags,
               decision_us={k:[round(float(x)/1000,2) for x in base.np.percentile(v,[50,95])]
                            for k,v in [('all',policy.latencies),('grants',policy.active_latencies)]})
    base.save(path,dict(status='complete',result=res,endpoints=ends,
                        grants=[asdict(g) for g in ep.public.grants.values()],switches=policy.switches))
    print(key,res['summary']['classes']['E2']['timely'], round(res['seconds'],1),flush=True)
    return key,'complete'


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['register','run'])
    mode = parser.parse_args().mode
    register()
    if mode == 'run':
        statepath = OUT/'execution.json'
        if statepath.exists():
            raise FileExistsError(statepath)
        cells = [(s,p,n) for s in (0,1) for p in PHASES for n in METHODS]
        state = dict(status='running', cells={})
        base.save(statepath,state)
        with ProcessPoolExecutor(max_workers=3) as pool:
            for key, status in pool.map(run_cell,cells):
                state['cells'][key] = status
                base.save(statepath,state)
        state['status'] = 'finished'
        base.save(statepath,state)
