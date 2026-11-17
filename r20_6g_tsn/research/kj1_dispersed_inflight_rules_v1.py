"""Fresh paired developer sources. Alter WINDOW's public exit forecast only."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import copy
from dataclasses import asdict
import gzip
import hashlib
import json
from pathlib import Path
import random
from types import FunctionType, SimpleNamespace

from r20_6g_tsn.research import kj1_dispersed_rules_v1 as D

B, M, Q, R, S, C = D.base, D.M, D.Q, D.R, D.S, D.C
ID = 'KJ1_DISPERSED_INFLIGHT_RULES_DEV_V1'
OUT = D.OUT.parent / 'kj1_dispersed_inflight_rules_v1_20261112'
METHODS = ('EDF', 'WINDOW', 'INFLIGHT')


def bind(fn, **local):
    # Reuse the same decision/settlement code without patching frozen globals.
    return FunctionType(fn.__code__, dict(fn.__globals__, **local), fn.__name__, fn.__defaults__, fn.__closure__)


def sources(sample):
    token = f'D{2+sample}'
    seed = hashlib.sha256(f'{ID}/DEV/{token}/arrival'.encode()).digest()
    draw = random.Random(int.from_bytes(seed, 'big'))
    payload = bytes(range(20))
    out = [C.SourceMessage(u, 'E2', draw.randint(1,998)*R.MS, f'{token}:E2:{u}', payload)
           for u in range(10000)]
    out.extend(C.SourceMessage(u, cls, e*R.MS, f'{token}:{cls}:{e}', payload)
               for cls,(u,period,phase) in C.PERIODIC.items() for e in range(phase,1000,period))
    assert Counter(r.class_id for r in out) == S.EXPECTED_COUNTS
    return out


class Endpoint(S.EndpointContract):
    def __post_init__(self):
        assert self.source_scope == ID
        S.EndpointContract(**dict(asdict(self),source_scope='complete_finite_burst'))


class Public(D.Public):
    def commit(self,g):
        super().commit(g)
        if not hasattr(self,'first_grant'):
            self.first_grant = {}
        self.first_grant.setdefault(g.ue,g.grant_id)


def support(lo,hi,assembly,delay):
    """Number of equally possible births with available <= assembly < deadline."""
    a = max(lo, (assembly-2*R.MS)//R.MS+1)
    b = min(hi, (assembly-delay)//R.MS)
    return max(0,b-a+1), hi-lo+1


def projected_view(public):
    view = Q.QueryView.from_public(public)
    groups, omit, causes = defaultdict(list), set(), {}
    delay = dict(public.law.delays)['E2']
    for g in public.active:
        if g.width != 12 or g.grant_id in public.received or g.ue < 4:
            continue
        s = public.ues[g.ue]
        if s.completed:
            omit.add(g.grant_id); causes[g.grant_id] = 'complete'
            continue
        if public.first_grant.get(g.ue) != g.grant_id or s.first_sr < 0:
            continue
        # With ambiguous/nonstandard support, retain the original reservation.
        if s.hi-s.lo not in (0,1):
            continue
        a,n = support(s.lo,s.hi,public.law.assembly(g.interval[0]).tick,delay)
        if not a:
            omit.add(g.grant_id); causes[g.grant_id] = 'impossible'
        elif a < n:
            assert (a,n)==(1,2)
            at = g.interval[1]+R.DECODE+R.FORWARD
            window = (at-public.endpoint.gateway_phase_ticks)//S.CYCLE
            groups[window].append((at,g.ue,int(g.grant_id.split(':')[-1]),g.grant_id))
    for group in groups.values():
        for item in sorted(group)[1::2]:
            omit.add(item[3]); causes[item[3]] = 'half'
    public.forecast_audit = (dict(sorted(causes.items())),sum(map(len,groups.values())))
    view.exit_source = public
    if omit:
        shadow = copy.copy(public)
        shadow.active = [g for g in public.active if g.grant_id not in omit]
        shadow._forecast_cache = {}
        # Only the predicted FIFO timeline and matching capacity use the reduced list.
        # Eligibility, pending UE locks and the physical ledger use the original view.
        view.forecast_finish = shadow.forecast_finish
        view.exit_source = shadow
        assert view.active is public.active and view.ledger is public.ledger
    return view


def graph(public,view):
    return Q.DemandGraph(view.exit_source,view)


_estimated_choose = bind(D.Policy.choose, Q=SimpleNamespace(
    QueryView=SimpleNamespace(from_public=projected_view), DemandGraph=graph))


class Policy(D.Policy):
    def choose(self, public):
        if self.name != 'INFLIGHT':
            return super().choose(public)
        chosen = _estimated_choose(self,public)
        dropped, ambiguous = public.forecast_audit
        self.flags['queries'] += 1
        self.flags['queries_with_half'] += int(bool(ambiguous))
        self.flags['queries_with_changed_reservations'] += int(bool(dropped))
        if dropped:
            self.switches.append([public.tick,public.serial,
                                  chosen.grant_id if chosen is not None else None,dropped,ambiguous])
        return chosen


class Episode(D.Episode):
    __init__ = bind(D.Episode.__init__, ID=ID, Endpoint=Endpoint, Public=Public)


_run_cell = bind(D.run_cell, sources=sources, Policy=Policy, Episode=Episode, OUT=OUT, ID=ID)


def run_cell(cell):
    return _run_cell(cell)


def register():
    assert support(1,2,2*R.MS,0)==(2,2)
    assert support(1,2,3*R.MS,0)==(1,2)
    assert support(1,2,4*R.MS,0)==(0,2)
    reg = dict(identity=ID,methods=METHODS,phases=D.PHASES,limit_seconds=D.LIMIT,
               protocol=B.digest(OUT/'PROTOCOL.md'),sources={},dependency_sha256={})
    for name,path in {'runner':__file__,'parent':D.__file__,'common':M.__file__,
                      'matching':Q.__file__,'view':Q.QueryView.from_public.__func__.__code__.co_filename,
                      'exit_projection':Q.W.__file__,'padding_bsr':D.B.__file__}.items():
        reg['dependency_sha256'][name]=B.digest(Path(path))
    seen=set()
    for sample in (0,1):
        old=json.loads(gzip.decompress((D.OUT/f'source_{sample}.json.gz').read_bytes()))
        seen.add(S.fingerprint([r[1:] for r in old]))
    for sample in (0,1):
        data=D.records(sources(sample)); bare=S.fingerprint([r[1:] for r in data])
        assert len({r[0] for r in data})==11500 and bare not in seen
        seen.add(bare)
        path=OUT/f'source_{sample}.json.gz'
        if not path.exists(): B.save(path,data)
        assert json.loads(gzip.decompress(path.read_bytes())) == [list(row) for row in data]
        reg['sources'][str(sample)] = dict(identity=ID,label=f'D{2+sample}',messages=len(data),
                                            source_sha256=S.fingerprint(data),arrival_sha256=bare)
    path=OUT/'registration.json'
    if path.exists():
        assert json.loads(path.read_bytes())==json.loads(json.dumps(reg))
    else:
        B.save(path,reg)


if __name__ == '__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('mode',choices=['register','run'])
    mode=ap.parse_args().mode
    register()
    if mode=='run':
        path=OUT/'execution.json'
        if path.exists(): raise FileExistsError(path)
        state={'status':'running','cells':{}}
        B.save(path,state)
        cells=[(s,p,n) for s in (0,1) for p in D.PHASES for n in METHODS]
        with ProcessPoolExecutor(max_workers=3) as pool:
            jobs=[pool.submit(run_cell,c) for c in cells]
            for future in as_completed(jobs):
                key,status=future.result()
                state['cells'][key]=status
                B.save(path,state)
        state['status']='finished'
        B.save(path,state)
