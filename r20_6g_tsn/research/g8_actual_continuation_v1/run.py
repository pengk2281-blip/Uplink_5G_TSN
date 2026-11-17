from collections import Counter
from fractions import Fraction as F
from pathlib import Path
from time import monotonic
from types import SimpleNamespace as NS
import gzip
import json
import sys

from .runtime import trial, edf
from ..g8_three_arm_mvp_v1.core import BASE, ROOT, read, write, sha
from ..g8_three_arm_mvp_v1.run import verify, seal
from ..g8_public_contract_rule_v1.run import rational
from ..g8_legal_choice_review_v1.run import from_packets
from ..g8_public_arrival_lookahead_v1.run import summarize
from ..g8_within_run_drift_v1.run import window_values
from ..stage8c4h.replay import unavailable_segments, between
from ...structured_rl.contracts import make_contract

OUT = BASE/'artifacts/g8_actual_continuation_v1'
PRE = BASE/'artifacts/g8_actual_continuation_preflight_v1'
LOAD = BASE/'artifacts/g8_load_drift_v1'
TAPES = BASE/'artifacts/g8_load_drift_preflight_v1/tapes.json'
CAUSAL = BASE/'artifacts/g8_causal_planning_v1'
PARENT = BASE/'artifacts/g8_causal_planning_delivery_v1'
PROTO = BASE/'docs/G8_ACTUAL_CONTINUATION_V1_PROTOCOL.md'
KEYS = ('on_time_ratio','average_excess','worst_flow_miss','time_excess','satisfied_ratio','business_J')


def base(i):
    return read(LOAD/'runs/recent'/f'tape{i}.json')


def prior(i):
    return read(CAUSAL/'runs/causal_joint12'/f'tape{i}.json')


def dump(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, 'xt', encoding='utf-8', compresslevel=1) as stream:
        json.dump(obj, stream, ensure_ascii=False, separators=(',', ':'), allow_nan=False)


def load(path):
    with gzip.open(path, 'rt', encoding='utf-8') as stream:
        return json.load(stream)


def same(a, b):
    assert a['metrics'] == b['metrics'] and a['packet_outcomes'] == b['packet_outcomes']
    assert a['actual_decodes'] == b['actual_decodes']
    assert [(r['tick'], r['action']) for r in a['actions']] == [(r['tick'], r['action']) for r in b['actions']]


def check_prefix(tr, source, decision):
    for a, b in zip(tr['actions'][:decision+1], source['actions'][:decision+1]):
        for key in ('observation','context','history'):
            assert a[key] == b[key], ('prefix public mismatch', key)
    assert [r['action'] for r in tr['actions'][:decision]] == [r['action'] for r in source['actions'][:decision]]


def prefix_values(tr, end):
    contracts = {fid: make_contract(fid, fid[0]) for fid in ('A0','A1','B0','B1')}
    fake = NS(observer=NS(contracts=contracts), packets={q['packet_id']: NS(flow_id=q['flow'],
              on_time=q['on_time'], delivery_tick=q['delivery'], deadline_tick=q['deadline']) for q in tr['packet_outcomes']})
    avg = time = F(0)
    rates = []
    total = good = sat = 0
    for fid, c in contracts.items():
        pp = [q for q in tr['packet_outcomes'] if q['flow'] == fid and q['deadline'] <= end]
        n = len(pp)
        assert n
        missed = sum(not q['on_time'] for q in pp)
        rate = F(missed,n)
        rates.append(rate)
        avg += max(F(0),rate-c.epsilon)/4
        ok = rate <= c.epsilon
        if c.has_time:
            u = between(unavailable_segments(fake,fid,end),0,end)
            time += max(F(0),F(u,end)-c.eta)/2
            ok = ok and F(u,end) <= c.eta
        total += n
        good += n-missed
        sat += ok
    return dict(business_J=avg+time, average_excess=avg, time_excess=time,
                worst_flow_miss=max(rates), on_time_ratio=F(good,total), satisfied_ratio=F(sat,4))


def bindings():
    inherited = read(PARENT/'delivery_manifest.json')['bindings']
    # Retain all frozen executable/model/config identities, without copying the
    # many irrelevant historical trace bindings into this finite experiment.
    frozen = {name: h for name,h in inherited.items() if name.endswith('.py') or '/configs/' in name}
    verify(frozen)
    paths = [PARENT/'delivery_manifest.json', PROTO, TAPES]
    paths += list(Path(__file__).parent.glob('*.py'))
    for i in range(40):
        paths += [LOAD/'runs/recent'/f'tape{i}.json', CAUSAL/'runs/causal_joint12'/f'tape{i}.json']
        for p in prior(i)['planning_records']:
            if p['status'] == 'joint_ready':
                path = ROOT/p['graph_path']
                assert sha(path) == p['graph_sha256']
                paths.append(path)
    for p in paths:
        name = p.relative_to(ROOT).as_posix()
        if name in inherited:
            assert sha(p) == inherited[name], ('parent source changed', name)
        frozen[name] = sha(p)
    return frozen


def specifications():
    roots, specs, plans = [], [], []
    for i in range(40):
        source, old = base(i), prior(i)
        start = next(j for j,r in enumerate(source['actions']) if r['tick'] >= 32*30720 and sum(r['legal']) >= 2)
        assert old['intervention_start'] == start
        for offset in (0,4,8):
            decision = start+offset
            row = source['actions'][decision]
            oldplan = old['planning_records'][offset//4]
            assert oldplan['decision'] == decision
            for key in ('observation','context','history'):
                assert oldplan[key] == row[key]
            legal = [a for a,ok in zip(row['actions'],row['legal']) if ok]
            assert len(legal) == 2
            roots.append(dict(index=i,offset=offset,decision=decision,root=row, end=oldplan['end'],
                              model_reference=oldplan['reference'], plan_status=oldplan['status']))
            for action_no, action in enumerate(legal):
                for tail in ('recent','EDF12'):
                    specs.append(dict(id=f'tape{i}_o{offset}_a{action_no}_{tail}',kind='factorial',index=i,
                                      offset=offset,decision=decision,root=row,end=oldplan['end'],
                                      first_action=action,tail=tail))
            if oldplan['status'] == 'joint_ready':
                assert offset == 8 and oldplan['joint']['candidate_exact_joint']
                assert not any(p['status']=='joint_ready' for p in old['planning_records'][:2])
                for length in (4,12):
                    plans.append(dict(id=f'tape{i}_plan{oldplan["plan_id"]}_commit{length}',kind='plan',
                                      index=i,decision=decision,root=row,plan=oldplan,length=length,end=oldplan['end']))
    assert len(roots)==120 and len(specs)==480 and len(plans)==18
    return roots,specs,plans


def execute(spec, tape, source, folder):
    tr = trial(tape,spec)
    check_prefix(tr,source,spec['decision'])
    path = folder/'runs'/f'{spec["id"]}.json.gz'
    dump(path,tr)
    return tr,path


def preflight():
    assert not PRE.exists() and not OUT.exists()
    frozen = bindings()
    roots,specs,plans = specifications()
    write(PRE/'entry.json',dict(bindings=frozen,roots=120,factorial_cells=480,plan_cells=18,training=False))
    start = monotonic()
    tapes = read(TAPES)
    for i,offset in ((0,0),(39,8)):
        source = base(i)
        spec = next(s for s in specs if s['index']==i and s['offset']==offset and s['tail']=='recent'
                    and s['first_action']==s['root']['action'])
        tr,path = execute(spec,tapes[i],source,PRE)
        same(tr,source)
    write(PRE/'decision.json',dict(passed=True,root_prefix_checks=120,disabled_complete_replays=2,
                                  seconds=monotonic()-start,training=False,G8_original=False))
    seal(PRE,frozen)
    print(read(PRE/'decision.json'),flush=True)


def run():
    assert not OUT.exists() and read(PRE/'decision.json')['passed']
    frozen = bindings()
    roots,specs,plans = specifications()
    write(OUT/'entry.json',dict(bindings=frozen,protocol_sha256=sha(PROTO),coordinates=list(range(40)),
                              offsets=[0,4,8],optimistic_min_gain_pp=0.01,training=False))
    write(OUT/'roots.json',roots)
    write(OUT/'specifications.json',specs+plans)
    tapes = read(TAPES)
    sources = {i:base(i) for i in range(40)}
    rows=[]
    start=monotonic()
    executed=0
    try:
        for number,spec in enumerate(specs+plans):
            source=sources[spec['index']]
            reuse=spec['kind']=='factorial' and spec['tail']=='recent' and spec['first_action']==spec['root']['action']
            if reuse:
                tr=source
                path=LOAD/'runs/recent'/f'tape{spec["index"]}.json'
            else:
                tr,path=execute(spec,tapes[spec['index']],source,OUT)
                executed+=1
                if spec['kind']=='plan' and spec['length']==4:
                    same(tr,prior(spec['index']))
            full=from_packets(tr['packet_outcomes'],tr['metrics'])
            rows.append(dict(id=spec['id'],index=spec['index'],kind=spec['kind'],
                             offset=spec.get('offset'),first_action=spec.get('first_action'),tail=spec.get('tail'),
                             length=spec.get('length'),path=path.relative_to(ROOT).as_posix(),sha256=sha(path),reused=reuse,
                             full=full,post32ms=window_values(tr,32*30720),prefix=prefix_values(tr,spec['end']),
                             reasons=dict(Counter(r.get('intervention_reason','reused') for r in tr['actions'])),
                             sequence_changes=sum(a['action']!=b['action'] for a,b in zip(tr['actions'],source['actions']))))
            if (number+1)%40==0 or number+1==len(specs+plans):
                print(dict(cells=number+1,total=len(specs+plans),executed=executed,seconds=round(monotonic()-start,3)),flush=True)
        write(OUT/'outcomes.json',rational(rows))
        write(OUT/'decision.json',dict(execution_passed=True,factorial_cells=480,plan_cells=18,
                                      new_full_executions=executed,reused_cells=120,seconds=monotonic()-start,
                                      training=False,G8_original=False))
        assert executed==378
    except BaseException as exc:
        write(OUT/'failure.json',dict(error=repr(exc),completed_cells=len(rows),executed=executed))
        raise
    finally:
        seal(OUT,frozen)


if __name__=='__main__':
    {'preflight':preflight,'run':run}[sys.argv[1]]()
