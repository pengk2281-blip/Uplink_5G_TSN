"""Paired resource and fixed-arrival egress evaluation of agv_report_grants_v1."""
from collections import Counter
from hashlib import sha256
import argparse
import gzip
import itertools
import json
import math
from pathlib import Path
import random
import statistics
import time

from r20_6g_tsn.research import agv_report_grants_v1 as agv


OUT = Path(__file__).resolve().parents[1] / 'artifacts' / 'agv_report_grants_v1_20261115'
NAMES = ('buffer', 'two_batch')
LAGS = (0, 500)
SEEDS = tuple(range(16))


def packed(x):
    return json.dumps(x, ensure_ascii=True, separators=(',', ':'), allow_nan=False).encode()


def fixture():
    for x in range(0, 10*agv.MS, 3229):
        for size in (100, 200):
            m = agv.Message(0, 0, 0, size)
            for gate in (False, True):
                assert agv.finish_time(x, m, gate) == agv.air.wire_finish(x, size == 100, gate)
    m = agv.Message(0, 0, 0, 1450)
    tx = agv.ReportBearer(0, 0, skip_empty=True)
    tx.enqueue_report(m)
    parts = []
    while tx.queues[1]:
        raw = tx.build(len(parts)*agv.air.CYCLE, agv.WIDTH)
        parsed = agv.mac.parse_mac(raw)
        parts.extend(x.payload for x in parsed if x.kind == 'sdu')
    assert len(parts) >= 4 and sum(len(agv.mac.parse_um(x).data) for x in parts) == 1481
    decoder = agv.mac.RlcUmRx(5*agv.MS)
    assert all(decoder.receive(x, i) is None for i,x in enumerate(parts[:-1]))
    assert decoder.receive(parts[-1], len(parts))[3:] == agv.datagram(m)
    decoder = agv.mac.RlcUmRx(5*agv.MS)
    assert all(decoder.receive(x, 0) is None for x in parts[:1] + parts[2:])
    obs = agv.Observer(0)
    obs.publish(10, ('bsr', 1, 0, 500))
    obs.observe(10)
    assert not obs.ready()
    obs.observe(11)
    assert obs.ready()[1].volume == 500
    # Delayed retry CE reflects the old TB's assembly time.
    obs.volume(1, 53, 20)
    obs.volume(1, 500, 0)
    assert obs.ready()[1].volume == 53
    assert agv.PROFILE.state_width == 9 and agv.TBS[agv.WIDTH] == 405
    return {'gate_reference_checked': True, 'long_report_full_width_segments': len(parts),
            'missing_middle_no_delivery': True, 'strict_observer_and_stale_ce_checked': True}


def verify_trace(run, lag):
    previous = {}
    total = 0
    slot_use = Counter()
    for batch,lane,u,rb,w,retry,attempt,ok,original,bsr,segments,complete in run.trace:
        start,end = agv.air.Grant(u, 2*batch+lane, rb, w, 0).interval
        assert agv.cg_lane(u,batch) != lane and rb == 3*agv.STATE_WIDTH + slot_use[batch,lane]
        slot_use[batch,lane] += w
        assert slot_use[batch,lane] <= agv.WIDTH
        if u in previous:
            pb,ready,pw,prior_ok,prior_original = previous[u]
            assert pb < batch and ready < batch*agv.air.CYCLE
        if retry:
            assert u in previous and not prior_ok and pw == w
            if attempt == 2:
                assert original == prior_original
        if complete:
            assert ok and segments
        if not ok:
            assert bsr is None
        previous[u] = batch, end+lag, w, ok, original
        total += 12*w
    assert total == run.cost['reserved']


def assess_port(source, times):
    counts = {k: Counter() for k in agv.KINDS}
    delta = {k: [] for k in agv.KINDS}
    for m, (r,g,o) in zip(source, times, strict=True):
        c = counts[m.kind]
        c['generated'] += 1
        if r is None:
            assert g is None and o is None
            continue
        assert g >= r + agv.air.SLOT and o >= r + agv.air.SLOT
        c['decoded'] += 1
        c['gated_timely'] += int(g <= m.due)
        c['open_timely'] += int(o <= m.due)
        c['gated_only'] += int(g <= m.due < o)
        c['open_only'] += int(o <= m.due < g)
        c['gated_slower'] += int(g > o)
        c['gated_faster'] += int(g < o)
        delta[m.kind].append(g-o)
    for k, values in delta.items():
        c = counts[k]
        c['sum_delta_ns'] = sum(values)
        c['max_delta_ns'] = max(values, default=0)
        c['min_delta_ns'] = min(values, default=0)
    return counts


def reuse(base, plan):
    c = Counter()
    for batch, (b,p) in enumerate(zip(base, plan, strict=True)):
        left, right = b[0], p[0]
        extra = [max(0, y-x) for x,y in zip(left,right)]
        freed = [max(0, x-y) for x,y in zip(left,right)]
        c['gross_freed'] += sum(freed)*12
        c['newly_locked'] += sum(extra)*12
        c['freed_slots'] += sum(f > 0 for f in freed)
        control = 4-len(p[1])
        c['heartbeat_sized_slots_with_cce'] += min(control, sum(f >= agv.width_for(agv.PROBE, agv.WIDTH) for f in freed))
        # Construct a joint legal same-batch witness on just the difference,
        # using only waiting UEs the plan has not served. Include the option
        # to issue an extra grant at each lane (one witness per lane).
        options = []
        for lane, f in enumerate(freed):
            fits = [(None,0)]
            for u,volume,retry in p[2]:
                if f and agv.cg_lane(u,batch) != lane and retry <= f:
                    w = retry or agv.width_for(volume, f)
                    fits.append((u,w))
            options.append(fits)
        best = (0,0)
        for pair in itertools.product(*options):
            ues = [u for u,w in pair if w]
            if len(ues) <= control and len(ues) == len(set(ues)):
                best = max(best, (sum(w for u,w in pair)*12, len(ues)))
        c['waiting_fit_resources'] += best[0]
        c['waiting_fit_grants'] += best[1]
    return c


def pair(seed, lag_us, messages, raw):
    mats = []
    cases = {}
    rows = [(m.ue,m.seq,m.born,m.size) for m in messages]
    identity = sha256(packed(rows)).hexdigest()
    raw.write(packed({'source': [seed,lag_us], 'sha256':identity, 'messages':rows}) + b'\n')
    for name in NAMES:
        lag = lag_us * agv.air.US
        run = agv.RadioRun(messages, seed, lag, name == 'two_batch').run()
        verify_trace(run, lag)
        gate = agv.egress(run.arrivals, True)
        opened = agv.egress(run.arrivals, False)
        times = [(run.arrivals.get(m), gate.get(m), opened.get(m)) for m in messages]
        raw.write(packed({'arm':[seed,lag_us,name], 'source_sha256':identity,
                          'times':times,'grants':run.trace,'batches':run.batches}) + b'\n')
        cases[name] = {'cost':run.cost, 'port':assess_port(messages, times),
                       'radio_sha256':sha256(packed([x[0] for x in times])).hexdigest()}
        mats.append((times,run.batches))
    protected = {k: Counter() for k in agv.KINDS}
    for m, old, new in zip(messages,mats[0][0],mats[1][0], strict=True):
        for col, port in ((1,'gated'),(2,'open')):
            a = old[col] is not None and old[col] <= m.due
            b = new[col] is not None and new[col] <= m.due
            protected[m.kind][port+'_lost'] += int(a and not b)
            protected[m.kind][port+'_gained'] += int(b and not a)
    delta = reuse(mats[0][1], mats[1][1])
    save = cases['buffer']['cost']['reserved']-cases['two_batch']['cost']['reserved']
    assert save == delta['gross_freed']-delta['newly_locked']
    return dict(seed=seed, lag_us=lag_us, source_sha256=identity, arms=cases, saved=save,
                reuse=delta, paired=protected)


def summarize(cases):
    out = {}
    for lag in LAGS:
        group = [r for r in cases if r['lag_us'] == lag]
        assert len(group) == len(SEEDS)
        totals = {}
        for name in NAMES:
            entries = [r['arms'][name] for r in group]
            cost = Counter()
            for e in entries:
                cost.update(e['cost'])
            cost['max_sr_streak'] = max(e['cost']['max_sr_streak'] for e in entries)
            port = {}
            for k in agv.KINDS:
                stats = [e['port'][k] for e in entries]
                counts = Counter()
                for s in stats:
                    counts.update(s)
                counts['max_delta_ns'] = max(s['max_delta_ns'] for s in stats)
                counts['min_delta_ns'] = min(s['min_delta_ns'] for s in stats)
                port[k] = counts
            totals[name] = dict(cost=cost,port=port)
        saved = [r['saved'] for r in group]
        rng = random.Random(4439)
        boots = sorted(statistics.mean(rng.choices(saved,k=len(saved))) for _ in range(4000))
        matched = {k:Counter() for k in agv.KINDS}
        reuse_total = Counter()
        for r in group:
            reuse_total.update(r['reuse'])
            for k in agv.KINDS:
                matched[k].update(r['paired'][k])
        out[str(lag)] = dict(arms=totals,saved=sum(saved),save_pct=100*sum(saved)/totals['buffer']['cost']['reserved'],
                            by_seed=saved,mean_ci95=[boots[99],boots[3900]],paired=matched,reuse=reuse_total,
                            individually_protected=sum(all(r['paired'][k]['gated_lost']==0 for k in agv.KINDS) for r in group))
    return out


def execute():
    checks = fixture()
    prefix = OUT / 'receipts.jsonl.gz'
    if prefix.exists() or (OUT/'results.json').exists():
        raise FileExistsError('registered output exists; use --verify')
    begin = time.monotonic()
    results = []
    with gzip.open(prefix, 'xb', compresslevel=3) as raw:
        for seed in SEEDS:
            messages = agv.source(seed)
            for lag in LAGS:
                if time.monotonic()-begin > 600:
                    raise TimeoutError('bounded experiment exceeded 600 s')
                results.append(pair(seed, lag, messages, raw))
    summary = summarize(results)
    files = [Path(agv.__file__),Path(__file__),OUT/'PROTOCOL.md',prefix,
             Path(agv.air.__file__),Path(agv.mac.__file__)]
    doc = dict(checks=checks, elapsed_seconds=round(time.monotonic()-begin,3),
               hashes={p.name:sha256(p.read_bytes()).hexdigest() for p in files},summary=summary,cases=results)
    with (OUT/'results.json').open('x',encoding='utf8') as f:
        json.dump(doc,f,ensure_ascii=False,indent=1,allow_nan=False)
    print(json.dumps({l:(s['saved'],s['save_pct'],s['individually_protected']) for l,s in summary.items()}))


def verify():
    with (OUT/'results.json').open(encoding='utf8') as f:
        doc=json.load(f)
    expected={(r['seed'],r['lag_us']):r for r in doc['cases']}
    assert len(expected)==len(SEEDS)*len(LAGS)
    assert sha256((OUT/'receipts.jsonl.gz').read_bytes()).hexdigest()==doc['hashes']['receipts.jsonl.gz']
    checked=0
    with gzip.open(OUT/'receipts.jsonl.gz','rt',encoding='utf8') as records:
        for line in records:
            block=json.loads(line)
            if 'source' in block:
                key=tuple(block['source'])
                rows=block['messages']
                assert sha256(packed(rows)).hexdigest()==expected[key]['source_sha256']
                messages=[agv.Message(*row) for row in rows]
                endpoints={}
                batches={}
                continue
            seed,lag,name=block['arm']
            assert key==(seed,lag) and block['source_sha256']==expected[key]['source_sha256']
            times=block['times']
            assert len(times)==len(rows)
            radio={m:r for m,(r,g,o) in zip(messages,times) if r is not None}
            for col,gated in ((1,True),(2,False)):
                wire=agv.egress(radio,gated)
                assert [wire.get(m) for m in messages]==[x[col] for x in times]
            endpoints[name]=times
            batches[name]=block['batches']
            totals=expected[key]['arms'][name]['cost']
            assert sum(g[4]*12 for g in block['grants'])==totals['reserved']
            assert totals['reserved']==totals.get('actual', 0)+totals.get('empty', 0)
            assert assess_port(messages,times)==expected[key]['arms'][name]['port']
            if name=='two_batch':
                assert reuse(batches['buffer'],batches[name])==expected[key]['reuse']
                for kind in agv.KINDS:
                    for col,port in ((1,'gated'),(2,'open')):
                        a={i for i,(m,t) in enumerate(zip(messages,endpoints['buffer'])) if m.kind==kind and t[col] is not None and t[col]<=m.due}
                        b={i for i,(m,t) in enumerate(zip(messages,times)) if m.kind==kind and t[col] is not None and t[col]<=m.due}
                        v=expected[key]['paired'][kind]
                        assert (len(a-b),len(b-a))==(v[port+'_lost'],v[port+'_gained'])
            checked+=1
    assert checked==2*len(expected)
    print(f'verified {checked} complete radio trajectories and both egress journals per trajectory')


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=('check','run','verify'))
    mode=parser.parse_args().mode
    if mode=='check':
        print(fixture())
    elif mode=='run':
        execute()
    else:
        verify()
