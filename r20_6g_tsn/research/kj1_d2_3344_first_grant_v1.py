"""Four D2 single-grant interventions from independently replayed, identical roots."""
import gzip
import json
import os
import pickle
import sys
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from r20_6g_tsn.research import kj1_variable_event_bsr_v1 as J


OUT = J.OUT.parent / 'kj1_d2_3344_first_grant_v1_20261113'
METHODS = ('UPPER', 'BSR')
CELLS = tuple((phase, method) for phase in J.PHASES for method in METHODS)
EPOCH, FOCAL = 737, 3344
TICK = EPOCH * J.R.MS
SITE = (EPOCH, 1, 2, 12, 12)
OTHER = (EPOCH, 1, 2, 24, 12)
LIMIT = 180


def relative(path):
    return path.resolve().relative_to(J.ROOT).as_posix()


def sha_path(path):
    return J.sha(path.read_bytes())


def freeze():
    old_reg = J.read(J.OUT / 'registration.json')
    old_recovery = J.read(J.OUT / 'execution_recovery.json')
    assert old_recovery['status'] == 'finished' and old_reg['limit_seconds'] == LIMIT
    deps = {}
    for name, old_sha in old_reg['dependencies'].items():
        actual = sha_path(J.ROOT / name)
        if name == relative(Path(J.__file__)):
            assert actual == old_recovery['runner_fixed_sha'] and old_sha == old_recovery['runner_original_sha']
        else:
            assert actual == old_sha, name
        deps[name] = actual
    files = [Path(__file__), OUT / 'PROTOCOL.md', J.OUT / 'registration.json',
             J.OUT / 'execution_recovery.json', J.OUT / 'D2_source.json.gz']
    files += [J.OUT / f'D2_{phase}_{method}.json.gz' for phase, method in CELLS]
    deps.update({relative(f): sha_path(f) for f in files})
    source_digest = old_reg['sources']['D2']
    assert J.sha(J.canon(J.read(J.OUT / 'D2_source.json.gz'))) == source_digest
    for phase, method in CELLS:
        old = J.read(J.OUT / f'D2_{phase}_{method}.json.gz')
        assert old['source_sha'] == source_digest and old['status'] == 'SR_SCOPE_EXIT'
        assert old['tick'] == old['diagnostic']['tick'] and old['diagnostic']['ue'] == FOCAL
    J.save(OUT / 'registration.json', dict(cells=CELLS, source_sha=source_digest,
           control_tick=TICK, target=FOCAL, fixed_site=SITE, observed_site=OTHER,
           per_cell=dict(root_count=1, reference=1, intervention=1),
           per_arm_seconds_including_common_prefix=LIMIT, dependencies=deps,
           original_registration_sha=sha_path(J.OUT / 'registration.json'),
           python=sys.version, pid=os.getpid(), training_updates=0))


def check_budget(end):
    if time.monotonic() >= end:
        raise TimeoutError('registered 180-second trajectory budget')


def close_batch(ep, method, end):
    while ep.used < 8:
        check_budget(end)
        grant = ep.public.choose(method)
        if grant is None:
            break
        ep.issue(grant)
    ep.index += 1
    ep.prepared = False


def sr_history(runtime):
    records = []
    for ready, row in runtime._public:
        if row['kind'] != 'SR':
            continue
        ue, epoch = row['ue'], row['epoch_observed']
        slot, symbol, _ = runtime._sr_cells[(ue // 2) // 12]
        start, stop = J.R.span(epoch, slot, symbol, 1)
        assert ready == stop + J.R.DECODE
        records.append(dict(ue=ue, epoch=epoch, tx_tick=start, decode_tick=ready))
    return records


def grant_signature(ep):
    return J.sha(J.canon([asdict(g) for g in ep.public.grants.values()]))


def make_root(rows, phase, method, end):
    ep = J.Episode(rows, phase)
    while True:
        check_budget(end)
        ep.prepare()
        if ep.public.tick == TICK:
            break
        assert ep.public.tick < TICK
        close_batch(ep, method, end)
    p = ep.public
    assert ep.index == J.POINTS.index(TICK) and ep.used == 0 and ep.r.tick == TICK
    prefix_grants = list(p.grants.values())
    assert all(g.control[0] < TICK for g in prefix_grants)
    assert all(g.ue != FOCAL for g in prefix_grants)
    reqs = [x for x in sr_history(ep.r) if x['ue'] == FOCAL and x['decode_tick'] < TICK]
    assert len(reqs) == 4 and len({x['tx_tick'] for x in reqs}) == 4
    assert FOCAL in p.live and p.demand[FOCAL].first_sr == reqs[0]['decode_tick']
    assert not p.demand[FOCAL].inflight and p.demand[FOCAL].confirmed == 0
    assert p.demand[FOCAL].report_at < 0 and not p.demand[FOCAL].touched
    natural = p.choose(method)
    assert natural is not None
    assert natural.ue != FOCAL
    for location in (SITE, OTHER):
        row, = (x for x in p._menu if x[:5] == location)
        assert p.legal(p.grant(FOCAL, row))
    blob = pickle.dumps(ep, protocol=5)
    evidence = dict(root_count=1, root_tick=TICK, root_sha256=J.sha(blob),
                    snapshot_bytes=len(blob), root_grants=len(prefix_grants),
                    root_grants_sha256=grant_signature(ep), root_trace_sha256=J.sha(J.canon(ep.r.trace)),
                    root_public_sha256=J.sha(J.canon(ep.r._public)), root_public_tick=p.tick,
                    prefix_grants_to_3344=0, four_requests=reqs, root_grant_budget_used=ep.used,
                    original_first_choice=asdict(natural), focal_public_state=p.evidence(FOCAL),
                    original_costs=dict(ep.r.costs))
    return blob, evidence


def append_focal_audit(ep, audit, previous_tick):
    for row in ep.r._sr_audit.get(FOCAL, ()):
        if row['tick'] > previous_tick:
            audit.append(dict(row))
    return ep.r.tick


def collect(ep, rows, status, diagnostic, reason, audit, arm, root, seconds):
    r, gw = ep.r, ep.r._cqf
    end = min(r.tick, gw._last_time)
    actual = {k: (at, what, size) for at, k, what, size in r.trace}
    receipts = {row['grant_id']: (tick, row) for tick, row in r._public if row['kind'] == 'PUSCH'}
    radio = {gw._by_key[(row['ue'], lc, sn)]: (tick, gid)
             for gid, (tick, row) in receipts.items() for lc, sn in row.get('complete_protocols', ())}
    assert len(actual) == len(r.trace)
    fin, dropped = gw.deliveries, gw.dropped
    service = {gw._by_key[key]: (start, finish) for key, start, finish in gw.service_log}
    assert all(start <= gw._last_time and fin[t] == finish for t, (start, finish) in service.items())
    labels = []
    for token, ue, cls, birth, deadline, size in rows:
        tick, gid = radio.get(token, (None, None))
        confirmed = fin.get(token)
        start = service.get(token, (None, None))[0]
        finish = confirmed if confirmed is not None and confirmed <= end else None
        assert finish is None or tick is not None and tick < finish <= r.tick
        arrived = gw._by_token.get(token) in gw._arrived
        labels.append(dict(token=token, ue=ue, class_id=cls, birth=birth, deadline=deadline, size=size,
                           radio_tick=tick, radio_gid=gid, finish_tick=finish,
                           gateway_arrival_tick=tick + J.R.FORWARD if arrived else None,
                           service_start_tick=start, scheduled_finish_tick=confirmed,
                           drop_tick=dropped.get(token, (None, None))[0]))
    grants = []
    counts = Counter()
    for g in ep.public.grants.values():
        tx_at, state, tbs = actual.get(g.grant_id, (None, 'pending', None))
        ready, pdu = receipts.get(g.grant_id, (None, {}))
        assert tx_at is None or tx_at == g.interval[0] <= r.tick
        assert ready is None or tx_at is not None and ready == g.interval[1] + J.R.DECODE and ready <= r.tick
        assert ready is None or ((state == 'transmit') == (pdu['crc'] == 'OK'))
        counts[state] += 1
        segment_refs = []
        if state == 'transmit':
            emitted = r._assembled[g.grant_id].pdu
            assert emitted is not None and len(emitted.raw) == tbs
            for token, lcid, sn, offset, size in emitted.private_refs:
                app_size = max(0, size - max(0, 3 - offset))
                segment_refs.append(dict(token=token, lcid=lcid, pdcp_sn=sn, offset=offset,
                                         data_octets=size, app_bytes=app_size))
        sent_app_bytes = sum(x['app_bytes'] for x in segment_refs) if state != 'pending' else None
        if ready is not None:
            assert sent_app_bytes == pdu.get('event_application_bytes')
        grants.append(dict(gid=g.grant_id, ue=g.ue, control=g.control[0], control_end=g.control[1],
                           start=g.interval[0], end=g.interval[1], epoch=g.epoch, slot=g.slot,
                           symbol=g.symbol, rb=g.rb, width=g.width, pid=g.pid, ndi=g.ndi,
                           tx=state, tx_tick=tx_at, tx_tbs=tbs, decode_tick=ready,
                           tx_app_bytes=sent_app_bytes, tx_segment_refs=segment_refs,
                           crc=pdu.get('crc'), app_bytes=pdu.get('event_application_bytes'),
                           bsr=pdu.get('bsr'), rlc=pdu.get('rlc'),
                           complete_protocols=pdu.get('complete_protocols')))
    assert counts['transmit'] * 24 == r.costs['DG_actual_PRB_symbols']
    assert len(grants) == r.costs['DCI'] and 24 * len(grants) == r.costs['DG_reserved_PRB_symbols']
    assert 2 * len(grants) == r.costs['CCE'] and len(rows) == sum(J.COUNTS.values())
    if status == 'complete':
        original = J.settle(ep, rows)
        assert all(a['finish_tick'] == b[8] and a['radio_tick'] == b[6]
                   for a, b in zip(labels, original['labels']))
        classes = original['classes']
    else:
        classes = None
    return dict(arm=arm, root_sha256=root, root_tick=TICK, status=status,
                tick=r.tick, gateway_clock=gw._last_time, observation_end=end,
                costs=dict(r.costs), diagnostic=diagnostic, reason=reason,
                source_sha=J.sha(J.canon(rows)), audit_3344=audit,
                public_sr=sr_history(r), labels=labels, grants=grants,
                grant_counts=counts, classes=classes, elapsed_including_prefix_seconds=seconds)


def continuation(blob, root, rows, method, arm, prefix_seconds):
    started = time.monotonic()
    end = started + max(0, LIMIT - prefix_seconds)
    assert J.sha(blob) == root['root_sha256']
    ep = pickle.loads(blob)
    assert grant_signature(ep) == root['root_grants_sha256']
    assert J.sha(J.canon(ep.r.trace)) == root['root_trace_sha256']
    assert J.sha(J.canon(ep.r._public)) == root['root_public_sha256']
    assert ep.used == 0 and ep.public.tick == TICK and ep.r.tick == TICK
    audit = []
    last_audit = append_focal_audit(ep, audit, -1)
    if arm == 'intervention':
        position, = (x for x in ep.public._menu if x[:5] == SITE)
        first = ep.public.grant(FOCAL, position)
        assert ep.public.legal(first)
    else:
        first = ep.public.choose(method)
        assert J.canon(asdict(first)) == J.canon(root['original_first_choice'])
    ep.issue(first)
    assert ep.used == 1
    status, diagnostic, reason = 'complete', None, None
    try:
        while ep.index < len(J.POINTS):
            close_batch(ep, method, end)
            ep.prepare()
            last_audit = append_focal_audit(ep, audit, last_audit)
        assert ep.r.tick == J.K.HORIZON
    except (J.SrScopeExit, TimeoutError) as error:
        status = 'SR_SCOPE_EXIT' if isinstance(error, J.SrScopeExit) else 'TIME_LIMIT'
        diagnostic, reason = getattr(error, 'snapshot', None), str(error)
        append_focal_audit(ep, audit, last_audit)
    elapsed = prefix_seconds + time.monotonic() - started
    return collect(ep, rows, status, diagnostic, reason, audit, arm, root['root_sha256'], elapsed)


def run_cell(phase, method, source_sha):
    key = f'D2_{phase}_{method}'
    rows = J.read(J.OUT / 'D2_source.json.gz')
    assert J.sha(J.canon(rows)) == source_sha
    old = J.read(J.OUT / f'{key}.json.gz')
    started = time.monotonic()
    blob, info = make_root(rows, phase, method, started + LIMIT)
    prefix_seconds = time.monotonic() - started
    print(f'{key} root ready ({prefix_seconds:.2f}s) hash={info["root_sha256"]}', flush=True)
    archive = OUT / f'{key}_root.pkl.gz'
    with archive.open('xb') as handle:
        handle.write(gzip.compress(blob, compresslevel=3, mtime=0))
    results = {}
    for arm in ('reference', 'intervention'):
        res = continuation(blob, info, rows, method, arm, prefix_seconds)
        results[arm] = res
        J.save(OUT / f'{key}_{arm}.json.gz', res)
        print(f'{key} {arm} {res["status"]} tick={res["tick"]}', flush=True)
    ref, alt = results['reference'], results['intervention']
    checks = {name: J.canon(ref[current]) == J.canon(old[name]) for name, current in
              (('status', 'status'), ('source_sha', 'source_sha'), ('tick', 'tick'),
               ('reason', 'reason'), ('diagnostic', 'diagnostic'), ('prefix_costs', 'costs'))}
    sites = {}
    for arm, res in results.items():
        sites[arm] = [g for g in res['grants'] if (g['epoch'], g['slot'], g['symbol'],
                      g['rb'], g['width']) in (SITE, OTHER)]
        assert len(sites[arm]) == len({r['rb'] for r in sites[arm]})
    assert any(r['ue'] == FOCAL and r['rb'] == 12 and r['control'] == TICK
               for r in sites['intervention'])
    cutoff = min(ref['tick'], alt['tick'])
    summary = dict(info, phase=phase, method=method, source_sha=source_sha,
                   root_file=archive.name, root_file_sha256=sha_path(archive),
                   common_cutoff=cutoff, common_gateway_cutoff=min(cutoff, ref['gateway_clock'], alt['gateway_clock']),
                   reference_status=ref['status'], intervention_status=alt['status'],
                   old_reproduction=checks, verified=all(checks.values()), physical_sites=sites)
    J.save(OUT / f'{key}_pair.json', summary)
    return dict(verified=summary['verified'], reference=ref['status'], intervention=alt['status'],
                root_count=1, arms=2, common_cutoff=cutoff)


def run():
    reg = J.read(OUT / 'registration.json')
    for name, digest in reg['dependencies'].items():
        assert sha_path(J.ROOT / name) == digest, name
    assert reg['cells'] == [list(x) for x in CELLS]
    run_file = OUT / 'execution.json'
    state = dict(status='running', registration_sha256=sha_path(OUT / 'registration.json'),
                 pid=os.getpid(), started=time.time(), cells={}, training_updates=0)
    J.save(run_file, state)
    try:
        for phase, method in CELLS:
            state['cells'][f'D2_{phase}_{method}'] = run_cell(phase, method, reg['source_sha'])
            J.save(run_file, state, replace=True)
        state.update(status='finished', elapsed_seconds=time.time() - state['started'])
    except Exception as error:
        state.update(status='technical_error', exception=repr(error), elapsed_seconds=time.time() - state['started'])
        raise
    finally:
        J.save(run_file, state, replace=True)


if __name__ == '__main__':
    if sys.argv[1:] == ['freeze']:
        freeze()
    elif sys.argv[1:] == ['run']:
        run()
    else:
        raise SystemExit('choose freeze or run explicitly')
