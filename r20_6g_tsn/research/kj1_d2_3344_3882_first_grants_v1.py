"""D2 only. Restore four frozen roots; issue exactly two prescribed grants per continuation."""
import gzip
import os
import pickle
import sys
import time
from dataclasses import asdict
from pathlib import Path

from r20_6g_tsn.research import kj1_d2_3344_first_grant_v1 as D


J = D.J
OUT = D.OUT.parent / 'kj1_d2_3344_3882_first_grants_v1_20261113'
FIRST_TWO = ((3344, D.SITE), (3882, D.OTHER))
COMPARE_ARMS = ('reference', 'intervention')


def freeze():
    old = J.read(D.OUT / 'registration.json')
    execution = J.read(D.OUT / 'execution.json')
    assert execution['status'] == 'finished' and execution['training_updates'] == 0
    assert old['cells'] == [list(v) for v in D.CELLS] and old['target'] == 3344
    deps = old['dependencies'].copy()
    for name, sha in deps.items():
        assert D.sha_path(J.ROOT / name) == sha, name
    reg_path = D.OUT / 'registration.json'
    assert D.sha_path(reg_path) == execution['registration_sha256']
    files = [Path(__file__), OUT / 'PROTOCOL.md', reg_path, D.OUT / 'execution.json']
    roots = {}
    for phase, method in D.CELLS:
        name = f'D2_{phase}_{method}'
        pairpath = D.OUT / f'{name}_pair.json'
        pair = J.read(pairpath)
        assert pair['verified'] and all(pair['old_reproduction'].values())
        assert pair['phase'] == phase and pair['method'] == method and pair['root_tick'] == D.TICK
        assert pair['source_sha'] == old['source_sha']
        archive = D.OUT / pair['root_file']
        blob = gzip.decompress(archive.read_bytes())
        assert D.sha_path(archive) == pair['root_file_sha256'] and J.sha(blob) == pair['root_sha256']
        roots[name] = dict(root_sha256=pair['root_sha256'], compressed_sha256=pair['root_file_sha256'],
                           old_stop_tick=pair['common_cutoff'], old_gateway_clock=pair['common_gateway_cutoff'])
        files.extend((archive, pairpath))
        for arm in COMPARE_ARMS:
            old_file = D.OUT / f'{name}_{arm}.json.gz'
            observed = J.read(old_file)
            assert (observed['source_sha'], observed['root_sha256']) == (old['source_sha'], J.sha(blob))
            assert observed['tick'] == pair['common_cutoff'] and observed['gateway_clock'] == pair['common_gateway_cutoff']
            assert observed['diagnostic']['ue'] == (3344 if arm == 'reference' else 3882)
            files.append(old_file)
    deps.update({D.relative(p): D.sha_path(p) for p in files})
    J.save(OUT / 'registration.json', dict(cells=D.CELLS, roots=roots, first_two=FIRST_TWO,
           source_sha=old['source_sha'], dependencies=deps, per_cell_new_continuations=1,
           stored_control_arms_per_cell=2, replay_control_arms=0, per_cell_seconds=D.LIMIT,
           python=sys.version, training_updates=0))


def root_evidence(ep, pair, stored):
    p = ep.public
    assert ep.prepared and ep.used == 0 and ep.index == J.POINTS.index(D.TICK)
    assert ep.r.tick == p.tick == D.TICK and len(p.grants) == pair['root_grants']
    assert D.grant_signature(ep) == pair['root_grants_sha256']
    assert J.sha(J.canon(ep.r._public)) == pair['root_public_sha256']
    assert J.sha(J.canon(ep.r.trace)) == pair['root_trace_sha256']
    assert dict(ep.r.costs) == pair['original_costs']
    seen = D.sr_history(ep.r)
    summary = {}
    for ue, _ in FIRST_TWO:
        req = [x for x in seen if x['ue'] == ue and x['decode_tick'] < D.TICK]
        assert len(req) == 4 and len({x['epoch'] for x in req}) == 4
        assert ue in p.live and not any(g.ue == ue for g in p.grants.values())
        s = p.demand[ue]
        assert (s.first_sr, s.confirmed, s.report_at, s.touched, bool(s.inflight)) == (
            req[0]['decode_tick'], 0, -1, False, False)
        summary[str(ue)] = dict(public_requests=req, public_state=p.evidence(ue), earlier_grants=0)
    assert summary['3344']['public_requests'] == pair['four_requests']
    def geometry(g):
        return (g.grant_id, g.ue, g.control[0], *J.K.site(g), g.pid, g.ndi)
    before = [geometry(g) for g in p.grants.values()]
    for arm in stored:
        old = arm['grants']
        prefix = [(x['gid'], x['ue'], x['control'], x['epoch'], x['slot'], x['symbol'], x['rb'],
                   x['width'], x['pid'], x['ndi']) for x in old if x['control'] < D.TICK]
        assert before == prefix
        assert seen == [x for x in arm['public_sr'] if x['decode_tick'] <= D.TICK]
    return summary


class CutoffRecorder:
    """Read costs only after existing FIFO clock updates; never move the model clock."""
    def __init__(self, runtime, old_gateway, old_stop):
        self.runtime = runtime
        self.clocks = {'common_gateway': old_gateway, 'original_stop': old_stop}
        self.records = {}
        self.original = runtime._cqf.advance_to

    def sample(self, name, tick, phase):
        r = self.runtime
        self.records[name] = dict(tick=tick, gateway_clock=r._cqf._last_time,
                                  phase=phase, costs=dict(r.costs), public_rows=len(r._public),
                                  tx_rows=len(r.trace), service_rows=len(r._cqf.service_log))

    def advance_to(self, tick):
        self.original(tick)
        for name, target in self.clocks.items():
            if tick == target:
                # Same-tick callbacks replace the earlier observation. The stored values
                # describe completed dispatcher events, without a synthetic decision.
                self.sample(name, tick, 'after_existing_clock_update')

    def close(self):
        del self.runtime._cqf.advance_to
        for name, tick in self.clocks.items():
            if self.runtime._fault is not None and self.runtime.tick == tick:
                self.sample(name, tick, 'stopped_during_dispatch')
            if self.runtime.tick >= tick:
                assert name in self.records, (name, tick, self.runtime.tick)


def read_audit(runtime, ue, after, records):
    records.extend(dict(x) for x in runtime._sr_audit.get(ue, ()) if x['tick'] > after)


def run_cell(phase, method, reg):
    start = time.monotonic()
    end = start + D.LIMIT
    key = f'D2_{phase}_{method}'
    pair = J.read(D.OUT / f'{key}_pair.json')
    root_info = reg['roots'][key]
    archive = D.OUT / pair['root_file']
    assert D.sha_path(archive) == root_info['compressed_sha256']
    blob = gzip.decompress(archive.read_bytes())
    assert J.sha(blob) == root_info['root_sha256']
    ep = pickle.loads(blob)
    del blob
    rows = J.read(J.OUT / 'D2_source.json.gz')
    assert J.sha(J.canon(rows)) == reg['source_sha']
    stored = [J.read(D.OUT / f'{key}_{arm}.json.gz') for arm in COMPARE_ARMS]
    prior = root_evidence(ep, pair, stored)
    assert ep.r._cqf.phase == phase
    del stored
    audits = {ue: [] for ue, _ in FIRST_TWO}
    for ue, rec in audits.items():
        read_audit(ep.r, ue, -1, rec)
    last_audit = ep.r.tick
    forced = []
    for i, (ue, site) in enumerate(FIRST_TWO, 1):
        row, = (row for row in ep.public._menu if row[:5] == site)
        grant = ep.public.grant(ue, row)
        assert ep.public.legal(grant) and ep.public.legal_reference(grant) and ep.used == i - 1
        before = dict(ep.r.costs)
        ep.issue(grant)
        charged = {k: ep.r.costs[k] - before.get(k, 0) for k in ('DCI', 'CCE', 'DG_reserved_PRB_symbols')}
        assert charged == dict(DCI=1, CCE=2, DG_reserved_PRB_symbols=24)
        forced.append(dict(rank=i, grant=asdict(grant), charged=charged))
    print(f'{key} root restored, slots 12/24 issued', flush=True)
    status, diagnostic, reason = 'complete', None, None
    recorder = CutoffRecorder(ep.r, pair['common_gateway_cutoff'], pair['common_cutoff'])
    ep.r._cqf.advance_to = recorder.advance_to
    try:
        while ep.index < len(J.POINTS):
            D.close_batch(ep, method, end)
            ep.prepare()
            for ue, rec in audits.items():
                read_audit(ep.r, ue, last_audit, rec)
            last_audit = ep.r.tick
        assert ep.r.tick == J.K.HORIZON
    except (J.SrScopeExit, TimeoutError) as error:
        status = 'SR_SCOPE_EXIT' if isinstance(error, J.SrScopeExit) else 'TIME_LIMIT'
        reason = str(error)
        diagnostic = getattr(error, 'snapshot', None)
        for ue, rec in audits.items():
            read_audit(ep.r, ue, last_audit, rec)
    finally:
        recorder.close()
    elapsed = time.monotonic() - start
    res = D.collect(ep, rows, status, diagnostic, reason, audits[3344], 'two_first_grants',
                    root_info['root_sha256'], elapsed)
    res.update(phase=phase, method=method, focal_root_evidence=prior, forced_grants=forced,
               audit_3882=audits[3882], cutoff_snapshots=recorder.records,
               elapsed_continuation_seconds=elapsed, simulated_common_prefix_seconds=0,
               registration_sha256=D.sha_path(OUT / 'registration.json'))
    for moment in recorder.records.values():
        t = moment['tick']
        reserved = [g for g in res['grants'] if g['control'] <= t]
        aired = [g for g in reserved if g['tx'] == 'transmit' and g['tx_tick'] <= t]
        c = moment['costs']
        assert len(reserved) == c['DCI'] and 2*len(reserved) == c['CCE']
        assert sum(2*g['width'] for g in reserved) == c['DG_reserved_PRB_symbols']
        assert sum(2*g['width'] for g in aired) == c['DG_actual_PRB_symbols']
    output = OUT / f'{key}_double.json.gz'
    J.save(output, res)
    print(f'{key} {status} tick={res["tick"]} fault={diagnostic and diagnostic["ue"]}', flush=True)
    return dict(status=status, tick=res['tick'], gateway_clock=res['gateway_clock'],
                fault_ue=diagnostic['ue'] if diagnostic else None, elapsed_seconds=elapsed,
                file=output.name, sha256=D.sha_path(output), loaded_roots=1, new_branches=1,
                new_reference_runs=0)


def run():
    reg_path = OUT / 'registration.json'
    reg = J.read(reg_path)
    for name, digest in reg['dependencies'].items():
        assert D.sha_path(J.ROOT / name) == digest, name
    assert reg['cells'] == [list(x) for x in D.CELLS]
    statuspath = OUT / 'execution.json'
    state = dict(status='running', registration_sha256=D.sha_path(reg_path), pid=os.getpid(),
                 started=time.time(), cells={}, training_updates=0)
    J.save(statuspath, state)
    try:
        for phase, method in D.CELLS:
            state['cells'][f'D2_{phase}_{method}'] = run_cell(phase, method, reg)
            J.save(statuspath, state, replace=True)
        state['status'] = 'finished'
    except Exception as error:
        state.update(status='technical_error', error=repr(error))
        raise
    finally:
        state['elapsed_seconds'] = time.time() - state['started']
        J.save(statuspath, state, replace=True)


if __name__ == '__main__':
    if sys.argv[1:] == ['freeze']:
        freeze()
    elif sys.argv[1:] == ['run']:
        run()
    else:
        raise SystemExit('choose freeze or run explicitly')
