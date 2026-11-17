"""Independent durable full COST_0 attempt; unchanged grouped scientific worker."""
import time
ENTER = time.perf_counter()
import json
import os
from pathlib import Path
import sys
from r20_6g_tsn.research.kj1_durable_meter_v1 import atomic, read, sha

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/'r20_6g_tsn/artifacts/standard_nr_kj1_durable_full_cost_v1_20261030'
PREV = ROOT/'r20_6g_tsn/artifacts/standard_nr_kj1_grouped_active_v1_20261029'
INFRA = ROOT/'r20_6g_tsn/artifacts/kj1_durable_meter_repair_v1_20261030'
MODULE = 'r20_6g_tsn.research.standard_nr_kj1_durable_full_cost_v1'


def verify():
    p = read(OUT/'full/protocol.json')
    assert sha(OUT/'full/protocol.json') == read(OUT/'full/launch.json')['protocol_sha256']
    for name, digest in p['inputs'].items(): assert sha(ROOT/name) == digest, name
    return p


def freeze():
    full = OUT/'full'; full.mkdir(parents=True, exist_ok=True)
    if (full/'protocol.json').exists(): raise FileExistsError('one registration only')
    parent = read(PREV/'full/protocol.json'); infrastructure = read(INFRA/'results.json')
    assert infrastructure['status'] == 'PASS_DURABLE_NO_BUSINESS_JOURNAL_AND_COOPERATIVE_SETTLEMENT'
    inputs = dict(parent['inputs'])
    inputs.update(read(INFRA/'protocol.json')['inputs'])
    extra = [Path(__file__), Path(__file__).with_name('kj1_durable_meter_v2.py'), OUT/'PLAN.md',
             PREV/'review.json', PREV/'full/protocol.json', PREV/'full/progress.json',
             PREV/'full/actions.jsonl', INFRA/'results.json', INFRA/'cooperative/settlement.json']
    extra += list((PREV/'full/public_roots').glob('*'))
    for f in extra:
        if f.is_file(): inputs[f.relative_to(ROOT).as_posix()] = sha(f)
    for name, digest in inputs.items(): assert sha(ROOT/name) == digest, name
    p = dict(id='KJ1_DURABLE_FULL_COST_V1_20261030',
        authorization='User 2026-10-30: independently freeze, bind and execute unique full cost trace from zero using persistent task; 3600s target; no training/tuning/resume',
        budget=dict(wall_seconds=3590, outer_total_wall_seconds=3600, technical_seconds=120,
                    aggregate_RSS_bytes=2*1024**3, checkpoint_bytes=512*1024**2, full_cost_attempts=1),
        budget_accounting='outer single monotonic wall from launch preparation; worker absolute cutoff outer_start+3590, outer stop at3598/fallback3600; 10s management margin, not extra budget; inner timings are components only',
        data=parent['data'], trace=parent['trace'], checkpoint=parent['checkpoint'], inputs=inputs,
        inherited_lower=infrastructure['cumulative_charge_lower_seconds'],
        inherited_upper=infrastructure['cumulative_conservative_occupancy_seconds'],
        old_missing_tail_unknown=True, full_environment_resume=False, training=False, NOMA=False, P2=False, VQ=False)
    atomic(full/'protocol.json',p); atomic(full/'launch.json',dict(protocol_sha256=sha(full/'protocol.json')))
    # Exercise the actual process-local worker binding without entering a trajectory.
    from r20_6g_tsn.research import standard_nr_kj1_grouped_cost_probe_v1 as G
    from r20_6g_tsn.research import standard_nr_kj1_indexed_full_cost_v1 as B
    from r20_6g_tsn.research import standard_nr_kj1_indexed_adapter_v1 as I
    from r20_6g_tsn.research import standard_nr_kj1_performance_probe_v1 as P
    from r20_6g_tsn.research.standard_nr_kj1_grouped_active_adapter_v1 import GroupedActiveAdapter
    G.OUT = OUT
    checks = {}
    def bound_worker(deadline):
        assert B.OUT == full and B.verify()['data'] == parent['data']
        assert I.IndexedFineAdapter is GroupedActiveAdapter
        assert deadline > time.perf_counter()
        probe = P.MemoryProbe()
        atomic(OUT/'STOP_REQUEST.json', dict(reason='binding-only stop path check; no trajectory'))
        try:
            try: probe.rss()
            except RuntimeError as error:
                assert str(error) == 'COOPERATIVE_MANUAL_STOP'
            else: raise AssertionError('worker did not read shared stop')
        finally:
            probe.close(); os.replace(OUT/'STOP_REQUEST.json', OUT/'binding_stop_request.json')
        checks.update(actual_worker_binding=True, shared_stop_path=True,
            full_output_directory=str(full), full_policy_identity=I.IndexedFineAdapter.__name__,
            source_tape_unchanged=True, from_zero=True, trajectory_calls=0)
    B.worker = bound_worker
    G.full_worker(time.perf_counter()+30)
    assert not (OUT/'STOP_REQUEST.json').exists() and not (full/'worker_result.json').exists()
    binding_cost = time.perf_counter()-ENTER
    assert binding_cost < 30
    checks['binding_phase_charged_seconds'] = binding_cost
    atomic(OUT/'binding_validation.json', checks)
    p['inherited_lower'] += binding_cost; p['inherited_upper'] += binding_cost
    p['inputs'][(OUT/'binding_validation.json').relative_to(ROOT).as_posix()] = sha(OUT/'binding_validation.json')
    atomic(full/'protocol.json', p)
    atomic(full/'launch.json', dict(protocol_sha256=sha(full/'protocol.json'), binding_phase_charged_seconds=binding_cost))
    print(json.dumps(dict(status='FROZEN_BINDING_PASS', protocol_sha256=sha(full/'protocol.json'),
        inputs=len(p['inputs']), binding_phase_seconds=binding_cost)), flush=True)


def prepare_launch():
    p = verify()
    if (OUT/'spec.json').exists(): raise FileExistsError('one launch only')
    meter = Path(__file__).with_name('kj1_durable_meter_v2.py')
    started = time.perf_counter()
    spec = dict(module=MODULE, args=['worker',str(started+3590)], workload='COST_0_FULL_FROM_ZERO',
        wall_cap_seconds=3600, cooperative_grace_seconds=2, journal_interval_seconds=1,
        aggregate_RSS_bytes=2*1024**3, inherited_lower=p['inherited_lower'],
        inherited_occupancy=p['inherited_upper'], inherited_final_charge_unknown=True,
        inherited_evidence=str(OUT/'full/protocol.json'), inherited_evidence_sha256=sha(OUT/'full/protocol.json'),
        source_sha256=sha(meter), billing_entry_perf=started,billing_entry_utc_ns=time.time_ns(),
        business_endpoint_accesses=None, training_updates=0)
    atomic(OUT/'spec.json',spec); atomic(OUT/'binding.json',dict(spec_sha256=sha(OUT/'spec.json')))


def worker(deadline):
    verify()
    with (OUT/'full/full_started.json').open('x',encoding='utf-8') as stream:
        json.dump(dict(pid=os.getpid(), time=time.time(), worker_absolute_deadline=deadline),stream)
    from r20_6g_tsn.research import standard_nr_kj1_grouped_cost_probe_v1 as G
    G.OUT = OUT
    G.full_worker(deadline)
    result = read(OUT/'full/worker_result.json')
    atomic(OUT/'full/results.json',result)
    return 0 if result['complete'] else 1


if __name__ == '__main__':
    if sys.argv[1] == 'freeze': freeze()
    elif sys.argv[1] == 'prepare-launch': prepare_launch()
    elif sys.argv[1] == 'worker': sys.exit(worker(float(sys.argv[2])))
