"""Append-only progress recovery of the same frozen E1; no scientific changes."""
import time
ENTER = time.perf_counter()
import copy
from pathlib import Path
import sys
import traceback
import types
from r20_6g_tsn.research.kj1_durable_meter_v1 import atomic, read, sha

ROOT = Path(__file__).resolve().parents[2]
ORIGINAL = ROOT/'r20_6g_tsn/artifacts/standard_nr_kj1_factorized_e1_v1_20261030'
PREV = ROOT/'r20_6g_tsn/artifacts/standard_nr_kj1_factorized_e1_recovery_v1_20261030'
OUT = ROOT/'r20_6g_tsn/artifacts/standard_nr_kj1_factorized_e1_recovery_v2_20261030'
MODULE = 'r20_6g_tsn.research.standard_nr_kj1_factorized_e1_recovery_v2'
OVERHEAD = 'integration_data_import_save_closeout'


def freeze():
    if (OUT/'protocol.json').exists():
        raise FileExistsError('one append recovery only')
    old = read(PREV/'protocol.json')
    review = read(PREV/'review.json')
    result = read(PREV/'results.json')
    original_result = read(ORIGINAL/'results.json')
    assert not result['complete'] and result['optimizer_updates'] == 0
    assert review['scientific_worker_not_entered']
    assert review['shared_delete_held_reader_still_fails']
    assert original_result['optimizer_updates'] == 870
    inputs = dict(old['inputs'])
    for f, h in inputs.items():
        assert sha(ROOT/f) == h, f
    for f in [Path(__file__), OUT/'PLAN.md',
              ROOT/'r20_6g_tsn/research/kj1_durable_meter_v5.py',
              ROOT/'r20_6g_tsn/research/kj1_progress_journal_v1.py',
              ROOT/'r20_6g_tsn/research/kj1_progress_journal_probe_v1.py',
              *[PREV/n for n in ('protocol.json', 'results.json', 'review.json',
                                 'settlement.json', 'task_cleanup.json',
                                 'io_probe/probe_evidence.json')]]:
        inputs[f.relative_to(ROOT).as_posix()] = sha(f)
    spent = review['cost']['E1_5100_package_spent_seconds']
    charged = dict(old['recovery']['charged_old_phase_seconds'])
    charged[OVERHEAD] += review['cost']['new_recorded_seconds']
    assert abs(sum(charged.values())-spent) < 1e-8
    cumulative_caps = dict(old['recovery']['cumulative_phase_caps_seconds'])
    remaining_caps = {k: v-charged.get(k, 0) for k, v in cumulative_caps.items()}
    assert min(remaining_caps.values()) > 0
    budget = copy.deepcopy(old['budget'])
    budget['phase_caps_seconds'] = remaining_caps
    budget['new_future_wall_cap_seconds'] = 5100-spent
    budget['authorization'] = 'user continues append-channel implementation, validation and same E1 recovery'
    p = dict(id='KJ1_FACTORIZED_E1_APPEND_PROGRESS_RECOVERY_20261030',
        authorization='user: according to goals analyze next step and continue execution after append-only recovery recommendation',
        inputs=inputs, design=old['design'], learning=old['learning'], seed=old['seed'],
        budget=budget, inherited=review['cost'], scientific_training_authorized=True,
        attempts=1, output_bytes=old['output_bytes'], old_TRAIN0_recollection=False,
        meter='v5 live append-only progress journal; final atomic results only after child wait',
        recovery=dict(original_total_cap_seconds=5100, already_spent_seconds=spent,
            already_incurred_optimizer_updates=870, charged_old_phase_seconds=charged,
            cumulative_phase_caps_seconds=cumulative_caps,
            effective_remaining_phase_caps_seconds=remaining_caps,
            total_cap_unchanged=True, sum_of_phase_caps_may_exceed_total=True,
            all_caps_apply_simultaneously=True, IO_probe_wall_cap_seconds=60,
            IO_probe_charged_to=OVERHEAD,
            restart='restore original complete TRAIN0 initial model/emptyAdam/postcollectionRNG; never load870-step forensic state',
            scientific_worker='same original worker code object; only OUT, verify and progress-publication atomic adapter rebound',
            progress='single writer; continuous sequence; complete newline records; incomplete tail retained; complete malformed records stop',
            live_reads='progress.jsonl and fees.jsonl only; atomic results read only after target exit',
            no_further_automatic_repair_or_retry=True))
    atomic(OUT/'protocol.json', p)
    atomic(OUT/'launch.json', dict(protocol_sha256=sha(OUT/'protocol.json'),
                                 registration_seconds=time.perf_counter()-ENTER))


def verify():
    p = read(OUT/'protocol.json')
    assert sha(OUT/'protocol.json') == read(OUT/'launch.json')['protocol_sha256']
    for f, h in p['inputs'].items():
        assert sha(ROOT/f) == h, f
    return p


def prepare():
    p = verify()
    reg = read(OUT/'launch.json')['registration_seconds']
    start = ENTER  # Include prepare imports and input verification in this attempt.
    if (OUT/'spec.json').exists():
        raise FileExistsError('one append recovery attempt')
    remaining = p['budget']['new_future_wall_cap_seconds']
    atomic(OUT/'spec.json', dict(module=MODULE, args=['worker', str(start+remaining-10-reg)],
        workload='ONE_APPEND_PROGRESS_RECOVERY_SAME_E1_NO_PARTIAL_RESUME',
        wall_cap_seconds=remaining-reg, cooperative_grace_seconds=2,
        journal_interval_seconds=1, aggregate_RSS_bytes=2*1024**3,
        inherited_lower=p['inherited']['cumulative_charge_lower_seconds']+reg,
        inherited_occupancy=p['inherited']['cumulative_conservative_occupancy_seconds']+reg,
        inherited_evidence=str(OUT/'protocol.json'), inherited_evidence_sha256=sha(OUT/'protocol.json'),
        source_sha256=sha(ROOT/'r20_6g_tsn/research/kj1_durable_meter_v5.py'),
        progress_journal_source_sha256=sha(ROOT/'r20_6g_tsn/research/kj1_progress_journal_v1.py'),
        billing_entry_perf=start, billing_entry_utc_ns=time.time_ns(), business_endpoint_accesses=None,
        inherited_optimizer_updates=870,
        optimizer_count_scope='current target updates; add inherited870 for all incurred steps'))
    atomic(OUT/'binding.json', dict(spec_sha256=sha(OUT/'spec.json')))


def worker(deadline):
    p = verify()
    spec = read(OUT/'spec.json')
    reg = read(OUT/'launch.json')['registration_seconds']
    started = time.perf_counter()
    probe_result = None
    entered_science = False
    def probe_guard():
        now = time.perf_counter()
        if now >= deadline or now-started >= 60:
            raise TimeoutError('IO_PROBE_WALL')
        if (OUT/'STOP_REQUEST.json').exists():
            raise RuntimeError('COOPERATIVE_STOP')
    try:
        from r20_6g_tsn.research.kj1_progress_journal_v1 import AppendProgress
        from r20_6g_tsn.research.kj1_progress_journal_probe_v1 import run_probe
        publisher = AppendProgress(OUT/'progress.jsonl')
        def publish_adapter(path, value):
            if Path(path) == OUT/'progress.json':
                publisher.publish(value)
            else:
                atomic(path, value)
        publish_adapter(OUT/'progress.json', dict(phase='NO_BUSINESS_IO_PROBE',
            optimizer_updates=0, inherited_optimizer_updates=870))
        probe_result = run_probe(OUT/'io_probe', probe_guard)
        atomic(OUT/'io_precheck.json', probe_result)
        if not probe_result['passed']:
            raise RuntimeError('IO_PRECHECK_FAILED')
        probe_guard()
        from r20_6g_tsn.research import standard_nr_kj1_factorized_e1_v1 as original
        bound = types.FunctionType(original.worker.__code__,
            dict(original.worker.__globals__, OUT=OUT, verify=verify, atomic=publish_adapter),
            argdefs=original.worker.__defaults__)
        assert bound.__code__ is original.worker.__code__
        atomic(OUT/'recovery_binding.json', dict(scientific_worker_code_unchanged=True,
            source_sha256=sha(ROOT/'r20_6g_tsn/research/standard_nr_kj1_factorized_e1_v1.py'),
            rebound_globals=['OUT', 'verify', 'atomic_progress_adapter'],
            atomic_progress_json_not_created=True, append_channel=str(OUT/'progress.jsonl'),
            original_failures_preserved=True, forensic_partial_not_loaded=True,
            old_optimizer_steps_incurred=870, io_precheck_sha256=sha(OUT/'io_precheck.json')))
        entered_science = True
        code = bound(deadline)
        result = read(OUT/'results.json')
    except BaseException as error:
        code = 1
        result = dict(status='INCOMPLETE_APPEND_RECOVERY_STOP', complete=False,
            phase='IO_PRECHECK_OR_UNHANDLED_WORKER', reason=str(error), traceback=traceback.format_exc(),
            optimizer_updates=None if entered_science else 0,
            completed_episode_updates=None if entered_science else 0,
            new_trajectories=None if entered_science else 0,
            data_roles_accessed=None if entered_science else [], phase_seconds={
                OVERHEAD: time.perf_counter()-spec['billing_entry_perf']+reg})
    result.update(engineering_recovery=True, inherited_optimizer_updates=870,
        all_incurred_optimizer_updates=(870+result['optimizer_updates']
            if result['optimizer_updates'] is not None else None),
        original_failure_evidence=str(ORIGINAL/'results.json'),
        previous_no_business_failure_evidence=str(PREV/'results.json'),
        IO_precheck_pass=bool(probe_result and probe_result['passed']),
        prior_partial_not_resumed=True, original_total_cap_seconds=5100)
    result['cumulative_phase_seconds'] = {k: result.get('phase_seconds', {}).get(k, 0)+v
        for k, v in p['recovery']['charged_old_phase_seconds'].items()}
    for k, v in result.get('phase_seconds', {}).items():
        result['cumulative_phase_seconds'].setdefault(k, v)
    atomic(OUT/'results.json', result)
    return code


if __name__ == '__main__':
    if sys.argv[1] == 'freeze': freeze()
    elif sys.argv[1] == 'prepare': prepare()
    elif sys.argv[1] == 'worker': sys.exit(worker(float(sys.argv[2])))
