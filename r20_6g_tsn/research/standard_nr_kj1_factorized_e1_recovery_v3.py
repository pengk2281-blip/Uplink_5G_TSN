"""Same E1, prospectively reallocated stage budgets; frozen science unchanged."""
import time
ENTER = time.perf_counter()
import copy
from pathlib import Path
import sys
import traceback
import types
from r20_6g_tsn.research.kj1_durable_meter_v1 import atomic, read, sha

ROOT = Path(__file__).resolve().parents[2]
PREV = ROOT/'r20_6g_tsn/artifacts/standard_nr_kj1_factorized_e1_recovery_v2_20261030'
OUT = ROOT/'r20_6g_tsn/artifacts/standard_nr_kj1_factorized_e1_recovery_v3_20261030'
MODULE = 'r20_6g_tsn.research.standard_nr_kj1_factorized_e1_recovery_v3'
OVERHEAD = 'integration_data_import_save_closeout'


def freeze():
    if (OUT/'protocol.json').exists():
        raise FileExistsError('one budget recovery attempt only')
    old = read(PREV/'protocol.json')
    review = read(PREV/'review.json')
    result = read(PREV/'results.json')
    assert not result['complete'] and result['reason'] == 'PHASE_WALL:UPDATE_0'
    assert result['optimizer_updates'] == 2913 and result['all_incurred_optimizer_updates'] == 3783
    assert result['data_roles_accessed'] == ['TRAIN/0'] and result['completed_episode_updates'] == 0
    assert review['IO_precheck_passed'] and review['all_model_optimizer_tensors_finite']
    assert read(PREV/'io_precheck.json')['passed']
    inputs = dict(old['inputs'])
    for f, h in inputs.items():
        assert sha(ROOT/f) == h, f
    for f in [Path(__file__), OUT/'PLAN.md', *[PREV/n for n in (
            'protocol.json', 'results.json', 'review.json', 'settlement.json',
            'task_cleanup.json', 'io_precheck.json', 'binding_validation.json',
            'recovery_binding.json', 'stopped_forensic_state.pt', 'progress.jsonl',
            'fees.jsonl', 'REPORT.md')]]:
        inputs[f.relative_to(ROOT).as_posix()] = sha(f)
    spent = review['cost']['E1_5100_package_spent_seconds']
    charged = dict(result['cumulative_phase_seconds'])
    # Assign all supervisor/import/closeout differences to overhead, not free time.
    charged[OVERHEAD] = spent-sum(v for k, v in charged.items() if k != OVERHEAD)
    assert abs(sum(charged.values())-spent) < 1e-8
    cumulative = dict(old['recovery']['cumulative_phase_caps_seconds'])
    cumulative.update(UPDATE_0=800, UPDATE_1=420)
    cumulative[OVERHEAD] = 180
    remaining_caps = {k: v-charged.get(k, 0) for k, v in cumulative.items()}
    assert min(remaining_caps.values()) > 0
    budget = copy.deepcopy(old['budget'])
    budget['phase_caps_seconds'] = remaining_caps
    budget['new_future_wall_cap_seconds'] = 5100-spent
    budget['authorization'] = 'current user continues proposed same-E1 stage-budget reallocation'
    p = dict(id='KJ1_FACTORIZED_E1_STAGE_REALLOCATION_RECOVERY_20261030',
        authorization='user: according to goals analyze next step and continue execution after stage-budget recommendation',
        inputs=inputs, design=old['design'], learning=old['learning'], seed=old['seed'],
        budget=budget, inherited=review['cost'], scientific_training_authorized=True,
        attempts=1, output_bytes=old['output_bytes'], old_TRAIN0_recollection=False,
        meter=old['meter'],
        recovery=dict(original_total_cap_seconds=5100, already_spent_seconds=spent,
            already_incurred_optimizer_updates=3783, charged_old_phase_seconds=charged,
            cumulative_phase_caps_seconds=cumulative,
            effective_remaining_phase_caps_seconds=remaining_caps,
            prior_phase_caps_seconds=old['recovery']['cumulative_phase_caps_seconds'],
            reallocation_basis=dict(full_update_observed_fraction=2913/3296,
                full_update_conditional_seconds=[343.4, 351.3],
                update0_future_seconds=remaining_caps['UPDATE_0'],
                update1_future_seconds=420, overhead_future_seconds=remaining_caps[OVERHEAD],
                forecast_not_guarantee=True, global_cap_dominates=True),
            total_cap_unchanged=True, sum_of_phase_caps_may_exceed_total=True,
            all_caps_apply_simultaneously=True, IO_probe_reused_not_rerun=True,
            IO_probe_evidence=str(PREV/'io_precheck.json'),
            IO_probe_evidence_sha256=sha(PREV/'io_precheck.json'),
            restart='original complete TRAIN0 initial model/emptyAdam/postcollectionRNG; no870or2913step partial loaded',
            scientific_worker='same original worker code object; only OUT, verify, atomic progress adapter rebound',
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
    start = ENTER
    if (OUT/'spec.json').exists():
        raise FileExistsError('one budget recovery attempt only')
    remaining = p['budget']['new_future_wall_cap_seconds']
    atomic(OUT/'spec.json', dict(module=MODULE, args=['worker', str(start+remaining-10-reg)],
        workload='ONE_STAGE_REALLOCATION_RECOVERY_SAME_E1_NO_PARTIAL_RESUME',
        wall_cap_seconds=remaining-reg, cooperative_grace_seconds=2,
        journal_interval_seconds=1, aggregate_RSS_bytes=2*1024**3,
        inherited_lower=p['inherited']['cumulative_charge_lower_seconds']+reg,
        inherited_occupancy=p['inherited']['cumulative_conservative_occupancy_seconds']+reg,
        inherited_evidence=str(OUT/'protocol.json'), inherited_evidence_sha256=sha(OUT/'protocol.json'),
        source_sha256=sha(ROOT/'r20_6g_tsn/research/kj1_durable_meter_v5.py'),
        progress_journal_source_sha256=sha(ROOT/'r20_6g_tsn/research/kj1_progress_journal_v1.py'),
        billing_entry_perf=start, billing_entry_utc_ns=time.time_ns(), business_endpoint_accesses=None,
        inherited_optimizer_updates=3783,
        optimizer_count_scope='current target updates; add inherited3783 for all incurred scientific steps'))
    atomic(OUT/'binding.json', dict(spec_sha256=sha(OUT/'spec.json')))


def worker(deadline):
    p = verify()
    spec = read(OUT/'spec.json')
    reg = read(OUT/'launch.json')['registration_seconds']
    entered_science = False
    try:
        from r20_6g_tsn.research.kj1_progress_journal_v1 import AppendProgress
        publisher = AppendProgress(OUT/'progress.jsonl')
        def publish_adapter(path, value):
            if Path(path) == OUT/'progress.json':
                publisher.publish(value)
            else:
                atomic(path, value)
        publish_adapter(OUT/'progress.json', dict(phase='BOUND_SAME_E1_RESTART',
            optimizer_updates=0, inherited_optimizer_updates=3783))
        from r20_6g_tsn.research import standard_nr_kj1_factorized_e1_v1 as original
        bound = types.FunctionType(original.worker.__code__,
            dict(original.worker.__globals__, OUT=OUT, verify=verify, atomic=publish_adapter),
            argdefs=original.worker.__defaults__)
        assert bound.__code__ is original.worker.__code__
        atomic(OUT/'recovery_binding.json', dict(scientific_worker_code_unchanged=True,
            source_sha256=sha(ROOT/'r20_6g_tsn/research/standard_nr_kj1_factorized_e1_v1.py'),
            rebound_globals=['OUT', 'verify', 'atomic_progress_adapter'],
            original_failures_preserved=True, forensic_partial_not_loaded=True,
            old_optimizer_steps_incurred=3783, IO_probe_reused_not_rerun=True,
            io_precheck_sha256=p['recovery']['IO_probe_evidence_sha256']))
        entered_science = True
        code = bound(deadline)
        result = read(OUT/'results.json')
    except BaseException as error:
        code = 1
        result = dict(status='INCOMPLETE_BUDGET_RECOVERY_STOP', complete=False,
            phase='BINDING_OR_UNHANDLED_WORKER', reason=str(error), traceback=traceback.format_exc(),
            optimizer_updates=None if entered_science else 0,
            completed_episode_updates=None if entered_science else 0,
            new_trajectories=None if entered_science else 0,
            data_roles_accessed=None if entered_science else [], phase_seconds={
                OVERHEAD: time.perf_counter()-spec['billing_entry_perf']+reg})
    result.update(budget_recovery=True, inherited_optimizer_updates=3783,
        all_incurred_optimizer_updates=(3783+result['optimizer_updates']
            if result['optimizer_updates'] is not None else None),
        previous_failure_evidence=str(PREV/'results.json'),
        IO_precheck_reused=True, prior_partial_not_resumed=True, original_total_cap_seconds=5100)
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
