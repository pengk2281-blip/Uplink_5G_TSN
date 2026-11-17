"""Scheduled supervision with append-only live progress; no scientific imports.

Run the ENTIRE supervisor through start_persistent_python_task.ps1. A public
controller snapshot is never used for restart. Unexpected host loss leaves a
lower-bound journal, never a fabricated final charge.

Live update counts come only from the target's progress.jsonl. A sample may
lag actual updates; results.json is read only after the target has exited and
been waited for. Only its committed final count is exact.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from r20_6g_tsn.research import kj1_progress_journal_v1 as progress_journal

MODULE = 'r20_6g_tsn.research.kj1_durable_meter_v5'
ROOT = Path(__file__).resolve().parents[2]
OLD = ROOT/'r20_6g_tsn/artifacts/standard_nr_kj1_grouped_active_v1_20261029/review.json'


def read(path):
    return json.loads(Path(path).read_text('utf-8'))


def atomic(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix+'.tmp')
    with temp.open('w', encoding='utf-8', newline='\n') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write('\n'); stream.flush(); os.fsync(stream.fileno())
    os.replace(temp, path)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def target_updates(folder, is_final, reader=None, *, target_exited=False):
    """Sample the append journal; read exact results only after confirmed exit.

    The supervisor supplies one persistent Reader. Live malformed complete
    records raise and enter the existing supervisor stop path. Final reporting
    records evidence errors explicitly so a failed target can still be billed.
    """
    if is_final and not target_exited:
        raise ValueError('final target reporting requires child.wait completion')
    count = None; source = None
    errors = []
    if is_final:
        try:
            report = read(Path(folder)/'results.json')
            candidate = report.get('optimizer_updates') if isinstance(report, dict) else None
            if type(candidate) is not int or candidate < 0:
                raise ValueError('final optimizer_updates must be a nonnegative integer')
            prior = reader.last_record if reader is not None else None
            if prior is not None and candidate < prior['optimizer_updates']:
                raise ValueError('final optimizer_updates precedes sampled progress')
            count = candidate; source = 'results.json'
        except (OSError, ValueError) as error:
            errors.append('results.json: '+repr(error))
    if source is None:
        owned_reader = reader is None
        if owned_reader:
            reader = progress_journal.Reader(Path(folder)/'progress.jsonl')
        try:
            report = reader.poll()
            if report is not None:
                count = report['optimizer_updates']; source = 'progress.jsonl'
        except (OSError, progress_journal.JournalError) as error:
            if not is_final:
                raise
            errors.append('progress.jsonl: '+repr(error))
        finally:
            if owned_reader:
                reader.close()
    exact = bool(is_final and source == 'results.json')
    return dict(training_updates=count, optimizer_updates=count,
        training_updates_source=source,
        training_updates_exact=exact,
        training_updates_error='; '.join(errors) if errors else None,
        training_updates_status=('FINAL_RESULTS_EXACT' if exact else
            ('SAMPLED_INCOMPLETE_MAY_LAG' if source else 'UNREPORTED_UNKNOWN')),
        training_updates_interpretation=(
            'Target results.json is the exact committed final count.' if exact else
            'Sampled/incomplete target reporting may lag actual updates; '
            'only final results.json establishes the exact count.'))


def prepare(folder, case, inherited_path=None):
    folder = Path(folder).resolve(); folder.mkdir(parents=True, exist_ok=True)
    if (folder/'spec.json').exists():
        raise FileExistsError('No automatic attempt reuse')
    if inherited_path:
        prior = read(inherited_path)
        assert prior['final'] and prior['target_return_code'] == 0
        lower = prior['cumulative_charge_lower_seconds']
        occupied = prior['cumulative_conservative_occupancy_seconds']
    else:
        prior = read(OLD)['costs']
        lower = prior['cumulative_actual_charge_lower_seconds']
        occupied = prior['cumulative_conservative_occupancy_seconds']
    spec = dict(case=case, module=MODULE, args=['probe', str(folder)],
        wall_cap_seconds=35 if case=='normal' else 45,
        probe_duration_seconds=15 if case=='normal' else 30,
        cooperative_grace_seconds=2, journal_interval_seconds=1,
        inherited_lower=lower, inherited_occupancy=occupied,
        inherited_final_charge_unknown=True,
        inherited_evidence=str(Path(inherited_path).resolve() if inherited_path else OLD),
        inherited_evidence_sha256=sha(inherited_path or OLD),
        source_sha256=sha(__file__), launcher_sha256=sha(ROOT/'r20_6g_tsn/tools/start_persistent_python_task.ps1'),
        progress_journal_source_sha256=sha(progress_journal.__file__),
        wrapper_sha256=sha(ROOT/'r20_6g_tsn/research/jf_r20_persistent_task_wrapper_v1.py'),
        billing_entry_perf=time.perf_counter(), billing_entry_utc_ns=time.time_ns(),
        billing_clock='Python perf_counter shared host clock; includes preparation-to-launch delay',
        business_endpoint_accesses=0, training_updates=0)
    atomic(folder/'spec.json', spec)
    atomic(folder/'binding.json', dict(spec_sha256=sha(folder/'spec.json')))


def supervise(folder):
    folder = Path(folder).resolve(); p = read(folder/'spec.json')
    assert sha(folder/'spec.json') == read(folder/'binding.json')['spec_sha256']
    assert sha(__file__) == p['source_sha256']
    assert sha(progress_journal.__file__) == p['progress_journal_source_sha256']
    assert sha(p['inherited_evidence']) == p['inherited_evidence_sha256']
    with (folder/'attempt_started.json').open('x', encoding='utf-8') as stream:
        json.dump(dict(pid=os.getpid(), spec_sha256=sha(folder/'spec.json')), stream)
    start = p['billing_entry_perf']; deadline = start+p['wall_cap_seconds']
    child = None; reason = 'NORMAL'; requested = None; sequence = 0
    final = None; target_exited = False
    progress_reader = progress_journal.Reader(folder/'progress.jsonl')
    from r20_6g_tsn.research.standard_nr_kj1_performance_probe_v1 import MemoryProbe
    memory = MemoryProbe(); peak = 0
    def publish(is_final):
        nonlocal sequence, final
        sequence += 1; now = time.perf_counter(); charged = now-start
        value = dict(sequence=sequence, final=is_final, state='FINAL' if is_final else ('STOP_REQUESTED' if requested else 'RUNNING'),
            supervisor_pid=os.getpid(), target_pid=child.pid if child else None,
            target_return_code=child.poll() if child else None, reason=reason,
            sampled_perf=now, sampled_utc_ns=time.time_ns(), billing_entry_perf=start,
            phase_charged_seconds=charged, remaining_seconds=max(0, deadline-now),
            cumulative_charge_lower_seconds=p['inherited_lower']+charged,
            cumulative_conservative_occupancy_seconds=p['inherited_occupancy']+charged,
            inherited_final_charge_unknown=True,
            charge_exact_for_recorded_phase=is_final,
            accounting_endpoint='final monotonic sample before final journal fsync; no CPU sum or child double charge',
            unexpected_loss_interpretation='last complete journal is lower bound; missing tail unknown',
            business_endpoint_accesses=p.get('business_endpoint_accesses'),
            **target_updates(folder, is_final and target_exited, progress_reader,
                             target_exited=target_exited),
            aggregate_RSS_peak_bytes=peak, workload=p.get('workload', 'no_business'))
        with (folder/'fees.jsonl').open('a', encoding='utf-8', newline='\n') as log:
            log.write(json.dumps(value, ensure_ascii=False)+'\n'); log.flush(); os.fsync(log.fileno())
        atomic(folder/'fees_latest.json', value)
        if is_final:
            atomic(folder/'settlement.json', value); final = value
    def kill_tree():
        nonlocal target_exited
        if child and child.poll() is None:
            if os.name == 'nt':
                subprocess.run(['taskkill', '/PID', str(child.pid), '/T', '/F'], capture_output=True, timeout=3)
            else:
                child.kill()
        if child:
            child.wait(timeout=3)
            target_exited = True
    try:
        publish(False)
        if time.perf_counter() >= deadline-2:
            raise TimeoutError('launch delay consumed frozen budget')
        with (folder/'target_stdout.log').open('x') as stdout, (folder/'target_stderr.log').open('x') as stderr:
            child = subprocess.Popen([sys.executable, '-m', p['module'], *p['args']], cwd=ROOT, stdout=stdout, stderr=stderr,
                env=dict(os.environ, PYTHONUTF8='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1'))
            publish(False); next_journal = time.perf_counter()+p['journal_interval_seconds']
            while child.poll() is None:
                now = time.perf_counter()
                try:
                    peak = max(peak, memory.rss()+memory.rss(os.getppid())+memory.rss(child.pid))
                except OSError:
                    if child.poll() is not None: break
                    raise
                if peak > p.get('aggregate_RSS_bytes', 2*1024**3) and requested is None:
                    reason = 'AGGREGATE_RSS_LIMIT'; requested = now
                    atomic(folder/'STOP_REQUEST.json', dict(reason=reason)); publish(False)
                if requested is None and ((folder/'STOP_REQUEST.json').exists() or now >= deadline-p['cooperative_grace_seconds']):
                    reason = 'COOPERATIVE_REQUEST' if (folder/'STOP_REQUEST.json').exists() else 'WALL_LIMIT'
                    requested = now
                    if not (folder/'STOP_REQUEST.json').exists():
                        atomic(folder/'STOP_REQUEST.json', dict(reason=reason))
                    publish(False)
                if requested is not None and now-requested >= p['cooperative_grace_seconds']:
                    reason += '__FORCED_TREE_STOP'; kill_tree(); break
                if now >= next_journal:
                    publish(False); next_journal = now+p['journal_interval_seconds']
                time.sleep(.1)
            child.wait(timeout=3)
            target_exited = True
            if reason == 'NORMAL' and (folder/'STOP_REQUEST.json').exists():
                reason = 'COOPERATIVE_REQUEST'
            if child.returncode and reason == 'NORMAL': reason = 'TARGET_FAILED'
    except BaseException as error:
        reason = 'SUPERVISOR_EXCEPTION:'+repr(error)
        kill_tree()
    finally:
        try:
            kill_tree()
        except BaseException as error:
            reason += '__CLEANUP_ERROR:'+repr(error)
        try:
            publish(True)
        finally:
            progress_reader.close(); memory.close()
    return 0 if final['target_return_code'] == 0 and reason in ('NORMAL', 'COOPERATIVE_REQUEST') else 1


def probe(folder):
    folder = Path(folder); p = read(folder/'spec.json'); start = time.perf_counter(); n = 0
    while True:
        n += 1; stopped = (folder/'STOP_REQUEST.json').exists()
        done = time.perf_counter()-start >= p['probe_duration_seconds']
        atomic(folder/'probe.json', dict(pid=os.getpid(), heartbeat=n,
            elapsed_seconds=time.perf_counter()-start,
            state='COOPERATIVE_STOP' if stopped else ('COMPLETE' if done else 'RUNNING'),
            business_endpoint_accesses=0, training_updates=0))
        if stopped or done: return 0
        time.sleep(.2)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('command', choices=['prepare','supervise','probe'])
    parser.add_argument('folder'); parser.add_argument('--case', choices=['normal','cooperative'])
    parser.add_argument('--inherit')
    args = parser.parse_args()
    if args.command == 'prepare': prepare(args.folder, args.case, args.inherit)
    else: sys.exit(supervise(args.folder) if args.command == 'supervise' else probe(args.folder))
