"""Synthetic Windows sharing checks; call run_probe from a bounded worker.

No training or scientific imports. The caller supplies a guard enforcing its
60-second total budget. Every child uses Windows spawn, shares the supervisor's
hidden console (no new console is requested), and is joined before return.
"""
import json
import multiprocessing
import os
from pathlib import Path
import time
import traceback

from r20_6g_tsn.research import kj1_durable_meter_v4 as meter


def _payload(count):
    return dict(optimizer_updates=count, generation=count,
                records=list(range(count, count + 32)), padding='完整JSON' * 128)


def _check_payload(value):
    count = value.get('generation') if isinstance(value, dict) else None
    if type(count) is not int or count < 0 or value != _payload(count):
        raise AssertionError('Incomplete or inconsistent synthetic JSON')
    return count


def _receive(connection, process, guard, timeout=10):
    deadline = time.perf_counter() + timeout
    while True:
        guard()
        if connection.poll(.02):
            result = connection.recv()
            if result.get('state') == 'ERROR':
                raise RuntimeError(result)
            return result
        if not process.is_alive():
            raise RuntimeError(('child exited without result', process.exitcode))
        if time.perf_counter() >= deadline:
            raise TimeoutError('Synthetic child communication timeout')


def _join_child(process, stop):
    """Cooperate first; do not leave a reader holding a file after any failure."""
    stop.set()
    if process.pid is None:
        return dict(started=False, forced=False, exitcode=None)
    process.join(timeout=1)
    forced = process.is_alive()
    if forced:
        process.terminate()
        process.join(timeout=2)
    if process.is_alive():
        process.kill()
        process.join(timeout=2)
    if process.is_alive():
        raise RuntimeError(('Synthetic child survived termination', process.pid))
    outcome = dict(started=True, pid=process.pid, forced=forced,
                   exitcode=process.exitcode)
    process.close()
    return outcome


def _held_reader(path, shared_delete, connection, stop):
    try:
        stream = meter._open_live_binary(path) if shared_delete else Path(path).open('rb')
        with stream:
            connection.send(dict(state='HELD', pid=os.getpid()))
            deadline = time.perf_counter() + 15
            while not stop.is_set():
                if connection.poll(.02):
                    if connection.recv() != 'READ_AND_CLOSE':
                        raise ValueError('Unexpected reader command')
                    raw = stream.read()
                    break
                if time.perf_counter() >= deadline:
                    raise TimeoutError('Held-reader command timeout')
            else:
                return
        value = json.loads(raw.decode('utf-8'))
        connection.send(dict(state='SNAPSHOT', value=value, pid=os.getpid()))
    except BaseException:
        connection.send(dict(state='ERROR', traceback=traceback.format_exc()))
    finally:
        connection.close()


def _held_case(folder, guard, shared_delete):
    name = 'shared_delete' if shared_delete else 'ordinary_open'
    path = folder / (name + '.json')
    old, new = _payload(0), _payload(1)
    meter.atomic(path, old)
    context = multiprocessing.get_context('spawn')
    parent, child = context.Pipe()
    stop = context.Event()
    process = context.Process(target=_held_reader,
        args=(str(path), shared_delete, child, stop), name='kj1-' + name)
    detail = dict(name=name, passed=False, writer_pid=os.getpid(),
                  replacement_winerror=None)
    try:
        guard()
        process.start()
        child.close()
        held = _receive(parent, process, guard)
        if held['state'] != 'HELD':
            raise AssertionError(held)
        detail['reader_pid'] = held['pid']
        try:
            # The unmodified atomic writer is deliberately used in both cases.
            meter.atomic(path, new)
        except OSError as error:
            detail.update(replacement_winerror=getattr(error, 'winerror', None),
                          replacement_error=repr(error))
            if shared_delete or detail['replacement_winerror'] not in (5, 32):
                raise
        else:
            if not shared_delete:
                raise AssertionError('Ordinary open did not reproduce WinError 5/32; cause unproven')
        detail['replacement_succeeded_while_held'] = shared_delete
        parent.send('READ_AND_CLOSE')
        snapshot = _receive(parent, process, guard)
        if snapshot['state'] != 'SNAPSHOT' or snapshot['value'] != old:
            raise AssertionError(('Old handle did not retain complete old JSON', snapshot))
        detail['old_handle_complete_old_json'] = True
        current = meter.read_live_json(path)
        if current != (new if shared_delete else old):
            raise AssertionError('Path content inconsistent with replacement outcome')
        detail['path_complete_expected_json'] = True
    except BaseException:
        detail['error'] = traceback.format_exc()
        raise
    finally:
        try:
            detail['child_cleanup'] = _join_child(process, stop)
        finally:
            parent.close()
            child.close()
            meter.atomic(folder / (name + '_evidence.json'), detail)
    if detail['child_cleanup']['forced'] or detail['child_cleanup']['exitcode'] != 0:
        raise AssertionError(('Reader did not finish cooperatively', detail))
    if not shared_delete:
        # The same writer must succeed after the ordinary reader closes.
        meter.atomic(path, new)
        if meter.read_live_json(path) != new:
            raise AssertionError('Replacement after ordinary reader release failed')
        detail['replacement_succeeded_after_release'] = True
    detail['passed'] = True
    meter.atomic(folder / (name + '_evidence.json'), detail)
    return detail


def _stress_writer(folder, connection, stop):
    try:
        folder = Path(folder)
        connection.send(dict(state='READY', pid=os.getpid()))
        deadline = time.perf_counter() + 15
        while not stop.is_set():
            if connection.poll(.02):
                if connection.recv() != 'START':
                    raise ValueError('Unexpected stress command')
                break
            if time.perf_counter() >= deadline:
                raise TimeoutError('Stress start timeout')
        else:
            return
        start = time.perf_counter()
        count = 0
        while time.perf_counter() - start < 3 and not stop.is_set():
            count += 1
            meter.atomic(folder / 'progress.json', _payload(count))
        if stop.is_set():
            return
        meter.atomic(folder / 'results.json', _payload(count))
        connection.send(dict(state='COMPLETE', writes=count,
                             elapsed_seconds=time.perf_counter() - start))
    except BaseException:
        connection.send(dict(state='ERROR', traceback=traceback.format_exc()))
    finally:
        connection.close()


def _stress_case(folder, guard):
    folder = folder / 'stress'
    folder.mkdir()
    meter.atomic(folder / 'progress.json', _payload(0))
    context = multiprocessing.get_context('spawn')
    parent, child = context.Pipe()
    stop = context.Event()
    process = context.Process(target=_stress_writer,
        args=(str(folder), child, stop), name='kj1-snapshot-writer')
    detail = dict(name='concurrent_stress', passed=False, reads=0,
                  last_sampled_generation=0, sampled_positive_versions=0,
                  reader_pid=os.getpid())
    try:
        guard()
        process.start()
        child.close()
        ready = _receive(parent, process, guard)
        if ready['state'] != 'READY':
            raise AssertionError(ready)
        detail['writer_pid'] = ready['pid']
        parent.send('START')
        deadline = time.perf_counter() + 10
        while True:
            guard()
            count = _check_payload(meter.read_live_json(folder / 'progress.json'))
            if count < detail['last_sampled_generation']:
                raise AssertionError('Snapshot generation moved backwards')
            if count > detail['last_sampled_generation']:
                detail['sampled_positive_versions'] += 1
            detail['last_sampled_generation'] = count
            detail['reads'] += 1
            if parent.poll():
                result = _receive(parent, process, guard)
                if result['state'] != 'COMPLETE':
                    raise AssertionError(result)
                detail.update(writes=result['writes'], elapsed_seconds=result['elapsed_seconds'])
                break
            if not process.is_alive() or time.perf_counter() >= deadline:
                raise TimeoutError('Stress writer ended without completion or timed out')
        final = _check_payload(meter.read_live_json(folder / 'results.json'))
        progress = _check_payload(meter.read_live_json(folder / 'progress.json'))
        sampled = meter.target_updates(folder, True)
        if final != detail['writes'] or progress != final:
            raise AssertionError('Final JSON counts do not match committed writes')
        if not sampled['training_updates_exact'] or sampled['optimizer_updates'] != final:
            raise AssertionError(('Final target_updates is not exact', sampled))
        detail.update(final_count=final, final_target_updates=sampled,
                      complete_json_reads=detail['reads'])
        if min(detail['reads'], detail['writes']) < 200:
            raise AssertionError('Fixed three-second stress did not reach 200 reads and writes')
        if detail['sampled_positive_versions'] < 2:
            raise AssertionError('Stress did not observe multiple live committed versions')
    except BaseException:
        detail['error'] = traceback.format_exc()
        raise
    finally:
        try:
            detail['child_cleanup'] = _join_child(process, stop)
        finally:
            parent.close()
            child.close()
            meter.atomic(folder / 'evidence.json', detail)
    if detail['child_cleanup']['forced'] or detail['child_cleanup']['exitcode'] != 0:
        raise AssertionError(('Stress writer did not finish cooperatively', detail))
    detail['passed'] = True
    meter.atomic(folder / 'evidence.json', detail)
    return detail


def run_probe(folder, guard):
    """Return evidence or raise; folder must be new; guard enforces caller budget."""
    guard()
    if os.name != 'nt':
        raise RuntimeError('This mechanism probe requires Windows')
    folder = Path(folder).resolve()
    folder.mkdir(parents=True, exist_ok=False)
    report = dict(passed=False, business_endpoint_accesses=0, training_updates=0,
                  synthetic_counts_are_not_training_updates=True, checks=[])
    try:
        report['checks'].append(_held_case(folder, guard, shared_delete=False))
        report['checks'].append(_held_case(folder, guard, shared_delete=True))
        report['checks'].append(_stress_case(folder, guard))
        guard()
        report['passed'] = True
        report['interpretation'] = ('Synthetic Windows reader-sharing mechanism verified; '
            'does not by itself establish the cause of a historical failure or any scientific result.')
        return report
    except BaseException:
        report['error'] = traceback.format_exc()
        raise
    finally:
        meter.atomic(folder / 'probe_evidence.json', report)
