"""Bounded, synthetic Windows append-journal checks; no scientific imports.

The caller supplies its <=60-second guard. This module starts one spawn reader
and one spawn writer, preserves all fixtures/evidence in a new folder, and
never retries a failed writer. Call run_probe explicitly; importing does no IO.
"""
import json
import multiprocessing
import os
from pathlib import Path
import time
import traceback

from r20_6g_tsn.research.kj1_progress_journal_v1 import (
    AppendProgress, JournalError, Reader,
)


def _payload(count):
    return dict(optimizer_updates=count, generation=count,
                records=list(range(count, count + 8)), padding='完整JSON' * 32)


def _check_payload(value):
    count = value.get('generation') if isinstance(value, dict) else None
    if type(count) is not int or count < 0 or value != _payload(count):
        raise AssertionError('Incomplete or inconsistent synthetic record')
    return count


def _write_json(path, value):
    # Evidence is private to this new probe folder and has no concurrent reader.
    with Path(path).open('w', encoding='utf-8', newline='\n') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())


def _append_bytes(path, data):
    with Path(path).open('ab') as stream:
        if stream.write(data) != len(data):
            raise OSError('Short fixture append')
        stream.flush()
        os.fsync(stream.fileno())


def _command(connection, stop, expected, timeout=12):
    deadline = time.perf_counter() + timeout
    while not stop.is_set():
        if connection.poll(.01):
            command = connection.recv()
            if command != expected:
                raise AssertionError(('Unexpected probe command', expected, command))
            return
        if time.perf_counter() >= deadline:
            raise TimeoutError(('Probe command timeout', expected))
    raise InterruptedError('Probe cooperatively stopped')


def _receive(connection, process, guard, expected, timeout=12):
    deadline = time.perf_counter() + timeout
    while True:
        guard()
        if connection.poll(.01):
            result = connection.recv()
            if result.get('state') != expected:
                raise RuntimeError(('Unexpected child response', expected, result))
            return result
        if not process.is_alive():
            raise RuntimeError(('Probe child exited without response', process.exitcode))
        if time.perf_counter() >= deadline:
            raise TimeoutError(('Probe child response timeout', expected))


def _join(process, guard, timeout=3):
    deadline = time.perf_counter() + timeout
    while process.is_alive():
        guard()
        if time.perf_counter() >= deadline:
            raise TimeoutError(('Probe child exit timeout', process.pid))
        process.join(timeout=.02)
    process.join(timeout=0)
    if process.exitcode != 0:
        raise RuntimeError(('Probe child failed', process.pid, process.exitcode))


def _cleanup(process, stop):
    stop.set()
    if process.pid is None:
        return dict(started=False, forced=False, exitcode=None)
    process.join(timeout=1)
    forced = process.is_alive()
    if forced:
        process.terminate()
        process.join(timeout=1)
    if process.is_alive():
        process.kill()
        process.join(timeout=1)
    if process.is_alive():
        raise RuntimeError(('Probe child survived termination', process.pid))
    result = dict(started=True, pid=process.pid, forced=forced,
                  exitcode=process.exitcode)
    process.close()
    return result


def _writer(folder, connection, stop):
    folder = Path(folder)
    evidence = dict(passed=False, pid=os.getpid(), scientific_data_accesses=0)
    try:
        controlled = folder / 'controlled' / 'progress.jsonl'
        with AppendProgress(controlled) as writer:
            writer.publish(_payload(0))
            connection.send(dict(state='READY', pid=os.getpid()))
            _command(connection, stop, 'APPEND_WHILE_HELD')
            emitted = writer.publish(_payload(1))
            if emitted != dict(sequence=2, record=_payload(1)):
                raise AssertionError(('Unexpected emitted wrapper', emitted))
        connection.send(dict(state='APPENDED_WHILE_HELD'))
        _command(connection, stop, 'SPLIT_HEAD')
        line = (json.dumps(dict(sequence=3, record=_payload(2)),
                           ensure_ascii=False) + '\n').encode('utf-8')
        split = len(line) // 2
        _append_bytes(controlled, line[:split])
        connection.send(dict(state='HEAD_APPENDED', bytes=split))
        _command(connection, stop, 'SPLIT_REST')
        _append_bytes(controlled, line[split:])
        connection.send(dict(state='REST_APPENDED', bytes=len(line) - split))
        _command(connection, stop, 'PREPARE_STRESS')
        with AppendProgress(folder / 'stress' / 'progress.jsonl') as writer:
            writer.publish(_payload(0))
            connection.send(dict(state='STRESS_READY'))
            _command(connection, stop, 'RUN_STRESS')
            started = time.perf_counter()
            count = 0
            while time.perf_counter() - started < 3:
                if stop.is_set():
                    raise InterruptedError('Stress cooperatively stopped')
                count += 1
                writer.publish(_payload(count))
            elapsed = time.perf_counter() - started
        _write_json(folder / 'stress' / 'results.json', _payload(count))
        evidence.update(stress_writes=count, elapsed_seconds=elapsed)
        # Keep the writer alive until the parent has checked the final-read gate.
        connection.send(dict(state='STRESS_COMPLETE', writes=count,
                             elapsed_seconds=elapsed))
        _command(connection, stop, 'ALLOW_EXIT')
        evidence['passed'] = True
    except BaseException:
        evidence['error'] = traceback.format_exc()
        try:
            connection.send(dict(state='ERROR', traceback=evidence['error']))
        except (BrokenPipeError, EOFError, OSError):
            pass
    finally:
        _write_json(folder / 'writer_evidence.json', evidence)
        connection.close()


def _reader(folder, connection, stop):
    folder = Path(folder)
    evidence = dict(passed=False, pid=os.getpid(), scientific_data_accesses=0)
    try:
        with Reader(folder / 'controlled' / 'progress.jsonl') as reader:
            if reader.poll() != _payload(0) or reader.last_seq != 1:
                raise AssertionError('Initial journal record is incorrect')
            # Reader.poll has opened its ordinary binary handle and keeps it.
            connection.send(dict(state='HELD', pid=os.getpid()))
            _command(connection, stop, 'CHECK_APPEND')
            if reader.poll() != _payload(1) or reader.last_seq != 2:
                raise AssertionError('Append was not visible to the held reader')
            checkpoint = reader.offset
            if reader.poll() != _payload(1) or reader.offset != checkpoint:
                raise AssertionError('An idle poll changed the committed record')
            connection.send(dict(state='APPEND_VERIFIED', offset=checkpoint))
            _command(connection, stop, 'CHECK_HEAD')
            if reader.poll() != _payload(1) or reader.last_seq != 2:
                raise AssertionError('Incomplete tail replaced the last complete record')
            if (reader.offset != checkpoint or not reader.tail
                    or reader.read_offset <= checkpoint):
                raise AssertionError('Incomplete tail did not preserve the committed offset')
            tail_bytes = len(reader.tail)
            if reader.poll() != _payload(1) or len(reader.tail) != tail_bytes:
                raise AssertionError('Repeated incomplete-tail poll changed its state')
            evidence['incomplete_tail_bytes'] = tail_bytes
            connection.send(dict(state='HEAD_VERIFIED', tail_bytes=tail_bytes,
                                 committed_offset=checkpoint))
            _command(connection, stop, 'CHECK_REST')
            if reader.poll() != _payload(2) or reader.last_seq != 3:
                raise AssertionError('Completed tail was lost or counted incorrectly')
            if reader.tail or reader.offset != reader.read_offset:
                raise AssertionError('Completed tail left uncommitted bytes')
            evidence.update(held_append_passed=True, split_tail_passed=True,
                            controlled_records=reader.last_seq)
            connection.send(dict(state='REST_VERIFIED', last_seq=reader.last_seq))
        _command(connection, stop, 'HOLD_STRESS')
        with Reader(folder / 'stress' / 'progress.jsonl') as reader:
            if reader.poll() != _payload(0) or reader.last_seq != 1:
                raise AssertionError('Stress journal initial record is incorrect')
            connection.send(dict(state='STRESS_HELD'))
            _command(connection, stop, 'RUN_STRESS')
            connection.send(dict(state='STRESS_READING'))
            deadline = time.perf_counter() + 12
            polls = 0
            advances = 0
            last_seq = 1
            accounted_records = 1
            while not stop.is_set():
                count = _check_payload(reader.poll())
                polls += 1
                if reader.last_seq < last_seq or reader.last_seq != count + 1:
                    raise AssertionError('Incremental reader lost sequence or count consistency')
                if reader.last_seq > last_seq:
                    advances += 1
                    accounted_records += reader.last_seq - last_seq
                    last_seq = reader.last_seq
                if connection.poll():
                    command = connection.recv()
                    if not isinstance(command, dict) or command.get('state') != 'DRAIN':
                        raise AssertionError(('Unexpected stress reader command', command))
                    final = _check_payload(reader.poll())
                    accounted_records += reader.last_seq - last_seq
                    if (final != command['writes'] or reader.last_seq != final + 1
                            or accounted_records != reader.last_seq or reader.tail
                            or reader.offset != reader.read_offset):
                        raise AssertionError('Final incremental reader count or boundary is wrong')
                    if advances < 2:
                        raise AssertionError('Concurrent reader did not observe multiple advances')
                    evidence.update(stress_final_count=final, stress_records=reader.last_seq,
                                    stress_polls=polls, stress_advances=advances,
                                    accounted_records=accounted_records,
                                    final_committed_offset=reader.offset, passed=True)
                    connection.send(dict(state='DRAINED', **evidence))
                    break
                if time.perf_counter() >= deadline:
                    raise TimeoutError('Stress reader drain timeout')
                stop.wait(.001)
            else:
                raise InterruptedError('Reader cooperatively stopped')
    except BaseException:
        evidence['error'] = traceback.format_exc()
        try:
            connection.send(dict(state='ERROR', traceback=evidence['error']))
        except (BrokenPipeError, EOFError, OSError):
            pass
    finally:
        _write_json(folder / 'reader_evidence.json', evidence)
        connection.close()


def _parser_fixtures(folder, guard):
    checks = []
    fixtures = {
        'complete_bad_json': b'{not valid JSON}\n',
        'sequence_gap': (json.dumps(dict(sequence=2, record=_payload(0))) + '\n').encode('utf-8'),
    }
    for name, raw in fixtures.items():
        guard()
        path = folder / (name + '.jsonl')
        path.write_bytes(raw)
        with Reader(path) as reader:
            try:
                reader.poll()
            except JournalError as error:
                checks.append(dict(name=name, passed=True, expected_error=repr(error)))
            else:
                raise AssertionError(('Invalid complete fixture was accepted', name))
    guard()
    path = folder / 'valid_json_without_newline.jsonl'
    raw = json.dumps(dict(sequence=1, record=_payload(0)), ensure_ascii=False).encode('utf-8')
    path.write_bytes(raw)
    with Reader(path) as reader:
        if reader.poll() is not None or reader.last_seq != 0 or reader.offset != 0:
            raise AssertionError('Valid JSON without a newline was prematurely committed')
        if reader.read_offset != len(raw) or reader.tail != raw:
            raise AssertionError('Valid JSON without a newline was not retained intact')
        _append_bytes(path, b'\n')
        if (reader.poll() != _payload(0) or reader.last_seq != 1
                or reader.tail or reader.offset != len(raw) + 1):
            raise AssertionError('Newline did not commit the retained valid JSON exactly once')
    checks.append(dict(name='valid_json_requires_newline', passed=True))
    return checks


def run_probe(new_folder, guard):
    """Return passed evidence or raise; preserve fixtures and always reap children."""
    guard()
    if os.name != 'nt':
        raise RuntimeError('This append-sharing probe requires Windows')
    started = time.perf_counter()
    folder = Path(new_folder).resolve()
    folder.mkdir(parents=True, exist_ok=False)
    (folder / 'controlled').mkdir()
    (folder / 'stress').mkdir()
    report = dict(passed=False, business_endpoint_accesses=0, training_updates=0,
                  synthetic_counts_are_not_training_updates=True, checks=[],
                  multiprocessing_start_method='spawn', writer_attempts=1)
    context = multiprocessing.get_context('spawn')
    writer_parent, writer_child = context.Pipe()
    reader_parent, reader_child = context.Pipe()
    stop = context.Event()
    writer = context.Process(target=_writer, args=(str(folder), writer_child, stop),
                             name='kj1-append-probe-writer')
    reader = context.Process(target=_reader, args=(str(folder), reader_child, stop),
                             name='kj1-append-probe-reader')

    def bounded_guard():
        guard()
        # Reserve ten seconds for bounded cleanup within the caller's 60s cap.
        if time.perf_counter() - started >= 50:
            raise TimeoutError('Synthetic append probe work cap')

    try:
        bounded_guard()
        writer.start()
        writer_child.close()
        report['writer_ready'] = _receive(writer_parent, writer, bounded_guard, 'READY')
        reader.start()
        reader_child.close()
        report['reader_held'] = _receive(reader_parent, reader, bounded_guard, 'HELD')
        if report['writer_ready']['pid'] == report['reader_held']['pid']:
            raise AssertionError('Reader and writer are not independent processes')
        writer_parent.send('APPEND_WHILE_HELD')
        _receive(writer_parent, writer, bounded_guard, 'APPENDED_WHILE_HELD')
        reader_parent.send('CHECK_APPEND')
        report['held_append'] = _receive(reader_parent, reader, bounded_guard, 'APPEND_VERIFIED')
        writer_parent.send('SPLIT_HEAD')
        _receive(writer_parent, writer, bounded_guard, 'HEAD_APPENDED')
        reader_parent.send('CHECK_HEAD')
        report['partial_tail'] = _receive(reader_parent, reader, bounded_guard, 'HEAD_VERIFIED')
        writer_parent.send('SPLIT_REST')
        _receive(writer_parent, writer, bounded_guard, 'REST_APPENDED')
        reader_parent.send('CHECK_REST')
        report['completed_tail'] = _receive(reader_parent, reader, bounded_guard, 'REST_VERIFIED')
        writer_parent.send('PREPARE_STRESS')
        _receive(writer_parent, writer, bounded_guard, 'STRESS_READY')
        reader_parent.send('HOLD_STRESS')
        _receive(reader_parent, reader, bounded_guard, 'STRESS_HELD')
        reader_parent.send('RUN_STRESS')
        _receive(reader_parent, reader, bounded_guard, 'STRESS_READING')
        writer_parent.send('RUN_STRESS')
        stress = _receive(writer_parent, writer, bounded_guard, 'STRESS_COMPLETE')
        if stress['writes'] < 200 or stress['elapsed_seconds'] < 3:
            raise AssertionError(('Fixed three-second append minimum not reached', stress))
        from r20_6g_tsn.research import kj1_durable_meter_v5 as meter
        if not writer.is_alive():
            raise AssertionError('Writer exited before final-read gate check')
        with Reader(folder / 'stress' / 'progress.jsonl') as meter_reader:
            live = meter.target_updates(folder / 'stress', False, meter_reader)
            if live['optimizer_updates'] != stress['writes'] or live['training_updates_exact']:
                raise AssertionError(('Live sample is incorrect or falsely exact', live))
            try:
                meter.target_updates(folder / 'stress', True, meter_reader, target_exited=False)
            except ValueError as error:
                report['pre_exit_final_read_rejected'] = repr(error)
            else:
                raise AssertionError('Meter permitted a final read before target exit')
            writer_parent.send('ALLOW_EXIT')
            _join(writer, bounded_guard)
            report['writer_exitcode_before_final_read'] = writer.exitcode
            final = meter.target_updates(folder / 'stress', True, meter_reader, target_exited=True)
        if final['optimizer_updates'] != stress['writes'] or not final['training_updates_exact']:
            raise AssertionError(('Exited target final count is not exact', final))
        reader_parent.send(dict(state='DRAIN', writes=stress['writes']))
        drained = _receive(reader_parent, reader, bounded_guard, 'DRAINED')
        _join(reader, bounded_guard)
        report.update(stress=stress, incremental_reader=drained,
                      live_target_updates=live, final_target_updates=final)
        report['checks'].extend(_parser_fixtures(folder, bounded_guard))
        bounded_guard()
    except BaseException:
        report['error'] = traceback.format_exc()
        raise
    finally:
        cleanup_errors = []
        for name, process in (('writer_cleanup', writer), ('reader_cleanup', reader)):
            try:
                report[name] = _cleanup(process, stop)
            except BaseException:
                cleanup_errors.append(traceback.format_exc())
        for connection in (writer_parent, writer_child, reader_parent, reader_child):
            connection.close()
        report['elapsed_seconds'] = time.perf_counter() - started
        if cleanup_errors:
            report['cleanup_errors'] = cleanup_errors
        _write_json(folder / 'probe_evidence.json', report)
        if cleanup_errors:
            raise RuntimeError(('Probe child cleanup failed', cleanup_errors))
    for name in ('writer_cleanup', 'reader_cleanup'):
        if report[name]['forced'] or report[name]['exitcode'] != 0:
            raise AssertionError(('Probe children did not finish cooperatively', report[name]))
    report['passed'] = True
    report['interpretation'] = (
        'Synthetic append sharing, complete-line parsing and exited-target accounting verified; '
        'this is not a scientific result or proof of the historical failure cause.')
    _write_json(folder / 'probe_evidence.json', report)
    return report
