"""Single-writer progress JSONL; readers never replace or delete live files.

Each complete line is ``{"sequence": N, "record": {...}}``. Sequences begin
at one. A missing file or an incomplete first line is unknown, not zero.
This is reporting only: neither writer nor reader resumes scientific state.
"""
import json
import os
from pathlib import Path


class JournalError(ValueError):
    """A complete journal record violates the reporting contract."""


def _updates(record, previous):
    if not isinstance(record, dict):
        raise JournalError('record must be an object')
    count = record.get('optimizer_updates')
    if type(count) is not int or count < 0:
        raise JournalError('optimizer_updates must be a nonnegative integer')
    if previous is not None and count < previous:
        raise JournalError('optimizer_updates went backwards')
    return count


def _reject_constant(value):
    raise JournalError('non-JSON numeric constant: '+value)


class AppendProgress:
    """Append durable complete records under the caller's single-writer rule.

    A nonempty existing journal is rejected: this transport cannot restart an
    attempt or infer a scientific checkpoint. No append is attempted after an
    I/O failure because its committed extent may be unknown.
    """
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._stream = self.path.open('ab')
        if os.fstat(self._stream.fileno()).st_size:
            self._stream.close()
            raise FileExistsError('No automatic progress journal reuse: '+str(self.path))
        self.sequence = 0
        self._last_updates = None
        self._failed = False

    def publish(self, record):
        if self._stream.closed or self._failed:
            raise JournalError('progress writer is closed or has failed')
        count = _updates(record, self._last_updates)
        envelope = dict(sequence=self.sequence+1, record=record)
        raw = (json.dumps(envelope, ensure_ascii=False, allow_nan=False,
                          separators=(',', ':'))+'\n').encode('utf-8')
        try:
            if self._stream.write(raw) != len(raw):
                raise OSError('short progress journal write')
            self._stream.flush()
            os.fsync(self._stream.fileno())
        except BaseException:
            self._failed = True
            raise
        self.sequence += 1
        self._last_updates = count
        return envelope

    def close(self):
        self._stream.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class Reader:
    """Incrementally validate all complete lines and return the latest record.

    ``offset`` is the complete-line committed byte boundary; ``read_offset``
    includes the retained incomplete ``tail``. ``last_seq`` counts every
    validated line, even when one poll spans many lines. No new complete line
    returns the previously validated record. The normal read handle may stay
    open while the sole writer appends; no Windows share-delete flags are used.
    """
    def __init__(self, path):
        self.path = Path(path)
        self.offset = 0
        self.read_offset = 0
        self.tail = b''
        self.last_seq = 0
        self.last_record = None
        self._last_updates = None
        self._stream = None
        self._closed = False

    def poll(self):
        if self._closed:
            raise JournalError('progress reader is closed')
        if self._stream is None:
            try:
                self._stream = self.path.open('rb')
            except FileNotFoundError:
                return None
        if os.fstat(self._stream.fileno()).st_size < self.read_offset:
            raise JournalError('append-only progress journal was truncated')
        raw = self._stream.read()
        self.read_offset += len(raw)
        self.tail += raw
        while b'\n' in self.tail:
            line, rest = self.tail.split(b'\n', 1)
            try:
                envelope = json.loads(line.decode('utf-8'),
                                      parse_constant=_reject_constant)
                if not isinstance(envelope, dict) or set(envelope) != {'sequence', 'record'}:
                    raise JournalError('expected sequence and record envelope')
                sequence = envelope['sequence']
                if type(sequence) is not int or sequence != self.last_seq+1:
                    raise JournalError('sequence must be consecutive starting at one')
                count = _updates(envelope['record'], self._last_updates)
            except (ValueError, UnicodeError) as error:
                raise JournalError(
                    f'{self.path}: complete line {self.last_seq+1}: {error}') from error
            self.offset += len(line)+1
            self.tail = rest
            self.last_seq = sequence
            self.last_record = envelope['record']
            self._last_updates = count
        return self.last_record

    def close(self):
        if self._stream is not None:
            self._stream.close()
        self._closed = True

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
