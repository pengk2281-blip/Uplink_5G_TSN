"""Single-writer durable records; progress is a noncritical view of those records."""
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time
import uuid


def json_bytes(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False,
                      indent=2).encode('utf-8')


def atomic_bytes(path, blob, *, replace=os.replace, attempts=3):
    """Bounded retry, unique temporary file, fsync and exact readback. Fail closed."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=path.name+'.', suffix='.tmp', dir=path.parent)
    try:
        with os.fdopen(fd, 'wb') as out:
            out.write(blob)
            out.flush()
            os.fsync(out.fileno())
        for attempt in range(attempts):
            try:
                replace(name, path)
                break
            except PermissionError:
                if attempt == attempts-1:
                    raise
                time.sleep(.02*(attempt+1))
        if path.read_bytes() != blob:
            raise IOError('durable write readback mismatch: '+str(path))
    finally:
        if os.path.exists(name):
            os.unlink(name)


def atomic_json(path, value, **kwargs):
    atomic_bytes(path, json_bytes(value), **kwargs)


class ProgressView:
    """Failure of this optional pointer never cancels a committed execution."""
    def __init__(self, directory, writer=atomic_json):
        self.directory = Path(directory)
        self.writer = writer
        self.failures = []

    def write(self, value):
        try:
            self.writer(self.directory/'progress.json', value)
            return True
        except OSError as error:
            self.failures.append({'error':repr(error), 'active':value.get('active_execution')})
            return False


class Journal:
    """Immutable hash-chained critical ledger. Use one writer, never a display file."""
    def __init__(self, directory):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.sequence = 0
        self.digest = None
        self.latest = None
        for path in sorted(self.directory.glob('*.json')):
            blob = path.read_bytes()
            item = json.loads(blob)
            if (path.name != f'{self.sequence+1:08d}.json' or
                    item['sequence'] != self.sequence+1 or item['previous_sha256'] != self.digest):
                raise RuntimeError('ledger gap/corruption; manual accounting required')
            self.sequence += 1
            self.digest = hashlib.sha256(blob).hexdigest()
            self.latest = item

    def append(self, kind, payload):
        record = {'sequence':self.sequence+1, 'previous_sha256':self.digest,
                  'kind':kind, 'payload':payload}
        path = self.directory/f'{self.sequence+1:08d}.json'
        if path.exists():
            raise RuntimeError('ledger collision: single writer required')
        blob = json_bytes(record)
        atomic_bytes(path, blob)
        self.sequence += 1
        self.digest = hashlib.sha256(blob).hexdigest()
        self.latest = record
        return record


def unique_name(prefix):
    return prefix+'-'+uuid.uuid4().hex
