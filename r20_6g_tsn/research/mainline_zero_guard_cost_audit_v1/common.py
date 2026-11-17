import hashlib
import json
import os
from pathlib import Path
from time import monotonic
from ..mainline_behavior_repair_trial_v1.resource_guard import working_set

ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / 'r20_6g_tsn'
OUT = BASE / 'artifacts/mainline_zero_guard_cost_audit_v1'
RUN = BASE / 'artifacts/mainline_zero_guard_trial_v1'
PLAN = BASE / 'configs/mainline_zero_guard_cost_audit_v1.json'
PROTO = BASE / 'docs/MAINLINE_ZERO_GUARD_COST_AUDIT_V1_PROTOCOL.md'


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for part in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(part)
    return h.hexdigest()


def check(end):
    if monotonic() >= end:
        raise TimeoutError('fixed audit budget')
    if working_set(os.getpid()) > read(PLAN)['memory_bytes']:
        raise MemoryError('audit memory budget')
    if OUT.exists() and sum(p.stat().st_size for p in OUT.rglob('*') if p.is_file()) > read(PLAN)['output_bytes']:
        raise MemoryError('audit output budget')


def verify(entry, end):
    for path, expected in entry['bindings'].items():
        check(end)
        if sha(ROOT / path) != expected:
            raise ValueError('binding changed: ' + path)
    for path, expected in entry['external'].items():
        check(end)
        if sha(Path(path)) != expected:
            raise ValueError('external binding changed: ' + path)


def write(name, value):
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / name).open('x', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')


def events(cell):
    raw = (RUN / 'telemetry' / (cell + '.jsonl')).read_bytes()
    if not raw.endswith(b'\n'):
        raise ValueError('audit requires the reviewed complete journal tail')
    return [json.loads(line) for line in raw.splitlines()]


def seal(entry):
    files = sorted(p for p in OUT.rglob('*') if p.is_file())
    write('delivery_manifest.json', dict(bindings={**entry['bindings'], **{
        p.relative_to(ROOT).as_posix(): sha(p) for p in files
    }}, external=entry['external'], navigation_excluded='CURRENT_DELIVERY.md'))
