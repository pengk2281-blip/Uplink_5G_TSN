from pathlib import Path
import hashlib
import json
from time import monotonic

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / 'r20_6g_tsn/artifacts/mainline_behavior_repair_compute_audit_v1'
CONFIG = ROOT / 'r20_6g_tsn/configs/mainline_behavior_repair_compute_audit_v1.json'
PROTO = ROOT / 'r20_6g_tsn/docs/MAINLINE_BEHAVIOR_REPAIR_COMPUTE_AUDIT_V1_PROTOCOL.md'


def read(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))


def sha(p):
    h = hashlib.sha256()
    with p.open('rb') as stream:
        for block in iter(lambda: stream.read(1048576), b''):
            h.update(block)
    return h.hexdigest()


def verify(bindings, external):
    errors = [p for p, h in bindings.items() if not (ROOT / p).is_file() or sha(ROOT / p) != h]
    errors += [p for p, h in external.items() if not Path(p).is_file() or sha(Path(p)) != h]
    if errors:
        raise AssertionError('Binding mismatch: ' + repr(errors[:5]))


def write(name, value):
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / name).open('x', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')


def expired(end):
    if monotonic() >= end:
        raise TimeoutError('static audit budget exhausted; no retry')
