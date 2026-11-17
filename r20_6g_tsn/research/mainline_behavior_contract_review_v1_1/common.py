from pathlib import Path
from time import monotonic
import json
from ..mainline_behavior_contract_review_20261008.common import ROOT, BASE, PARENT, BOUND, SORT, read, sha, rows

OLD = BASE / 'artifacts/mainline_behavior_contract_review_20261008'
OUT = BASE / 'artifacts/mainline_behavior_contract_review_v1_1'
CONFIG = BASE / 'configs/mainline_behavior_contract_review_v1_1.json'
PROTO = BASE / 'docs/MAINLINE_BEHAVIOR_CONTRACT_REVIEW_V1_1_PROTOCOL.md'


def write(name, value):
    p = OUT / name
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open('x', encoding='utf-8') as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write('\n')


def write_rows(name, values):
    import gzip
    p = OUT / name
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open('xb') as raw, gzip.GzipFile(fileobj=raw, mode='wb', mtime=0) as f:
        for row in values:
            f.write((json.dumps(row, ensure_ascii=False, separators=(',', ':'), allow_nan=False) + '\n').encode())


def deadline(end):
    if monotonic() >= end:
        raise TimeoutError('frozen worker deadline reached')


def checked_bindings(bindings, end):
    for p, h in bindings.items():
        deadline(end)
        if sha(ROOT / p) != h:
            raise AssertionError('binding mismatch: ' + p)


def cell_names(cfg):
    return [f'{v}_seed{s}_cp{cp}' for cp in cfg['checkpoints'] for v in cfg['variants'] for s in cfg['seeds']]
