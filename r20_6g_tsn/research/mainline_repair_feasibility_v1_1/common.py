from ..mainline_repair_feasibility.common import (
    REPO, ROOT, SOURCE, BOUNDARY, read, sha, read_rows, error_reason,
    load_cell, exact_opposite, active_columns, primal_metrics, dual_metrics,
    aggregate, np, math, Fraction,
)
import gzip
import json
from pathlib import Path

PREVIOUS = ROOT / 'artifacts/mainline_repair_feasibility_v1'
OUT = ROOT / 'artifacts/mainline_repair_feasibility_v1_1'
CONFIG = ROOT / 'configs/mainline_repair_feasibility_v1_1.json'
PROTOCOL = ROOT / 'docs/MAINLINE_REPAIR_FEASIBILITY_V1_1_PROTOCOL.md'


def write(name, value):
    path = OUT / name
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as f:
        json.dump(value, f, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        f.write('\n')


def save(name, **arrays):
    path = OUT / name
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('xb') as f:
        np.savez_compressed(f, **arrays)


def write_rows(name, records):
    path = OUT / name
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('xb') as raw, gzip.GzipFile(fileobj=raw, mode='wb', mtime=0) as f:
        for row in records:
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(',', ':'),
                               allow_nan=False).encode('utf-8') + b'\n')


def check_bindings():
    entry = read(OUT / 'entry.json')
    bad = [p for p, h in entry['bindings'].items() if sha(REPO / p) != h]
    bad += [p for p, h in entry['external'].items() if sha(Path(p)) != h]
    assert not bad, bad


def normalized_problem(J, g, E):
    """Positive row scaling only; keep every exactly active original column."""
    norms = np.linalg.norm(J, axis=1)
    gn = float(np.linalg.norm(g))
    active = active_columns(J, g)
    A = np.divide(J[:, active], norms[:, None], out=np.zeros((len(J), len(active))),
                  where=norms[:, None] != 0.)
    objective_present = bool(np.any(g != 0.))
    matrix = -A
    rhs = -E.astype(float)
    if objective_present:
        matrix = np.vstack((matrix, g[active] / gn))
        rhs = np.r_[rhs, 0.]
    return matrix, rhs, active, norms, gn, objective_present


def inverse_dual(normalized_y, normalized_eta, norms, gn, objective_present):
    # Zero non-error J rows are redundant. Their multipliers map to zero.
    y = np.divide(normalized_y, norms, out=np.zeros_like(normalized_y), where=norms != 0.)
    eta = float(normalized_eta / gn) if objective_present else 0.
    return y, eta
