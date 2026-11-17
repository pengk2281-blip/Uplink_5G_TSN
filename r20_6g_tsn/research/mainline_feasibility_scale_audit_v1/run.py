"""Describe cached feasibility witnesses without re-solving or changing gates.

Run from the repository root with PYTHONDONTWRITEBYTECODE=1. The diagnostic
1e-9 coefficient bin is descriptive only. All decisions remain the sealed v1
decisions; this module neither imports a solver nor executes a learned policy.
"""
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np


REPO = Path(__file__).resolve().parents[3]
ROOT = REPO / 'r20_6g_tsn'
OLD = ROOT / 'artifacts/mainline_repair_feasibility_v1'
PAIRS = ROOT / 'artifacts/mainline_pair_direction_v1'
OUT = ROOT / 'artifacts/mainline_feasibility_scale_audit_v1'
PLAN = ROOT / 'docs/MAINLINE_EVIDENCE_COMPLETION_NEXT_STEP_20261008.md'


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write(path, data):
    with path.open('x', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
        f.write('\n')


def main():
    start = time.monotonic()
    assert not OUT.exists(), 'Audit is single-use; preserve prior results.'
    config_path = ROOT / 'configs/mainline_repair_feasibility_v1.json'
    config = read(config_path)
    tolerance = config['engineering_tolerance']['absolute']
    assert tolerance == 1e-10
    inputs = {config_path, OLD / 'RESULTS.md', OLD / 'decision.json',
              OLD / 'review.json', OLD / 'review_coverage.json',
              OLD / 'completion.json', OLD / 'evidence_manifest.json',
              ROOT / 'research/mainline_repair_feasibility/worker.py',
              ROOT / 'research/mainline_repair_feasibility/common.py', PLAN,
              Path(__file__), Path(__file__).with_name('__init__.py')}
    cell_paths = []
    for variant in config['variants']:
        for seed in config['seeds']:
            for cp in config['checkpoints']:
                cell = f'{variant}_seed{seed}_cp{cp}'
                path = OLD / 'cells' / f'{cell}.json'
                info = read(path)
                jac = PAIRS / 'jacobians' / f"{info['position']}.npy"
                vector = OLD / 'vectors' / f'{cell}.npz'
                inputs.update((path, jac, vector))
                cell_paths.append((cell, info, jac, vector))
    before = {p.relative_to(REPO).as_posix(): digest(p) for p in sorted(inputs)}
    output = []
    for cell, info, jac, vector in cell_paths:
        assert time.monotonic() - start < 60, 'Read-only audit time limit exceeded.'
        J = np.load(jac, mmap_mode='r', allow_pickle=False)
        assert J.shape == (2996, 2305)
        norms = np.linalg.norm(J, axis=1)
        nz = np.abs(J[J != 0.])
        with np.load(vector, allow_pickle=False) as z:
            E = z['E']
            assert E.shape == (2996,) and E.dtype == np.dtype(bool)
            assert np.array_equal(norms, z['J_norms'])
            row = dict(cell=cell, sealed_classification=info['classification'],
                       J_norm_min=float(norms.min()), J_norm_max=float(norms.max()),
                       J_norm_range_ratio=float(norms.max() / norms.min()),
                       nonzero_abs_min=float(nz.min()),
                       descriptive_coefficient_le_1e_9=int(np.count_nonzero(nz <= 1e-9)),
                       errors=int(E.sum()), has_returned_primal='primal_d' in z)
            if 'primal_d' in z:
                d = z['primal_d']
                jd = J @ d
                raw = jd - np.where(E, norms, 0.)
                normalized = jd / norms - E.astype(float)
                bad = normalized < -tolerance
                assert math.isclose(float(np.linalg.norm(d)), info['primal']['point_norm'], rel_tol=1e-12)
                row.update(point_norm=float(np.linalg.norm(d)),
                           diagnostic_normalized_bad_rows=int(bad.sum()),
                           diagnostic_bad_but_raw_within_tolerance=int(np.count_nonzero(bad & (raw >= -tolerance))),
                           diagnostic_raw_min=float(raw.min()),
                           sealed_rho_point_estimate=info['primal']['rho_point_estimate'])
                if np.any(bad):
                    i = int(np.argmin(normalized))
                    dot = math.fsum(float(a) * float(b) for a, b in zip(J[i], d))
                    row['worst_numpy_row_checked_with_math_fsum'] = dict(
                        pair_index=i, in_E=bool(E[i]), J_norm=float(norms[i]),
                        raw_slack=dot - (float(norms[i]) if E[i] else 0.),
                        normalized_slack=dot / float(norms[i]) - float(E[i]),
                        uses_original_stored_row_norm=True,
                        does_not_replace_sealed_full_independent_review=True)
            output.append(row)
    after = {p.relative_to(REPO).as_posix(): digest(p) for p in sorted(inputs)}
    assert before == after, 'An input changed during the read-only audit.'
    assert len(output) == 18
    report = dict(
        kind='read_only_cached_formulation_audit_not_new_feasibility_run',
        cells=output, cells_audited=18, cached_primal_points=17,
        matrix_vector_products=17, source_hashes_unchanged=True,
        diagnostic_normalized_bad_rows=sum(r.get('diagnostic_normalized_bad_rows', 0) for r in output),
        diagnostic_bad_but_raw_within_tolerance=sum(r.get('diagnostic_bad_but_raw_within_tolerance', 0) for r in output),
        counts_are_numpy_diagnostics_not_new_admission_decisions=True,
        original_independent_review_keeps_authority=True,
        observed_solver_rows='raw -J and raw g_total',
        observed_acceptance='Jd/row_norm and g_dot_d/gradient_norm',
        mathematical_equivalence_only_in_exact_arithmetic=True,
        scaling_as_unique_cause_proven=False,
        conditioning_number_computed=False,
        small_coefficients_dropped_by_engine_confirmed=False,
        solver_calls=0, policy_forwards=0, autograd_calls=0,
        environment_replays=0, exact_O_calls=0, parameter_updates=0,
        optimizer_step_calls=0, checkpoint_saves=0, certification_semantic_reads=0,
        first_gate_passed=False, second_gate_permission=False, training_permission=False,
        original_G8=False, G8_claims_closure=True,
        scope='Only consumed inputs checked; not a fresh audit of all historical seals.',
        seconds=time.monotonic() - start,
    )
    OUT.mkdir(parents=True)
    write(OUT / 'audit.json', report)
    write(OUT / 'evidence_manifest.json', dict(input_files=before,
          files={(OUT / 'audit.json').relative_to(REPO).as_posix(): digest(OUT / 'audit.json')},
          original_artifact_changes=0, solver_calls=0))
    assert sum(p.stat().st_size for p in OUT.iterdir()) < 65536
    print(json.dumps({k: report[k] for k in ('cells_audited', 'cached_primal_points',
          'diagnostic_normalized_bad_rows', 'diagnostic_bad_but_raw_within_tolerance',
          'source_hashes_unchanged', 'solver_calls', 'first_gate_passed', 'seconds')}, ensure_ascii=False))


if __name__ == '__main__':
    main()
