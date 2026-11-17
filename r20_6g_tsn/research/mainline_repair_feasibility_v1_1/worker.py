import sys
import time
from ..mainline_repair_feasibility.worker import lp
from .common import *


def solve(J, g, delta, E, config, deadline):
    norms = np.linalg.norm(J, axis=1)
    gn = float(np.linalg.norm(g))
    result = dict(classification=None, primal_solver=None, dual_solver=None, primal=None, dual=None,
                  exact_conflict_pair=None, radius=float(np.linalg.norm(delta)),
                  active_columns=int(len(active_columns(J, g))),
                  objective_row_present=bool(np.any(g != 0.)), gradient_norm=gn,
                  dual_origin=None, primal_LP_calls=0, dual_LP_calls=0)
    vectors = {}
    zeros = ~np.any(J != 0., axis=1)
    if np.any(E & zeros):
        result.update(classification='certified_infeasible_zero_error_J',
                      zero_error_pairs=np.flatnonzero(E & zeros).tolist())
    elif np.any((norms == 0) & ~zeros) or not np.isfinite(norms).all():
        result['classification'] = 'blocked_J_norm_underflow_or_nonfinite'
    elif np.any(g != 0.) and (gn == 0. or not math.isfinite(gn)):
        result['classification'] = 'blocked_objective_norm_underflow'
    elif result['radius'] == 0.:
        result['classification'] = 'blocked_zero_Adam_radius'
    elif not np.any(E):
        result['classification'] = 'no_protected_error_to_correct'
    elif deadline - time.monotonic() <= .5:
        result['classification'] = 'blocked_time_before_solver'
    else:
        opposite = exact_opposite(J, E)
        if opposite:
            y = np.zeros(len(J)); y[opposite] = 1.
            dm, clean, eta = dual_metrics(J, g, E, y, 0.)
            assert dm['exact_infeasible']
            result.update(classification='certified_infeasible_exact_opposite_pairs',
                          exact_conflict_pair=opposite, dual=dm, dual_origin='original_exact_opposite')
            vectors.update(raw_dual_y=y, raw_dual_eta=np.array([0.]),
                           dual_y=clean, dual_eta=np.array([eta]))
        else:
            matrix, rhs, active, norms, gn, present = normalized_problem(J, g, E)
            # No thresholding of small entries; detect any division underflow.
            original = np.vstack((-J[:, active], g[active])) if present else -J[:, active]
            lost = (original != 0.) & (matrix == 0.)
            result['normalization_lost_nonzero_entries'] = int(np.count_nonzero(lost))
            if np.any(lost) or not np.isfinite(matrix).all():
                result['classification'] = 'blocked_normalization_underflow_or_nonfinite'
            else:
                options = dict(config['solver_options'])
                options['time_limit'] = max(.001, min(config['primal_solver_seconds'],
                                                     deadline - time.monotonic() - .5))
                answer, info = lp(np.zeros(len(active)), A_ub=matrix, b_ub=rhs,
                                  bounds=(None, None), options=options)
                result['primal_LP_calls'] += 1
                result['primal_solver'] = info
                if answer.x is not None and np.isfinite(answer.x).all():
                    d = np.zeros(J.shape[1]); d[active] = answer.x
                    pm, _ = primal_metrics(J, g, E, d, config)
                    result['primal'] = pm; vectors['primal_d'] = d
                    if pm['positive_rho_resolved']:
                        result['classification'] = 'numerically_feasible_positive_rho'
                if result['classification'] is None and time.monotonic() < deadline - .5:
                    mass = np.r_[E.astype(float), 0.] if present else E.astype(float)
                    eq = np.vstack((matrix.T, mass))
                    target = np.zeros(len(active) + 1); target[-1] = 1.
                    options = dict(config['solver_options'])
                    options['time_limit'] = max(.001, deadline - time.monotonic() - .5)
                    answer, info = lp(np.zeros(len(rhs)), A_eq=eq, b_eq=target,
                                      bounds=(0, None), options=options)
                    result['dual_LP_calls'] += 1; result['dual_solver'] = info
                    if answer.x is not None and np.isfinite(answer.x).all():
                        ny = answer.x[:len(J)]
                        ne = float(answer.x[-1]) if present else 0.
                        ry, re = inverse_dual(ny, ne, norms, gn, present)
                        dm, y, eta = dual_metrics(J, g, E, ry, re)
                        result.update(dual=dm, dual_origin='normalized_LP_mapped_to_original')
                        vectors.update(normalized_raw_dual_y=ny, normalized_raw_dual_eta=np.array([ne]),
                                       raw_dual_y=ry, raw_dual_eta=np.array([re]), dual_y=y,
                                       dual_eta=np.array([eta]))
                        if dm['exact_infeasible']:
                            result['classification'] = 'certified_infeasible_exact_dual_null'
                        elif dm['conservative_rho_upper_bound'] is not None and dm['conservative_rho_upper_bound'] <= config['positive_rho_numerically_unresolved_at_or_below']:
                            result['classification'] = 'blocked_near_zero_rho_upper_bound'
                if result['classification'] is None:
                    result['classification'] = 'blocked_no_verified_feasibility_certificate'
    return result, vectors


def main():
    cell = sys.argv[1]; start = time.monotonic(); config = read(CONFIG)
    deadline = min(start + config['seconds_per_cell'] - .5, float(sys.argv[2]))
    J, g, delta, oldrows, E, reasons, old, pos = load_cell(cell)
    result, vectors = solve(J, g, delta, E, config, deadline)
    norms = np.linalg.norm(J, axis=1)
    jd = J @ vectors['primal_d'] if 'primal_d' in vectors else None
    rows = []
    for i, r in enumerate(oldrows):
        rows.append(dict(cell=cell, pair_index=i, config=r['config'], record_index=r['record_index'],
            global_index=r['global_index'], input_hash=r['input_hash'], critical=r['critical'],
            region=r['region'], G_gap=r['G_gap'], teacher_index=r['teacher_index'],
            competitor_index=r['competitor_index'], margin_before=r['margin_before'],
            before_choice=r['before_choice'], in_E=bool(E[i]), error_reason=reasons[i],
            J_norm=float(norms[i]), exact_conflict_member=bool(result['exact_conflict_pair'] is not None
                and i in result['exact_conflict_pair']),
            primal_J_dot=None if jd is None else float(jd[i]),
            dual_weight=None if 'dual_y' not in vectors else float(vectors['dual_y'][i])))
    vectors.update(E=E, J_norms=norms, objective_scale=np.array([result['gradient_norm']]))
    save(f'vectors/{cell}.npz', **vectors); write_rows(f'rows/{cell}.jsonl.gz', rows)
    assert time.monotonic() < deadline, 'Per-cell wall-clock exhausted'
    result.update(cell=cell, position=pos, original_update=old['original_update'], errors=int(E.sum()),
                  pairs=len(E), groups=aggregate(rows), seconds=time.monotonic() - start, complete=True,
                  final_repair_candidate=False, primal_vector_must_not_be_applied_to_policy=True,
                  training_permission=False, original_G8=False)
    write(f'cells/{cell}.json', result)
    print(cell, result['classification'], 'errors', result['errors'], flush=True)


if __name__ == '__main__':
    main()
