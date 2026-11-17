import sys
import time
import warnings
from .common import *


def lp(c, **kwargs):
    from scipy.optimize import linprog
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        answer = linprog(c, method='highs', **kwargs)
    info = dict(status=int(answer.status), success=bool(answer.success), message=str(answer.message),
                iterations=int(answer.nit), warnings=[str(w.message) for w in caught])
    return answer, info


def solve(J, g, delta, E, config, deadline):
    primal_calls = dual_calls = 0; norms = np.linalg.norm(J, axis=1)
    result = dict(classification=None, primal_solver=None, dual_solver=None, primal=None, dual=None,
                  exact_conflict_pair=None, radius=float(np.linalg.norm(delta)), active_columns=int(len(active_columns(J,g))))
    vectors = {}
    exact_zero_rows = ~np.any(J != 0., axis=1)
    if np.any(E & exact_zero_rows):
        result['classification'] = 'certified_infeasible_zero_error_J'
        result['zero_error_pairs'] = np.flatnonzero(E & exact_zero_rows).tolist()
    elif np.any((norms == 0) & ~exact_zero_rows) or not np.isfinite(norms).all():
        result['classification'] = 'blocked_J_norm_underflow_or_nonfinite'
    elif np.any(g != 0) and np.linalg.norm(g) == 0:
        result['classification'] = 'blocked_objective_norm_underflow'
    elif result['radius'] == 0:
        result['classification'] = 'blocked_zero_Adam_radius'
    elif not np.any(E):
        result['classification'] = 'no_protected_error_to_correct'
    else:
        opposite = exact_opposite(J,E)
        if opposite:
            y = np.zeros(len(J)); y[opposite] = 1.
            dm,clean,eta = dual_metrics(J,g,E,y,0.)
            assert dm['exact_infeasible']
            result.update(classification='certified_infeasible_exact_opposite_pairs', exact_conflict_pair=opposite, dual=dm)
            vectors.update(raw_dual_y=y,raw_dual_eta=np.array([0.]),dual_y=clean,dual_eta=np.array([eta]))
        else:
            active = active_columns(J,g)
            matrix = np.vstack((-J[:,active], g[active]))
            bounds = np.zeros(len(J)+1); bounds[:len(J)][E] = -norms[E]
            options = dict(config['solver_options']); options['time_limit'] = max(.001,min(
                config['primal_solver_seconds'],deadline-time.monotonic()-.5))
            answer,info = lp(np.zeros(len(active)),A_ub=matrix,b_ub=bounds,bounds=(None,None),options=options)
            primal_calls += 1; result['primal_solver'] = info
            if answer.x is not None and np.isfinite(answer.x).all():
                d = np.zeros(J.shape[1]); d[active] = answer.x
                pm,_ = primal_metrics(J,g,E,d,config); result['primal'] = pm; vectors['primal_d'] = d
                if pm['positive_rho_resolved']:
                    result['classification'] = 'numerically_feasible_positive_rho'
            if result['classification'] is None and time.monotonic() < deadline-.5:
                # Nonnegative y with weighted error mass 1; objective is only feasibility.
                eq = np.vstack((matrix.T, np.r_[np.where(E,norms,0.),0.]))
                target = np.zeros(len(active)+1); target[-1] = 1.
                options = dict(config['solver_options']); options['time_limit'] = max(.001,deadline-time.monotonic()-.5)
                dual,di = lp(np.zeros(len(J)+1),A_eq=eq,b_eq=target,bounds=(0,None),options=options)
                dual_calls += 1; result['dual_solver'] = di
                if dual.x is not None and np.isfinite(dual.x).all():
                    raw_y,raw_eta = dual.x[:-1],float(dual.x[-1])
                    dm,y,eta = dual_metrics(J,g,E,raw_y,raw_eta); result['dual'] = dm
                    vectors.update(raw_dual_y=raw_y,raw_dual_eta=np.array([raw_eta]),dual_y=y,dual_eta=np.array([eta]))
                    if dm['exact_infeasible']:
                        result['classification'] = 'certified_infeasible_exact_dual_null'
                    elif dm['conservative_rho_upper_bound'] is not None and dm['conservative_rho_upper_bound'] <= config['positive_rho_numerically_unresolved_at_or_below']:
                        result['classification'] = 'blocked_near_zero_rho_upper_bound'
            if result['classification'] is None:
                result['classification'] = 'blocked_no_verified_feasibility_certificate'
    result['primal_LP_calls'] = primal_calls; result['dual_LP_calls'] = dual_calls
    return result, vectors


def main():
    cell = sys.argv[1]; start = time.monotonic(); config = read(CONFIG)
    deadline = min(start+config['seconds_per_cell']-.5,float(sys.argv[2]))
    J,g,delta,oldrows,E,reasons,old,pos = load_cell(cell)
    result,vectors = solve(J,g,delta,E,config,deadline)
    records=[]; norms=np.linalg.norm(J,axis=1)
    jd=J@vectors['primal_d'] if 'primal_d' in vectors else None
    for i,r in enumerate(oldrows):
        records.append(dict(cell=cell,pair_index=i,config=r['config'],record_index=r['record_index'],global_index=r['global_index'],
            input_hash=r['input_hash'],critical=r['critical'],region=r['region'],G_gap=r['G_gap'],
            teacher_index=r['teacher_index'],competitor_index=r['competitor_index'],margin_before=r['margin_before'],
            before_choice=r['before_choice'],in_E=bool(E[i]),error_reason=reasons[i],J_norm=float(norms[i]),
            exact_conflict_member=bool(result['exact_conflict_pair'] is not None and i in result['exact_conflict_pair']),
            primal_J_dot=None if jd is None else float(jd[i]),
            dual_weight=None if 'dual_y' not in vectors else float(vectors['dual_y'][i])))
    vectors['E']=E;vectors['J_norms']=norms
    save(f'vectors/{cell}.npz',**vectors);write_rows(f'rows/{cell}.jsonl.gz',records)
    assert time.monotonic() < deadline, 'Per-cell wall-clock exhausted'
    result.update(cell=cell,position=pos,original_update=old['original_update'],errors=int(E.sum()),pairs=len(E),
        groups=aggregate(records),seconds=time.monotonic()-start,complete=True,final_repair_candidate=False,
        primal_vector_must_not_be_applied_to_policy=True,training_permission=False,original_G8=False)
    write(f'cells/{cell}.json',result)
    print(cell,result['classification'],'errors',result['errors'],flush=True)


if __name__=='__main__':
    main()
