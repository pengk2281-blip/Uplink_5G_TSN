"""Deterministic synthetic boundary cases; no original J or policy imported."""
import time
from .common import np, read, CONFIG, error_reason, active_columns, exact_opposite, dual_metrics
from .worker import solve


def checks():
    c=read(CONFIG); total_primal=total_dual=0
    def run(J,g,E):
        nonlocal total_primal,total_dual
        answer,_=solve(np.asarray(J,dtype=float),np.asarray(g,dtype=float),
            np.ones(len(g)),np.asarray(E,dtype=bool),c,time.monotonic()+10)
        total_primal+=answer['primal_LP_calls'];total_dual+=answer['dual_LP_calls']
        return answer
    feasible=run([[1,0],[0,1]],[-1,-1],[True,False])
    assert feasible['classification']=='numerically_feasible_positive_rho'
    opposite=run([[1],[-1]],[0],[True,False])
    assert opposite['classification']=='certified_infeasible_exact_opposite_pairs'
    objective=run([[1]],[1],[True])
    assert objective['classification']=='certified_infeasible_exact_dual_null'
    near=run([[1,0],[-1,1e-5]],[0,0],[True,False])
    assert near['classification']=='numerically_feasible_positive_rho'
    assert exact_opposite(np.array([[1,0],[-1,1e-5]]),np.array([True,False])) is None
    assert active_columns(np.array([[1.,1e-20,0.]]),np.array([0.,0.,1e-25])).tolist()==[0,1,2]
    assert error_reason(-1e-16,0,1)=='negative_margin'
    assert error_reason(0.,0,1) is None and error_reason(0.,1,1)=='wrong_exact_tie'
    zero=run([[0]],[0],[True]);assert zero['classification']=='certified_infeasible_zero_error_J'
    underflow=run([[1e-300]],[0],[True]);assert underflow['classification']=='blocked_J_norm_underflow_or_nonfinite'
    dm,_,_=dual_metrics(np.array([[1.,0.],[-1.,1e-8]]),np.zeros(2),
                       np.array([True,False]),np.ones(2),0.)
    assert not dm['exact_infeasible'] and dm['conservative_rho_upper_bound']>=1e-8
    return dict(passed=True,synthetic_cases=9,synthetic_primal_LP_calls=total_primal,
        synthetic_dual_LP_calls=total_dual,primal_feasible_checked=True,exact_conflict_checked=True,
        objective_conflict_checked=True,nearly_opposite_not_infeasible=True,tiny_columns_retained=True,
        exact_tie_unchanged=True,norm_underflow_not_certified_infeasible=True,
        original_policy_forwards=0,autograd_calls=0,original_data_reads=0)
