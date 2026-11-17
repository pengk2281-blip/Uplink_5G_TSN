def checks(c):
    import numpy as np
    from scipy.optimize import nnls
    from .common import quality,objectives
    def solve(a,u):
        y,_=nnls(a.T,-u,maxiter=3*len(a));return u+a.T@y,y
    a=np.array([[1.,0.]]) ;u=np.array([-1.,2.]);d,y=solve(a,u)
    assert np.max(np.abs(d-[0,2]))<1e-10 and quality(a,u,d,y,c)['certified']
    a=np.array([[1.,0.],[-1.,0.],[0.,1.],[0.,-1.]]) ;u=np.array([1.,2.]);d,y=solve(a,u)
    assert np.linalg.norm(d)<1e-10 and not quality(a,u,d,y,c)['candidate_pass']
    a=np.array([[1.,0.],[1.,0.],[-1.,0.]]) ;u=np.array([-1.,2.]);d,y=solve(a,u)
    assert np.max(np.abs(d-[0,2]))<1e-10
    yy=np.array([.2,.3,.4]);lhs=.5*float(np.linalg.norm(a.T@yy+u)**2);rhs=.5*float(np.linalg.norm(a.T@yy)**2)+float((a@u)@yy)+.5*float(u@u)
    assert abs(lhs-rhs)<1e-10 and objectives(a,u,d,y)['gap_identity_residual']<1e-10
    a=np.array([[1.,0.]]);u=np.array([-1.,2.]);y=np.zeros(1);d=u.copy()
    assert not quality(a,u,d,y,c)['certified']
    return dict(passed=True,checks=['analytic_single_halfspace','opposed_constraints_zero_counterexample',
        'duplicate_underdetermined_NNLS','exact_QP_NNLS_equivalence_and_gap','same_gate_rejects_violation'])
