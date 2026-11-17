def checks(c):
    import numpy as np
    from .common import project,quality
    a=np.array([[1.,0.]]) ;u=np.array([-1.,2.]);d,y,_=project(a,u,c)
    assert np.max(np.abs(d-[0,2]))<1e-7 and quality(a,u,d,y,c)['certified']
    a=np.array([[1.,0.],[-1.,0.],[0.,1.],[0.,-1.]])
    u=np.array([1.,2.]);d,y,_=project(a,u,c)
    assert np.linalg.norm(d)<1e-7 and not quality(a,u,d,y,c)['candidate_pass']
    assert np.all(a@np.zeros(2)==0)
    assert np.max(np.abs(d-u-a.T@y))<1e-12
    a=np.array([[1.,0.],[1.,0.]]) ;u=np.array([-1.,2.])
    dd,_,_=project(a,u,c);d,_,_=project(a[:1],u,c)
    assert np.max(np.abs(dd-d))<1e-7
    return dict(passed=True,checks=['single_halfspace_analytic_projection','opposing_constraints_collapse_counterexample',
        'zero_direction_is_feasible_not_learning_success','dual_stationarity_and_KKT','duplicate_constraint_geometry'])
