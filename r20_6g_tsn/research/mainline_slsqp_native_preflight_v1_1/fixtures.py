import numpy as np


def make(name):
    eq=[];ineq=[];bounds=None;x0=np.zeros(2);goal=np.array([1.,-2.]);expected=goal.copy()
    if name=='bounds':goal=np.array([2.,-2.]);bounds=[(0.,1.),(-1.,2.)];expected=np.array([1.,-1.])
    elif name=='equality':goal=np.array([2.,0.]);eq=[(np.array([[1.,1.]]),np.array([-1.]))];expected=np.array([1.5,-.5])
    elif name in ('inequality','redundant'):
        goal=np.zeros(2);A=np.array([[1.,1.],[1.,0.],[0.,1.]]);b=np.array([-1.,0.,0.])
        if name=='redundant':A=np.vstack([A,A[0]]);b=np.r_[b,b[0]]
        ineq=[(A,b)];expected=np.array([.5,.5])
    elif name=='mixed':
        x0=np.zeros(3);goal=np.array([1.,2.,-1.]);expected=np.array([7/6,7/6,-4/3])
        eq=[(np.ones((1,3)),np.array([-1.]))];ineq=[(np.array([[1.,-1.,0.]]),np.zeros(1))]
    elif name=='disk':goal=np.array([2.,0.]);expected=np.array([1.,0.])
    elif name=='infeasible':
        x0=np.zeros(1);goal=np.zeros(1);ineq=[(np.array([[1.],[-1.]]),np.array([-1.,0.]))];expected=None
    elif name!='unconstrained':raise ValueError(name)
    cons=[]
    for kind,items in [('eq',eq),('ineq',ineq)]:
        for A,b in items:
            cons.append(dict(type=kind,fun=lambda x,A=A,b=b:A@x+b,jac=lambda x,A=A:A))
    if name=='disk':cons=[dict(type='ineq',fun=lambda x:np.array([1.-x@x]),jac=lambda x:np.array([-2*x]))]
    return dict(x0=x0,goal=goal,expected=expected,bounds=bounds,constraints=cons)


def raw_args():
    n=2
    return [0,0,np.zeros(n),np.full(n,np.nan),np.full(n,np.nan),0.,np.zeros(0),np.zeros(n+1),
            np.zeros((1,n+1)),np.array(1e-9),np.array(19,dtype=np.int64),np.array(0,dtype=np.int64),
            np.zeros(1),np.zeros(1),*[np.array(0.) for _ in range(10)],*[np.array(0,dtype=np.int64) for _ in range(8)]]
