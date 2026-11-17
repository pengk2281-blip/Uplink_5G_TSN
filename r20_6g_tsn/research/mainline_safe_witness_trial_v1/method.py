"""Fixed epigraph formulation; original policy constraints remain separate."""
import math
import numpy as np


def interior_start(start,guard):
    u=np.asarray(start,dtype=np.float64)* (math.sqrt(1-2*guard)/float(np.linalg.norm(start)))
    assert .0025<float(np.dot(u,u))<1-guard
    return u


def scales(values,J,guard):
    assert values.ndim==1 and J.shape[0]==len(values) and np.isfinite(J).all()
    sigma=np.maximum(np.maximum(np.linalg.norm(J,axis=1),np.abs(values)),guard)
    assert np.isfinite(sigma).all() and (sigma>0).all()
    sigma.setflags(write=False);return sigma


def lift_values(c,slack,sigma):
    out=np.asarray(c,dtype=np.float64).copy()
    out[:-2]=out[:-2]/sigma[:-2]+slack
    return out


def lift_J(J,sigma):
    out=np.zeros((len(sigma),J.shape[1]+1),dtype=np.float64)
    out[:-2,:-1]=J[:-2]/sigma[:-2,None];out[:-2,-1]=1.
    out[-2:,:-1]=J[-2:]
    return out


def stage_record(raw):
    return dict(success=bool(raw.success),status=int(raw.status),message=str(raw.message),
        iterations=int(raw.nit),function_evaluations=int(raw.nfev),jacobian_evaluations=int(raw.njev),objective=float(raw.fun))


def restoration_permission(raw,slack,ftol,old_full,signed_full,upper_guarded):
    return bool(raw.success and 0<=slack<=ftol and np.all(old_full>=0) and np.all(signed_full>=0) and upper_guarded>-10*ftol)
