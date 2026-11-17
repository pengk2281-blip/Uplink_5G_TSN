from fractions import Fraction as F
import math
import numpy as np
from .core import difference,binary64_lower,replace_risk_rows
from ..mainline_behavior_repair_trial_v1.review import directions,intervals

def main():
    tests=[]
    def ok(name,v):assert v,name;tests.append(name)
    for label,b,a in [('identity',[0.,0.],[0.,0.]),('offset',[0.,0.],[1.,1.]),
                      ('tiny_up',[0.,0.],[0.,1e-17]),('tiny_down',[0.,0.],[1e-17,0.]),
                      ('ordinary',[1.,0.],[1.,.01])]:
        g=['1','0'];m=[True,True];p=difference(b,a,g,m)
        own=directions(b,a,dict(mask=m,guidance=g))
        for key,v in p.items():
            ok(label+'_'+key+'_direction',v['status']==own[key])
            ok(label+'_'+key+'_lower',F(v['value'])<=F(v['lower']))
        if label in ('tiny_up','ordinary'):ok(label+'_negative_preserved',all(v['value']<0 for v in p.values()))
        if label=='tiny_down':ok('positive_preserved',all(v['value']>0 for v in p.values()))
    ok('negative_underflow',binary64_lower(F(-1,10**400))==-np.nextafter(0.,1.))
    ok('positive_underflow_conservative',binary64_lower(F(1,10**400))==0.)
    ok('zero_exact',binary64_lower(F(0))==0.)
    for i,f in enumerate([F(1,3),F(-1,3),F(123456789,100000000),F(-123456789,100000000)]):
        ok('rational_directed_'+str(i),F(binary64_lower(f))<=f)
    # Same smooth mathematical target: two-action exact expression derivative.
    for x in (-1.,0.,1.):
        h=1e-5;p0=1/(1+math.exp(x));deriv=p0*(1-p0)
        lo=difference([0.,0.],[x-h,0.],['1','0'],[True,True])['expected']['value']
        hi=difference([0.,0.],[x+h,0.],['1','0'],[True,True])['expected']['value']
        ok('unchanged_target_derivative_'+str(x),abs((hi-lo)/(2*h)-deriv)<1e-8)
    original=np.array([3.,0.,0.,4.,5.,6.],dtype=np.float64)
    lay=dict(witness=[(0,0,0,1)],expected=[(0,0)],high=[(0,0)])
    meta=[dict(mask=[True,True],guidance=['1','0'])]
    updated,details=replace_risk_rows(original,lay,meta,np.array([[0.,0.]]),np.array([[0.,1e-17]]))
    ok('rows_shape_kept',updated.shape==original.shape)
    ok('original_not_mutated',np.array_equal(original,[3.,0.,0.,4.,5.,6.]))
    ok('nonrisk_rows_exact',np.array_equal(updated[[0,3,4,5]],original[[0,3,4,5]]))
    ok('hidden_risk_detected',all(updated[i]<0 for i in (1,2)))
    return dict(passed=True,count=len(tests),tests=tests,solver_calls=0,forwards=0,research_reads=0)
