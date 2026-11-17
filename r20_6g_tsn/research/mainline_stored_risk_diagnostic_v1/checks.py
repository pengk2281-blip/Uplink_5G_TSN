from fractions import Fraction as F
import numpy as np
import torch
from ..mainline_behavior_repair_design_v1.numeric_spec import compare,greedy,binary_weight_risks
from ..mainline_behavior_repair_design_v1.gate_spec import displacement_safe
from ..mainline_behavior_repair_trial_v1.review import directions,scalar
from .common import classify_risk

def check():
    checks=[]
    def ok(name,value):
        assert value,name
        checks.append(name)
    meta=dict(mask=[True,True],guidance=['1','0'],deadlines={1:1,2:2},actions=[1,2])
    for label,old,new in [('same',[0.,0.],[0.,0.]),('shift',[0.,0.],[1.,1.]),
                          ('tiny_up',[0.,0.],[0.,1e-17]),('down',[0.,0.],[1e-17,0.]),
                          ('greedy_same_risk_up',[1.,0.],[1.,.01])]:
        p=compare(old,new,meta['guidance'],meta['mask']);q=directions(old,new,meta)
        ok(label+'_independent_direction',all(p[k]['status']==q[k] for k in q))
        if label in ('same','shift'):ok(label+'_identity',all(v=='IDENTITY' for v in q.values()))
        if label in ('tiny_up','greedy_same_risk_up'):ok(label+'_true_increase',all(v=='CERTIFIED_INCREASE' for v in q.values()))
        if label=='down':ok('tiny_down',all(v=='CERTIFIED_NONINCREASE' for v in q.values()))
    old=torch.tensor([0.,0.],dtype=torch.float64);new=torch.tensor([0.,1e-17],dtype=torch.float64)
    bw=old.softmax(-1).numpy();aw=new.softmax(-1).numpy()
    ok('binary_rounded_identity',np.array_equal(bw,aw))
    ok('float_zero_can_hide_real_risk',(bw[1]-aw[1])==0 and directions(old.tolist(),new.tolist(),meta)['high']=='CERTIFIED_INCREASE')
    for label,z in [('tie',[0.,0.]),('no_tolerance',[0.,1e-17]),('greedy_correct',[1.,0.])]:
        a,r=greedy(z,meta['guidance'],meta['mask'],[(1,1),(2,2)])
        aa,rr,be,bh=scalar(z,torch.tensor(z,dtype=torch.float64).softmax(-1).numpy(),meta)
        ok(label+'_argmax',a==aa and r==rr)
        if label=='no_tolerance':ok('no_added_tie_tolerance',a==1 and r==1)
    ok('actual_norm_exact_upper',not displacement_safe([0.],[1.0000000000000002],[1.]))
    ok('actual_norm_exact_lower',not displacement_safe([0.],[.01],[1.]))
    ok('genuine_class',classify_risk('IDENTITY',False,'CERTIFIED_INCREASE',False)=='GENUINE_STORED_RISK_INCREASE')
    ok('binary_genuine_class',classify_risk('IDENTITY',False,'IDENTITY',True)=='GENUINE_STORED_RISK_INCREASE')
    ok('domain_class',classify_risk('CERTIFIED_INCREASE',False,'IDENTITY',False)=='PROXY_EVALUATION_DOMAIN_DIFFERENCE')
    ok('false_class',classify_risk('IDENTITY',False,'IDENTITY',False)=='FLOAT_REDUCTION_FALSE_NEGATIVE')
    ok('unresolved_class',classify_risk('UNRESOLVED_REJECT',False,'IDENTITY',False)=='UNRESOLVED')
    single=dict(mask=[True,False],guidance=['1','0'],deadlines={1:1,2:2},actions=[1,2])
    zz=[0.,float('-inf')];ww=[1.,0.]
    ok('single_candidate',scalar(zz,ww,single)[0]==0 and all(v=='IDENTITY' for v in directions(zz,zz,single).values()))
    br=binary_weight_risks([.25,.25],meta['guidance'],meta['mask'])
    ok('binary_exact_normalization',br['expected']==br['high']==F(1,2))
    return dict(passed=True,checks=checks,count=len(checks),research_reads=0,solver_calls=0)
