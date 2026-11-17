"""Post-run C1 fixture identity repair, not training or new admission data.

The registered timing fixture reused C1 geometry with the current B contract
and omitted historical N/M. Retain it, and restore the original legacy contract
and exactly realizable histories here. No training/evaluation gate changes.
"""
from dataclasses import replace
from fractions import Fraction as F
from rl_training.stage8c4n_learning import torch
from .common import *
from .structure import safety
from .runtime import teacher_label,guidance
from .benchmark import student_forward
from ..stage8c3c.test_structured import fixture,MODEL
from rl_training.stage8c4n_learning import Learner

def main():
    c=read(CONFIG);torch.set_num_threads(1);origin=3072000
    histories=((1,0,0,0,0,0,1,1),(1,0,0,0,0,0,0,1,0,1),(1,0,0,0,0,0,0,1,0,1))
    zs=[]
    for h in histories:
        z=F(0)
        for missed in h:z=max(F(0),z+missed-F(1,10))
        zs.append(z)
    assert zs==[F(11,5),F(2),F(2)]
    ob,ctx,_=fixture(deadlines=(origin+61440,origin+56400,origin+56400),
        z=tuple(zs),classes=('B_legacy',)*3,origin=origin)
    ob=replace(ob,flows=tuple(replace(v,N=len(h),M=sum(h)) for v,h in zip(ob.flows,histories)))
    assert all(v.contract.epsilon==F(1,10) for v in ob.flows)
    view=safety(MODEL,ob,ctx);t,w,region,gap,O=teacher_label(MODEL,ob,ctx,view)
    scores=guidance(ob,O);rows=[]
    for v in c['variants']:
        for seed in c['seeds']:
            l=Learner.load(OUT/v/f'seed{seed}'/'checkpoint6.pt')
            j,_=student_forward(l.policy,MODEL,ob,ctx,v)
            regret=scores[t]-scores[j]
            rows.append(dict(variant=v,seed=seed,selected=view.actions[j],teacher=view.actions[t],
                teacher_disagreement=j!=t,teacher_regret=regret,
                strict_error=regret>F(1,20),H_error=not view.h_mask[j]))
    write('C1_original_contract_check.json',dict(rows=rows,histories=histories,Z=zs,
        original_epsilon='1/10',legacy_contract=True,reported_N_M_restored=True,
        H=view.H,mask=view.h_mask,teacher_scores=scores,
        mathematical_geometry_restored=True,posthoc_fixture_identity_repair=True,
        original_registered_fixture_retained='benchmark.json.core_C1',
        reason='registered helper defaults to current B epsilon=.2 and N=M=0; original C1 uses epsilon=.1 and valid histories',
        policy_updates=0,admission_criteria_changed=False,new_business_scenario=False,
        future_truth_used=False,DP_oracle_used=False))
    print('C1 original contract/history restored; previous geometry diagnostic retained',flush=True)

if __name__=='__main__':main()
