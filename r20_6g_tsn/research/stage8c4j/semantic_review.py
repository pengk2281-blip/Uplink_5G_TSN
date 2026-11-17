"""FNT SLA counterexamples, separate from preregistered endpoint separation.
No changes to scenarios, rules, CRN labels, thresholds or VQ.
"""
from fractions import Fraction as F
from .common import *
from ..stage8c4i.feasibility import cohort_region

def activation_counterexample(active):
    assert active in (40,80)
    vertices=cohort_region(('B0','B1','B2'),2)
    pairs=((F(9,10),F(9,10),F(0)),(F(9,10),F(0),F(9,10)),(F(0),F(9,10),F(9,10)))
    assert all(v in vertices for v in pairs),'all branches are legal causal two-distinct-packet trees'
    wrong=tuple(sum(v[i] for v in pairs)/3 for i in range(3))
    weights=(F(0),F(1,2),F(1,2)) if active==40 else (F(1,9),F(4,9),F(4,9))
    correct=tuple(sum(w*v[i] for v,w in zip(pairs,weights)) for i in range(3))
    def miss(xx):return tuple(1-(((320-active)*F(9,10)+active*xx[i])/320 if i<2 else xx[i]) for i in range(3))
    bad=miss(wrong);good=miss(correct)
    assert bad[2]>F(1,5) and all(m<=F(1,5) for m in good)
    return dict(active_packets=active,total_packets=[320,320,active],wrong_service=wrong,correct_service=correct,
        wrong_miss=bad,correct_miss=good,correct_pair_weights=weights,
        causal='pair chosen before TB; failed first does not force retry when all remaining packets share last-opportunity tier; active packets only',
        no_future_truth=True,no_policy_training=True)

def main():
    grid=read(OUT/'grid.json');a=read(OUT/'rule_analysis.json');rr=[]
    for s in grid:
        if not any(v['scenario']==s['id'] and v['FNT'] for v in a['grid']):continue
        strict=s['activation']!='continuous' or s['NA']==s['NB']==1 and s['phase']=='aligned0'
        proof=('finite exposure causal pair-mixture counterexample' if s['activation']!='continuous' else
            'A-first (.99,.81) satisfies witness; B-first (.81,.99) violates A epsilon=.1' if strict else
            'endpoint/worst-flow separation only; two B H-protected cohort expectation can satisfy both epsilon=.2')
        rr.append(dict(scenario=s['id'],strict_SLA_FNT=strict,proof=proof,
            region=next(v['region'] for v in a['grid'] if v['scenario']==s['id'])))
    assert sum(v['strict_SLA_FNT'] for v in rr)==7
    write('fnt_definition_review.json',dict(preregistered_separation_points=10,strict_SLA_FNT_points=7,
        strict_F=3,strict_B=4,rows=rr,finite_exposure_proofs=[activation_counterexample(40),activation_counterexample(80)],
        reason='user requires wrong causal scheduling can violate SLA, which worst-flow endpoint separation alone does not prove',
        acceptance_thresholds_changed=False,grid_changed=False,policy_changed=False,
        ALW_in_strict_SLA_FNT=0,ALW_outside_strict_SLA_FNT=2,
        not_a_claim_about_every_H_policy=True))
    print('FNT semantic review: 10 separation points; 7 strict SLA counterexample points (3F+4B)',flush=True)

if __name__=='__main__':main()
