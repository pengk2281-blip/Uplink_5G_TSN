"""Exact finite trees; geometry tests are diagnostic, not policy training."""
from fractions import Fraction as F
from .common import write
from ..stage8c4k.counterexamples import debt,exact_case
from ..stage8c4k.sensitivity import empirical
from .geometry import positive,interval_improvement

def paired(histories):
    r=exact_case(histories);states=r['states'];eps=F(1,5)
    for a in r['actions']:
        j=a['flow'];p=[]
        for i,s in enumerate(states):
            x=F(9,10) if i==j else F(0)
            p.append(positive(s['M']+1-x-eps*(s['N']+1)))
        a['projected']=dict(P1_cost=sum(s['Z']*v for s,v in zip(states,p)),
            P2_cost=sum(s['Z']*v/(s['N']+1) for s,v in zip(states,p)),
            mean_JE=sum(v/(s['N']+1) for s,v in zip(states,p))/2)
    r['rank'].update(P1=min(range(2),key=lambda j:r['actions'][j]['projected']['P1_cost']),
        P2=min(range(2),key=lambda j:r['actions'][j]['projected']['P2_cost']))
    return r

def main():
    a=paired(([1,1],[0,0,0,1,1]))  # identical nonzero reflected debt, unequal margins/exposure
    b=paired(([0,0,0,1,1],[0]*6+[1]*4))  # same .4 miss ratio; outcome leverage differs
    c=paired(([1]*25+[0]*74,[0]*6+[1]*3))
    d=paired(([1,0,0,0,0]*19+[1,1,0,0],[1,0,0,0,0,1,0,0,0]))
    assert a['states'][0]['Z']==a['states'][1]['Z'] and a['states'][0]['s']['margin']!=a['states'][1]['s']['margin']
    assert b['states'][0]['s']['margin']==b['states'][1]['s']['margin'] and b['states'][0]['N']!=b['states'][1]['N']
    assert c['rank']['raw_Z']!=c['rank']['margin'] and d['rank']['raw_Z']!=d['rank']['sensitivity']
    # Red team: a rigorous weighted surrogate still need not minimize unweighted SLA excess.
    assert b['rank']['P2']!=b['optimum']['J_M']
    e=dict(common_history=[0,0,0,1,1],Z=F(8,5),margin=F(-1,5),
        joint_service_tree_1=((F(9,10),0),(0,F(9,10))),
        joint_service_tree_2=((F(9,10),0),(F(9,10),F(9,10))),
        interpretation='tree 2: a later common opportunity can serve flow0 if root serves flow1; each row is ONE complete schedule, never independent maxima',
        online_random_truth=False,second_tree_joint_dominant_action=1)
    # Crossing/Jensen difference: one Bernoulli failure, epsilon=.2, N0=0.
    jensen=dict(mean_positive=positive(F(1,10)-F(1,5)),
        expected_positive=F(1,10)*positive(F(1)-F(1,5)),
        threshold_probability_from_mean_not_valid=True)
    prefix=dict(released_N=1,released_M=1,Z=F(4,5),current_margin=F(-4,5),
        possible_future_histories={'one_success_then_stop':F(1,2),'99_successes_then_stop':F(1,100)},
        future_session_unknown_to_rule=True,prefix_hard_contract=False,
        conclusion='same current public state, different possible final contracts: P2 cannot guarantee absence of prefix overprotection')
    y=dict(period_ticks=61440,Y_ticks=61440,Tobs=39321600,
        uncertainty_interval=(0,3840),U0=61440,Ua=0,
        robust_ratio_PCI=interval_improvement(0,3840,61440,0,F(39321600,10000),39321600),
        tick_debt_not_packet_debt=True)
    out=dict(cases={'A_same_Z_different_margin':a,'B_same_margin_different_exposure':b,
        'C_Z_margin_opposite':c,'D_Z_sensitivity_opposite':d,'E_same_history_different_joint_O':e},
        weighted_excess_redteam='B: P2 prefers high-Z longer history, while unweighted JE prefers smaller exposure',
        Jensen_counterexample=jensen,prefix=prefix,time=y,
        short_safe_long_near_boundary=paired(([0]*5,[1]*20+[0]*79)),
        short_recoverable_long_last_opportunity='H mask admits only long last opportunity; no P2 score can override mask',
        exact_branch_integration=True,formal_policy_training=False)
    write('geometry_counterexamples.json',out)
    print('4L five geometry cases and weighted-target/prefix red teams retained',flush=True)
if __name__=='__main__':main()
