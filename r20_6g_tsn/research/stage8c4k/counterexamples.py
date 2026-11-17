"""Exact one-opportunity causal tree; diagnostic objectives remain a vector."""
from fractions import Fraction as F
from .common import write
from .sensitivity import empirical

def debt(history,epsilon=F(1,5)):
    z=F(0)
    for e in history:z=max(F(0),z+e-epsilon)
    return z

def exact_case(histories):
    eps=F(1,5);states=[dict(N=len(h),M=sum(h),Z=debt(h),s=empirical(len(h),sum(h),eps)) for h in histories]
    actions=[]
    for chosen in range(2):
        branches=[]
        for outcome,prob in ((0,F(9,10)),(1,F(1,10))):
            e=[1,1];e[chosen]=outcome
            zz=[max(F(0),s['Z']+k-eps) for s,k in zip(states,e)]
            pp=[F(s['M']+k,s['N']+1) for s,k in zip(states,e)]
            branches.append(dict(probability=prob,J_Z=sum(z*z for z in zz)/2,
                J_M=sum(max(F(0),p-eps) for p in pp)/2,J_S=F(sum(p<=eps for p in pp),2),
                on_time=1-outcome,ratios=pp))
        actions.append(dict(flow=chosen,expected={k:sum(b['probability']*b[k] for b in branches) for k in ('J_Z','J_M','J_S','on_time')},branches=branches))
    ranks=dict(raw_Z=max(range(2),key=lambda j:states[j]['Z']),
        margin=max(range(2),key=lambda j:F(states[j]['M'],states[j]['N'])-eps),
        sensitivity=max(range(2),key=lambda j:states[j]['s']['branch_sensitivity']),
        B6=max(range(2),key=lambda j:states[j]['Z']/(states[j]['N']+1)))
    opt={k:(max if k in ('J_S','on_time') else min)(range(2),key=lambda j:actions[j]['expected'][k]) for k in ('J_Z','J_M','J_S','on_time')}
    return dict(histories=histories,states=states,actions=actions,rank=ranks,optimum=opt,
        current_information_only=True,one_remaining_UL=True,identical_H=(1,0),future_TB_known=False)

def main():
    first=exact_case(([1,0,0,0,0]*19+[1,1,0,0],[1,0,0,0,0,1,0,0,0]))
    second=exact_case(([1]*25+[0]*74,[1,0,0,0,0,1,0,0,0]))
    assert first['rank']['raw_Z']==0 and first['rank']['B6']==1 and first['optimum']['J_M']==first['optimum']['J_S']==1
    assert second['rank']['margin']==second['rank']['B6']==0 and second['optimum']['J_S']==1
    write('geometry_counterexamples.json',dict(cases=[first,second],
        same_Z_different_exposure=dict(histories=[[1,0,0,0,0],[1,0,0,0,0]*20],Z=[debt([1,0,0,0,0]),debt([1,0,0,0,0]*20)],
            S1=[F(1,6),F(1,101)]),
        conclusion='raw debt drift, continuous excess and threshold satisfaction differ; B6 is not a universally correct threshold controller',
        no_new_VQ=True,no_online_final_denominator=True))
    print('Exact geometry counterexamples closed; B6 red-team failure retained',flush=True)
if __name__=='__main__':main()
