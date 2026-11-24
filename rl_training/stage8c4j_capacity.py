"""Standalone capacity certificate LP. No neural nets, policies, learning or tuning."""
from fractions import Fraction as F

def solve(ids,regions,contracts,counts,time_slack):
    from scipy.optimize import linprog
    variables=[(k,j) for k,r in enumerate(regions) for j in range(len(r['vertices']))]
    n=len(variables);c=[0.]*n+[-1.];eq=[];be=[]
    for k in range(len(regions)):eq.append([int(g==k) for g,j in variables]+[0.]);be.append(1.)
    ub=[];bu=[]
    for i in ids:
        row=[]
        for k,j in variables:
            r=regions[k];x=r['vertices'][j][r['flows'].index(i)] if i in r['flows'] else 0
            row.append(-float(r['cohorts']*x))
        row.append(float(contracts[i].epsilon*counts[i]));ub.append(row)
        bu.append(-float((1-contracts[i].epsilon)*counts[i]))
    ans=linprog(c,A_ub=ub,b_ub=bu,A_eq=eq,b_eq=be,bounds=[(0,None)]*n+[(None,float(min(F(1),time_slack)))],method='highs')
    if not ans.success:raise ValueError(ans.message)
    weights=[]
    for k in range(len(regions)):
        w=[F(float(ans.x[v])).limit_denominator(10**6) for v,(g,j) in enumerate(variables) if g==k]
        total=sum(w);assert total>0;weights.append([x/total for x in w])
    return weights
