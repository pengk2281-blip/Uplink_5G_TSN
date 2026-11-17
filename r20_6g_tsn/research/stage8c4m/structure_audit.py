"""Same-state probability sensitivity; no new controllers, fit or coefficient search."""
from itertools import combinations
from .common import *
from .analyze import numbers,aggregate

def sign(x):return (x>0)-(x<0)
def main():
    rows=[]
    for s in read(OUT/'grid.json'):
        for t in (0,1,2):
            a=numbers(read(OUT/f"runs/{s['id']}_C0_{t}.json"))
            b=numbers(read(OUT/f"runs/{s['id']}_C1_{t}.json"))
            count=dict(decisions=0,multi=0,p_diff=0,g_values_changed=0,rank_sign_changes=0,
                       positive_scaling=0,all_zero_both=0,non_scaling_without_rank_change=0,mask_changes=0,
                       actual_actions_changed=0,Y_action_sensitive=0)
            for x,y in zip(a['audit'],b['audit']):
                count['decisions']+=1
                if x['action']!=y['action']:count['actual_actions_changed']+=1
                if x['mask']!=y['mask']:count['mask_changes']+=1
                # Same public trajectories are prerequisite, not assumed globally.
                if x['action']!=y['action'] or x['Z']!=y['Z'] or x['Y']!=y['Y']:continue
                ix=[j for j,ok in enumerate(x['mask']) if ok]
                if len(ix)<2:continue
                count['multi']+=1
                if x['p_hat']!=y['p_hat']:count['p_diff']+=1
                gx=[x['g'][i] for i in ix];gy=[y['g'][i] for i in ix]
                count['g_values_changed']+=gx!=gy
                changed=any(sign(gx[i]-gx[j])!=sign(gy[i]-gy[j]) for i,j in combinations(range(len(ix)),2))
                count['rank_sign_changes']+=changed
                count['Y_action_sensitive']+=len({x['gy'][i] for i in ix})>1
                if not any(gx) and not any(gy):count['all_zero_both']+=1
                else:
                    ratios={q/p for p,q in zip(gx,gy) if p}
                    scaled=len(ratios)==1 and next(iter(ratios))>0 and all(p or not q for p,q in zip(gx,gy))
                    count['positive_scaling']+=scaled
                    count['non_scaling_without_rank_change']+=not scaled and not changed
            rows.append(dict(scenario=s['id'],CRN=t,counts=count))
    totals={k:sum(r['counts'][k] for r in rows) for k in rows[0]['counts']}
    write('structure_audit.json',dict(rows=rows,totals=totals,
        scope='Registered C0/C1 paths only, not theorem over all possible states or per-flow hidden channels',
        no_alpha_search=True,no_new_policy=True))
    print(totals,flush=True)
if __name__=='__main__':main()
