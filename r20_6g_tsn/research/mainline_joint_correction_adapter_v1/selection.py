"""One old-position derivative scan; local bounds are not feasibility proofs."""
import math
from fractions import Fraction as F
import numpy as np
import torch
from ..mainline_behavior_repair_trial_v1.math_core import legal_action_jacobian
from ..mainline_explicit_correction_target_audit_v1.spec import state
from ..mainline_behavior_repair_trial_v1.transaction import digest


def pair_bound(gap, derivative_norm, radius, margin):
    need=max(F(0),F(float(margin))-F(gap))
    if not need:return 0.
    if derivative_norm==0:return math.inf
    return float(need)/(radius*derivative_norm)


def select(con,meta,old,margin,maximum):
    errors=set(con.entry_errors);records=[]
    eligible=[r for r in con.legal.tolist() if int(con.active[r[0]]) in errors]
    ids=torch.tensor(eligible,dtype=torch.int64).reshape(-1,2)
    local=np.zeros((9,len(con.theta)),dtype=np.float64);filled=np.zeros(9,dtype=bool)
    pending=None;actions=0
    def flush(k):
        i=int(con.active[k]);s=state(old[i],meta[i]);assert F(s['regret'])>0
        if not np.array_equal(filled,con.mask[k].numpy()):raise ValueError('incomplete target selection derivative')
        q=s['q'];bounds=[]
        for j in s['bad']:
            gap=F(float(old[i,q]))-F(float(old[i,j]));dn=float(np.linalg.norm(local[q]-local[j]))
            rho=pair_bound(gap,dn,con.radius,margin)
            bounds.append(dict(action=j,gap=str(gap),derivative_norm=dn,required_norm=None if math.isinf(rho) else rho,
                               infinite_linear_requirement=math.isinf(rho)))
        worst=max((math.inf if r['infinite_linear_requirement'] else r['required_norm']) for r in bounds)
        records.append(dict(global_index=i,active_index=k,q=q,bad=s['bad'],good=s['good'],old_regret=s['regret'],
                            single_pair_bounds=bounds,score=None if math.isinf(worst) else worst,infinite_score=math.isinf(worst)))
    with torch.no_grad():
        for first in range(0,len(ids),con.cfg['analytic_derivative_block_legal_actions']):
            con.guard();part=ids[first:first+con.cfg['analytic_derivative_block_legal_actions']]
            if actions+len(part)>maximum:raise MemoryError('target selection derivative action cap')
            jj=legal_action_jacobian(con.theta,con.inputs[part[:,0],part[:,1]]).numpy()
            for row,(k,j) in enumerate(part.tolist()):
                if pending!=k:
                    if pending is not None:flush(pending)
                    local.fill(0);filled.fill(False);pending=k
                if filled[j]:raise ValueError('duplicate target selection derivative')
                local[j]=jj[row];filled[j]=True
            actions+=len(part)
            con.counts['analytic_jacobian_legal_actions']+=len(part)
        if pending is not None:flush(pending)
    con.counts['target_selection_derivative_passes']=1
    con.counts['target_selection_analytic_actions']=actions
    selected=min(records,key=lambda r:(math.inf if r['infinite_score'] else r['score'],r['global_index'])) if records else None
    return selected,records,dict(derivative_passes=1,analytic_actions=actions,candidate_errors=len(records),
                               table_hash=digest(records),joint_feasibility='UNKNOWN')
