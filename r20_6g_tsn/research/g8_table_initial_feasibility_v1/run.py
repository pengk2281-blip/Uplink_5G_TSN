from pathlib import Path
from fractions import Fraction as F
from time import monotonic
import numpy as np
import torch
from scipy.optimize import linprog
from ..mainline_warm_transfer_v1.common import ROOT,BASE,read,sha,verify,write_at,save_at,seal
from ..g8_relation_table_v1_1.model import Policy,COUNTS
from ..g8_table_derivative_v1.math_core import named

OUT=BASE/'artifacts/g8_table_initial_feasibility_v1'
PARENT=BASE/'artifacts/g8_table_source_admission_v1'
PROTO=BASE/'docs/G8_TABLE_INITIAL_FEASIBILITY_V1_PROTOCOL.md'

def exact_solution(A):
    # Each row is a support feature vector; solve 16 zero sums and one unit sum.
    n=len(A);aug=[[F(float(A[j,k])) for j in range(n)]+[F(0)] for k in range(16)]+[[F(1) for _ in range(n)]+[F(1)]]
    pivots=[];at=0
    for col in range(n):
        pivot=next((r for r in range(at,len(aug)) if aug[r][col]),None)
        if pivot is None:continue
        aug[at],aug[pivot]=aug[pivot],aug[at];scale=aug[at][col];aug[at]=[v/scale for v in aug[at]]
        for r in range(len(aug)):
            if r!=at and aug[r][col]:
                scale=aug[r][col];aug[r]=[x-scale*y for x,y in zip(aug[r],aug[at])]
        pivots.append((at,col));at+=1
    if any(not any(row[:n]) and row[n] for row in aug):return None
    weights=[F(0) for _ in range(n)]
    for r,col in pivots:weights[col]=aug[r][n]
    if any(w<0 for w in weights):return None
    if sum(weights,F())!=1 or any(sum((w*F(float(a)) for w,a in zip(weights,A[:,k])),F()) for k in range(16)):return None
    return weights

def main():
    if OUT.exists():raise FileExistsError('one fixed initial feasibility diagnosis')
    m=read(PARENT/'delivery_manifest.json');verify(m['bindings'],m['external']);assert read(PARENT/'decision.json')['passed']
    entry=dict(bindings=dict(m['bindings']),external=m['external'],new_linear_programs=1,new_slsqp_calls=0,new_network_positions=0,new_training=False,automatic_retries=0)
    for p in (PARENT/'delivery_manifest.json',PROTO,*sorted(Path(__file__).parent.glob('*.py'))):entry['bindings'][p.relative_to(ROOT).as_posix()]=sha(p)
    write_at(OUT,'entry.json',entry);start=monotonic();torch.set_num_threads(1)
    try:
        with np.load(PARENT/'batch.npz',allow_pickle=False) as h:data={k[6:]:torch.tensor(h[k]) for k in h.files if k.startswith('guard_')}
        with np.load(PARENT/'proposal.npz',allow_pickle=False) as h:theta=torch.tensor(h['theta'])
        policy=Policy();assert torch.count_nonzero(theta[-17:])==0
        meta=read(PARENT/'metadata.json');assert len(meta)==7053;states=[];pairs=[]
        for i,r in enumerate(meta):
            legal=[j for j,ok in enumerate(r['mask']) if ok];g=list(map(F,r['guidance']))
            if r['critical'] and len(legal)==2 and g[legal[0]]!=g[legal[1]]:
                q=max(legal,key=lambda j:g[j]);j=next(j for j in legal if j!=q);states.append(i);pairs.append((q,j))
        captured=[];handle=policy.head[3].register_forward_hook(lambda module,inputs,output:captured.append(output.detach().numpy().copy()))
        try:
            for first in range(0,7053,64):
                with torch.no_grad():torch.func.functional_call(policy,named(policy,theta),({k:v[first:first+64] for k,v in data.items()},))
        finally:handle.remove()
        hidden=np.concatenate(captured);A=np.array([hidden[i,q]-hidden[i,j] for i,(q,j) in zip(states,pairs)])
        save_at(OUT,'initial_margin_matrix.npz',dict(A=A,states=np.array(states),pairs=np.array(pairs)))
        i=states[0];q,j=pairs[0];t=theta.clone().requires_grad_(True);z=torch.func.functional_call(policy,named(policy,t),({k:v[i:i+1] for k,v in data.items()},))[0]
        derivative=torch.autograd.grad(z[q]-z[j],t)[0].detach().numpy();assert np.all(derivative[:-17]==0) and derivative[-1]==0
        error=float(np.max(np.abs(derivative[-17:-1]-A[0])));assert error<=2e-14
        c=np.r_[np.zeros(16),-1.];ub=np.column_stack((-A,np.ones(len(A))));raw=linprog(c,A_ub=ub,b_ub=np.zeros(len(A)),bounds=[(-1.,1.)]*16+[(None,None)],method='highs',options=dict(time_limit=30.))
        result=dict(success=bool(raw.success),status=int(raw.status),message=str(raw.message),iterations=int(raw.nit))
        certificate=None
        if raw.success:
            result['maximum_gamma']=float(raw.x[-1]);dual=-raw.ineqlin.marginals;support=np.flatnonzero(dual>1e-9);result['dual_support']=support.tolist();result['dual_sum']=float(dual.sum());result['floating_dual_residual']=float(np.max(np.abs(dual@A)))
            if len(support)<=17:
                weights=exact_solution(A[support])
                if weights is not None:
                    certificate=dict(kind='EXACT_RATIONAL_POSITIVE_COMBINATION_ZERO',matrix_scope='saved binary64 hidden-feature differences interpreted exactly',indices=support.tolist(),states=[states[int(k)] for k in support],weights=list(map(str,weights)),exact_sum='1',exact_residual=['0']*16,nonnegative=True)
        write_at(OUT,'linear_program.json',result);write_at(OUT,'certificate.json',certificate)
        analysis=dict(states=7053,two_action_strict_protection_rows=len(A),initial_effective_margin_columns=16,hidden_parameter_initial_derivatives_zero=True,ordinary_autograd_calls=1,ordinary_margin_error=error,linear_program=result,
            exact_fixed_feature_strict_infeasibility_certified=certificate is not None,full_nonlinear_infeasibility_proven=False,arbitrary_floating_deployment_infeasibility_proven=False,new_linear_programs=1,new_slsqp_calls=0,new_policy_updates=0,new_O_queries=0,new_environment_rollouts=0,new_adoptions=0,forward_counters=COUNTS,G8_original=False,execution_seconds=monotonic()-start)
        write_at(OUT,'analysis.json',analysis);write_at(OUT,'decision.json',dict(passed=True,status='INITIAL_FIRST_ORDER_FEASIBILITY_DIAGNOSED',exact_fixed_feature_infeasibility=certificate is not None,G8_original=False))
        assert monotonic()-start<180;verify(entry['bindings'],entry['external']);print(analysis,flush=True)
    except BaseException as exc:write_at(OUT,'failure.json',dict(error=repr(exc)));raise
    finally:seal(OUT,entry)

if __name__=='__main__':main()
