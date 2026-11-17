from pathlib import Path
from time import monotonic
from fractions import Fraction as F
import hashlib
import numpy as np
import torch
from ..mainline_warm_transfer_v1.common import ROOT,BASE,read,sha,verify,write_at,save_at,seal
from ..g8_relation_table_v1_1.model import Policy,COUNTS
from ..g8_table_derivative_v1.math_core import named

OUT=BASE/'artifacts/g8_table_initial_feature_proof_v1'
PARENT=BASE/'artifacts/g8_table_initial_feasibility_v1'
SOURCE=BASE/'artifacts/g8_table_source_admission_v1'
PROTO=BASE/'docs/G8_TABLE_INITIAL_FEATURE_PROOF_V1_PROTOCOL.md'

def solve(good,bad):
    n=len(good);A=[[F(float(good[j,k]))-F(float(bad[j,k])) for j in range(n)] for k in range(16)]
    aug=[row+[F(0)] for row in A]+[[F(1)]*n+[F(1)]];pivots=[];at=0
    for col in range(n):
        r=next((r for r in range(at,len(aug)) if aug[r][col]),None)
        if r is None:continue
        aug[at],aug[r]=aug[r],aug[at];scale=aug[at][col];aug[at]=[x/scale for x in aug[at]]
        for r in range(len(aug)):
            if r==at or not aug[r][col]:continue
            scale=aug[r][col];aug[r]=[x-scale*y for x,y in zip(aug[r],aug[at])]
        pivots.append((at,col));at+=1
    if any(not any(row[:n]) and row[n] for row in aug):return None
    w=[F(0)]*n
    for r,col in pivots:w[col]=aug[r][n]
    if any(x<0 for x in w) or sum(w,F())!=1:return None
    return w

def main():
    if OUT.exists():raise FileExistsError('one unrounded-feature support review')
    m=read(PARENT/'delivery_manifest.json');verify(m['bindings'],m['external']);assert read(PARENT/'decision.json')['exact_fixed_feature_infeasibility']
    entry=dict(bindings=dict(m['bindings']),external=m['external'],new_network_positions=0,new_linear_programs=0,new_training=False,automatic_retries=0)
    for p in (PARENT/'delivery_manifest.json',PROTO,*sorted(Path(__file__).parent.glob('*.py'))):entry['bindings'][p.relative_to(ROOT).as_posix()]=sha(p)
    write_at(OUT,'entry.json',entry);start=monotonic();torch.set_num_threads(1)
    try:
        with np.load(SOURCE/'batch.npz',allow_pickle=False) as h:data={k[6:]:torch.tensor(h[k]) for k in h.files if k.startswith('guard_')}
        with np.load(SOURCE/'proposal.npz',allow_pickle=False) as h:theta=torch.tensor(h['theta'])
        with np.load(PARENT/'initial_margin_matrix.npz',allow_pickle=False) as h:oldA=h['A'].copy();states=h['states'].copy();pairs=h['pairs'].copy()
        support=read(PARENT/'linear_program.json')['dual_support'];wanted={int(states[j]) for j in support};feature_by_state={};policy=Policy();capture=[]
        handle=policy.head[3].register_forward_hook(lambda module,args,out:capture.append(out.detach().numpy().copy()))
        try:
            for first in sorted({i//64*64 for i in wanted}):
                capture.clear()
                with torch.no_grad():torch.func.functional_call(policy,named(policy,theta),({k:v[first:first+64] for k,v in data.items()},))
                hidden=capture[0]
                for i in wanted:
                    if first<=i<first+len(hidden):feature_by_state[i]=hidden[i-first]
        finally:handle.remove()
        good=np.array([feature_by_state[int(states[j])][pairs[j,0]] for j in support]);bad=np.array([feature_by_state[int(states[j])][pairs[j,1]] for j in support])
        assert np.array_equal(good-bad,oldA[support]);weights=solve(good,bad)
        certified=weights is not None
        if certified:
            # Independent exact accumulation from separate feature columns, no rounded A.
            assert sum(weights,F())==1 and min(weights)>=0
            residual=[sum((w*F(float(h)) for w,h in zip(weights,good[:,k])),F())-sum((w*F(float(h)) for w,h in zip(weights,bad[:,k])),F()) for k in range(16)]
            assert all(x==0 for x in residual)
            write_at(OUT,'exact_feature_certificate.json',dict(support=support,states=[int(states[j]) for j in support],weights=list(map(str,weights)),nonnegative=True,exact_sum='1',exact_unrounded_feature_difference_residual=list(map(str,residual)),scope='ideal linear readout on separately stored actual binary64 hidden features'))
        save_at(OUT,'support_hidden_features.npz',dict(good=good,bad=bad,support=np.array(support),states=states[support],pairs=pairs[support]))
        analysis=dict(support_states=len(support),original_batch64_difference_bitwise_reproduced=True,unrounded_binary_feature_strict_readout_infeasibility_certified=certified,rounded_difference_proof_not_overextended=True,
            full_nonlinear_infeasibility_proven=False,arbitrary_IEEE_deployment_infeasibility_proven=False,new_linear_programs=0,new_autograd_calls=0,new_O_queries=0,new_environment_rollouts=0,new_slsqp_calls=0,new_adoptions=0,forward_counters=COUNTS,G8_original=False,execution_seconds=monotonic()-start)
        write_at(OUT,'analysis.json',analysis);write_at(OUT,'decision.json',dict(passed=certified,status='UNROUNDED_BINARY_HIDDEN_FEATURE_SUPPORT_REVIEW',G8_original=False))
        assert monotonic()-start<180;verify(entry['bindings'],entry['external']);print(analysis,flush=True)
    except BaseException as exc:write_at(OUT,'failure.json',dict(error=repr(exc)));raise
    finally:seal(OUT,entry)

if __name__=='__main__':main()
