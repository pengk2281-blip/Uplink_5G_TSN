from pathlib import Path
from time import monotonic
from fractions import Fraction as F
import hashlib
import numpy as np
import torch
from .math_core import named,jacobian,inputs
from .review import jacobian as numpy_jacobian
from ..g8_online_lineage_admission_v1.model import Policy,Value,pack,COUNTS
from ..mainline_warm_transfer_v1.common import ROOT,BASE,read,sha,verify,write_at,save_at,seal

OUT=BASE/'artifacts/g8_safe_29_derivative_admission_v1'
PARENT=BASE/'artifacts/g8_online_public_capture_v1'
PROTO=BASE/'docs/G8_SAFE_29_DERIVATIVE_ADMISSION_V1_PROTOCOL.md'
PARAMS=BASE/'artifacts/g8_online_lineage_admission_v1/initial_diagnostic_parameters_and_gradients.npz'


def frame():
    rows=[]
    for r in read(BASE/'artifacts/g8_public_relation_coverage_v3/rows.json'):
        rows.append(dict(features=r['features'],mask=r['mask'],guidance=r['guidance'],actions=list(r['context']['candidate_ids']) if 'candidate_ids' in r['context'] else [v['packet_id'] for v in r['context']['candidates']]+['idle'],
                         deadlines={v['packet_id']:v['deadline_tick'] for v in r['context']['candidates']}))
    for r in read(PARENT/'teacher_development_rows.json'):
        rows.append(dict(**r['inputs']['relation_priority'],guidance=r['guidance'],actions=r['safety']['actions'],
                         deadlines={v['packet_id']:v['deadline_tick'] for v in r['context']['candidates']}))
    assert len(rows)==7008
    return rows


def flat(arrays,prefix):return torch.tensor(np.concatenate([arrays[prefix+n].reshape(-1) for n in ('net.0.weight','net.0.bias','net.2.weight','net.2.bias','net.4.weight','net.4.bias')]),dtype=torch.float64)


def main():
    if OUT.exists():raise FileExistsError('one new-input derivative admission')
    parent=read(PARENT/'delivery_manifest.json');verify(parent['bindings'],parent['external'])
    assert read(PARENT/'decision.json')['passed']
    entry=dict(bindings=dict(parent['bindings']),external=parent['external'],full_states=7008,parameter_positions=2,
               new_parameter_positions=0,new_training=False,automatic_retries=0)
    for p in (PARENT/'delivery_manifest.json',PROTO,*sorted(Path(__file__).parent.glob('*.py'))):entry['bindings'][p.relative_to(ROOT).as_posix()]=sha(p)
    write_at(OUT,'entry.json',entry);torch.set_num_threads(1);start=monotonic();ordinary=0
    try:
        rows=frame();x,p,m=pack(rows);joined,pooled=inputs(x,p)
        legal=torch.nonzero(m,as_tuple=False);policy_inputs=joined[legal[:,0],legal[:,1]]
        with np.load(PARAMS,allow_pickle=False) as h:arrays={k:h[k].copy() for k in h.files}
        policy=Policy();value=Value();answers=[];small={}
        selection=[i for i,r in enumerate(rows) if sum(r['mask'])>1][:8];assert len(selection)==8
        sx,sp,sm=pack([rows[i] for i in selection]);sj,sv=inputs(sx,sp)
        for position in ('initial','diagnostic'):
            theta=flat(arrays,position+'_policy_');vtheta=flat(arrays,position+'_value_')
            assert len(theta)==2433 and len(vtheta)==1505
            hash_j=hashlib.sha256();hash_v=hashlib.sha256();max_policy=max_value=0.
            for module,theta_here,source,prefix,kind,digest in (
                (policy,theta,policy_inputs,position+'_policy_','policy',hash_j),
                (value,vtheta,pooled,position+'_value_','value',hash_v)):
                maximum=0.
                for first in range(0,len(source),256):
                    if monotonic()-start>180:raise TimeoutError('all-column derivative clock')
                    block=source[first:first+256]
                    with torch.no_grad():primary=jacobian(module,theta_here,block).numpy()
                    independent=numpy_jacobian(arrays,prefix,block.numpy())
                    assert primary.shape==independent.shape and np.isfinite(primary).all()
                    error=float(np.max(np.abs(primary-independent)));maximum=max(maximum,error)
                    assert error<=2e-13
                    if position=='initial':assert np.all(primary[:,:-17]==0)
                    digest.update(primary.tobytes())
                if kind=='policy':max_policy=maximum
                else:max_value=maximum
            t=theta.clone().requires_grad_(True);vt=vtheta.clone().requires_grad_(True)
            logits=torch.func.functional_call(policy,named(policy,t),(sx,sp,sm));prob=logits.softmax(-1)
            predictions=torch.func.functional_call(value,named(value,vt),(sx,sp))
            with torch.no_grad():J=jacobian(policy,theta,sj.reshape(-1,58)).reshape(8,9,2433).numpy();VJ=jacobian(value,vtheta,sv).numpy()
            action_rows=torch.nonzero(sm,as_tuple=False)[:16]
            errors=[]
            def check(output,leaf,expected,label):
                nonlocal ordinary
                derivative=torch.autograd.grad(output,leaf,retain_graph=True)[0].detach().numpy();ordinary+=1;COUNTS['autograd_calls']+=1
                error=float(np.max(np.abs(derivative-expected)));assert error<=2e-11
                errors.append(dict(label=label,columns=len(derivative),max_abs_error=error))
            assert len(action_rows)==16
            for i,a in action_rows.tolist():check(logits[i,a],t,J[i,a],f'logit_{i}_{a}')
            for local,index in enumerate(selection):
                row=rows[index];allowed=[a for a,ok in enumerate(row['mask']) if ok];g=list(map(F,row['guidance']));best=max(g[a] for a in allowed)
                target=min((a for a in allowed if g[a]==best),key=lambda a:(row['deadlines'].get(row['actions'][a],10**30),row['actions'][a]))
                other=next(a for a in allowed if a!=target)
                check(logits[local,target]-logits[local,other],t,J[local,target]-J[local,other],f'margin_{local}')
                regret=np.zeros(9);bad=np.zeros(9)
                for a in allowed:regret[a]=float(best-g[a]);bad[a]=int(best-g[a]>F(1,20))
                q=prob[local].detach().numpy()
                for loss_type,weights in (('expected',regret),('high',bad)):
                    risk=(prob[local]*torch.tensor(weights,dtype=torch.float64)).sum()
                    expected=np.sum((q*(weights-np.dot(q,weights)))[:,None]*J[local],axis=0)
                    check(risk,t,expected,f'{loss_type}_{local}')
                check(predictions[local],vt,VJ[local],f'value_{local}')
            answers.append(dict(position=position,policy_legal_action_rows=len(legal),value_state_rows=len(rows),
                policy_parameter_columns=2433,value_parameter_columns=1505,policy_numpy_max_abs_error=max_policy,
                value_numpy_max_abs_error=max_value,policy_J_sha256=hash_j.hexdigest(),value_J_sha256=hash_v.hexdigest(),ordinary_checks=errors))
            small[position+'_policy_jacobian']=J;small[position+'_value_jacobian']=VJ
        try:jacobian(policy,torch.zeros(2305,dtype=torch.float64),torch.zeros((1,58),dtype=torch.float64))
        except ValueError:pass
        else:raise AssertionError('old width silently accepted')
        assert ordinary==96
        save_at(OUT,'ordinary_check_jacobians.npz',small)
        analysis=dict(full_states=7008,source_geometric_states=6912,source_mixed_online_states=96,
            policy_legal_action_rows_per_position=len(legal),value_state_rows_per_position=7008,parameter_positions_reviewed=2,
            results=answers,ordinary_autograd_calls=ordinary,legacy_2305_shape_rejected=True,
            full_policy_derivative_columns=2433,full_value_derivative_columns=1505,
            new_generic_jacobian_implemented=True,new_safe_constructor_integrated=False,
            new_parameter_positions=0,new_O_queries=0,new_environment_rollouts=0,new_solver_calls=0,new_training=0,new_adoptions=0,
            actual_Torch_forward_counters=COUNTS,G8_original=False,G8_claims_closure=True,execution_seconds=monotonic()-start)
        write_at(OUT,'analysis.json',analysis);write_at(OUT,'decision.json',dict(passed=True,status='FULL_NEW_WIDTH_DERIVATIVE_ADMISSION_PASSED',
            full_states=7008,all_policy_2433_and_value_1505_columns_reviewed=True,ordinary_checks=96,G8_original=False))
        assert sum(p.stat().st_size for p in OUT.rglob('*') if p.is_file())<64*1024**2
        verify(entry['bindings'],entry['external']);print({k:analysis[k] for k in ('full_states','policy_legal_action_rows_per_position','ordinary_autograd_calls','execution_seconds')},flush=True)
    except BaseException as exc:write_at(OUT,'failure.json',dict(error=repr(exc),ordinary_autograd_calls=ordinary,seconds=monotonic()-start));raise
    finally:seal(OUT,entry)


if __name__=='__main__':main()
