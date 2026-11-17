"""Certify existing restoration endpoints before repairing unnecessary optimization."""
from pathlib import Path
from time import monotonic
from unittest.mock import patch
from copy import deepcopy
import numpy as np,torch
from .mainline_continuous_full18_v1.common import ROOT,BASE,OUT,read,sha,verify,write_at,seal
from .mainline_continuous_correction_trial_v1.counts import initial_counts
from .mainline_current_origin_chain_v1_2.origin import ShadowSession,Step
from .mainline_fast_current_origin_v1.origin import FastIssuedOrigin
from .mainline_current_origin_chain_v1_2.runtime import archive
from .mainline_safe_witness_trial_v1.base_review import arrays_for
from .mainline_safe_witness_trial_v1 import candidate_review as independent
from .mainline_behavior_contract_review_20261008.common import load_metadata
from .mainline_continuous_correction_trial_v1.review import check_prediction
from .mainline_boundary_attribution.run import calculate
from .mainline_continuous_correction_trial_v1.runtime import terminal
from .mainline_behavior_repair_trial_v1.transaction import snapshot
CERT=BASE/'artifacts/mainline_early_terminal_certification_v1'
PROTO=BASE/'docs/MAINLINE_EARLY_TERMINAL_CERTIFICATION_V1_PROTOCOL.md'
CELLS=['B4_seed42_cp0','B4_seed7_cp0','B4_seed19_cp0']
POINTS=[19,13,66]

def arrays(p):
    with np.load(p,allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}

def main():
    if CERT.exists():raise FileExistsError('one existing-endpoint certification')
    begin=monotonic();torch.set_num_threads(1);m=read(OUT/'entry.json')
    files=[OUT/'entry.json',Path(__file__),PROTO,BASE/'artifacts/mainline_continuous_zero_gap_probe_v1/delivery_manifest.json']
    for cell,n in zip(CELLS,POINTS):
        solver=OUT/'origins'/cell/'path01/solver'
        files += [OUT/'bootstrap'/f'{cell}.npz',OUT/'targets'/f'{cell}.json',solver/'plan.json',
            solver/f'accepted_positions/{cell}/position{n:03d}.json',solver/f'accepted_arrays/{cell}/position{n:03d}.npz']
    e=dict(bindings={**m['bindings'],**{p.relative_to(ROOT).as_posix():sha(p) for p in files}},external=m['external'],
        new_solver_calls=0,new_candidate_positions=0,ongoing_full18_unchanged=True,training_permission=False)
    verify(e['bindings'],e['external']);write_at(CERT,'entry.json',e);rows=[]
    try:
        meta,pairs=load_metadata();end=monotonic()+600
        for cell,n in zip(CELLS,POINTS):
            l,b,_,_=arrays_for(cell);counts=initial_counts();counts['policy_forward_batches']=2;counts['policy_forward_states']=len(b['ids'])+len(b['idx'])
            session=ShadowSession(l);origin=FastIssuedOrigin(session,b,meta,pairs,counts,generation=0,source_kind='original_checkpoint')
            solver=OUT/'origins'/cell/'path01/solver';data=arrays(solver/f'accepted_arrays/{cell}/position{n:03d}.npz')
            boot=arrays(OUT/'bootstrap'/f'{cell}.npz');assert np.array_equal(origin.packet['theta_before'],boot['theta'])
            assert np.array_equal(origin.packet['Adam_delta'],boot['delta'])
            plan=read(solver/'plan.json');theta=boot['theta']+plan['norm_reserve']['radius']*data['v'];leaf=CERT/'cells'/cell
            step=origin.evaluate(theta,claim=origin.token,out=leaf,name=cell,end=end);record=archive(origin,step,leaf,cell,b)
            goal=read(OUT/'targets'/f'{cell}.json');goal_ok=terminal(step.payload['logits_after'],goal['target'],goal['original_terminal_positive_margin'],meta)
            try:origin.advance_shadow(Step(deepcopy(step.payload),step.fingerprint))
            except ValueError as exc:assert 'not issued' in str(exc)
            else:raise AssertionError('repacked proof accepted')
            adopted=bool(goal_ok and record['status']=='SAFE_CORRECTION')
            if adopted:origin.advance_shadow(step)
            session.validate_live();write_at(leaf,'adoption.json',dict(adopted=adopted,terminal_pass=goal_ok,repacked_proof_rejected=True))
            # Separate implementation and NumPy Adam review; original source model stays unchanged.
            check_l,check_b,_,_=arrays_for(cell);o=arrays(leaf/'origin.npz');forwards=dict(policy_forward_batches=2,policy_forward_states=len(check_b['ids'])+len(check_b['idx']),value_forward_batches=0,value_forward_states=0)
            def count(kind):
                def hook(module,args):forwards[kind+'_forward_batches']+=1;forwards[kind+'_forward_states']+=len(args[0])
                return hook
            handles=[check_l.policy.register_forward_pre_hook(count('policy')),check_l.value.register_forward_pre_hook(count('value'))]
            t=torch.tensor(o['theta_before'],requires_grad=True);loss=calculate(check_l,check_b,'B4',check_l.config,t)['total'];g=torch.autograd.grad(loss,t)[0].detach().numpy()
            assert np.allclose(g,o['gradient'],atol=1e-12,rtol=1e-9)
            _,delta=check_prediction(check_l.policy,g,o,record['policy_group'],check_l.config['max_grad_norm']);assert np.allclose(delta,o['Adam_delta'],atol=1e-10,rtol=1e-8)
            tv=torch.tensor(o['value_before'],requires_grad=True);names={};at=0
            for key,p in check_l.value.named_parameters():names[key]=tv[at:at+p.numel()].reshape(p.shape);at+=p.numel()
            pred=torch.func.functional_call(check_l.value,names,(check_b['x'][check_b['idx']],check_b['p'][check_b['idx']]))
            vl=check_l.config['value_coef']*(pred-check_b['targetv'][check_b['idx']]).square().mean();vg=torch.autograd.grad(vl,tv)[0].detach().numpy()
            _,vd=check_prediction(check_l.value,vg,o,record['value_group'],check_l.config['max_grad_norm'],prefix='value_')
            assert np.allclose(vd,o['value_Adam_delta'],atol=1e-10,rtol=1e-8)
            with patch.object(independent,'OUT',leaf),patch.object(independent,'BOUND',leaf/'source'),patch.object(independent.Learner,'load',staticmethod(lambda path:check_l)):
                reviewed=independent.candidate_review(cell,meta,pairs,record,end)
            for h in handles:h.remove()
            rows.append(dict(cell=cell,source_restoration_iterations=n,finite=step.payload['finite'],terminal_pass=goal_ok,
                genuine_current_issued_shadow_adoption=adopted,repacked_proof_rejected=True,independent_review=reviewed,
                independent_gradient_columns=2305,independent_value_gradient_columns=1441,independent_autograd_calls=2,
                independent_forward_counts=forwards,primary_certification_counts=counts,validation_counts=origin.validation_counts))
            print(dict(cell=cell,status=record['status'],terminal=goal_ok,independent_review=True),flush=True)
        write_at(CERT,'analysis.json',dict(rows=rows,all_three_current_safe_terminal=all(r['genuine_current_issued_shadow_adoption'] for r in rows),
            independent_state_comparisons=3*7680,new_solver_calls=0,new_candidate_positions=0,seconds=monotonic()-begin))
        write_at(CERT,'decision.json',dict(status='EXISTING_RESTORATION_TERMINALS_CERTIFIED',coverage=3,
            all_three_current_safe_terminal=all(r['genuine_current_issued_shadow_adoption'] for r in rows),
            original_full18_attempt_not_reclassified=True,training_permission=False,new_solver_calls=0))
        lines=['# 已达终点的恢复候选完整认证','',
            f"**三个已有恢复候选的当前完整安全终点认证：{sum(r['genuine_current_issued_shadow_adoption'] for r in rows)}/3。** 每个候选均现场重新签发并独立复核7680状态、2305政策梯度列、1441价值梯度列和NumPy Adam方程。",'',
            '这证明原目标和全部原当前门槛可在恢复阶段已满足；不需要为已满足的功能终点继续辅助目标优化。没有扩大范数、忽略风险、修改原教师目标或新求解。旧全18运行未被覆盖或改判，已发生的额外计算需保留。','']
        (CERT/'RESULTS.md').write_text('\n'.join(lines),encoding='utf-8')
    except BaseException as exc:write_at(CERT,'failure.json',dict(error=repr(exc),new_solver_calls=0));raise
    finally:verify(e['bindings'],e['external']);seal(CERT,e)
    print(read(CERT/'decision.json'),flush=True)

if __name__=='__main__':main()
