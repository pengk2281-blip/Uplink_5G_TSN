"""Exploratory gradients at three already observed positions; never optimizes."""
from pathlib import Path
from time import monotonic
from fractions import Fraction as F
import numpy as np,torch
from .mainline_continuous_full18_v1.common import ROOT,BASE,OUT,read,sha,verify,write_at,save_at,seal
from .mainline_continuous_correction_trial_v1.constructor import common_gap
from .mainline_safe_witness_trial_v1.base_review import arrays_for
from .mainline_behavior_contract_review_20261008.common import load_metadata
from .mainline_behavior_repair_trial_v1.math_core import named
from .mainline_behavior_repair_trial_v1.transaction import snapshot,digest
PROBE=BASE/'artifacts/mainline_continuous_zero_gap_probe_v1'
PROTO=BASE/'docs/MAINLINE_CONTINUOUS_ZERO_GAP_PROBE_V1_PROTOCOL.md'
CELL='B4_seed19_cp0'

def arrays(p):
    with np.load(p,allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}

def main():
    if PROBE.exists():raise FileExistsError('one exploratory fixed-position gradient probe')
    begin=monotonic();torch.set_num_threads(1)
    old=BASE/'artifacts/mainline_endpoint_gate_repair_v1';parent=BASE/'artifacts/mainline_continuous_correction_close_v1/delivery_manifest.json'
    leaf=OUT/'origins'/CELL/'path01/solver';target_file=OUT/'targets'/f'{CELL}.json';boot_file=OUT/'bootstrap'/f'{CELL}.npz'
    files=[parent,Path(__file__),PROTO,target_file,boot_file,leaf/'plan.json',
        leaf/f'accepted_positions/{CELL}/position066.json',leaf/f'accepted_arrays/{CELL}/position066.npz',
        old/'cells'/f'{CELL}.json',old/'proposals'/f'{CELL}.npz']
    m=read(parent);e=dict(bindings={**m['bindings'],**{p.relative_to(ROOT).as_posix():sha(p) for p in files}},external=m['external'],
        stage='EXPLORATORY_ALREADY_OBSERVED_POSITION_GRADIENTS',new_solver_calls=0,new_candidate_positions=0,
        old_and_ongoing_acceptance_changed=False,training_permission=False)
    verify(e['bindings'],e['external']);write_at(PROBE,'entry.json',e)
    try:
        meta,_=load_metadata();l,b,source,_=arrays_for(CELL);before=snapshot(l).fingerprint();boot=arrays(boot_file)
        target=read(target_file)['target'];i=target['global_index'];q=target['q'];assert len(target['bad'])==1;j=target['bad'][0]
        record=read(leaf/f'accepted_positions/{CELL}/position066.json');assert record['stage']=='restoration' and record['mode']==0
        accepted=arrays(leaf/f'accepted_arrays/{CELL}/position066.npz');radius=read(leaf/'plan.json')['norm_reserve']['radius']
        theta0=boot['theta'];assert np.array_equal(theta0,source['theta_before'])
        assert digest(theta0)==read(leaf/'plan.json')['norm_reserve']['theta_hash']
        theta_restored=theta0+radius*accepted['v'];old_prop=arrays(old/'proposals'/f'{CELL}.npz');old_theta=old_prop['stored_parameters']
        assert read(old/'cells'/f'{CELL}.json')['status']=='SAFE_CORRECTION'
        counts=dict(policy_forward_batches=2,policy_forward_states=len(b['ids'])+len(b['idx']),value_forward_batches=0,
            value_forward_states=0,autograd_calls=0,new_solver_calls=0,new_candidate_positions=0)
        def forward(module,args):counts['policy_forward_batches']+=1;counts['policy_forward_states']+=len(args[0])
        handle=l.policy.register_forward_pre_hook(forward);rows=[]
        for role,theta in [('original',theta0),('current_restoration_endpoint',theta_restored),('previous_certified_endpoint',old_theta)]:
            t=torch.tensor(theta,requires_grad=True)
            logits=torch.func.functional_call(l.policy,named(l.policy,t),(b['dx'][i:i+1],b['dp'][i:i+1],b['dm'][i:i+1]))[0]
            loss=logits[q]-logits[j];g=torch.autograd.grad(loss,t)[0].detach().numpy();counts['autograd_calls']+=1
            actual=F(float(logits[q].detach()))-F(float(logits[j].detach()))
            if role=='previous_certified_endpoint':assert np.array_equal(logits.detach().numpy(),old_prop['logits_after'][i])
            displacement=theta-theta0;norm=float(np.linalg.norm(displacement));gn=float(np.linalg.norm(g))
            cosine=float(np.dot(g,displacement)/(gn*norm)) if gn and norm else None
            tangent=g-(np.dot(g,displacement)/np.dot(displacement,displacement))*displacement if norm else g.copy()
            rows.append(dict(role=role,exact_gap=str(actual),rounded_gap=float(loss.detach()),gradient_norm=gn,
                normalized_direction_derivative=radius*gn,displacement_norm=norm,norm_ratio=norm/radius,
                radial_cosine=cosine,tangent_gradient_norm=float(np.linalg.norm(tangent)),
                terminal_margin_pass=actual>=F(read(target_file)['original_terminal_positive_margin'])))
            save_at(PROBE,f'{role}.npz',dict(theta=theta,target_gradient=g,logits=logits.detach().numpy()))
        handle.remove();assert snapshot(l).fingerprint()==before
        write_at(PROBE,'analysis.json',dict(cell=CELL,target=target,rows=rows,counts=counts,
            derivative_scope='one frozen q-bad pair, all 2305 columns; not full joint feasible directions',
            old_target_identical=target==read(BASE/'artifacts/mainline_safe_witness_trial_v1/representation'/f'{CELL}.json')['joint_correction']['target'],
            actual_local_learner_unchanged=True,no_training_or_adoption=True,seconds=monotonic()-begin))
        lines=['# 零初始间隔点的已有位置梯度诊断','',
            '仅比较三个已观察位置，不重跑求解、不产生新候选、不改变全18运行或旧认证。以下梯度用于检验径向停滞假设，不证明联合约束可行或不可行。','',
            '|位置|精确得分差的浮点表示|梯度范数|径向余弦|切向梯度范数|终点余量|','|---|---:|---:|---:|---:|---|']
        for r in rows:lines.append(f"|{r['role']}|{float(F(r['exact_gap'])):.12g}|{r['gradient_norm']:.12g}|{r['radial_cosine']}|{r['tangent_gradient_norm']:.12g}|{r['terminal_margin_pass']}|")
        lines+=['',f"新增政策前向{counts['policy_forward_batches']}批/{counts['policy_forward_states']}状态，目标autograd{counts['autograd_calls']}次，包含读取原批次的2批损失前向。无价值前向、Adam预测、新求解或训练。梯度每个位置全部2305列；其切向分量只相对原范数球，不包含全部风险、动作和目标保护。",'']
        (PROBE/'RESULTS.md').write_text('\n'.join(lines),encoding='utf-8')
        write_at(PROBE,'decision.json',dict(status='FIXED_POSITION_ZERO_GAP_GRADIENT_PROBE_CLOSED',
            positions_observed=3,new_candidate_positions=0,new_solver_calls=0,training_permission=False))
    except BaseException as exc:write_at(PROBE,'failure.json',dict(error=repr(exc),new_solver_calls=0));raise
    finally:verify(e['bindings'],e['external']);seal(PROBE,e)
    print(read(PROBE/'analysis.json'),flush=True)

if __name__=='__main__':main()
