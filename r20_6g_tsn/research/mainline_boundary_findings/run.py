import json
import hashlib
import sys
from pathlib import Path
import numpy as np
from ..mainline_boundary_attribution.common import REPO,ROOT,read,sha

PARENT=ROOT/'artifacts/mainline_boundary_attribution_v1'
OUT=ROOT/'artifacts/mainline_boundary_findings_v1'


def write(name,value):
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/name).open('x',encoding='utf-8') as f:
        json.dump(value,f,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False);f.write('\n')


def verify():
    e=read(OUT/'evidence_manifest.json');bad=[p for p,h in {**e['files'],**e['source_bindings']}.items() if sha(REPO/p)!=h]
    assert not bad,bad
    print(dict(read_only=True,posthoc_algebraic_findings_verified=True,mismatches=[],optimizer_step_calls=0,original_G8=False))


def main():
    if '--verify' in sys.argv:verify();return
    if OUT.exists():raise FileExistsError('Findings already sealed')
    assert read(PARENT/'review.json')['passed']
    from rl_training.stage8c4n_learning import torch
    parent=read(PARENT/'evidence_manifest.json');sources=dict(parent['files'])
    assert not [p for p,h in sources.items() if sha(REPO/p)!=h]
    sources[(PARENT/'evidence_manifest.json').relative_to(REPO).as_posix()]=sha(PARENT/'evidence_manifest.json')
    sources[Path(__file__).relative_to(REPO).as_posix()]=sha(Path(__file__))
    rows=[]
    for path in sorted((PARENT/'cells').glob('*.json')):
        row=read(path);name=path.stem;v,seed,cp=row['variant'],row['seed'],row['checkpoint']
        checkpoint=ROOT/f'artifacts/stage8c4n/{v}/seed{seed}/checkpoint{cp}.pt'
        sources[checkpoint.relative_to(REPO).as_posix()]=sha(checkpoint)
        group=torch.load(checkpoint,map_location='cpu',weights_only=False)['optimizer']['param_groups'][0]
        b1,b2=group['betas'];step=row['original_update']
        with np.load(PARENT/f'bundles/{name}.npz',allow_pickle=False) as a:
            g=a['g_total'];den=np.sqrt(a['moment_v_predicted']/(1-b2**step))+group['eps']
            multiplier=-group['lr']/(1-b1**step)
            history=multiplier*b1*a['moment_m_before']/den
            current=multiplier*(1-b1)*g*row['clip_scale']/den
            delta=a['delta_predicted']
            assert np.allclose(history+current,delta,atol=1e-10,rtol=1e-8)
            total=float(np.dot(g,delta));old=float(np.dot(g,history));new=float(np.dot(g,current))
            assert abs(total-old-new)<=1e-10 and new<=1e-10
            before=a['logits_before'];after=a['logits_after'];targets=a['dt'];weights=a['dw'];mask=a['dm']
            def ce(scores):
                maximum=scores.max(axis=1)
                logsum=maximum+np.log(np.exp(scores-maximum[:,None]).sum(axis=1))
                return (logsum-scores[np.arange(len(scores)),targets])*weights
            cb,ca=ce(before),ce(after)
            teacher_ce_delta=float((ca-cb).mean())
            multi=mask.sum(1)>1
            multi_ce_delta=float((ca[multi]-cb[multi]).mean())
            ties_before=all(np.all(scores[legal]==scores[legal][0]) for scores,legal in zip(before,mask))
        fb,fa=row['finite_objective_before'],row['finite_objective_after']
        if v=='B4':guide_delta=row['lambda_guide']*.5*((fa['own']-fb['own'])+(fa['static_a']-fb['static_a']))
        else:guide_delta=fa['total']-fb['total']
        rows.append(dict(cell=name,variant=v,seed=seed,checkpoint=cp,original_update=step,
            gradient_dot_delta=total,gradient_dot_carried_moment_part=old,gradient_dot_current_gradient_part=new,
            history_dominates_current_descent=total>1e-10 and old>abs(new),
            decomposition_is_fixed_denominator_algebra_not_counterfactual=True,
            guide_batch_finite_change=guide_delta,full_teacher_CE_change_posthoc=teacher_ce_delta,
            multi_teacher_CE_change_posthoc=multi_ce_delta,all_legal_logits_tied_before=ties_before,
            finite_total_change=fa['total']-fb['total'],behavior=row['behavior']))
    initial=[r for r in rows if r['checkpoint']==0];middle=[r for r in rows if r['checkpoint']==3];b4=[r for r in rows if r['variant']=='B4']
    conclusion=dict(initial_cells=len(initial),initial_batch_guidance_descended=sum(r['guide_batch_finite_change']<0 for r in initial),
        initial_cells_with_structural_regret_worsening=sum(r['behavior']['all']['regret_increased']>0 for r in initial),
        initial_regret_worsening_range=[min(r['behavior']['all']['regret_increased'] for r in initial),max(r['behavior']['all']['regret_increased'] for r in initial)],
        initial_exact_ties_verified=all(r['all_legal_logits_tied_before'] for r in initial),
        middle_cells_no_static_action_change=sum(r['behavior']['all']['changed']==0 for r in middle),
        B4_cells_guidance_descended=sum(r['guide_batch_finite_change']<0 for r in b4),
        B4_cells_total_descended=sum(r['finite_total_change']<0 for r in b4),
        history_dominance_cells=[r['cell'] for r in rows if r['history_dominates_current_descent']],
        universal_PPO_cancels_guidance_supported=False,RL_unique_failure_supported=False,
        full_training_failure_cause_proved=False,old_No_Go_reversed=False,original_G8=False,
        posthoc_metrics=['fixed_denominator_Adam_moment_decomposition','full_teacher_CE_from_sealed_logits'])
    write('findings.json',dict(rows=rows,conclusion=conclusion,optimizer_step_calls=0,new_policy_forwards=0,new_environment_steps=0,
                             scope='posthoc_read_only_algebra_on_sealed18_boundary_cells'))
    lines=['# 原训练更新归因：经过独立复核的结论','',
        '**18个边界首批完成恢复；没有恢复完整训练失败原因。** 原轨迹12次重建、30720决策；训练更新和optimizer.step均为0。','',
        '1. B4六个单元的加权指导与完整目标均下降，不支持这两个边界上“PPO普遍抵消teacher”。这是有限范围结论。',
        '2. 初始化9个单元的原首批指导目标均下降，但全静态teacher状态均出现结构regret恶化，范围402～407条/7680。BC/B6亦出现，不能归因于RL独有。初始化所有合法logit精确平局；首步打破原deadline/ID选择的平局，优化loss与保护结构动作不能等同。',
        '3. checkpoint3后9个单元中7个静态greedy动作完全不变；B4 seed19与B6 seed19各改善1条、恶化0条。目标下降不等于跨过动作边界。',
        '4. B6 seed7/19在原更新121的推导Adam方向上，当前完整监督目标的一阶及有限变化为正。固定同一实际二阶分母分解时，保存一阶moment的贡献压过当前梯度下降分量。该现象不使用PPO，不能解释为RL回报破坏指导。','',
        '## 动量分解的含义','',
        '令d为已恢复更新的同一bias-corrected二阶分母，k=lr/(1−β1^step)，则Δ=−kβ1m_before/d−k(1−β1)g_clipped/d。',
        '本轮clip=1，所以当前梯度分量对当前完整目标的一阶变化必为非正；若总变化为正，已有moment项必须占主导。全部18个单元验证和原delta一致。',
        '**这只是固定分母下的精确代数分解，不是重新运行“去动量”Adam，也不是把PPO/CE各自优化器步骤相加。** 不能据此改变β、清空moment或断言moment导致最终SLA失败。',
        '', '## 下一步仍沿原题目','',
        '当前定位更具体：原显式指导已进入优化并能降低其目标，但目标下降、打破初始化平局、保护G优先级及闭环合同保持之间仍未等价；已有moment也可能使特定边界更新偏离当前目标的负梯度。',
        '先记录这些原方法机制，不直接改teacher、loss、reward、critic、mask或Adam。原E2已证明仅换对称point-label不能修复这批排序；原E5投影仍No-Go。任何修复需单独有界对照，不以本诊断解锁训练。','',
        '## 覆盖与未知','',
        '只覆盖B4/BC/B6三seed的更新1/121，共18/2160个原更新；均为normal。其余2142个、joint/stress实际更新和完整失败因果链仍未恢复。',
        '更新后逐batch参数历史未保存；delta是同源重建目标与保存moment的推导，动作结果是临时原步长functional探针，不是新闭环执行或历史已保存的有限变化。',
        'full-teacher CE与动量分解是在主18单元复核完成后的只读补充，标为posthoc；没有改变原成功阈值、方法、场景或科学结论门槛。状态可能重复，不作为独立样本显著性。',
        'G8_original=false、G8_claims_closure=true；所有No-Go及Learning/Amortization/Closed-loop收益false保持，无V3/8C-5/认证开发访问。']
    with (OUT/'RESULTS.md').open('x',encoding='utf-8') as f:f.write('\n'.join(lines)+'\n')
    files={p.relative_to(REPO).as_posix():sha(p) for p in OUT.glob('*') if p.is_file()}
    write('evidence_manifest.json',dict(files=files,source_bindings=sources,posthoc=True,original_G8=False))
    print(conclusion);verify()


if __name__=='__main__':main()
