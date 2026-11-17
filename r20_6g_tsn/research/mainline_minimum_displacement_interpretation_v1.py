"""Read-only norm gains, comparison-origin counterexample and proof limits."""
from pathlib import Path
from time import monotonic
from fractions import Fraction as F
from itertools import zip_longest
import json,gzip
from .mainline_safe_witness_trial_v1.common import ROOT,BASE,read,sha,verify,write_at,seal

OUT=BASE/'artifacts/mainline_minimum_displacement_interpretation_v1'
PARENT=BASE/'artifacts/mainline_displacement_lower_bound_v1'
RUN=BASE/'artifacts/mainline_minimum_displacement_trial_v1'
BEFORE=BASE/'artifacts/mainline_radius_compatibility_trial_v1_1'
PROTO=BASE/'docs/MAINLINE_MINIMUM_DISPLACEMENT_INTERPRETATION_V1_PROTOCOL.md'
CELLS=['B4_seed7_cp3','B5_seed42_cp3','B5_seed7_cp3']

def main():
    if OUT.exists():raise FileExistsError('one read-only interpretation')
    begin=monotonic();m=read(PARENT/'delivery_manifest.json');verify(m['bindings'],m['external'])
    assert read(RUN/'review.json')['passed'] and read(RUN/'decision.json')['new_lower_displacement_witnesses']==3
    files=[Path(__file__),PROTO,PARENT/'delivery_manifest.json']
    e=dict(bindings={**m['bindings'],**{p.relative_to(ROOT).as_posix():sha(p) for p in files}},external=m['external'],
        new_solver_or_network_or_J=0,original_acceptance_changed=False,training_permission=False)
    write_at(OUT,'entry.json',e);rows=[]
    try:
        for cell in CELLS:
            old=read(BEFORE/'cells'/f'{cell}.json');new=read(RUN/'cells'/f'{cell}.json');lower=read(PARENT/'cells'/f'{cell}.json')
            supervision=read(RUN/'supervision'/f'{cell}.json')
            assert supervision['owned_process_exited'] and supervision['exit_code']==0 and supervision['stop_reason'] is None
            assert new['solver']['raw_success'] and new['solver']['raw_status']==0
            assert new['new_lower_displacement_witness'] and new['status']=='UNSAFE' and not new['finite']['norm_safe']
            assert new['all_other_original_protections_pass']
            counts=dict(critical_binary_expected_increase_vs_parent=0,critical_binary_high_increase_vs_parent=0,
                greedy_regression_vs_parent=0,states=0)
            maxe=maxh=F()
            with gzip.open(BEFORE/'states'/f'{cell}.jsonl.gz','rt',encoding='utf-8') as bs,\
                 gzip.open(RUN/'states'/f'{cell}.jsonl.gz','rt',encoding='utf-8') as ns:
                for a,b in zip_longest(bs,ns):
                    assert a is not None and b is not None
                    a,b=json.loads(a),json.loads(b)
                    assert a['global_index']==b['global_index']==counts['states'] and a['input_hash']==b['input_hash']
                    assert a['critical']==b['critical'] and a['before_regret']==b['before_regret'] and a['binary_before']==b['binary_before']
                    counts['states']+=1;counts['greedy_regression_vs_parent']+=F(b['after_regret'])>F(a['after_regret'])
                    if a['critical']:
                        de=F(b['binary_after']['expected'])-F(a['binary_after']['expected'])
                        dh=F(b['binary_after']['high'])-F(a['binary_after']['high'])
                        counts['critical_binary_expected_increase_vs_parent']+=de>0
                        counts['critical_binary_high_increase_vs_parent']+=dh>0
                        maxe=max(maxe,de);maxh=max(maxh,dh)
            assert counts['states']==7680
            assert counts['critical_binary_expected_increase_vs_parent']>0
            assert new['finite']['counts']['binary_expected_increase']==new['finite']['counts']['binary_high_increase']==0
            row=dict(cell=cell,previous_norm_ratio=old['exact_norm']['norm_ratio'],new_norm_ratio=new['exact_norm']['norm_ratio'],
                radius_reduction_percent=100*(1-new['exact_norm']['norm_ratio']/old['exact_norm']['norm_ratio']),
                iterations=new['solver']['iterations'],parameters=new['counts']['parameter_evaluations'],J=new['counts']['jacobian_evaluations'],
                objectives=new['solver']['objective_calls'],policy_old=old['finite']['policy_objective_after'],
                policy_new=new['finite']['policy_objective_after'],
                entry_binary_expected_old=float(F(old['finite']['entry_binary_expected_after'])),
                entry_binary_expected_new=float(F(new['finite']['entry_binary_expected_after'])),
                predecessor_comparison=counts,max_critical_binary_expected_increase_vs_parent=str(maxe),
                max_critical_binary_high_increase_vs_parent=str(maxh),
                origin_comparison_safe=True,sequential_update_from_parent_not_certified=True,
                ideal_fixed_target_necessary_radius_ratio_lower=lower['ideal_fixed_target_necessary_radius_ratio_lower'],
                actual_binary64_lower_bound_certified=False,global_safe_minimum_certified=False,
                margin_declines_vs_origin=new['finite']['counts']['margin_declines'],
                worker_seconds=supervision['seconds'],peak_MiB=supervision['sampled_peak_working_set_bytes']/2**20)
            rows.append(row)
        write_at(OUT,'analysis.json',dict(cells=rows,new_solver_or_network_or_J=0,
            comparison_origin_is_original_checkpoint_not_previous_shadow_witness=True,
            frozen_acceptance_not_changed=True,original6_status='3/6',original18_revalidated=False))
        lines=['# 最小位移诊断：效果、下界与比较基准','',
            '**三点均找到较小且相对原始参数满足其他保护的实际见证；原上范数仍拒绝，原六点正式3/6不变。**','',
            '|边界|旧倍率→新倍率|位移减少|迭代|参数/J|',
            '|---|---:|---:|---:|---:|']
        for r in rows:lines.append(f"|{r['cell']}|{r['previous_norm_ratio']:.9g}→{r['new_norm_ratio']:.9g}|{r['radius_reduction_percent']:.4f}%|{r['iterations']}|{r['parameters']}/{r['J']}|")
        lines+=['','**不是连续更新链证书。** 新旧末点都是相对同一原始参数评价的备选更新，上一轮影子末点未提交；不能把本轮求解初始化冒充一次已部署更新。若直接将上一轮末点当作before，下列关键二进制风险会增加：','',
            '|边界|期望风险增加状态|高风险概率增加状态|贪心退化|',
            '|---|---:|---:|---:|']
        for r in rows:
            c=r['predecessor_comparison'];lines.append(f"|{r['cell']}|{c['critical_binary_expected_increase_vs_parent']}|{c['critical_binary_high_increase_vs_parent']}|{c['greedy_regression_vs_parent']}|")
        lines+=['','这些计数由已保存的精确二进制风险有理数逐状态比较得到，没有重新运行网络。它们不推翻相对原始参数风险增加为0的认证，但构成“更小位移意味着所有收益更好”和“不同轮次见证可直接串接”的反例。B4原错误集合的二进制期望风险总和从上一见证约8810.138565增至8810.245806，仍低于原始基准；政策损失进一步降低。目标间隔下降记录保留，不能称全面支配上一候选。','',
            '三个原固定目标的理想模型必要倍率下界约1.17489、1.02044、1.54507；实际较小见证仍为1.96543、3.26297、7.43402。下界与见证之间仍有明显知识空缺，且前者只适用于理想模型、同一固定目标，不能合称实际最小安全位移的严格上下界。三点的5/5/6次局部停止，不证明全局最小或冷启动成本，也不能直接冻结2/4/8为正式上限。','',
            '下一步应优先验证逐步更新比较基准的有限步累积纠错：每步使用当前参数、概率、损失及对应Adam提议重新认证；原单步规范与累计纠错规范分开登记。不得只把较小总位移切段并沿用原始风险或原始Adam半径，冒充真实连续更新认证。任何新规则先在影子诊断中明确，再独立登记全18验证。','',
            '本轮无预算停止、训练、提交、模型保存或新教师查询；每点仍只纠正1处原错误。原18、G8和闭环收益状态保持。','']
        (OUT/'RESULTS.md').write_text('\n'.join(lines),encoding='utf-8');verify(e['bindings'],e['external'])
        write_at(OUT,'decision.json',dict(status='MINIMUM_DISPLACEMENT_INTERPRETATION_CLOSED',cases=3,
            predecessor_binary_risk_counterexample_confirmed=True,new_solver_or_network_or_J=0,
            original_acceptance_changed=False,seconds=monotonic()-begin))
    except BaseException as exc:
        write_at(OUT,'failure.json',dict(error=repr(exc),research_not_repeated=True));raise
    finally:seal(OUT,e)
    print(read(OUT/'decision.json'),flush=True)

if __name__=='__main__':main()
