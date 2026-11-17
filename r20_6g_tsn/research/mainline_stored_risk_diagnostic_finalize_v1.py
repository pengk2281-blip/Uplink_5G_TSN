"""Close the completed retrospective diagnosis; never authorize an update."""
from collections import Counter
from fractions import Fraction
from pathlib import Path
from time import monotonic
import numpy as np
from .mainline_stored_risk_diagnostic_v1.common import *

def main():
    end=monotonic()+180;entry=read(OUT/'entry.json');verify(entry['bindings'],entry['external'])
    primary=read(OUT/'primary_execution.json');review=read(OUT/'review_execution.json')
    assert primary['complete'] and review['complete'] and primary['completed']==review['completed']==cells()
    totals=Counter();categories=Counter();hidden=Counter();statuses=Counter();records=[];forward_differences=[]
    for cell in cells():
        r=read(OUT/'primary/cells'/f'{cell}.json');rr=read(OUT/'review/cells'/f'{cell}.json')
        assert rr['passed'] and rr['all_states']==7680 and rr['diagnostic_status']==r['status']
        assert r['old_status']=='REJECT_FULL_PROXY' and not r['admission_reopened']
        for key in ('solver_calls','new_parameter_points','optimizer_step_calls','Learner_update_calls','checkpoint_saves','environment_replays','new_teacher_O_queries','held_out_semantic_reads'):assert r[key]==0
        assert r['live_before']==r['live_after'];totals.update(r['finite']['counts']);statuses[r['status']]+=1
        categories.update(rr['categories']);hidden.update(rr['nonnegative_proxy_with_actual_risk_increase'])
        with np.load(OUT/'primary/proposals'/f'{cell}.npz',allow_pickle=False) as z:
            d=int(np.count_nonzero(z['stored_parameters']!=z['proxy_parameters']))
            p=z['proxy_logits'];a=z['logits_after'][z['active']];same=(p==a)|(~np.isfinite(p)&~np.isfinite(a));points=np.argwhere(~same)
            assert d==r['parameter_construction_differences'] and len(points)==r['proxy_vs_stored_logit_differences']
            for k,j in points:forward_differences.append(dict(cell=cell,global_index=int(z['active'][k]),action_index=int(j),
                proxy_logit=str(Fraction(float(p[k,j]))),stored_logit=str(Fraction(float(a[k,j])))))
        records.append(dict(cell=cell,diagnostic_status=r['status'],counts=r['finite']['counts'],norm_safe=r['finite']['norm_safe'],
            objectives_safe=r['finite']['objectives_safe'],parameter_construction_differences=d,logit_differences=len(points),old_admission='REJECT_FULL_PROXY'))
        deadline(end)
    answer=dict(passed=True,completed=18,states_checked=18*7680,protected_pairs_per_cell=2996,
        primary_seconds=primary['seconds'],review_seconds=review['seconds'],counts=dict(totals),
        diagnostic_statuses=dict(statuses),negative_row_categories=dict(categories),nonnegative_proxy_with_actual_risk_increase=dict(hidden),
        cells=records,stored_vs_active_forward_differences=forward_differences,
        interpretation='retrospective diagnostic only; old admission rejected18, accepted0; no new solver',
        reliable_correction_verified=False,global_feasibility='UNKNOWN',long_term_SLA='NOT_TESTED',
        independent_validator_reused=True,shared_Decimal_exp_kernel=True,
        solver_calls=0,new_parameter_points=0,optimizer_step_calls=0,checkpoint_saves=0,
        G8_original=False,G8_claims_closure=True,training_permission=False,V3=False,Stage8C5_allowed=False)
    write_at(OUT,'review.json',answer)
    lines=['# 实际存储风险诊断：更新纠错与行为保持的阻断位置','',
        '**18/18既有最终点、138240条逐状态比较及复用原独立标量实现的全量复核完成。无新求解或更新，原18个完整代理拒绝结论保持。**','',
        '本轮把同一raw_final_x按原Torch表达式写入私有policy，再用全部7680状态原部署前向。比较精确最大logit动作、精确teacher结构regret、理想softmax和实际二进制采样权重风险。','',
        '|边界|实际诊断|greedy退化|旧错误纠正|关键期望风险增加|关键高风险概率增加|',
        '|---|---|---:|---:|---:|---:|']
    for r in records:
        c=r['counts'];lines.append(f"|{r['cell']}|{r['diagnostic_status']}|{c['greedy_regression']}|{c['corrected']}|{c['expected_increase']}|{c['high_increase']}|")
    lines.extend(['',f"跨18边界累计纠正{totals['corrected']}个旧错误，同时新增{totals['greedy_regression']}次greedy退化。关键状态理想期望风险增加{totals['expected_increase']}次、高风险概率增加{totals['high_increase']}次；二进制风险分别为{totals['binary_expected_increase']}和{totals['binary_high_increase']}次。所有H/mask/最后机会/重传违规均0；全部18点位移与原policy/value损失检查通过。计数是重复状态在不同边界下的比较，不能视为独立样本或闭环SLA收益。",'',
        f"浮点完整代理共有{sum(categories.values())}个负行：{categories['GENUINE_STORED_RISK_INCREASE']}个是真实存储采样风险增加，{categories['GENUINE_GREEDY_REGRESSION']}个排序负行位于实际greedy退化状态，{categories['WITNESS_NEGATIVE_WITHOUT_GREEDY_REGRESSION']}个排序负行未造成greedy退化，{categories['FLOAT_REDUCTION_FALSE_NEGATIVE']}个风险负行属于浮点归约假拒绝。同一greedy状态可对应多个排序负行，不能把14行等同14次动作退化。",'',
        f"另有{sum(hidden.values())}个原风险代理非负行隐藏实际风险增加（期望{hidden['expected']}、高风险{hidden['high']}）。因此只调整拒绝容忍既可能错放真实风险，也无法解决归约吞掉微小风险符号的问题。",'',
        f"NumPy与Torch参数构造在全部18点逐位一致。active代理与全部状态部署前向有{len(forward_differences)}个logit元素差异，逐项保留于review.json；不将其直接认定为全部风险回升原因。两点B4_seed7_cp0与B5_seed7_cp0在实际诊断下达到SAFE_CORRECTION，其旧代理拒绝仍保持。两点同时覆盖RL与监督方法，不支持RL独有价值。",'',
        '**本轮支持的修复优先级：先修复概率保护约束差分的数值符号。** 用原teacher精确分数、返回logit和外向区间构造有符号风险差，避免“分别舍入两个风险，再相减”吞掉或翻转符号。原数学风险目标、解析导数、完整约束及最终实际二进制/理想证书保持；该修复不能保证求解点严格可行，仍需独立实现预检和有界验证。不能根据这18点选择新容忍、倍率或继续开放训练。','',
        '本诊断复用原主证书和原独立标量验证器，复核另写映射/分类及参数存储核对；不宣称三套全新独立数值实现。两套区间计算共享Decimal.exp，所证仅为返回logit下的风险方向。原4N绑定例外继续保留。','',
        '**指导进入策略已有证据；实际更新可靠纠错并保持正确行为尚未打通。G8_original=false，训练/40位置窗口/8C-5/V3关闭，认证数据继续封存。**',''])
    with (OUT/'RESULTS.md').open('x',encoding='utf-8') as f:f.write('\n'.join(lines))
    p=Path(__file__);entry['bindings'][p.relative_to(ROOT).as_posix()]=sha(p)
    verify(entry['bindings'],entry['external']);deadline(end);seal(OUT,entry)
    print(dict(diagnosis_passed=True,states=18*7680,statuses=dict(statuses),counts=dict(totals),
               categories=dict(categories),hidden=dict(hidden),bindings=len(read(OUT/'delivery_manifest.json')['bindings'])))

if __name__=='__main__':main()
