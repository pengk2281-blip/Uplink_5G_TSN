from .common import *


def main():
    assert not (OUT/'completion.json').exists()
    bindings();e=read(OUT/'execution_complete.json');r=read(OUT/'review.json');c=read(CONFIG)
    assert e['complete'] and r['passed']
    write('decision.json',dict(design_complete=True,input_readiness_passed=True,synthetic_expression_review_passed=True,
        design_is_available_for_specific_static_trial_approval=True,
        universal_margin_protection=False,universal_greedy_regret_protection=False,
        cross_state_interference_eliminated=False,
        actual_original_state_repair_success='unknown',finite_behavior_gate_executed=False,
        old_final_displacement_candidate_reopened=False,
        first_repair_gate_passed=False,training_permission=False,
        loss_change_execution_authorized=False,original_candidate_execution_authorized=False,
        next_action='await_explicit_approval_of_only_static_guidance_loss_and_one_bounded_finite_check',
        G1_G7=True,original_G8=False,G8_claims_closure=True,
        Learning_Benefit=False,Amortization_Benefit=False,Closed_loop_Benefit=False,
        RL_independent_necessity=False,V3=False,Stage8C5=False,
        three_independent_original_innovations_certified=False,
        historical_exceptions=read(OUT/'entry.json')['historical_exceptions']))
    text='\n'.join([
        '# 原静态指导整改：设计与事前验收审查完成','',
        '2026-10-08。完成唯一拟变更条款、数值原型、输入接口及独立设计复核；尚未在原策略上运行新loss或候选。', '',
        '拟变更只有原静态teacher CE项：使用原完整G的归一化期望结构regret。自身CE、PPO/环境reward/critic、teacher、Z/Y/H/O、网络/初始化、采样/权重/源系数、Adam及student在线输入保持。student在线仍不运行exact O。完整原G来自既有静态元数据，而非teacher_data.pt内新增字段。', '',
        '## 已完成检查','',
        '7680条原静态记录的完整G、动作序列、合法标量teacher最优性、features/mask/target/weight和record ID绑定全部通过；无新增teacher数据、O查询或环境重放。未反序列化own public记录，按冻结annotate源码确定其未保存全动作G字段，本提案不恢复该信息。', '',
        f"纯合成检查17类，15个数值样例、6个链式样例；原型实际计算24次loss/解析logit梯度。独立实现检查{r['finite_difference_logit_coordinates']}个logit坐标及6个参数方向，实际计算{r['scalar_value_calls']}次标量值；最大有限差分误差{r['max_finite_difference_error']:.6g}，低于事前1e-8标准。", '',
        '反例一已确认：新期望loss下降仍可使greedy原G-regret由0变正。反例二已确认：两个状态自身方向各有利，共享更新仍可损害一个状态。另有一个合成有限纠错样例；它不表示原策略已修复。', '',
        '因此新项表达式与原CE不同、可直接利用结构代价，但没有普遍margin、greedy行为或跨状态保护保证。必须依靠事前完整有限检查判定原状态是否通过，不能用合成可能性替代。该标准表达式不认证原创性或RL独有机制。', '',
        '## 下一步的具体范围','',
        '只有明确批准本项loss变更后，才允许原18边界一次有限静态检查：每个边界全2996保护pair与7680状态，保留原采样、clip/Adam及moment，无solver/缩步/追加seed/挑成功点。全部margin门、逐状态原G-regret不增加、已有错误纠正、原/新batch目标不升、位移不退化及合法性必须同时成立。', '',
        '未来暂定预算：执行720秒、独立复核720秒、每边界40秒、256MiB、尝试1次、重试0；它是待批准配置，不是本轮消费。具体执行代码及输入/运行库必须在原状态计算之前绑定。旧最终位移候选保持停止。', '',
        'B门尚未执行，C/D不自动进入，训练继续禁止。原4N配置、NI和收益门槛不改；BC/B6未来需共用同一静态项，监督改善不能自动认证RL独立增益。', '',
        f"本轮设计执行{e['seconds']:.3f}秒、独立复核{r['seconds']:.3f}秒，各在60秒内。原策略前向/梯度/参数候选/optimizer.step/环境重放/exact O/solver/扰动checkpoint/认证语义读取均为0。旧文件hash绑定保持，历史4N例外保留。", '',
        '**当前状态：设计完整、可申请具体静态试验；修复成功未知。G1～G7=true，G8_original=false，G8_claims_closure=true；全部收益及RL独立必要性=false；训练/V3/正式8C-5=false。**', '',
        '设计与函数：[MAINLINE_STATIC_GUIDANCE_DESIGN_V1.md](../../docs/MAINLINE_STATIC_GUIDANCE_DESIGN_V1.md)；配置：[mainline_static_guidance_design_v1.json](../../configs/mainline_static_guidance_design_v1.json)。逐项检查、计数、输入绑定、权限及manifest均在本目录。'])
    with (OUT/'RESULTS.md').open('x',encoding='utf-8') as f:f.write(text+'\n')
    bindings();write('completion.json',dict(sealed=True,independent_review_passed=True,original_candidate_execution=False,
        original_file_mismatches=0,training_permission=False,original_G8=False))
    write('evidence_manifest.json',dict(files={p.relative_to(REPO).as_posix():sha(p) for p in sorted(OUT.rglob('*')) if p.is_file()},
        self_excluded=True,training_permission=False,original_G8=False))
    print(dict(design_sealed=True,actual_repair_success='unknown',training_permission=False,original_G8=False))


if __name__=='__main__':main()
