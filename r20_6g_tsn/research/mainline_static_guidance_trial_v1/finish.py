"""Seal the one trial; never grants training or method certification."""
from .common import *


def main():
    assert not (OUT/'completion.json').exists() and not (OUT/'evidence_manifest.json').exists()
    execution=read(OUT/'execution_complete.json');review=read(OUT/'review.json');assert execution['complete'] and review['passed'];bindings()
    cells=[read(OUT/f'cells/{name}.json') for name in execution['cells']];assert len(cells)==18
    passed=sum(c['scientific_pass'] for c in cells);allpass=passed==18
    failures={c['cell']:[k for k,v in c['gates'].items() if not v] for c in cells if not c['scientific_pass']}
    decision=dict(decision='Static gate passed' if allpass else 'No-Go',registered_boundaries=18,passing_boundaries=passed,
        failing_boundaries=18-passed,failures=failures,next_action='await separately specified training authorization' if allpass else 'stop this static guidance candidate; no result-driven tuning or training',
        training_permission=False,original_G8=False,G8_claims_closure=True,Learning_Benefit=False,Amortization_Benefit=False,
        Closed_loop_Benefit=False,RL_independent_necessity=False,V3=False,Stage8C5=False,
        old_loss_and_NoGo_evidence_preserved=True,not_closed_loop_or_long_term_performance_evidence=True)
    write('decision.json',decision)
    configs={};overall={k:0 for k in cells[0]['state_groups']['all']['counts']}
    for c in cells:
        for k,n in c['state_groups']['all']['counts'].items():overall[k]+=n
        for key,group in c['state_groups'].items():
            if not key.startswith('config:') or '|legal:' in key:continue
            q=configs.setdefault(key,{'states':0,'counts':{}});q['states']+=group['states']
            for k,n in group['counts'].items():q['counts'][k]=q['counts'].get(k,0)+n
    write('summary.json',dict(overall_counts=overall,configuration_counts=configs,
        protected_margin_violations=sum(c['pair_groups']['all']['margin_violations'] for c in cells),
        scientific_gate_pass_counts={k:sum(c['gates'][k] for c in cells) for k in cells[0]['gates']},
        denominators=execution['counts'],counts_are_state_occurrences_across_models_not_independent_traffic=True,
        exact_regret_not_normalized_loss=True,independent_review_passed=True))
    lines=['# 原静态VQ/H/O指导整改：有限行为检查结果','',
        f'2026-10-08。用户明确批准的一次静态试验已完成，独立复核通过。**行为准入结果：{decision["decision"]}，通过{passed}/18个边界。** 训练仍禁止。','',
        '本轮仅将原静态teacher CE替换为原完整G的归一化期望结构regret。B4保留PPO及own CE，B6保留own CE；B5-R是成本敏感监督蒸馏，原B5 BC证据不被替换。原采样、权重、lambda、网络、Adam历史moment和部署规则均沿用。','',
        '全部18边界各检查7680条记录与2996对关键排序，共138240状态出现、53928 pair出现；这是多模型重复诊断，不能当作独立交通样本。','',
        '| 原边界 | margin违规 | 原G-regret恶化 | 原错误纠正至零 | 原目标Δ | 新目标Δ | 位移/原Adam | 全门槛 |',
        '|---|---:|---:|---:|---:|---:|---:|---|']
    for c in cells:
        q=c['state_groups']['all']['counts'];o=c['objectives']
        lines.append(f'| {c["cell"]} | {c["pair_groups"]["all"]["margin_violations"]} | {q["regret_increased"]} | {q["corrected_to_zero"]} | {o["original_after"]["total"]-o["original_before"]["total"]:.6g} | {o["proposed_after"]["total"]-o["proposed_before"]["total"]:.6g} | {c["delta_norm_ratio"]:.4f} | {"通过" if c["scientific_pass"] else "未通过"} |')
    lines.extend(['','总体计数（状态出现次数）：',
        f'- 实际动作改变{overall["changed"]}，原G-regret增加{overall["regret_increased"]}、减少{overall["regret_decreased"]}。',
        f'- 原零regret变为正regret {overall["new_error"]}；原正regret纠正为零{overall["corrected_to_zero"]}。',
        f'- 原1/20高regret阈值进入{overall["high_regret_enter"]}、退出{overall["high_regret_exit"]}。',
        f'- mask/H/last/retry违规分别为{overall["mask_error"]}/{overall["H_error"]}/{overall["last_error"]}/{overall["retry_error"]}。',
        f'- 相比重建的原Adam动作，原G-regret更好{overall["better_than_reconstructed_Adam"]}、更差{overall["worse_than_reconstructed_Adam"]}。原Adam动作仅为同边界重建参照。','',
        '| 配置 | 状态出现 | 动作改变 | regret恶化 | 原错误纠正至零 |',
        '|---|---:|---:|---:|---:|'])
    for name,q in configs.items():
        k=q['counts'];lines.append(f'| {name.removeprefix("config:")} | {q["states"]} | {k["changed"]} | {k["regret_increased"]} | {k["corrected_to_zero"]} |')
    lines.extend(['','结果含义：',
        '新静态目标使指导直接依赖原Z/Y、H/O形成的全动作G差距，但不能由表达式推导greedy动作一定安全。损失下降、实际纠错与关键排序保护分别接受检查，任一失败均不能通过行为准入。',
        '如果部分边界比原Adam参照更好，只说明这项静态诊断有所变化；不能豁免逐状态不恶化或全部margin保护。完整失败门槛见decision.json，各配置、关键区域及单/多候选统计见cells。',
        'G是原短期机会与冻结续策略的结构分数，非长期最优价值。cp3历史moment来自原CE训练，故本次结果不能代表采用新指导全程训练后的表现。归一化跨状态绝对gap信息被消除；own CE未改。',
        '本次没有环境重放、O查询、value前向、optimizer.step、参数提交、训练或扰动checkpoint保存。108个执行网络批次前向与24次静态梯度调用完整登记；复核另用126个NumPy前向及66次显式链式求导。','',
        '证据完整性与停止决定：',
        '全部原证据和外部运行依赖哈希复核一致。历史4N N2_tests.json已知例外沿用entry.json原记录，不修补，也不宣称所有历史封存最初即一致。认证数据语义读取为0。',
        '独立复核重新计算所有梯度、原/新有限目标、候选位移、精确动作、有理数regret、关键margin、汇总和门槛；数值允许误差仅用于计算一致性，未扩大行为或目标门槛。',
        ('全部静态门槛通过也只支持下一阶段具体设计审查；训练需另行授权。' if allpass else '**本候选停止，不追加loss、归一化、权重、lambda、步长或训练来挽救结果。**'),
        '**G8_original=false，G8_claims_closure=true。Learning/Amortization/Closed-loop Benefit及RL independent necessity仍为false；V3、正式8C-5和训练均不开放。**',''])
    p=OUT/'RESULTS.md'
    with p.open('x',encoding='utf-8') as f:f.write('\n'.join(lines))
    bindings();write('completion.json',dict(sealed=True,review_passed=True,decision=decision['decision'],all_18_completed=True,
        original_G8=False,G8_claims_closure=True,training_permission=False,checkpoint_saves=0))
    files={p.relative_to(REPO).as_posix():sha(p) for p in sorted(OUT.rglob('*')) if p.is_file()}
    write('evidence_manifest.json',dict(files=files,sha256=True,excludes_self=True))
    assert sum(p.stat().st_size for p in OUT.rglob('*') if p.is_file())<=read(CONFIG)['output_bytes']
    print(decision['decision'],'pass boundaries',passed,'of 18','training false')


if __name__=='__main__':main()
