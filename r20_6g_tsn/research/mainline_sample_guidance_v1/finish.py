"""Seal only the completed, independently checked bounded diagnosis."""
from collections import Counter, defaultdict
from datetime import datetime, timezone
from .common import *


def summarize(records):
    categories = Counter(r['category'] for r in records)
    reference = Counter(r['directions']['reference'] for r in records)
    cross = Counter((r['category'], r['directions']['reference']) for r in records)
    return dict(pair_occurrences=len(records), categories=dict(categories), reference=dict(reference),
        category_reference_cross={a+'|'+b:n for (a,b),n in sorted(cross.items())},
        numeric_class_visited=sum(r['numeric_occurrences']>0 for r in records),
        exact_static_record_visited=sum(r['exact_record_occurrences']>0 for r in records),
        numeric_class_has_own=sum(r['same_numeric_own_occurrences']>0 for r in records),
        numeric_class_has_different_static_record=sum(r['same_numeric_different_static_records']>0 for r in records),
        reference_negative_by_legal_count=dict(Counter(str(r['legal_candidates']) for r in records
            if r['directions']['reference']=='negative')),
        actual_numeric_self_negative=sum(r['directions']['self']=='negative' for r in records),
        absent_class_but_reference_positive=sum(r['numeric_occurrences']==0 and r['directions']['reference']=='positive' for r in records),
        absent_class_but_reference_negative=sum(r['numeric_occurrences']==0 and r['directions']['reference']=='negative' for r in records),
        own_physical_identity_confirmed=False)


def main():
    assert not (OUT/'completion.json').exists(), 'Sealing is single-use.'
    bindings(); c=read(CONFIG); e=read(OUT/'execution_complete.json'); review=read(OUT/'review.json')
    assert e['complete'] and review['passed'] and review['complete']
    assert e['cells_completed']==9 and e['pair_rows']==review['pair_rows']==26964
    assert e['sample_occurrences']==review['sample_gradient_occurrences']==2304
    assert review['sample_pair_contributions']==6902784
    assert e['seconds']<=c['execution_seconds'] and review['seconds']<=c['review_seconds']
    records=[]; cells=[]; sample_groups=defaultdict(Counter)
    for method in c['variants']:
        for seed in c['seeds']:
            cell=f'{method}_seed{seed}_cp0'; result=read(OUT/f'cells/{cell}.json')
            rr=rows(OUT/f'rows/{cell}.jsonl.gz');assert result['complete'] and len(rr)==2996
            records.extend(rr);bad=[r for r in rr if r['new_worse_selected']]
            cells.append(dict(cell=cell,all=summarize(rr),new_worse=summarize(bad)))
            for group,counts in result['sample_groups'].items():sample_groups[group].update(counts)
    assert len(records)==26964
    bad=[r for r in records if r['new_worse_selected']]
    # Old labels were independently re-established from frozen original logits and G.
    assert len(bad)==3653
    config_names=['prospective-v2/dev-normal','prospective-v2/dev-joint','prospective-v2/dev-stress']
    summary=dict(complete=True,all=summarize(records),new_worse=summarize(bad),cells=cells,
        configurations={name:dict(all=summarize([r for r in records if r['config']==name]),
            new_worse=summarize([r for r in bad if r['config']==name])) for name in config_names},
        sample_groups={k:dict(v) for k,v in sorted(sample_groups.items())},
        protected_teacher_records=len({(r['config'],r['record_index']) for r in records}),
        new_worse_teacher_records_union=len({(r['config'],r['record_index']) for r in bad}),
        reference_units_excluding_repeated_methods=len({(r['cell'].split('_')[1],r['pair_index']) for r in records}),
        finite_intervention=False,closed_loop_SLA_experiment=False,training_permission=False,
        input_bindings_passed=True,independent_review_passed=True,
        original_G8=False,G8_claims_closure=True)
    write('summary.json',summary)
    decision=dict(scope='original nine initial-batch CE sample directions only',
        complete=True,local_diagnosis_closed=True,repair_reopened=False,first_repair_gate_passed=False,
        second_gate_permission=False,training_permission=False,solver_retry_permission=False,
        next_action='close_first_step_local_diagnosis_no_automatic_new_repair_or_training',
        G1_G7=True,G8_original=False,G8_claims_closure=True,
        Learning_Benefit=False,Amortization_Benefit=False,Closed_loop_Benefit=False,
        RL_independent_necessity=False,V3=False,Stage8C5=False,
        three_independent_original_innovations_certified=False,new_innovation_route=False,
        mathematical_repair_infeasibility_proven=False,
        historical_exceptions=read(OUT/'entry.json')['historical_exceptions'],
        interpretation_limits=['Correlated method/seed/pair occurrences are not independent traffic samples.',
            'Numeric supervision equality does not establish identical physical/hidden state.',
            'Reference own-state CE direction is not an actual batch contribution.',
            'Directional gradient attribution does not establish finite intervention or closed-loop SLA causality.',
            'Only nine first updates are audited; no generalization to unobserved historical updates.',
            'Shared BC/B6 phenomena do not establish an RL-specific mechanism or gain.'])
    write('decision.json',decision)
    def count(s,name):return s['categories'].get(name,0)
    a=summary['all'];b=summary['new_worse']; lines=[
        '# 原首步样本级指导归因v1：完成与收束', '',
        '2026-10-08。完成B4、BC(B5)、无PPO的B6 × seed42/7/19的九个原始更新1审查。全部旧输入、目标、优化器及停止锁保持；本次没有参数更新、扰动候选、环境重放或新teacher。', '',
        '## 全量覆盖与已确认结果', '',
        f"覆盖26964个模型—protected pair出现、2304次原CE样本消费及6902784个样本—pair方向贡献；保护集合对应{summary['protected_teacher_records']}条原teacher记录。保留重复采样、原权重、原0.5/128系数、合法性mask及含非法present候选的pooling。", '',
        '|指导坏向的互斥分类|全部26964个pair出现|原实际新恶化的3653个pair出现|',
        '|---|---:|---:|']
    names=[('absent_numeric_class_external_bad','状态数值类未入批，实际外部贡献坏向'),
        ('self_good_external_bad','状态数值类入批，自身有利而外部使合成坏向'),
        ('self_already_bad','状态数值类入批，自身贡献已坏向'),
        ('mixed_or_unresolved','指导坏向但自身/外部归因混合或近零未决'),
        ('guide_not_resolved_bad','完整指导方向未确认坏向（正或近零未决）')]
    for key,name in names:lines.append(f'|{name}|{count(a,key)}|{count(b,key)}|')
    lines += ['',
        f"实际新恶化集合中：{b['numeric_class_visited']}个pair对应的完整数值监督输入类曾进入原批次；{b['exact_static_record_visited']}个pair对应的原静态记录ID确切出现。两者不能混用；own与teacher物理身份未确认。未入批而自身参考CE方向有利的有{b['absent_class_but_reference_positive']}个，此时实际自身贡献为0，不能说实际自身指导被抵消。", '',
        f"全部pair的自身参考CE方向：{a['reference']}；实际新恶化集合的参考方向：{b['reference']}。工程确认参考坏向的合法候选数分布：全部{a['reference_negative_by_legal_count']}，新恶化{b['reference_negative_by_legal_count']}。该参考方向来自对应状态自身目标，不把它计入未出现状态的原批次。", '',
        '单状态多候选共享logit几何与跨状态原梯度聚合分别报告，不能由批次总CE下降推断所有关键G排序受保护。数值类自身贡献已坏向时，不应把全部问题归于其他状态；状态未入批时，也不能虚构实际自身CE与外部CE的抵消。', '',
        '## 九个原首步与原配置', '',
        '|原首步|新恶化pair出现|未入批外部坏向|自身好/外部坏|自身已坏|混合未决|指导未确认坏|',
        '|---|---:|---:|---:|---:|---:|---:|']
    for cell in cells:
        q=cell['new_worse'];lines.append('|'+cell['cell']+'|'+str(q['pair_occurrences'])+'|'+
            '|'.join(str(count(q,k)) for k,_ in names)+'|')
    lines+=['','|原配置|protected pair出现|新恶化pair出现|新恶化中数值类入批|', '|---|---:|---:|---:|']
    for config,result in summary['configurations'].items():
        lines.append(f"|{config}|{result['all']['pair_occurrences']}|{result['new_worse']['pair_occurrences']}|{result['new_worse']['numeric_class_visited']}|")
    lines += ['',
        f"原实际新恶化并集为{summary['new_worse_teacher_records_union']}条teacher记录；3653是跨方法、seed及pair的相关出现数。首步参考方向的独立参数位置仅三个seed，方法间重复不代表额外独立证据。单合法protected pair分母为0时N/A；实际批次中的单候选及零梯度另见summary.json/sample_groups。", '',
        '逐状态保留原critical/region标签、合法候选数、exact-record及数值类出现、源/来源配置贡献、参考方向、原before/after选择恢复的新恶化标签。来源配置贡献只描述该冻结更新内的梯度传递，不证明该配置造成整个训练失败。', '',
        '## 独立复核与资源', '',
        f"独立计算恢复全部2304样本梯度、26964参考方向及6902784个贡献；原源梯度最大误差{review['max_source_gradient_error']:.6g}，样本贡献最大误差{review['max_contribution_error']:.6g}，原Jacobian读出部分最大误差{review['max_J_error']:.6g}，均在预冻结abs1e-10/rel1e-8内。", '',
        f"原始浮点符号差异{review['raw_float_sign_disagreements']}个、原始零梯度判定差异{review['raw_zero_gradient_disagreements']}个；工程方向分类差异0。原始差异若处于近零，不作为已确认科学方向。", '',
        f"执行{e['seconds']:.3f}秒、独立复核{review['seconds']:.3f}秒，各不超过720秒，一次执行、零重试。执行解析计算23040个teacher状态、768个own消费状态、214272个含padding/非法候选的隐藏槽位；独立复核计算{review['independent_unique_supervised_inputs']}个不同seed/数值监督输入、{review['independent_legal_hidden_action_evaluations']}个合法候选隐藏表示。policy模块/autograd/solver调用、环境重放、exact O调用、optimizer.step、参数更新、checkpoint保存及认证语义读取均为0；解析隐藏计算不宣称为0。", '',
        '旧绑定文件及运行库前后检查一致；历史4N N2_tests.json例外按旧凭证公开保留，未修复、未用作唯一关键依据。全部结果及代码/输入绑定另见entry.json与evidence_manifest.json，支持只读验证。', '',
        '## 对原研究主线的意义与停止决定', '',
        '本结果补充“6G-TSN事件与合同 → Z/Y-H-O结构teacher → 原指导样本 → 共享读出 → 关键排序”这一既有证据链，解释指导概率拟合与结构排序保护的差别。它不替代三项原贡献，也不认证建模原创性、VQ独立系统收益或第三项RL原创增益。', '',
        'B4与BC/B6分别完整报告。监督方法共有的单状态/聚合现象不能称RL独有机制；原PPO成对贡献保留为单独列，未将指导分解当作整个有限Adam更新或长期SLA的因果归因。', '',
        '本次按预注册决定收束首步局部诊断，不继续循环扩充以寻找正证据，不复开已停止的最终位移修复、数值求解、第二道门或训练。没有新成功候选，也没有严格数学不可行证明。其他历史更新的样本归因仍未知。', '',
        '**G1～G7=true；G8_original=false（G8仍false）；G8_claims_closure=true。Learning/Amortization/Closed-loop Benefit和RL independent necessity=false；V3=false；正式8C-5=false。**', '',
        '关键文件：summary.json（完整汇总）、review.json（独立复核）、decision.json（停止和权限）、samples/与rows/（逐次消费与逐pair）、vectors/（原分量恢复与全部贡献）。']
    with (OUT/'RESULTS.md').open('x',encoding='utf-8') as f:f.write('\n'.join(lines)+'\n')
    bindings()
    write('completion.json',dict(sealed=True,utc=datetime.now(timezone.utc).isoformat(),
        independent_review_passed=True,local_diagnosis_closed=True,repair_reopened=False,
        original_file_mismatches=0,training_permission=False,original_G8=False,G8_claims_closure=True))
    files={p.relative_to(REPO).as_posix():sha(p) for p in sorted(OUT.rglob('*')) if p.is_file()}
    write('evidence_manifest.json',dict(files=files,entry_binding_sha=sha(OUT/'entry.json'),
        self_excluded=True,training_permission=False,original_G8=False))
    assert sum(p.stat().st_size for p in OUT.rglob('*') if p.is_file())<=c['output_bytes_limit']
    print(dict(sealed=True,pairs=len(records),samples=2304,new_worse=len(bad),
        local_diagnosis_closed=True,training_permission=False,original_G8=False))


if __name__=='__main__':main()
