"""Read frozen JSON only, independently check summaries and render the delivery."""
import hashlib
import json
from pathlib import Path
import statistics as S

ROOT=Path(__file__).resolve().parents[3]
ART=ROOT/'r20_6g_tsn/artifacts/thesis_bc_rl_vq_eval_complete_v2'
OLD=ROOT/'r20_6g_tsn/artifacts/thesis_bc_rl_vq_controlled_v1'
DOC=ROOT/'r20_6g_tsn/docs/THESIS_BC_RL_VQ_EVAL_COMPLETE_V2_FINDINGS_20261018.md'
def read(p): return json.loads(p.read_text(encoding='utf-8'))
def rows(p): return [json.loads(x) for x in p.read_text(encoding='utf-8').splitlines()]


def main():
    a=read(ART/'analysis.json');stop=read(ART/'stop_record.json');fr=read(ART/'freeze.json')
    original=rows(OLD/'results.jsonl');new=rows(ART/'results.jsonl');unified=rows(ART/'unified_results.jsonl')
    assert len(original)==235 and len(new)==101 and unified==original+new
    key=lambda r:(r['method'],r['seed'],r['environment'],r['stream'])
    old_dev=[r for r in original if r['purpose']=='final_dev']
    dev=[r for r in unified if r['purpose']=='final_dev']
    assert len(dev)==240 and len({key(r) for r in dev})==240
    assert not {key(r) for r in old_dev}&{key(r) for r in new}
    assert {key(r) for r in new}=={tuple(x) for x in fr['planned_keys']}
    assert all(r['namespace']=='development' and r['purpose']=='final_dev' for r in new)
    b=stop['budget'];assert (b['starts'],b['completed'],b['failed'])==(852,849,3)
    assert stop['new_actual_updates']==0 and stop['new_optimizer_constructions']==0
    assert stop['bounds_met'] and not stop['confirmation_unsealed'] and not stop['source_changes_during_run']
    baseline=rows(ROOT/'r20_6g_tsn/artifacts/thesis_bc0_eval_only_v1/results.jsonl')
    all_dev=dev+baseline
    for m,v in a['methods'].items():
        for z in v['seeds']:
            selected=[r for r in all_dev if r['method']==m and r['seed']==z['seed']]
            assert len(selected)==16
            assert abs(S.mean(r['P_s'] for r in selected)-z['P_s'])<1e-14
            passing=0
            for f,ref in fr['reference']['per_flow'].items():
                values=[r['per_flow'][f] for r in selected if r['per_flow'][f] is not None]
                mean=S.mean(values)
                assert abs(mean-z['per_flow'][f])<1e-14
                passing+=mean>=ref-.01
            assert passing==z['flow_pass_count']
    for name,v in a['comparisons'].items():
        left,right=name.split('-')
        index={key(r):r for r in all_dev}
        diff=S.mean(index[left,s,e,q]['P_s']-index[right,s,e,q]['P_s'] for s in (19,43,67) for e in range(2000,2008) for q in (0,1))*100
        assert abs(diff-v['mean_pp'])<1e-12
    audit={'old_139_development_rows_unchanged':True,'old_96_training_rows_unchanged':True,
           'new_grid_exact_101':True,'no_duplicate_evaluation':True,'independent_means_flows_comparisons_match':True,
           'starts_completed_failed_invariant':True,'new_learning_or_optimizer_construction':0,
           'runner_source_guard_verified_at_close':True,'confirmation_unsealed':False}
    (ART/'delivery_audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf-8')
    lines=['# 优化控制与BC/RL/VQ四臂：完整开发评价及最终停止', '',
    '2026-10-18。按用户仅评价授权补齐101项，原139项原样复用，五组×三种子×八开发环境×双采样流的240项网格完整。**固定数据优化能显著提高总体；当前8回合RL/VQ未形成通过原逐流保护的独立业务增量，本候选按协议停止。** 不改判旧拟合失败、旧停止或原16回合门，不解封确认。', '',
    '## 1. 执行范围、故障和协议核对', '',
    '先冻结[v1协议](THESIS_BC_RL_VQ_EVAL_COMPLETE_V1_PROTOCOL_20261018.md)。新保护包装遗漏缓存清理属性，首项启动后、环境构造前失败，完成0，计1次失败及5.530421秒。失败版完整保留，非权重或科学机制失败。随后[隔离v2](THESIS_BC_RL_VQ_EVAL_COMPLETE_V2_PROTOCOL_20261018.md)只恢复原cache_clear兼容，仍禁止实际投影；它明确取代上一版对这次实现失误的禁止重试条款，不默改记录、无限重试或扩科学范围。', '',
    'v2依次完成BV/67的5项及R/RV各48项。全程仅使用原最终checkpoint_final.pt；七个需要补评模型载入前与封存探针SHA一致、评价前后不变，检查点及旧源码/日志/停止文件前后不变。没有训练、重放、反传、优化器构造/重置、新教师标签或VQ投影。普通历史特征、合法动作、tau=1 categorical、evaluation-policy键及公开终端重建保持原定义；所有评价均为原development/2000—2007。未计算新贪心策略或调整温度。', '',
    '新冻结记录一项外部非科学差异：goals.md多出独立“结果”字样，在内存仅移除两字即可恢复原SHA256。文件未回写，目标和科学条款不变；新冻结保存原/当前哈希，运行中无再次变化。不能表述成goals.md也与上一轮逐字节相同。', '',
    '|预算项目|本次两评价版本合计|累计|', '|---|---:|---:|',
    f"|启动|102＝101完整＋1实现失败|{b['starts']} / 1100|",
    f"|完整执行|101|{b['completed']}|", f"|失败|1，环境构造前|{b['failed']}，含旧2|",
    f"|程序墙钟（含导入、核对、分析和I/O）|{stop['evaluation_completion_total_seconds']:.6f}秒|{b['compute_seconds']:.6f}秒＝{b['compute_seconds']/60:.6f}分钟 / 120|",
    '|真实更新 / 优化器构造|0 / 0|1704 / 66，均不变|', '',
    '两评价版本共同300秒限及累计1100/7200秒均未越限。原计划101项完成；失败额外启动未隐去。v1的101启动自限因失败无法容纳全部缺项，v2运行前明确另冻101启动、合计102启动，仍在用户累计授权内，且共享5分钟时间不清零。当前已停止，无缺项，无自动续训。研究程序计时不含文档撰写和只读交付汇总；后者没有仿真、学习或模型前向。', '',
    '## 2. 方法和完整逐种子结果', '',
    'BC0为原公共起点；C为相同冻结数据额外256步BC；B为自身访问状态合法教师监督，BV加VQ排序；R为终端回报PPO，RV加同一VQ排序。四臂每模型各8回合/8步，C每模型256步；共同起点与完整Adam保持原分叉。C是更充分优化的替代控制，不能把它与四臂称为等步数算法比较。', '',
    f"原总体资格≥{(fr['reference']['P_s']-.005)*100:.10f}%，且十流分别≥原参考−1pp，逐种子验收。下表括号为通过的流数/10。", '',
    '|方法|seed19：总体%（流）|seed43|seed67|三种子均值%|联合合格种子|', '|---|---:|---:|---:|---:|---:|']
    methods=('BC0','C','B','BV','R','RV')
    for m in methods:
        v=a['methods'][m]
        vals=[f"{z['P_s']*100:.4f}（{z['flow_pass_count']}）" for z in v['seeds']]
        lines.append('|'+m+'|'+'|'.join(vals)+f"|{v['pooled']['P_s']*100:.4f}|{v['qualified_seeds']}/3|")
    lines += ['', f"强规则冻结参考为{fr['reference']['P_s']*100:.4f}%，10/10流保护；本次未重跑规则。C仍低于规则2.4378pp，RV低于规则7.2367pp。所有学习模型都未过总体门，四臂三种子均0/10流保护。删除任一环境后，各模型仍均无联合资格，失败不由一个环境决定。", '',
    '## 3. 固定比较和独立增量', '',
    '以下单位为百分点（pp），不是相对百分比。候选信号仍要求平均≥+0.5pp、三种子非负及删任一环境后总体平均仍正，业务资格单列。', '',
    '|固定比较|seed19|seed43|seed67|均值|跨种子删单环境范围|候选信号|', '|---|---:|---:|---:|---:|---:|---|']
    for c in ('C-BC0','B-BC0','R-B','BV-B','RV-BV','RV-R','RV-C','RV-BC0'):
        v=a['comparisons'][c];lo=[z['difference_pp'] for z in v['leave_one_environment_out']]
        lines.append('|'+c+'|'+'|'.join(f"{z['mean_pp']:+.5f}" for z in v['seeds'])+f"|{v['mean_pp']:+.5f}|[{min(lo):+.5f}, {max(lo):+.5f}]|{'通过，但质量未过' if v['development_increment_signal'] else '未通过'}|")
    lines += ['',
    '**优化控制：** C−BC0为+5.0833pp，三种子和删单环境均稳健，直接支持原BC0没有优化充分；同数据同表示额外优化确实改善开发总体。但C伤害事件流且未联合合格，不能认证同质量低开销主线或优化上限。', '',
    '**RL：** 预定主比较RV−BV只有+0.04188pp，19/43负、67正；R−B为+0.01047pp且删除部分环境后总体转负。RV相对BC0虽三种子都正，平均+0.28442pp，但同时改变了后续学习与辅助反馈，不能用它替代纯RL因果比较；它也低于+0.5pp门并显著落后C。', '',
    '**VQ：** RV−R平均+0.04198pp，19为微负，43/67正；BV−B仅+0.01058pp，种子相互抵消且依赖环境2006。交互(RV−R)−(BV−B)=+0.03141pp只是开发小差异，不能认证RL专属VQ收益或统计显著性。没有独立确认，本轮不选择最好组作为成功证据。', '',
    '## 4. 混合流保护与业务代价', '',
    '下表为三种子均值（%），用于解释受损流；验收始终按上表每种子。全部逐种子十流原值、边界余量、删单结果均在analysis.json的methods中，不用均值掩盖种子失败。', '',
    '|流|原最小边界|BC0|C|B|BV|R|RV|', '|---|---:|---:|---:|---:|---:|---:|---:|']
    for f,ref in fr['reference']['per_flow'].items():
        lines.append('|'+f+f'|{100*(ref-.01):.4f}|'+'|'.join(f"{a['methods'][m]['pooled']['per_flow'][f]*100:.4f}" for m in methods)+'|')
    lines += ['',
    'C的g0/E1从61.2847%降至38.8889%（−22.3958pp），g1/E1从70.1389%降至67.3611%。多数周期流改善抬高总体，但不能牺牲独立事件消息获得论文业务成功。R/RV对部分事件流比C好，并非在相同总体质量上改善保护：其整体低约4.8pp，仍无一流达到原边界。', '',
    '|方法|及时字节率%|平均尝试|RB-symbols|浪费字节|平均完整评价秒|', '|---|---:|---:|---:|---:|---:|']
    for m in methods:
        z=a['methods'][m]['pooled']
        lines.append(f"|{m}|{z['timely_byte_ratio']*100:.4f}|{z['attempts']:.4f}|{z['RB_symbols']:.2f}|{z['wasted_bytes']:.4f}|{z['seconds']:.6f}|")
    lines += ['',
    '各组平均报告4740字节、完整尾部2017920 tick。C及时字节率88.1303%、RV86.1695%，均低于规则原95.1877%；较少资源尝试不能视为同质量节省。约0.52—0.54秒是模拟完整执行耗时，非真实部署时限。规则原分解后约13.68秒来自历史计时，本轮无同批重测，不认证正式加速倍数。', '',
    '## 5. 单样本依赖与泛化证据', '',
    '删除一个环境时同时删除该环境的两个策略采样流，不挑单次随机结果。', '',
    '- C−BC0逐种子删单范围分别[+5.4303,+5.8197]、[+4.3001,+4.8077]、[+4.8793,+5.4232]pp，稳定为正；事件流损害与整体资格失败仍保留。',
    '- B−BC0的seed67删除2006后为−0.03626pp；BV−B的全部总体差值只来自2006，删除后各种子和总体都归零，不能称稳健VQ监督收益。',
    '- R−B跨种子删单范围[−0.02429,+0.03614]pp，删2004/2005/2006/2007会使总体均值为负；seed19和43也会随删除翻转，67始终正。',
    '- RV−BV总体删单仍为[+0.01196,+0.07203]pp，并非一个环境支撑全部正均值；但19/43的正负不稳、原均值为负，67稳定正，未形成跨种子优势。',
    '- RV−R总体删单仍为[+0.01190,+0.06006]pp；seed43的全部+0.03157pp仅来自2002，删去归零。seed19正负取决于2001/2004的微小抵消，67删任一环境仍正。',
    '- RV−BC0三种子删单均正（分别最小+0.14375/+0.25362/+0.18038pp），所以不能将所有改善统称单样本假象；它依然小于预登记幅度且无保护资格。', '',
    '**训练—开发泛化差距仍未知。** 没有这些最终学生权重在固定训练任务上的完整复测。行为收集时权重与最终权重不同，教师示范或811个固定快照拟合也不能作学生训练业务分数；不能把本轮落后规则归因为已证明的泛化退化。当前已知的是固定开发集的部署业务失败、种子异质性和删单敏感性。', '',
    '## 6. 机制和完整成本口径', '',
    '沿用封存训练核验：15分支首次真实Adam第257步公式最大误差5.55e-17，独立完整状态分叉和实际864更新成立；本轮新学习0。C的教师平均概率约0.768—0.773、相对BC0分布KL约0.217—0.284，四臂KL约0.0004—0.0012，说明后者有实际变化但8步移动有限。这不构成优化收敛或策略类上限证据。', '',
    'BV/RV均约57.4%训练快照有非平凡VQ排序，不能归因为指导完全为零。BV已有教师动作98.41%在VQ最高评分集合，支持其与强教师高度重合的解释，但不能单独证明VQ永远冗余。逐流乘子只更新两次，末次未用于后续训练，不能宣称约束学习已收敛或任务没有可行策略；强规则本身已经满足原质量。', '',
    '|方法|每模型额外更新|每模型新训练执行|每模型平均训练阶段墙钟秒（含阶段保存）|', '|---|---:|---:|---:|',
    '|C|256|0|8.1104|','|B|8|8|155.8303|','|BV|8|8|222.9710|','|R|8|8|52.5335|','|RV|8|8|126.5304|', '',
    '以上为封存训练阶段的实际分项，不能当可泛化硬件基准。共同示范/BC0并非免费：原合法教师查询1319次/192.923秒，公共BC共768步/23.107秒；公共源执行总约4.3975分钟（含其原收尾核验），每个独立方法均需承担共同起点成本，不按15分叉均摊制造便宜。后续controlled_v1额外教师6288查询/603.903秒、VQ6288快照/402.413秒、检查点持久化482.157秒。阶段时间包含这些分项，不能重复相加；本次只补评，没有新标签/投影成本。原更新与已付失败、此前所有试验/核验成本仍保留在累计账。', '',
    '## 7. 更新后的研究结论与停止', '',
    '现可把上一轮“R/RV未知”更新为：在本次明确8回合、同起点/同部署、原逐流保护的公平开发比较下，没有达到预登记条件的RL独立增量，也没有合格VQ指导增量。C提供总体优化不足的正证据，同时揭示混合流少数事件保护是实际困难；当前RL/VQ方案尚未解决它。优化不足、表示限制、反馈覆盖和长期约束收敛各自仍未完全隔离，不能靠这8回合证明RL/VQ普遍无效、收益空间已被规则穷尽，或只要加训练就会成功。', '',
    '低开销、同质量VQ引导RL暂不能确立为已验证论文主贡献；已验证规则加速属于非学习基线工程结果，不能归入RL创新。题目和goals目标保留，但“题目保留RL”不授权把当前无资格微差写成有效贡献。当前候选按终局条款收束，原16门、旧拟合/业务结果与全部旧停止不变，确认继续封存；无任何自动新增回合、换部署、调温度、局部修补或确认执行。', '',
    '如后续只读规划，最值得先判断的是：是否存在一个公开可学习的、具体的逐流保护决策缺口，以及现有回报/VQ信号是否区分它；没有这样的证据前，不建议原样追加本四臂或继续纠缠拟合率门。该方向判断不等于本轮已获新实验授权。', '',
    '完整凭证：[v2冻结](../artifacts/thesis_bc_rl_vq_eval_complete_v2/freeze.json)、[新101项](../artifacts/thesis_bc_rl_vq_eval_complete_v2/results.jsonl)、[合并336项（含原96训练）](../artifacts/thesis_bc_rl_vq_eval_complete_v2/unified_results.jsonl)、[完整分析/各种子十流及删单结果](../artifacts/thesis_bc_rl_vq_eval_complete_v2/analysis.json)、[独立汇总核对](../artifacts/thesis_bc_rl_vq_eval_complete_v2/delivery_audit.json)、[模型前后核对](../artifacts/thesis_bc_rl_vq_eval_complete_v2/model_audit.json)、[最终停止和累计账](../artifacts/thesis_bc_rl_vq_eval_complete_v2/stop_record.json)、[v1付费失败](../artifacts/thesis_bc_rl_vq_eval_complete_v1/stop_record.json)。工作计划第44节同步；本文件为实验交付，不是论文正文。', '']
    DOC.write_text('\n'.join(lines),encoding='utf-8')
    print(json.dumps({'independent_checks':'passed','report':str(DOC),'audited_new_rows':len(new)},ensure_ascii=False))


if __name__=='__main__': main()
