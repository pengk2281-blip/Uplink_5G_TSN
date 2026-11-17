from pathlib import Path
from .core import *


def deliver(budget,bindings,full,gate,learners,evaluations,review,stage,failure):
    final=[r for r in evaluations if r['label'].endswith('_step128')]
    all_done=gate is not None and gate['passed'] and len(final)==6 and failure is None and review.get('passed',False)
    positive=[r for r in final if r['plan']==2];zero=[r for r in final if r['plan']==1]
    success=all_done and all(r['near_bound'] and r['deployment_accepted'] for r in final)
    if failure is not None:reason='mechanism_or_audit_failure; no_retry'
    elif gate is None or not gate['passed']:reason='full_feedback_control_failed; no_sampling'
    elif all_done:reason='frozen_128_paths_per_model_and_768_total_reached'
    else:reason='budget_or_incomplete_stop'
    decision=dict(stage=stage,completed=all_done,protocol_closed=True,sampling_completed=all_done,full_control_passed=gate['passed'] if gate is not None else False,
        sampling_started=bool(learners),sampled_all_near_feasible=success,
        positive_seed_near={r['label']:r['near_bound'] for r in positive},zero_seed_near={r['label']:r['near_bound'] for r in zero},
        stop=True,stop_reason=reason,failure=failure,new_real_task_executions=0,old_real_task_count=578,
        old_branch_remains_stopped=True,old_v2_remains_stopped=True,G8_original=False,
        expand_real_training=False,RL_independent_advantage_proven=False,VQ_increment_tested=False,
        graph_passes=budget.passes,sampled_paths=budget.paths,learning_value_backups=budget.backups,
        audit_value_backups=budget.audit_backups,gradient_optimizer_updates=0,seconds_before_delivery=budget.elapsed())
    write(OUT/'decision.json',decision)
    def f(x):return '未定义' if x is None else f'{float(x):.12g}'
    text=['# 贪心约束与等时间动作修复：全反馈控制及采样对照','',
        '2026-10-15。固定原正/零12机会图、H、转移、成本单位和参照。题目、物理场景及旧分支/v2停止不变；无真实任务训练。', '',
        '## 方法与边界','',
        '五成本Q采用精确字典序：时间、平均合同、最差流、未按时、合同未满足；五项全同才优先参照。全反馈为有模型Bellman规划，另做仅时间、平局参照的消融。优化器不读取证书动作、旧39节点清单或训练权重。有效下界只用于封存后的评价。',
        '最终贪心四旁精确非劣才接受部署；否则拒绝并保留原参照。原始候选与回退单列，回退不是正图成功。这个整政策模型验收不等于物理H，也不是纯RL安全保证。epsilon=1/2行为政策单列，不替代主对象。',
        '全反馈通过后才运行三种子表格Q学习：零初始化，alpha=1/访问次数、gamma=1，逐路径逆序备份；行为epsilon=1/2，最终epsilon=0。它使用路径成本和下一状态自有Q，不用精确期望或证书动作。精确与采样备份不同，不能把差别只叫梯度方差。无神经PPO、critic、教师标签、VQ消融或势差塑形。','',
        '## 全反馈控制与消融','',
        '|图/方法|原始贪心可行|时间收益pp|可行认证差距pp|原始近界|部署接受|','|---|---|---|---|---|---|']
    for r in full:
        text.append(f'|{r["plan"]}/{r["method"]}|{r["greedy"]["strictly_feasible"]}|{f(r["greedy"]["time_gain_pp"])}|{f(r["certified_feasible_gap_pp"])}|{r["near_bound"]}|{r["deployment_accepted"]}|')
    text+=['',f'全反馈门：**{None if gate is None else gate["passed"]}**。正图必须原始候选严格可行并捕获至少90%原空间；零图必须严格可行且时间不高于参照。不能靠回退过门。全反馈无随机优化种子，不虚构三次独立成功。',
        '每个候选的四旁差、行为政策成本、完整Q和greedy政策见full与evaluations目录。原始政策先封存，独立精确前后向传播完全一致才接受评价。','',
        '## 采样逐种子末态','',
        '|图/种子|路径|原始可行|原始时间收益pp|可行认证差距pp|近界|部署接受/回退|','|---|---|---|---|---|---|---|']
    for r in final:
        seed=r['seed'];text.append(f'|{r["plan"]}/{seed}|128|{r["greedy"]["strictly_feasible"]}|{f(r["greedy"]["time_gain_pp"])}|{f(r["certified_feasible_gap_pp"])}|{r["near_bound"]}|{r["deployment_accepted"]}|')
    if not final:text.append('|未启动或未完成|—|未知|未知|未知|未知|未知|')
    text+=['',
        '第16路径仅作固定机制/评价点；没有挑最好中途表。最终所有模型Q表先封存再统一评价。评价成本与拒绝/接受均未回传采样更新；最终部署验收仍需公开模型，所以完整流程应称“采样学习+模型验收”。不把模型筛选贡献全归学习器。','',
        '## 独立复核与反馈覆盖','',
        '|图/种子|访问状态/总状态|访问状态动作/总数|终端时间取值数|非零终端时间路径|时间并列时二级选择次数|','|---|---|---|---|---|---|']
    for r in review.get('models',[]):
        text.append(f'|{r["plan"]}/{r["seed"]}|{r["visited_states"]}/{r["total_states"]}|{r["visited_state_actions"]}/{r["total_state_actions"]}|{r["distinct_terminal_time_values"]}|{r["nonzero_terminal_time_paths"]}|{r["secondary_greedy_selections_on_time_ties"]}|')
    text+=['',f'复核通过：{review.get("passed",False)}。保存路径逐随机整数、H、终点成本及Q哈希独立重放；重建Q使用等价但单独实现的平均公式，不调用学习器更新，不产生新样本。复核备份{budget.audit_backups}次单列，不冒充新学习。',
        '未访问状态动作的Q保持0，有限样本bootstrap与精确字典序可能放大覆盖/估计影响。覆盖统计不是收敛证书；终端样本低于期望参照不等于因果收益。','',
        '## 研究判断与停止','']
    if gate is None or not gate['passed']:
        text+=['全反馈控制未达到原始候选可行近界标准；按预登记停止，未进入采样。字典序并列处理与最终验收不足以完成本图优化，不能归因采样反馈，也不能宣布原空间不存在。']
    elif success:
        text+=['全反馈与六个采样末态均达到所定局部标准，支持本参数化和预算下的局部优化链条。它不证明真实64ms收益、跨实例稳定性或RL相对强规则的独立优势。']
    else:
        text+=['全反馈控制通过，说明本次部署定义和精确模型下可获得原始贪心可行近界解。采样未全部复现，支持继续区分有限覆盖、成本估计、bootstrap和动作并列选择的影响；不把差别唯一归因采样方差。若部分种子通过，也不能挑它们作为一般优势。']
    text+=['',
        '本轮全反馈收益归有模型规划，不归RL；采样即使成功，也只支持图内Q学习，不涉及VQ独立增量。两图是既有实例，没有新留出场景，不能把逐种子差异称真实泛化或单样本稳健优势。旧局部零空间证书与真实任务未知空间均保持。',
        f'停止原因：{reason}。新增完整模型路径{budget.paths}/768，学习备份{budget.backups}/9216，全图传播{budget.passes}/120；写报告前沿本版本时钟{budget.elapsed():.3f}/600秒，最终交付耗时见清单。真实执行0，旧累计578保持。',
        '不自动追加真实训练、路径、种子、改H或换场景。若控制通过但采样不足，下一步只应基于覆盖和估计证据设计新的有限诊断；若全部通过，仍须另行验证模型—真实执行差距、同权限强规则和VQ消融。','',
        '## 证据','',
        '冻结协议G8_RL_GREEDY_REPAIR_V1_PROTOCOL.md；源码research/g8_rl_greedy_repair_v1；artifacts/g8_rl_greedy_repair_v1保存控制政策/Q、门、逐路径、16/128表、封存哈希、精确评价、独立重建和停止判定。入口拒绝覆盖已有目录。']
    if failure is not None:text+=['','异常（保留，不自动重试）：','```',str(failure),'```']
    assert not REPORT.exists();REPORT.write_text('\n'.join(text)+'\n',encoding='utf-8')
    for n,h in bindings.items():assert sha(ROOT/n)==h
    for p in (REPORT,*OUT.rglob('*')):
        if p.is_file():bindings[p.relative_to(ROOT).as_posix()]=sha(p)
    elapsed=budget.elapsed();assert elapsed<600
    write(OUT/'delivery_manifest.json',dict(bindings=bindings,full_control_passed=decision['full_control_passed'],
        completed=all_done,budget_respected=True,charged_seconds_at_delivery=elapsed,
        graph_passes=budget.passes,sampled_paths=budget.paths,learning_backups=budget.backups,audit_backups=budget.audit_backups,
        new_real_task_executions=0,old_branch_remains_stopped=True,G8_original=False))
    print(dict(full_control=decision['full_control_passed'],sampled_all_near=success,graph_passes=budget.passes,
        paths=budget.paths,backups=budget.backups,seconds=elapsed,report=str(REPORT)),flush=True)
