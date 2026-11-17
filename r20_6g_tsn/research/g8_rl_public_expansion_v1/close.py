from fractions import Fraction as F
from pathlib import Path
from .common import *


def main():
    assert not REPORT.exists()
    decision=read(OUT/'decision.json');review=read(OUT/'review.json');means=read(OUT/'means.json')
    records=read(OUT/'records.json');old=read(BASE/'artifacts/g8_load_drift_preflight_v1/tapes.json');fresh=read(SOURCE/'fresh_tapes.json')
    source_records=read(SOURCE/'records.json')
    baseline={(r['group'],r['index']):r for r in source_records if r['method']=='recent' and r['group'] in ('old','fresh')}
    identities=0;private_checks=0;core_action_equal=0;known_new_selected=0
    for r in records:
        tr=load(ROOT/r['path']);t=fresh[r['index']] if r['group']=='fresh' else old[r['index']]
        for e in tr['actual_decodes']:
            assert e['success']==t['private_TB_outcomes'][e['packet_id']][e['attempt']-1];private_checks+=1
        if tr['planning_records']:
            start=tr['intervention_start'];phi=[]
            for row in tr['actions'][start:]:
                phi.append(-sum(F(v['Z'])+(F(v['Y'])/30720 if v['Y'] is not None else 0)
                                for v in row['observation']['flows'])/100)
            phi.append(F(0));assert sum(b-a for a,b in zip(phi,phi[1:]))==-phi[0];identities+=1
            for p in tr['planning_records']:
                known_new_selected+=p['selected'] in p.get('new_candidates_outside_initial_model',[])
        if r['group'] in ('old','fresh'):
            base=baseline[r['group'],r['index']];btr=load(ROOT/base['path'])
            core_action_equal+=([x['action'] for x in tr['actions']]==[x['action'] for x in btr['actions']])
            assert all(F(r['values'][k])==F(base['values'][k]) for k in KEYS)
    assert identities==62 and core_action_equal==56 and private_checks==review['decoded_attempts']
    assert review['current_H_mismatches']==review['expanded_candidate_gaps']==0
    assert decision['exploratory_small_learning_recommended'] and not decision['advantage_established']
    summary=read(OUT/'model_scope.json')
    text='''# 公开状态扩展、H重核与小规模学习准入修订

2026-10-15。**公开新到达后的当前状态覆盖与H一致性修复通过；建议下一步只做一次有预算上限的探索性小规模学习验证。** 本轮没有训练、权重更新或新外生样本。题目、四流78报文、p=0.1、64ms及完整FLUSH保持，旧有限学习分支继续停止，原G8仍未通过。

准入建议的变化来自两项依据：实际公开状态/H修复已独立核验；旧“少数探针找到正例”门槛不构成一般RL空间的必要条件。**本轮没有发现新的完整时间性能优势，不以新性能正号解释结论变化。**

## 修复了什么，尚未修复什么

原冻结图在新报文公开后不能扩展候选，旧动作有时违反当前H。现在每次决策先从最新公开生成历史、活动报文和TX/ACK更新状态，再重算H、重建剩余控制模型；旧图不跨实际决策复用。

状态分成累计已生成登记册、当前活动/反馈待定报文、未来预测模板。真实报文只有公开后才登记，预测模板不进入当前物理H；预测与真实报文按公开(flow,generation)对应，实际出现后采用真实公开ID。报文完成/失期后的活动状态取自当前观察，历史登记册保留。

H由当前公开报文和资源日历重算。独立实现枚举仍可完成的一次/两次尝试，与原物理H逐项核对；出手前再次检查所选动作。新图只优化剩余12→1个机会，局部终点不随刷新延长。

**修复的边界是“当下已经知道的报文不能漏掉”。** 未来未知到达仍可能被预测漏掉。滚动重建不等于获得真实未来信息，也不使预测局部图成为完整任务的最优模型。未增加设备或流注册机制。

## 执行与独立核查

离线公开重放使用S1旧40与新16、recent/EDF/coin全部168条真实轨迹，各12个决策根，共2016根。冻结模型在其中637根遗漏实际候选；扩展状态在全部2016根完整覆盖当前候选，独立H一致。

在线新增68次完整事件引擎仿真：56条滚动修复政策、六个S0同根修复执行、两条禁用包装及四条固定重放。所有旧输入保持不变，没有以新随机样本或新场景追求正号；根0的两次重复专门核对显式起点接口，不作独立数据。

|核查项|结果|
|---|---:|
|在线重建决策根/图|744 / 744|
|独立检查图转移边|194597|
|当前候选漏覆盖|0|
|当前H不一致|0|
|非法执行动作 / 冻结旧图复用|0 / 0|
|有多个H合法选择的在线根|212|
|跨轨迹登记的未预报报文实例|184|
|固定完整重放|4，全部一致|

公开生成、TX/ACK、watermark及完整指标通过核查。未来历史、未知私有字段、伪造H和非法动作四个负例均被拒绝。5155次解码另与对应固定私有实现独立核对；私有实现只用于离线复核，不进入控制器。62条干预轨迹的真实Z/Y完整终端势差恒等式成立。

六个共同根旧冻结计划合计16次实际H回退，滚动修复不再发生这种“先选旧图动作再因当前H回退”的情况。但744次重建中，741次因没有严格局部改善而保留recent，2次有精确局部改善见证，1次数值候选未通过精确核验而保留recent。没有资源超限。

**因此，H失配已修复，不等于原计划收益已兑现。** 保留recent的原因与旧图冲突回退分别记录；没有把所有保留recent都包装成成功执行规划。

## 完整业务结果与模型剩余边界

原40和既有新16分开统计，均为%。滚动修复在这56条主轨迹上的动作序列与recent完全一致，六项完整指标也一致；本次没有建立新业务优势。

|数据组|时间超额↓|平均合同超额↓|最差流失期↓|按时率↑|合同满足率↑|J↓|
|---|---:|---:|---:|---:|---:|---:|
'''
    for group,label in (('old','旧40：recent=滚动修复'),('fresh','既有新16：recent=滚动修复')):
        v=means[group]['rolling'];text+='|'+label+'|'+'|'.join(f'{float(F(v[k])):.6f}' for k in KEYS)+'|\n'
    text+='''
六个共同根修复后的完整六指标与S1冻结候选也一致；样本0/根2相对原recent首动作+EDF参照仍有平均合同/J下降0.625 pp、最差流下降8.333333 pp的观察，但没有完整时间收益，不将弱参照改善写成相对recent的独立优势。

更新后的预测在744个重叠查询中仍有1104个遗漏到达实例、0误报；这些是查询实例计数，不能当独立丢失报文或总体预测误差。新报文实际公开后已进入下一根，不再因旧冻结报文集合而被排除。

局部参照仍是当前recent首动作+EDF剩余动作，完整参照则持续recent；预测分布、成本统计与真实64ms任务也不同。因此当前模型不提供真实全局最优界。局部无严格改善、数值未核验、窗口和模型近似均不能被合并解释为“一般RL无空间”。

## 为什么修订准入条件

此前S1冻结了“EDF/coin至少两个正例、至少一个新正例、删最优样本仍有正联合见证”的资源筛查。其计数和按原协议得到的“不准入”记录保持不变。

**把该筛查继续当成一般小规模学习的必要条件，会把有限搜索失败混同于策略空间被排除。** EDF/coin只覆盖少数固定反馈规则；RL还可在公开状态变化后组合多个动作。三条轨迹上的事后选择LP一方面限制可选轨迹，另一方面增加未来结果信息；它与一般因果RL最优值没有保证的上下界顺序。

严格成立的旧结论仍是：那三种已测政策的时间正收益高度集中于索引5。不能推出更丰富因果政策也只能从索引5受益；其正LP值也不能当可部署收益下界。需要这种必要性筛查时，应给出适用于同信息、同动作、同完整终点的有效界，而本项目尚无此类排除收益的证书。

本次修订依据为上述更强的策略范围推理和新的技术核验，**不是修改旧实验结果、恢复旧分支，也不是因用户希望RL获胜而预设其优势。** 探针结果继续作为覆盖风险与预算警告，学习后再评价实际泛化与样本依赖。

## 是否值得开展小规模学习验证

**建议一次有限、探索性的学习验证；不建议大规模训练或优势确认。** 当前候选覆盖、H重核、公开信息边界及真实完整反馈已可用；多动作选择确实存在，S1已证实动作会改变后续状态。真实收益空间仍未知，少数规则的负面结果不足以排除学习。这使一次有明确问题和退出规则的小实验有价值，但成功把握仍有限。

下一步只回答两个问题：在修复后的动态候选接口上，真实终端反馈能否学到联合可行政策；显式VQ状态是否比同网络、同预算的无显式VQ输入更有方向性收益。学习器从真实回合取得终端结果，不以局部预测图输出当真实标签或最优上限。

候选编码应共享参数并支持变长合法集合，不使用外生编号、报文ID含义或固定旧候选位置。两臂均保留公开N/M/U与合同等共同信息，仅切换显式Z/Y特征；这比较表示收益，不声称VQ新增了私有信息。原recent计算仍计入部署成本，不借此宣称推理加速。

## 最小预算、评价和停止条件

本轮实际训练为0。推荐下一次另冻协议后，最多执行3种子×无显式VQ/有VQ状态两臂×64完整回合，384次训练；加训练recent32、新验证recent16、最终模型验证96、冻结起点48、固定重放4，总上限580次完整执行、30分钟。

每模型前16回合仅核查机制：参数确实更新、梯度有限、公开状态/合法掩码正确、终端目标和势差校正一致；不要求16回合已有收益，也不根据早期正负号改种子或扩预算。这里不是接近最优性试验。

训练/验证使用新命名空间，旧40与本轮16不充作新验证，不复制索引5，不打开确认集。部署规则、共同初始化、网络规模、目标、约束处理与最终回合预先冻结；禁止挑最好中间检查点。优化采用真实完整时间和四项旁约束，J另报；可行性、优化残差和逐种子/逐样本差距均报告。

非法动作、未来泄漏、NaN或不完整结算立即停止；16回合机制核查失败则停止修复。通过机制检查也不自动追加到64以外。达到64回合/30分钟即停；最终无联合可行性，或收益弱且仍集中单一样本，则不升级投入。0.01pp是后续实质时间收益筛查量，不能要求机制试验立刻显著，也不能用该小试验宣称一般RL无效。

若出现方向性改善，仍须加入充分优化的监督/BC参照和独立确认，才能讨论RL独立优势。没有真实任务的紧有效界时，只能称固定预算内的优化结果，不能宣称接近真实RL上限。

## 文件与复现

协议：[G8_RL_PUBLIC_EXPANSION_V1_PROTOCOL.md](G8_RL_PUBLIC_EXPANSION_V1_PROTOCOL.md)。代码包`research/g8_rl_public_expansion_v1`提供`run`、`review`、`analyze`、`close`入口，证据在`artifacts/g8_rl_public_expansion_v1`；独占创建并拒绝覆盖。

旧S1报告、旧准入决策和旧权重保持原样。新决策明确区分“建议探索性小试”“优势未建立”“不建议大训练”，不是将旧负面结果改为正面结果。原G8仍未通过。
'''
    REPORT.write_text(text,encoding='utf-8')
    write(OUT/'analysis_review.json',dict(passed=True,private_decode_checks=private_checks,
        terminal_shaping_identities=identities,core_action_sequences_equal_recent=core_action_equal,
        selected_newly_supported_candidate_instances=known_new_selected,
        gate_revision_is_scope_reasoning_not_new_win=True,new_training_updates=0))
    bindings=dict(read(OUT/'entry.json')['bindings'])
    for name,digest in bindings.items():assert sha(ROOT/name)==digest
    for p in (REPORT,*Path(__file__).parent.glob('*.py'),*OUT.rglob('*')):
        if p.is_file():bindings[p.relative_to(ROOT).as_posix()]=sha(p)
    write(OUT/'delivery_manifest.json',dict(bindings=bindings,new_training_updates=0,new_complete_executions=68,
        old_branch_remains_stopped=True,exploratory_pilot_recommended=True,advantage_established=False,G8_original=False))
    print(REPORT,flush=True)


if __name__=='__main__':main()
