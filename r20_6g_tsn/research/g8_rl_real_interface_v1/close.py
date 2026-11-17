"""Reconcile the admission decision and render final evidence without training."""
from collections import Counter
from fractions import Fraction as F
from pathlib import Path
from .common import *
from ..g8_public_contract_rule_v1.run import rational

REPORT=BASE/'docs/G8_RL_REAL_INTERFACE_S1_FINDINGS_20261015.md'


def main():
    assert not REPORT.exists()
    records=read(OUT/'records.json');decision=read(OUT/'decision.json');means=read(OUT/'means.json')
    core={(r['group'],r['index'],r['method']):r for r in records if r['group'] in ('old','fresh')}
    positive=[]
    for group,n in (('old',40),('fresh',16)):
        for method in ('recent','EDF','coin'):
            for k in KEYS:
                value=sum(F(core[group,i,method]['values'][k]) for i in range(n))*100/n
                assert value==F(means[group][method][k])
        for i in range(n):
            b=F(core[group,i,'recent']['values']['time_excess'])
            if any(F(core[group,i,m]['values']['time_excess'])<b for m in ('EDF','coin')):positive.append([group,i])
    assert positive==decision['positive_coordinates']==[['old',5]]
    spaces=read(OUT/'space_diagnostic.json')
    for label,s in spaces.items():
        ids=s['ids'];weights=list(map(F,s['masses']));n=len(ids)
        assert len(weights)==3*n and min(weights)>=0
        delta={k:F(0) for k in KEYS}
        for j,(group,i) in enumerate(ids):
            assert sum(weights[3*j:3*j+3])==1
            for offset,method in enumerate(('recent','EDF','coin')):
                for k in KEYS:
                    delta[k]+=weights[3*j+offset]*100*(F(core[group,i,method]['values'][k])-F(core[group,i,'recent']['values'][k]))/n
        assert -delta['time_excess']==F(s['time_gain_pp'])
        assert s['exact_feasible']==(all(delta[k]<=0 for k in ('average_excess','worst_flow_miss')) and all(
            delta[k]>=0 for k in ('on_time_ratio','satisfied_ratio')))
    assert F(spaces['without_best']['time_gain_pp'])==0
    assert decision['small_RL_training_admitted']==all(decision['checks'].values())==False
    gaps=read(OUT/'model_gap.json');fallback=Counter();prefix_coverage=[]
    plans={i:read(BASE/'artifacts/g8_causal_planning_v1/runs/causal_joint12'/f'tape{i}.json')['planning_records'] for i in (0,39)}
    for r in gaps:
        plan=plans[r['index']][r['plan_id']]
        for method,values in r['methods'].items():
            tr=load(OUT/'runs'/f'model_plan{r["plan_id"]}'/method/f'tape{r["index"]}.json.gz')
            root=plan['decision'];before=tr['actions'][root]['history'];after=tr['actions'][root+11]['history']
            actual={(q['flow_id'],q['generation']) for q in after if q['generation']>plan['tick']}
            predicted={(q['flow_id'],q['generation']) for q in plan['forecasts']}
            g=values['gap']
            assert g['forecast_missed']==len(actual-predicted) and g['forecast_false_positive']==len(predicted-actual)
            assert g['model_path_status']=='actual_action_on_unmodeled_packet'
            assert g['fixed_path_model_cost'] is None and g['tail_nonidle_before_model_end']==0
            if method=='candidate':fallback.update(g['selection_reasons'])
            prefix_coverage.append((r['index'],r['plan_id'],method,g['matched_real_action_prefix']))
        a=F(r['methods']['reference']['values']['time_excess']);b=F(r['methods']['candidate']['values']['time_excess'])
        assert 100*(a-b)==F(r['actual_full_gain_pp'])==0
    assert fallback['actual_H_fallback']==16 and fallback['planned']==56
    bindings=read(OUT/'entry.json')['bindings']
    for name,digest in bindings.items():assert sha(ROOT/name)==digest
    execution=read(OUT/'execution.json');review=read(OUT/'review.json')
    text='''# S1真实多动作接口、模型差距与小规模RL训练准入

2026-10-15。**真实多动作接口核验通过；本轮小规模RL收益研究训练不准入。** 题目、四流/78报文、p=0.1、64ms及原物理场景保持，旧有限停止政策分支继续停止。新增训练和权重更新均为0，原G8仍未通过。

## 研究目的与执行内容

本阶段核查新控制问题是否真的能连续干预真实环境，以及局部最优政策与真实完整任务之间还有哪些差距。控制范围固定为32ms后首个多H合法根开始的12个上行机会，其他时刻持续重算recent。它是研究窗口，不向政策提供真实负载切换标签。

政策通过不可变序列化请求访问当前公开观察、上下文、已发生生成历史和H合法动作。私有外生编号、未来实际到达、未来解码和终端结果不进入请求。每次返回动作后事件引擎真实推进，后续状态随新动作改变；未使用旧单次干预缓存模拟多动作学习。

公开探针为recent、H合法EDF和独立coin的H合法随机政策，均不训练。旧40坐标全部使用；另固定16个新SHA256命名空间的解码先导，报文与物理参数完全不变。新先导是开发数据，不是确认集。相同物理分布下的新随机实现不等于更换场景。

完整执行：2条禁用包装、80条旧坐标多动作探针、48条新先导三探针、12条S0共同根政策对照、4条固定重放，**共146次新增完整执行**。另引用40条旧recent，无失败、截断或新增训练。

## 接口核验结果

禁用包装0/39的动作、解码、交付和完整指标与旧recent完全一致。连续12次回调都发生在真实环境中，探针最多有4次动作不同于当时recent，后续上下文也实际改变。窗口外调用的是当前状态下的recent，不是强行重放旧轨迹的动作。

独立复核182条完整记录（含40条引用），检查14655次实际解码、23296份因果决策和1680次公开回调。H集合独立重建，生成、TX、ACK与watermark时序通过；非法动作、未来历史的负例被拒绝；4次固定重放一致。

142条新增正式执行均完成真实Z/Y势函数的完整终端校正恒等式检查。势差一直结算到真实终端，不能在12步窗口结束时丢掉后续项。该检查证明目标保持的实现路径可用，不证明塑形能提高学习效率或保证SLA。

## 完整真实业务结果

以下均为%，每条完整会话先结算，再按各组坐标平均。新旧样本分别报告，不把两组均值差当算法效果。

|数据组|探针|时间超额↓|平均合同超额↓|最差流失期↓|按时率↑|合同满足率↑|J↓|
|---|---|---:|---:|---:|---:|---:|---:|
'''
    for group,label in (('old','旧40'),('fresh','新16')):
        for method in ('recent','EDF','coin'):
            v=means[group][method]
            text+='|'+label+'|'+method+'|'+'|'.join(f'{float(F(v[k])):.6f}' for k in KEYS)+'|\n'
    text+='''
旧40中EDF/coin都降低平均时间，但仍仅由索引5提供时间正收益。EDF损害合同、最差流、按时率及合同满足率；coin虽J下降，平均合同和最差流仍变差。不能将单项时间或J改善认定为联合优势。

新16中，EDF没有时间改善并损害部分合同指标；coin使平均时间上升0.09765625 pp。**合计56个外生坐标，时间改善仍仅来自旧索引5，新先导时间正例为0。** 这不是总体收益概率为零的统计证明，而是本次固定资源筛查没有获得独立正例覆盖。

三探针完整结果的事后联合选择LP有精确可行见证，56坐标时间收益为 **0.022580461 pp**。剔除最有利的旧索引5后，三探针族的联合时间最优收益严格为0：每个剩余完整分支都不能降低时间，且recent提供零变化可行解。

该事后选择不能部署，也不覆盖未测试的其他多动作政策。**它足以说明本轮已测收益仍依赖单一样本，不足以证明一般多动作RL不可能改善。**

## 六个模型与真实执行的差距

共同根分别执行recent首动作+EDF后续参照，以及S0的精确可行候选；两者均控制12次、随后真实recent并完整结算。

|样本|根|模型条件期望时间收益，pp|真实同模型终点前缀时间收益，pp|真实完整时间收益，pp|预测遗漏到达数|
|---|---:|---:|---:|---:|---:|
'''
    for r in gaps:
        text+=f"|{r['index']}|{r['plan_id']}|{float(F(r['model_expected_gain_pp'])):.9f}|{float(F(r['actual_prefix_gain_at_model_end_pp'])):.9f}|{float(F(r['actual_full_gain_pp'])):.9f}|{r['methods']['candidate']['gap']['forecast_missed']}|\n"
    text+='''
六根公开预测分别漏掉2–4个实际新到达，均无误报。候选72个干预机会中，56次执行模型计划、16次因实际H冲突回退至recent。两种政策的实际动作路径均在2–5步后首次选择模型未包含的报文；对应固定路径模型终端值全部记为未定义，未给不存在的预测报文编造解码。

**这是直接可核查的模型范围失配，不只是条件期望与随机实现的数值差。** 模型没有覆盖的实际到达会改变合法动作和政策执行，原局部最优证书不能迁移到真实控制问题。新接口自身能够处理这些实际报文；依赖旧冻结图的计划则需要回退。

模型终点为38/40/42ms，真实完整终点64ms。该六根中控制窗口后、模型终点前没有额外非idle动作，故本次不支持把局部差异归于这段尾策略污染；仍需保持完整任务与局部任务的统计口径区别。

两个模型正例都没有兑现时间收益；其中样本0/根2的真实平均合同超额与J仍下降0.625 pp，最差流下降8.333333 pp，不能说所有指标均无变化。六次单路径对照不构成总体预测偏差估计，也未因果分解到达遗漏、H回退和随机实现各自影响。

## 小规模RL训练准入判定

门槛在执行前冻结，不因结果修改：

|条件|结果|
|---|---|
|真实接口、合法性、因果性及完整结算|通过|
|至少两个不同外生坐标有时间改善|未通过，仅旧5|
|至少一个新先导时间正例|未通过，0/16|
|事后联合见证至少0.01pp|通过，0.022580461pp|
|剔除最有利坐标仍有严格正联合见证|未通过，0|

**最终判定：接口就绪，但当前不准入小规模RL收益研究训练。** 这是证据与资源筛查结论，不是RL一般不可达证明，也不把公开规则先全面获胜视作学习的理论必要条件。模型界失效时更不能以“局部图已接近最优”宣布真实RL已接近上限。

## 最小预算、评价标准与停止条件

**当前新增训练预算为0。** 以下仅为未来满足准入后的最小诊断预算，不在本轮执行，也不授权自动补数据直到过门槛。

- 3种子×无显式VQ/有VQ状态两臂，共6模型；每模型64完整回合，同32个新训练坐标两遍，8回合一批，384次训练执行。
- 训练recent基准32次，新验证recent16次，六最终模型验证96次，三个共同冻结起点48次，固定重放4次；上限580次完整执行。
- 训练/验证使用与本轮不同的预先冻结命名空间；不打开确认集，不挑中途检查点，网络总参数上限1万。按本次最慢回合成本乘1.25估计约14.7分钟，再单列优化开销；总CPU硬上限30分钟，预算在开训前冻结。

最小试验只回答能否学到可行策略及VQ方向性，不足以证明接近真实最优或稳定独立优势。评价使用原始完整终端时间目标、四旁约束及J；披露三个种子、冻结起点、每个验证样本和最有利坐标删除敏感性。

非法动作、未来信息、NaN或不完整结算立即停止；到64回合或30分钟即停。最终不能恢复联合可行性、相对recent没有实质时间收益，或收益仍由单一样本支撑，则停止该试验，不追加轮数、种子或换场景。若有方向性收益，后续仍需独立确认和可适用的最优差距检验。

当前本阶段收益准入筛查结束，不继续增加探针、先导坐标或训练追正号。若另立后续工作，应先明确如何处理公开新到达后的模型状态扩展与H重核，以及如何取得可泛化收益空间的独立依据；不能读取真实未来到达补成可部署模型，也不能将旧图最优当真实任务上限。

## 证据与复现

协议：[G8_RL_REAL_INTERFACE_V1_PROTOCOL.md](G8_RL_REAL_INTERFACE_V1_PROTOCOL.md)。代码：`research/g8_rl_real_interface_v1`。证据：`artifacts/g8_rl_real_interface_v1`，包含完整压缩轨迹、新先导uniform64、逐样本六指标、模型差距、联合空间见证、独立复核及准入判定。

执行入口为该包的`run`、`review`、`analyze`、`close`模块，输出独占创建，拒绝覆盖。训练次数0；旧权重、旧分支和原G8状态保持。
'''
    REPORT.write_text(text,encoding='utf-8')
    write(OUT/'analysis_review.json',dict(passed=True,means_reconciled=True,positive_coordinate_gate_reproduced=True,
        both_joint_witnesses_recomputed=True,model_arrivals_checked_against_released_history=True,
        candidate_model_steps=72,planned_steps=56,H_fallbacks=16,admission=False,new_training_updates=0))
    final=dict(bindings)
    for p in (REPORT,*Path(__file__).parent.glob('*.py'),*OUT.rglob('*')):
        if p.is_file():final[p.relative_to(ROOT).as_posix()]=sha(p)
    for name,digest in final.items():assert sha(ROOT/name)==digest
    write(OUT/'delivery_manifest.json',dict(bindings=final,new_training_updates=0,new_complete_runs=146,
        old_branch_remains_stopped=True,small_RL_training_admitted=False,G8_original=False))
    print(REPORT,flush=True)


if __name__=='__main__':main()
