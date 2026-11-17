from fractions import Fraction as F
from .common import *

def pct(x):return f'{100*float(F(x)):.4f}%'
def pp(x):return f'{100*float(F(x)):.6f}个百分点'

def main():
    a=read(OUT/'analysis.json');f=read(OUT/'feasibility.json');h=read(OUT/'horizon_summary.json');t=read(OUT/'tests.json')
    tab=['| V2场景 | 分类 | 理想无线服务上界 | 期望SLA最低服务 | 单条回放整数最低服务 | DFR |',
         '|---|---|---:|---:|---:|---:|']
    for r in f['rows']:
        b=r['ideal_full_bound'];tab.append(f"| {r['family']} | {r['classification']} | {b['ideal_capacity']} | {b['minimum_required_expectation']} | {b['minimum_required']} | {pct(r['DFR'])} |")
    hz=['| 场景 | 多动作窗口 | 2/4/6/8自然时域不一致 | 统一积分终点不一致 |', '|---|---:|---:|---:|']
    for r in h['scenarios']:hz.append(f"| {r['scenario'].split('/')[-1]} | {r['multi_states']} | {r['natural_disagreement']} | {r['common_end_disagreement']} |")
    th=['| 目标 | Boundary宽松oracle平均上界 | Boundary最大上界 | 全场景平均上界 |','|---|---:|---:|---:|']
    for k in ('on_time_ratio','average_excess','worst_flow_miss','satisfied_ratio','time_excess'):
        th.append(f"| {k} | {pp(a['TH']['Boundary'][k]['mean'])} | {pp(a['TH']['Boundary'][k]['max'])} | {pp(a['TH']['all'][k]['mean'])} |")
    witness=[r for r in f['rows'] if r['causal_witness']]
    g=a['classes'];alloracle=a['all_action_oracle'];el=a['ELW'];inc=a['terminal_incremental']
    text=f'''# Stage 8C-4I：SLA可行域、视野偏差与终端VQ价值诊断

课题保持《面向6G-TSN混合流的虚拟队列引导强化学习调度研究》。
**本轮诊断完成；policy重新训练 = No-Go；不进入8C-5；G8=false。**
没有正式policy更新、新policy seed/episode或checkpoint，没有认证trace语义访问。
本轮未拟合terminal predictor：先做oracle，再按预登记门槛停止。

## 1. 可行域与可验证的分类

定义固定到达、固定合同、iid p=.1下的期望有限窗可行域：

\\[
\\mathcal F_H^{{SLA}}=\\{{(\\epsilon,\\eta):\\exists\\pi\\in\\Pi_{{causal}},
\\mathbb E_\\pi M_i^H\\le\\epsilon_iN_i^H,\\quad
\\mathbb E_\\pi U_i^H\\le\\eta_iH\\ (i\\in A)\\}}.
\\]

不等同于某条固定TB回放可行，也不保证每个随机实现均满足。全失败有正概率，
所以不能声称有限窗hard stochastic保证。给出当前SLA点的联合外界/因果内界证书，
**没有穷尽整个随机availability耦合多约束可行域**。
Boundary按运行前登记：见证存在，但至少一个容忍预算的相对余量<=10%。
“没有宽余量Feasible实例”不是分类遗漏；不能为凑三类改合同。

{chr(10).join(tab)}

每个arrival cohort的当前prep→UL→decode/forward→strict CQF→deadline路径相同，
不同cohort的合法UL集合不重叠。对每个flow子集I计算：

\\[
\\sum_{{i\\in I}}(1-\\epsilon_i)N_i\\le
\\sum_c\\min\\{{n_c(I),|\\cup_{{p\\in c,I}}\\mathcal U_p|\\}}.
\\]

右侧放松所有无线失败、UE和重传，是联合资源上界，不能由各流独立最大值拼接。
四个Infeasible证书的期望缺口分别384、448、76.8、1280包。
recovery单条回放整数缺口78包，期望缺口76.8包，两种需求不混用。
主要瓶颈是deadline内同cohort UL机会竞争；1024/2048生成相位因prep丢失首机会，
只剩一次发送。不是已经证明TSN持续buffer拥塞或总链路带宽不足。

一/二UL cohort枚举ACK因果决策树，成功向量的凸包及各cohort Minkowski和形成
期望平均服务区域；availability另受跨cohort连续中断状态约束。比如双流两机会
(0.99,0.81)可实现，而(0.99,0.99)不在区域内。

normal/phase内界：A首发；已释放NACK则准备后重传A；ACK则服务已生成B。
当前首传反馈+重传准备在第二UL前完成；两UL产出位于不同合法CQF服务窗口。
A miss=.01，B miss=.19。此策略不读取receiver未释放报告或未来TB/arrival。

availability证明以q=p²=.01及零初始中断状态为基础。上一周期正好一个miss概率
q(1-q)，至少两个为q²。当前周期不可用积分上界：

\\[
\\frac{{q^2[(1-p)d_1+p(1-p)d_2+qT]+q(1-q)q(T-D-1)}}{{T}}.
\\]

正常/phase分别为{pct(witness[0]['causal_witness']['A_unavailability_expected_upper'])}、
{pct(witness[1]['causal_witness']['A_unavailability_expected_upper'])}，低于eta=.01%。
严格+1 tick来自冻结receiver合同。27条独立三周期物理结果枚举与冻结ReceiverMonitor
积分完全一致。零初始有限窗被平稳上界支配；没有据此认证真实标准availability。
两类B剩余.20-.19=.01=容忍预算5%，故归Boundary。

Infeasible今后单列总违约、债务增长、公平性和graceful overload；不再将
“没让所有流满足SLA”当学习失败。Boundary才进入主要长期协调诊断。

## 2. DFR与真正学习窗口

原DFR gap<=.05保持：Boundary {g['Boundary']['DFR_count']}/{g['Boundary']['decisions']}=
{pct(g['Boundary']['DFR'])}；Infeasible {g['Infeasible']['DFR_count']}/{g['Infeasible']['decisions']}=
{pct(g['Infeasible']['DFR'])}；宽余量Feasible样本为0，DFR无分母，记N/A。
全部仍为1175/15360=7.6497%。

ELW采用更严格的**操作性定义**：>=2 H合法动作、exact G无唯一赢家(并列)、
非联合不可行、两CRN同一替代动作产生同向可控约束改善。G并列是本合同的严格
条件，不是对一切长期策略的最优性证明。当前全体结构候选309，原36根完整长标签
确认{el['preregistered_root_confirmed']}个ELW(主要12根亦0)。
**不能写全体ELR=0**：未为所有309窗口生成长标签；可认证范围仅
0<=ELR<={pct(el['global_upper'])}，对应0～309/15360。
样本根0/36不是全体UL的ELR；不外推，不据此增加自由度或改资源。

## 3. 2/4/6/8机会与时间积分分离

六个完整B4回放逐个2773多H动作窗口计算诊断O。四机会坐标和H与正式O精确一致，
六条B4动作、G4事件、终点业务metrics与4H完全一致。

{chr(10).join(hz)}

自然时域246/2773={pct(F(246,2773))}动作不一致，占全部UL 1.6016%。
189个状态在6/8机会选择一致，57个到8机会才改变；这只说明有限组别内的排序形态，
不能称无限视野收敛。normal/phase完全无horizon动作差异。
**统一到八机会U积分终点后，2773状态全部2/4/6/8排序一致，服务X逐坐标无变化。**
已生成包仅在目前短deadline内可服务；再增加机会并不增加未来新包。
自然改变主要为未恢复状态的U积分范围扩张，提高Y项相对Z的权重；
这是accounting horizon sensitivity，没有证明搜索深度遗漏长期有利路径。

原36根中3根有4→8动作差异，均为不可行availability。两CRN共6配对：
4个指标向量全相同；一个第二序列增加3包/降低excess与worst；另一个第二序列
反而增加time excess约{pp(F(12083,7864320))}；第一序列均无收益。
严格共同有利0/3。没有认证“更长O更好”。未对全部246差异逐个做长期回放，
该采样限制保留，不能将3根结果外推为所有差异均无用。

离线每次自然O平均2/4/6/8约
{a['profiles']['2']['mean_ns']/1e6:.3f}/{a['profiles']['4']['mean_ns']/1e6:.3f}/
{a['profiles']['6']['mean_ns']/1e6:.3f}/{a['profiles']['8']['mean_ns']/1e6:.3f}ms；
平均搜索节点随深度增加，TB分支平均保持约11.83。
这些状态已知短包迅速结算，所以不能拿此处近线性趋势推导大规模一般复杂度。
最大wall-time有系统抖动，均非实时部署证据。仍满足本轮离线预算。

## 4. Perfect terminal：单位正确的宽松上界与真实尾段贡献

36原根、每根全部H合法动作、两套原CRN，共224次suffix回放。仅替换根动作，
前后其余策略统一冻结B4；原动作+原tape重现原业务metrics。
终端取第四个UL之后、第五个UL动作前，刷新**公开observer**；保存physical/H/
Z/Y/CQF/pending/class与watermark，不把真实receiver或未来trace输入terminal DTO。

向量future cost保留每流：sum(M-epsilon*N)、(U-eta*duration)/T及按期收益。
实际短段+perfect future tail严格分解。全部824个flow-branch记录没有未知新包
在短段内到deadline；但终点可以已有新周期包，根O仍没有推演这些包及真实后续策略。
自然O的U积分终点与第五UL端点不同，混合诊断统一到相同cut后才比较。
不把packet债务漂移直接加到SLA比例/flow计数。

TH下表为**每项分别挑选最有利根动作的hindsight宽松上界**，不是一个策略
可同时达到的收益，也不是训练或期望长期最优结果。使用实现的短段及完全知道B4
续结果的tail作为oracle；它比可部署预测器知道得更多。

{chr(10).join(th)}

Boundary只在一条序列/一个根上有worst改善1/320=.3125pp，另一序列未改善。
共同同向且其他primary不恶化的动作：主要0/12根、全体0/36根。
所有根SLA满足比例TH=0，没有boundary crossing修复。

**严格终端尾段贡献：Boundary 24根×tape标签中，全部合法根动作的future Z/Y/
按期收益向量相同(0/24 action-sensitive)。所以本次样本的尾段增量TH=0。**
上表唯一小收益来自终端前已发生的服务重新分布，不是terminal learning贡献。
这不证明所有时域、续策略或联合多动作控制没有学习空间；仅是当前预登记诊断No-Go。

额外混合标签以已知cohort的O期望替换实现短段，再拼实现尾段，20根出现模型内
“同向改善”，其中Boundary 9根。**它们不能视为terminal成功**：13/20根
(包括全部9个Boundary根)的相应future tail完全相同，改善来自短段期望/threshold
目标几何。选择这些动作没有在两条真实续跑上形成稳定改善。
混合期望+实现结果不是实际rollout指标，也不是完整期望长oracle；没有用于准入。

## 5. Predictor、Gated RL及停止点

预登记oracle要求主要场景稳定修复>=20%根且至少2场景；实际0/12。
因此**没有训练terminal predictor**，A physical、B physical+Z、C physical+Z+Y
的EV/rank/cross-trace结果全部N/A。不能说它们不可预测、Z/Y没有新信息，
也不能说terminal Y比旧critic容易；这些问题本轮未进入实证阶段。
最近邻terminal MPC/ADP检索的条件没有触发，本轮不提出新颖性主张。

既有O不输出包含新arrival、反馈/报告/VQ演化的完整terminal-state概率分布。
从真实支路取得合法terminal DTO是离线teacher采集，不等于根动作时已有该DTO。
若以后有headroom，必须先闭合因果终端状态预测，不能给部署actor私有未来state。

Gated调用在概念上合理：结构已唯一确定的窗口无需再学习。但现有ELW未获得
稳定长期标签，所以没有实现gated policy。不把“只调用少数窗口”当收益证据。
新policy准入：可行性/离线预算通过；有效学习窗口、稳定有害truncation、terminal
修复、合法预测及Z/Y新增信息未通过或未评估。**继续No-Go，不重训旧A5，也不
设计第三种RL。** 核心阻塞是没有被独立证明的长期可控增量学习对象，而非episode不足。

## 6. 最终25项回答索引

1. normal/phase=Boundary；其余4场景Infeasible；无宽余量Feasible样本。
2. 两类用ACK因果内界+renewal积分证书；四类用联合理想无线容量反证。
3. 同deadline cohort资源竞争，以及生成phase+prep导致首机会丢失。
4. Boundary DFR={pct(g['Boundary']['DFR'])}；Infeasible={pct(g['Infeasible']['DFR'])}；Feasible=N/A。
5. 全体ELR未精确识别；已证明范围0～{pct(el['global_upper'])}。
6. 原36根确认0个真正ELW；结构候选309，不等同已确认可学习窗口。
7. 自然视野246/2773={pct(F(246,2773))}改变；统一终点0/2773。
8. 有accounting差异集合，无已认证的搜索深度稳定差异集合。
9. 3根两tape没有共同同向长期收益，不能认证长O优势。
10. 当前主要是U积分长度敏感与不纳入新arrival；尚未证明有害search truncation。
11. 宽松oracle有极小单实现收益；真实共同有利0/36。
12. Boundary纯未来尾段TH=0；总体根动作上界见向量表，不混为一个scalar。
13. 未训练terminal probe，不能比较EV；遵守oracle先行。
14. Z新增预测价值未评估，不作肯定或否定。
15. Y新增预测价值未评估。
16. terminal Y可预测性未知，未训练不等于失败。
17. 未证明terminal修复horizon disagreement；样本改变仅在不可行availability。
18. 两套序列严格同向修复0/3，主要终端修复0/12。
19. 若未来条件成立可仅在学习窗口调用；当前不实现。
20. Gated有结构计算上的理由，没有增量性能认证。
21. 不满足重新policy训练准入，不允许8C-5。
22. 未来若成立应学习向量尾段g/U/收益价值，当前不存在获准新训练对象。
23. 缺稳定、有害的视野缺口及非零尾段可控headroom；预测项据此跳过。
24. 第二创新点只能是异构VQ/H/精确联合机会结构化引导已实现，terminal RL仍为假设。
25. G8=false，G1～G7保持。

## 7. 测试、冻结和第二创新点

本轮新增{t['new_tests']}项，实际新跑{t['tests']}项通过；测试库存{t['total_inventory']}项。
未重复会更新policy的全库存，不写“全部库存本轮重跑”。
历史10246保护文件/G1～G7与正式O/V2绑定由review/evidence_manifest核查。
全部来源、JSON、长期支路、终端DTO、原位复现和采样限制均登记在artifacts/stage8c4i。

题目保持。第二创新点当前允许表述：
“构建面向混合流异构deadline与availability债务的可审计虚拟队列约束状态，
结合重传余量感知可达性与精确联合服务机会形成结构化调度引导；研究有限机会窗
之外的长期VQ价值是否存在可学习增量。”
前半为已实现机制；后半为经过本轮负结果约束的研究假设。不能写已验证
Terminal-Value RL或稳定独立性能增益。可行性、积分范围偏差、机会域局限及负结果
可进入第三创新点的适用边界分析，不能从新名称推导原创性。
'''
    (ROOT/'docs/STAGE8C4I_RESULTS.md').write_text(text,encoding='utf-8')
    (ROOT/'docs/STAGE8C4I_EXECUTION_INDEX.md').write_text('''# Stage 8C-4I 后继执行索引

承接STAGE8C4H_EXECUTION_INDEX；不回写旧DOCS_EXECUTION_INDEX/MIGRATION_PROGRESS/G凭证。

STAGE8C4I_PROTOCOL → entry → feasibility → horizon_summary/root_horizons →
terminal_summary(36根/224全部合法动作suffix) → analysis → tests → STAGE8C4I_RESULTS → review/evidence_manifest。

结果：两Boundary、四联合Infeasible；自然horizon差异246、统一时间终点差异0；
主要尾段action-sensitive 0/24，真实stable oracle修复0/12；predictor依门槛未训练。
policy重新训练No-Go；不进8C-5；held-out不用；G8=false。
''',encoding='utf-8')
    print('4I results and successor index written',flush=True)

if __name__=='__main__':main()
