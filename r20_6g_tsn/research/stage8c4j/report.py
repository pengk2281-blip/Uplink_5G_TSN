"""Evidence-bound reports, no result-dependent changes to algorithms or gates."""
from fractions import Fraction as F
from .common import *

def pct(x):return 'N/A' if x is None else f'{float(F(x))*100:.5f}%'
def number(x):return '—' if x is None else f'{float(F(x)):.6f}'
def md(name,body):(ROOT/'docs'/name).write_text(body.strip()+'\n',encoding='utf-8')

def main():
    a=read(OUT/'analysis.json');r=read(OUT/'rule_analysis.json');f=read(OUT/'feasibility.json');tests=read(OUT/'tests.json')
    assert tests['passed'],'reports require complete fresh tests'
    grid=read(OUT/'grid.json');pairs=read(OUT/'paired_summary.json')
    ft=[v for v in r['grid'] if v['FNT']];semantic=read(OUT/'fnt_definition_review.json')
    top='''# Stage 8C-4J：SLA可行域与RL学习区诊断

课题：《面向6G-TSN混合流的虚拟队列引导强化学习调度研究》。
G1～G7保持true，G8=false。没有policy更新、训练seed/episode、参数搜索或认证集语义访问。
本轮是事先登记的业务负载扫描，不是Prospective V3。旧V2、83场景、H/Z/Y/O、业务合同、内核及checkpoint不变。
'''
    maprows='\n'.join(f"|{v['id']}|{v['packet_counts']}|{v['region']}|{number(v['Gamma_L'])}|{number(v['Gamma_U'])}|" for v in f['rows'])
    md('SLA_FEASIBILITY_REGION_MAP.md',top+r'''
## 余量、概率范围和证书

记 $S_i^\pi$ 为期望按期数，$m_i^\pi=1-S_i^\pi/N_i$，$u_i^\pi=E[U_i]/T$。

$$\Gamma(\pi)=\min\left\{\min_{i\in\mathcal F}\frac{\epsilon_i-m_i^\pi}{\epsilon_i},
\min_{i\in A}\frac{\eta_i-u_i^\pi}{\eta_i}\right\}.$$

每项均为无量纲的SLA容忍预算余量，**不是无线空闲率**。B不存在time项。
Γ_L在声明的ACK因果树凸混合见证族内优化，是可实现下界；Γ_U来自必要联合服务外界，
不是全系统随机SLA可行域的完整闭式距离。见证权重是为配置预先固定的常数；
执行只根据当前已到包及已发生ACK选择，不查询未来trace。
存在配置专用因果见证，不意味着已找到统一未知激活配置的在线策略。

F：Γ_L>0.1；B：0≤Γ_L≤0.1；I：有效外界排除目标；不能证明则Unresolved。
本次12 F、4 B、35 I，无Unresolved。四个B的Γ_U也≤0.1，故不是只凭保守见证误称边界。
分类针对固定iid p=.1的**期望有限窗**，不保证每次实现、不等于无限期队列稳定或标准合规。

## 网格

1280ms；A=0/1/2，B=0/1/2/3，排除空点；三个arrival相位
aligned0、aligned1024 ticks、class-separated(A0ms/B1ms)。33常开点。
另在B=3时，让最后B在[320,480)ms或[320,640)ms激活，共18点，总51。
业务period/deadline/epsilon/eta、无线时序、HARQ、CQF、pTB与最大尝试均未改。
有限周期会话具有业务解释；它的终止/未来到达不会送给规则observer。

## 独立外界与内界

- 每cohort具有同一组1或2个合法UL；不同cohort不共享UL，逐项断言。
- 理想共同容量与ACK因果树的期望服务顶点分开。不能拼接逐流独立最大值。
- 有反馈才能在第二机会区分ACK服务其他包/NACK重传；CQF合法交付时刻逐包检查。
- 相邻UL间距大于CQF周期；本网格没有额外下游并发容量收益可利用。
- Class A强化必要条件：$E[U_i]\ge p^2L_i[E[M_i]-2]^+$。
  内部连续两失期至少造成一段L的强制不可用；这些段不相交，前尾两包保守省略。
  该界采用冻结receiver合同：只有timely delivery恢复，late delivery不恢复availability状态。
  $L_i=T_i+d_{min}-D_i-1$，单位ticks，正常49919、错过第一UL时60415。
- A-first/retry见证的availability采用4I独立receiver验证的renewal上界。
- B联合服务凸混合LP只计算容量。浮点解转有理权重，重新精确验算非负性、和为1、全部SLA。
- I不是由某条启发式跑差判定，必须有联合容量必要条件的反证。

## 典型点

F：两B同相位，Γ_L=.5；一A与两B分离相位，Γ_L约.16877；
两常开B+160ms短B，Γ_L=4/17；加错峰A后约.16877。
B：一A一B同相位，Γ_L=.05、Γ_U≈.09290；短B持续320ms时Γ_L=Γ_U=0。
I：三常开B同相位；两A同相位；A相位1024失去首传/重传余量；A与多B重叠超出必要服务能力。

## 全网格

|配置|生成数|区域|Γ_L|Γ_U|
|---|---|---|---:|---:|
'''+maprows+'''

精确有理数据、顶点、权重和每个subset外界见artifacts/stage8c4j/feasibility.json。
低全局占用不等于deadline窗口宽松：空闲UL不能跨deadline补偿同cohort的竞争。
''')
    fnttable='\n'.join(f"|{v['scenario']}|{v['region']}|{v['multi_H']}|H→Z+H方向稳定的worst-flow改善|" for v in ft)
    md('FEASIBLE_NONTRIVIAL_REGION_ANALYSIS.md',top+f'''
## 结论

**Interior Feasible存在；FNT存在；完整RL Learning Region尚未认证。**
10个点满足预登记终点分离判据（6F+4B）。进一步按用户“错误调度可能违反SLA”定义审查，
**严格SLA-FNT为7点（3F+4B）**；其余三个F点只认证worst-flow终点可分离。
分类、抽样、回放和原门槛不改，额外区分概念强度，不把性能差别冒称SLA可行/不可行差别。
F/B的16个点跑五个冻结规则×三诊断CRN=240次；35个I各跑B4第0序列=35次。
主回放275次；固定released-margin+H补充48次；无训练。

FNT依据：自然多H候选，某一对规则三CRN均出现SLA跨界或worst/excess≥0.5pp差异，
且按期损失≤1pp。三序列方向一致是有限开发证据，**不等于显著性/认证**。

|配置|区域|自然多H窗口|稳定分离|
|---|---|---:|---|
{fnttable}

严格F点为两常开B+160ms短B的两个可用相位，以及其错峰叠加一A的点。
解析反例：每个活跃cohort两UL，随机均衡选择两个不同B，平均每B有效服务.6。
短B的期望miss=.4>epsilon=.2；常开B有280个背景cohort，最终miss=.1375。
合法替代控制在40个活跃cohort总是选择短B与轮换的一个常开B，每B服务(.45,.45,.9)，
最终miss=(.15625,.15625,.1)，全部满足。均只按当前生成包和预设随机选择发送，不读取未来TB。
320ms短会话的边界构造使用因果pair-mixture期望服务(.5,.5,.8)，最终三个miss均.2。
A1B1同相位的合法B-first使A miss=.19>.1，而A-first满足原见证。
精确因果树顶点、有理混合及计算见fnt_definition_review.json。

## VQ及O的分项作用

- H→Z+H：10个FNT配置有一致worst-flow改善；说明历史债务规则在这些可行/边界点有分配价值。
  不证明VQ优于EWMA/cumulative，更不证明RL独立性能。
- Z+H→Z/Y+H：F/B三CRN的终点全部相同，没有Y独立增量证据。
  Y有业务语义，但在该网格可满足点，A通常不与多个B争同一机会，或尚无安全可用的Y冲突窗口。
- Z/Y+H→Z/Y+H+O：F/B终点全部相同；第0序列F有14次动作变化，B为0，不能当成性能增量。
  I有较多O动作变化，但SLA不可行，不能用于主性能证明。

## 无算法空间的F点

单B、单A以及完全错峰的一A一B等点，冻结规则终点相同。
这些是F，不能据此要求RL获得增量。两B竞争则可行但规则worst-flow有差异。

## 解释边界

分类是在期望目标下存在因果见证；规则结果是三条随机实现。
某次F轨迹availability超限不反证期望F，三次满足也不构成期望availability认证。
短会话的最终失期比例与无限常开流长期平均比例不是同一统计范围，结果必须按scope区分。
''')
    regional='\n'.join(f"|{k}|{v['decisions']}|{pct(v['DFR'])}|{v['vector_nondominant_candidates']} ({pct(v['candidate_freedom_ratio'])})|{v['structural_tied']}|{v['sample_roots']}|{v['confirmed_ALW'] if v['confirmed_ALW'] is not None else '未标注'}|{pct(v['ELR_lower'])}～{pct(v['ELR_unlabelled_upper'])}|" for k,v in a['regional'].items())
    roots='\n'.join(f"- {v['scenario']}，tick={v['tick']}；{v['taxonomy']}；三CRN的worst-flow均改善1/320=0.3125pp，excess/satisfied/time均未改善。" for v in a['ALW'])
    md('ACTIONABLE_LEARNING_WINDOWS.md',top+f'''
## 调查框与因果标签必须分开

完整B4第0序列共130560个UL窗口。每点都保留完整自然轨迹。
DFR沿用gap≤1/20的reasonable-action统计。额外结构普查是H多合法且O向量无全支配动作。
**后者只是Effective Decision Freedom的候选上界**，尚未验证当前动作的长期可控性。

最初预登记的因果样本取top-1/top-2 G并列窗口，SHA256(grid_id|tick|4J-sample)的1/8抽样。
该条件比“没有服务向量支配”更窄。严格scalar G排序不能证明一个动作在全部服务坐标上支配。
发现该概念差别后补充全轨迹结构普查，未修改原抽样规则、未按结果重抽。
因此不能把tied-G样本上界称为全部ALW上界；宽框尚有未标注窗口。

|区|全UL|DFR|无O向量支配的候选自由度|G并列框|抽样|确认ALW|全框ELR识别区间|
|---|---:|---:|---:|---:|---:|---:|---:|
{regional}

F的HT估计{pct(a['regional']['F']['ELR_sample_HT'])}只估计**G并列部分对总ELR的贡献**；
B该贡献估计0；它们不是全ALW点估计。I不做CRN标签，不能把未标注写成0。
完整总体ELR为未知；区间是最坏未标注界，不是95%置信区间。

## CRN与终点

{pairs['roots']}个根，{pairs['suffix_runs']}次全部合法动作×三future CRN完整FLUSH。
固定已开始attempt，包括未释放反馈的传输。只有当前根动作改变，后续全用冻结B4。
future arrivals/TB只在私有executor中用于离线标签，actor DTO不包含。
131个原动作第0序列恢复基线业务终点逐项相同；只丢弃的prefix诊断日志长度不同。

ALW要求同一替代动作三CRN改善同一primary≥0.1pp，其他约束primary不恶化，OT损失≤1pp。
无A则time=N/A，不伪造0。当前确认2个ALW，均在同一F配置。

{roots}

## 重复性和预测性

两根属于联合机会/重传冲突，都只改变已经满足的流间worst-flow分布。
没有positive excess、SLA satisfied比例、time availability的稳定改善。
两根所在的常开两B点只通过终点分离判据，不属于七个具有错误策略SLA违反反例的严格FNT。
严格SLA-FNT范围内当前确认ALW为0；该范围同样还有宽框未标注窗口，不能据此证明不存在。
未达到预登记的≥8根、≥2配置同类重复门槛。
合法比较器菜单margin/Z/Y/class/N/slack采用leave-one-config-out；稳定符号只有2标签、1配置，
无法形成外配置折，accuracy/多数对照为N/A。不是“可预测性=0”，而是未获可验证证据。
未标注的严格G排序而服务向量冲突窗口可能还有控制空间，当前不证不存在。
''')
    simpletable='\n'.join(f"|{v['scenario']}|{', '.join(m['satisfied_ratio'] for m in v['before'])}|{', '.join(m['satisfied_ratio'] for m in v['after'])}|{', '.join(pct(d) for d in v['deltas']['worst_flow_miss'])}|{', '.join(pct(d) for d in v['deltas']['on_time_ratio'])}|" for v in a['simple_rule_cases'])
    md('STRUCTURED_POLICY_GAP_IN_FNT.md',top+f'''
## 真实失败类型

六个有限B会话配置中，B4三序列均出现常开流满足、短会话违反的约束再分配。
它不是资源全局不可行的同义词：三个F会话点均有联合期望SLA内界见证。
例如A0B3-aligned0-480第0序列：B0 40/320=12.5%，B1 51/320=15.9375%，
B2 16/40=40%；整体573/680，三个流ε都20%，只有短B违约。

解释：相同packet debt尺度不等于相同最终比例敏感性，1/40与1/320相差8倍。
Z的递推依然正确；短会话停止后无法靠未来packet成功偿还其历史债务。
这一观察是有限暴露SLA范围与长期债务控制的差别，不是立即发明新VQ的依据。
不能把参数来自配置的存在性见证，误当成actor知道未来会话终止时刻。

## 固定可解释baseline

预登记触发后只实现released-margin+H：用已释放M/N−epsilon，在同一H合法集排序，
无未来到达/停止时刻，无新VQ、无系数搜索。全部16个F/B×三CRN=48次。
同一observer、报告延迟、O、资源、TB tape；没有借新信息作弊。

|配置|B4满足比例（三CRN）|margin+H满足比例|worst改善|OT改变|
|---|---|---|---|---|
{simpletable}

worst改善11.25～22.5pp，但仍未让所有F会话点三CRN全部满足。
某些B点满足比例还下降，不能宣称这个规则已解决问题。
同时如此简单的比例状态规则已捕获大量差异，尚未建立“必须RL”的不可替代性。

## 稳定长期错误与单根可修复性不是一回事

完整规则轨迹有重复会话失败；G并列根三CRN安全改进仅2个，与该失败不重合。
单次替换可能被后续B4债务补偿抵消；当前并未证明一套可预测的闭环修复。
更宽的服务向量冲突框仍未全部因果标注，故总体action-control不可判为0。

## 当前禁止的推断

- 不能由三个 realized tapes声称availability期望保证、queue stability或显著独立增量。
- 不能由O改变14次动作声称O产生新增长期性能优势。
- 不能由FNT存在立即启动RL；也不能由本调查未认证学习区声称全部模型不存在学习区。
''')
    admiss='\n'.join(f"|{k}|{'通过必要证据' if v is True else '未认证' if v is None else '未通过当前准入'}|" for k,v in a['admissibility'].items())
    md('RL_PROBLEM_ADMISSIBILITY_REVIEW.md',top+f'''
## 定型结论

严格SLA-FNT七点存在，但**RL Learning Region未完成认证**。两确认ALW在只有worst-flow分离的其他F点。
本轮不进入8C-5，不创建Prospective V3，
不设计新actor/critic，不启动policy训练，G8=false。

|准入项|状态|
|---|---|
{admiss}

Need：完整轨迹显示结构规则有有限会话约束再分配错误；不等于已经证明RL必要。
Freedom：F/B存在当前H允许、O向量互不支配的候选。因果Effective Freedom需进一步标签。
Controllability：2个安全ALW仅一个配置，不满足跨配置重复门槛；宽框尚未识别。
Predictability：只有单配置2个稳定标签，无法外配置预测验证，不是假定现有observation无用。
Scale：F/B最多四个flow、三个同时竞争包，精确cohort控制/简单规则是否不可扩展尚无证据。
“未通过”指门槛未闭合，不是数学反证。

## 下一步只允许研究的问题

1. 先正式审查抽样框：scalar G严格排序与vector O互不支配的区别。
2. 若扩大因果调查，必须在新标签前固定抽样、CRN、续策略、原准入阈值；不按RL输赢挑case。
3. 针对有限会话暴露与SLA边界的完整因果链，比较同信息的配额/比例控制，不直接上RL。
4. 只有重复ALW、合法预测和可扩展必要性均闭合，才定型RL输入/输出/目标与安全边界。
5. 若以后设计V3，必须从完整网格固定覆盖F维持、B协调、I降级；本轮不能借发现FNT提前生成。

## 下一版RL的职责，仍为待验假设

只允许候选问题“有限业务暴露下的长期混合SLA协调”，不是重新学习短期O。
目前没有可靠训练目标，不能写Residual PPO/Terminal Value目标已成立。
现有状态包含合法M/N、Z/Y/H/O与class；是否能预测跨配置好坏仍未知。

## 第二创新点证据强度

可表述：构建异构VQ、deadline/retransmission可达性与联合服务机会组成的结构化调度引导，
在预登记可行/边界混合流工况中分析长期SLA分配及适用边界。
“利用RL学习规则难以表达的长期协调”目前仍是研究目标，不能写成已验证性能贡献。
题目保持，模型/机制/分析证据保留，不宣称新算法或VQ相对EWMA的显著优势。
''')
    answers=[
        'Γ用平均miss与time-unavailability相对各自SLA预算的最小归一化余量；报告因果见证Γ_L与必要容量Γ_U，非完整全局距离。',
        '51点：A0/1/2×B0/1/2/3除空，三arrival相位，33常开+18有限B会话，1280ms。业务合同和无线协议均未改。',
        'F12/B4/I35；逐点位置见可行域表。错峰、低负载有F，A1B1同相位和320ms短B为B，同相位多A/全开三B等为I。',
        'Interior Feasible存在，有有理化因果联合服务见证，非靠启发式好结果判定。',
        '严格SLA-FNT存在：F中3点、B中4点；另三个F只有worst-flow终点分离。预登记分离统计10点保留，但不等于RL Learning Region。',
        f"DFR F={pct(a['regional']['F']['DFR'])}，B={pct(a['regional']['B']['DFR'])}，I={pct(a['regional']['I']['DFR'])}。",
        '确认ALW2个，都在同一个F配置；B样本0，I未因果标注。样本131根/822完整后缀。',
        'ELR不是总体精确值：F确认下界0.00651%、宽框上界6.93034%；B0～15.57617%；I未识别、结构上界25.59710%。',
        '两ALW为联合机会/重传冲突，worst改善0.3125pp；没有SLA excess/满足比例/time的改善。',
        '不同冻结规则在10个FNT点有三CRN稳定worst/SLA分配差异，不代表统计认证。',
        'Z+H相对H在10点有稳定worst改善；没有证明Z胜过普通历史统计，也不是RL增量。',
        'Y相对Z：F/B终点完全相同，本网格未识别独立availability性能价值；不否定其约束语义。',
        'O相对Z/Y+H：F/B终点相同；F第0序列14次动作改变不能作为独立性能增量。',
        '主错误为常开流满足、有限会话高失期；raw packet债务与最终比例敏感性不同，且会话结束后无新包偿债。',
        '整体错误的可控性有容量见证与规则分离支持；单根安全可修复性只确认两处，宽框未闭合。',
        '两确认ALW在三CRN同方向；重复会话规则差异也同方向，但其单根因果修复尚未证实。',
        '当前观测含合法历史margin等；两稳定标签仅一个配置，外配置预测N/A，不能判断信息足够或不足。',
        '有重复会话分配问题；尚无跨配置重复ALW形成可学习长期任务。',
        'margin+H已大幅降低worst，但未完全满足全部F点；简单rule是否足够仍未证明，不能径直要求RL。',
        '五项未同时满足：Need/Freedom有必要证据，Controllability/Predictability未过，Scale未知。',
        '发现FNT候选，不存在已认证的RL Learning Region；未认证不是不存在的反证。',
        '不允许建立V3：学习区门槛未闭合。',
        '如果以后允许V3，从全网格固定覆盖F/B/I并含常开/有限会话/相位，不能只留正向点。',
        '若获准，RL仅学习结构规则未解决的长期混合SLA协调；当前无正式目标，不训练。',
        '第二创新点目前只能陈述结构化VQ/H/O机制与可行域/分配分析；RL增量仍属研究目标。',
        'G8=false；G1～G7由保护和正式凭证独立复核，认证集未使用。']
    md('STAGE8C4J_RESULTS.md',top+'\n## 26项正式回答\n\n'+'\n\n'.join(f'{i}. {v}' for i,v in enumerate(answers,1))+f'''

## 工程核查

新增{tests['new_tests']}项；本轮fresh {tests['tests']}项全部通过；测试inventory {tests['total_inventory']}。
未重跑含训练smoke的全inventory，不表述“900项本轮全跑”。原303项无训练检查+38新检查逐模块独立执行。
首次诊断中top-two tie误写成all-actions tie、prefix日志计数误当业务差异已修正，未改抽样或规则。
初次测试的相位L参考与模块累计内存错误完整留档；隔离模块仅改变测试进程生命周期，未改断言或门槛。
全51点结构普查恢复原B4动作/事件hash和业务metrics完全一致。

主要文档：SLA_FEASIBILITY_REGION_MAP、FEASIBLE_NONTRIVIAL_REGION_ANALYSIS、
ACTIONABLE_LEARNING_WINDOWS、STRUCTURED_POLICY_GAP_IN_FNT、RL_PROBLEM_ADMISSIBILITY_REVIEW。
正式完整性以artifacts/stage8c4j/review.json及evidence_manifest.json为准。
''')
    md('STAGE8C4J_EXECUTION_INDEX.md',top+'''
## 后继索引

承接STAGE8C4I_EXECUTION_INDEX，保留旧STAGE8C/DOCS/MIGRATION_PROGRESS/G凭证保护字节。

STAGE8C4J_PROTOCOL → entry → grid/grid_manifest → feasibility → rule_summary/rule_analysis →
simple_summary → paired_summary → freedom_summary → analysis → tests → 五份专报告与RESULTS → review/manifest。

运行入口research/stage8c4j：grid、capacity、run_rules、analyze_rules、
run_rules --simple、pairs、freedom、analyze、test_run、report、review。
grid/common.freeze一次性，不允许覆盖后重新挑场景；其余复核同一冻结数据。

结果：F12/B4/I35，终点分离6F+4B、严格SLA-FNT3F+4B，确认ALW2/131（不在严格FNT），
候选自由度的宽框未全部因果标注。
Stage8C-4J证据整理完成≠RL准入通过；不进8C-5、不建V3、不训练、不用held-out，G8=false。
''')
    print('Seven successor documents generated; no historical document changed',flush=True)

if __name__=='__main__':main()
