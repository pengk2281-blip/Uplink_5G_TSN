"""Evidence-derived conclusions. Reporting only; cannot update any policy."""
from collections import Counter
from fractions import Fraction as F
from .common import *

LABELS={'B1':'H','B4':'P0 raw VQ/H/O','B5':'margin+H','P1':'P1','P2':'P2 CC-VQ'}
METRICS=('on_time_ratio','worst_flow_miss','average_excess','satisfied_ratio','time_excess')

def percent(x):return 'N/A' if x is None else f'{100*float(F(x)):.6f}%'
def pp(x):return 'N/A' if x is None else f'{100*float(F(x)):+.6f} pp'
def mean(xs):
    xs=[F(x) for x in xs if x is not None]
    return sum(xs)/len(xs) if xs else None
def md(name,text):(ROOT/'docs'/name).write_text(text.rstrip()+'\n',encoding='utf-8')

def main():
    a=read(OUT/'analysis.json');ra=a['rule_analysis'];p=read(OUT/'predictability.json')
    census=read(OUT/'mechanism_audit.json');joint=read(OUT/'joint_recoverability.json');tests=read(OUT/'tests.json')
    alw=a['ALW'];daw=a['DAW'];margin_all=bool(daw) and all(v['margin_solves'] for v in daw)
    admission=dict(Need=bool(alw),Freedom=bool(a['alternative_pairs']),
        Controllability=bool(alw) and a['action_causality_verified'],Predictability=p['passed'],
        Repetition=bool(a['repeated_types']),Relevance=bool(daw),Scale=False)
    con=dict(Route_S='No-Go',Route_R='No-Go',Outcome='C',RL_target='RL-D: No admissible target',
        admission=admission,admission_scope='Need/Controllability/Relevance only local to the three observed Boundary roots; not a certified Learning Region',
        margin_solves_all_observed_DAW=margin_all,ALW_configs=len({r['scenario'] for r in alw}),
        DAW_configs=len({r['scenario'] for r in daw}),same_OT_DAW=sum(any(v['same_throughput'] for v in r['alternatives']) for r in daw),
        Route_S_numeric_checks=ra['Route_S_numeric_checks'],novelty_certified=False,
        policy_design_allowed=False,policy_training_allowed=False,V3_allowed=False,held_out_semantic_access=False,
        G8=False,no_universal_absence_of_residual_claim=True)
    assert not all(admission.values()) and not ra['numeric_Go']
    write('conclusions.json',con)
    a.update(RL_target=con['RL_target'],RL_admissibility=admission,
        scientific_conclusion='Outcome C: S-No-Go, R-No-Go',
        residual_controllability_scope=con['admission_scope'])
    write('analysis.json',a)
    aggregates=[];rule_table=[]
    for rule in ('B1','B5','B4','P1','P2'):
        rows=[read((J if rule.startswith('B') else OUT)/'rules'/f"{s['id']}_{rule}_r{t}.json") for s in strict_configs() for t in range(3)]
        agg={k:mean(r['metrics'][k] for r in rows) for k in METRICS}
        aggregates.append(dict(rule=rule,**agg))
        rule_table.append('| '+LABELS[rule]+' | '+' | '.join(percent(agg[k]) for k in METRICS)+' |')
    write('macro_summary.json',dict(rows=aggregates,scope='equal configuration/CRN weighting; not packet-pooled or population inference'))
    contrasts=[]
    for new in ('P1','P2'):
        for old in ('B1','B4','B5'):
            cc=[next(c for c in r['contrasts'] if c['old']==old) for r in ra['rows'] if r['new']==new]
            contrasts.append('| '+new+' − '+LABELS[old]+' | '+' | '.join(pp(mean(v for c in cc for v in c['deltas'][k])) for k in METRICS)+' |')
    # All signs in this table indicate *improvement*, regardless of metric direction.
    whole='''# Stage 8C-4L：完整规则诊断与Short/Long No-Harm

7个前序严格SLA-FNT配置，CRN0/1/2，1280ms+FLUSH。H、margin+H、P0复用冻结归档；P1/P2新增42次完整回放。逐次trace hash、TB outcome hash一致。本轮比较是有限确定磁带诊断，不是多seed显著性认证；没有训练、系数搜索、认证集使用或V3。

## 宏平均终点（每配置/CRN等权）

| 规则 | overall on-time | worst-flow miss | positive SLA excess | SLA-satisfied ratio | Class A time excess |
|---|---|---|---|---|---|
'''+ '\n'.join(rule_table)+'''

time列仅9个含Class A回放；无A的12个回放为N/A，不当真实0。SLA-satisfied ratio是当前联合约束口径，不只平均deadline。其余列21次等权，不能改称packet-pooled总体或置信区间。

## 平均差值（正号统一表示改善）

| 新规则 − 对照 | on-time | worst miss | positive excess | satisfaction | time excess |
|---|---|---|---|---|---|
'''+ '\n'.join(contrasts)+ '\n\n## P2逐配置/CRN相对P0与margin+H\n\n| 配置 | 对照 | OT改善0/1/2 | worst改善0/1/2 | excess改善0/1/2 | satisfied改善0/1/2 | 稳定新增SLA价值 |\n|---|---|---|---|---|---|---|\n'
    for r in ra['rows']:
        if r['new']!='P2':continue
        for c in r['contrasts']:
            if c['old']=='B1':continue
            vals=[' / '.join(pp(x) for x in c['deltas'][k]) for k in METRICS[:4]]
            whole+='| '+r['scenario']+' | '+LABELS[c['old']]+' | '+' | '.join(vals)+' | '+str(c['stable_SLA_gain'])+' |\n'
    whole+=f'''
## 短流与常开流

- 短会话B2：18/18较P0改善；miss平均下降{pp(ra['P2_short']['mean'])}，范围{pp(ra['P2_short']['minimum'])}至{pp(ra['P2_short']['maximum'])}。
- 常开：48个flow×配置×CRN观测，12改善、29恶化、7不变；满足→违反2，违反→满足0。前序4K已有2次跨界，本轮没有减半。
- 两次跨界均在`4j-A0B3-aligned0-640`的B1，CRN1/2：31/160=19.375%→13/64=20.3125%，超出ε=.2；3个额外miss/320包。当前报告历史并未公告最终曝光320，终点数仅用于离线审计。
- P2相对P0最大OT损失{percent(ra['max_OT_loss'])}（0.882353个百分点），未超预登记1pp；相对H在部分回放仍可超1pp，不能以相对P0安全替代全部对照安全。
- 相对P0，worst在18/21改善、3/21恶化；continuous excess在18/21改善、3不变；satisfaction在2/21下降、其余不变。
- 相对margin+H，worst在21/21更差；positive excess在18/21更差、3不变。尽管satisfaction宏均值较它略高，预登记新增价值仍为0/7配置，不能换终点让规则通过。

## Class/时长分层（按各回放内该组flow的miss率先等权，再等权汇总）

| 方法 | Class A平均miss | Class B平均miss | short B2 miss | always-on miss |
|---|---|---|---|---|
'''
    for rule in ('B1','B5','B4','P1','P2'):
        groups={k:[] for k in ('A','B','short','always')}
        for s in strict_configs():
            for t in range(3):
                m=read((J if rule.startswith('B') else OUT)/'rules'/f"{s['id']}_{rule}_r{t}.json")['metrics']
                for key in groups:
                    selected=[]
                    for f in m['flows']:
                        short=f['flow']=='B2' and s['activation']!='continuous'
                        include=(key=='A' and f['flow'].startswith('A')) or (key=='B' and f['flow'].startswith('B')) or (key=='short' and short) or (key=='always' and not short)
                        if include:selected.append(F(f['miss_rate']))
                    if selected:groups[key].append(mean(selected))
        whole+='| '+LABELS[rule]+' | '+' | '.join(percent(mean(groups[k])) for k in groups)+' |\n'
    whole+='''

availability真实时间比例/超额均未因本轮规则变化，不能解释为达到η=10^-4。P2全三CRN多动作窗口8378，其中Y非零320、Y-channel动作分数有差异0；此区域缺少Y新增控制证据。单元测试中的可控Y反例仍通过，不能把自然样本0差异泛化成Y永不重要。

## 不是机械短流优先

1579个自然短/长竞争窗口中，836次选短、743次选其他；其中144个有safe短流，803个含一结果边界敏感候选。这些是关联计数，不是完整规则增量的动作级因果归因。H最后机会依旧先于分数；高S/高Z但O没有可兑现差值不会自动加bonus。最终session recoverability未公开，不能保证消除prefix过保护。

## 决策

Route S = **No-Go**：虽然18/18短会话与6/7对P0连续SLA改善成立，常开伤害未减半，且相对margin+H没有达到新增价值门槛。保留数学候选及反例，不增加第四种权重。
'''
    md('STAGE8C4L_CC_RULE_DIAGNOSTIC.md',whole)
    regtable=[]
    for k,r in a['regional'].items():
        regtable.append(f"| {k} | {r['decisions']} | {r['multi']} | {r['sample']} | {r['ALW']} | {r['DAW']} | {percent(r['ELR_confirmed_lower'])} | {percent(r['ELR_HT'])} | {percent(r['ELR_unlabelled_upper'])} |")
    residual=f'''# Stage 8C-4L：新P2轨迹的因果残差、可预测性与RL准入

## 独立调查范围

π_CC=P2。7个CRN0自然轨迹共17920决策，2812个至少两H合法动作；先于结果登记的1/8概率SHA抽样364根，不依赖P2分差/near-tie/反事实结果。全部合法动作×三既有CRN，共2292次完整P2续策略FLUSH回放。保留根前所有已开始TB（包括pending解码）；原动作CRN0在364/364根恢复原始业务终点。CRN1/2也是同一自然根前缀，仅根后环境随机序列改变，不能误称三条独立自然策略轨迹。

ALW需同一替代动作在三CRN中至少一核心约束改善≥0.001，其余不恶化、OT损失≤1pp。DAW再要求每条磁带OT包数差绝对值≤1。规则和标签均非oracle在线控制。

## 密度及未标注边界

| 分区 | decisions | 多动作框 | 标注根 | ALW | DAW | 确认ELR下界 | 1/8抽样HT估计 | 未标注最宽上界 |
|---|---|---|---|---|---|---|---|---|
'''+ '\n'.join(regtable)+f'''

ALW=3，DAW=3；全样本3/364，全部决策确认下界3/17920。F标注根中未发现ALW，不把零样本标签等同总体零。HT仅设计估计，不是精确普查/显著性区间；未标注上界仍宽。不包含I区，不外推整个负载网格。

## 三个稳定局部残差

| 配置 | tick | 更优动作 | 三CRN worst改善 | OT包数变化 | margin+H已选中 | P1已选中 |
|---|---|---|---|---|---|---|
'''
    for r in daw:
        c=r['alternatives'][0]
        residual+=f"| {r['scenario']} | {r['tick']} | {c['action'].rsplit('/',2)[-2:]} | "+' / '.join(pp(d['worst_flow_miss']) for d in c['deltas'])+f" | {c['on_time_packets']} | {r['margin_solves']} | {r['P1_solves']} |\n"
    residual+=f'''

三根均在单一Boundary配置A1B1-aligned0-continuous；worst改善每次1/320=0.3125pp，不改变SLA满足数/excess/time；两个严格保持OT数，第三[+1,0,0]。已有margin+H选中3/3，P1选中0/3。本轮因此不能证明需要更复杂RL或state-dependent coefficient。

R4合同比例/跨flow权衡是已观测的局部差异；R3的“O窗口外”仅候选解释，未证明缺失feature/有限视野有害。未观察到这些ALW中的R1（Z/Y双约束动作冲突）或R2（短会话结束后恢复）；不得为所有非零残差强贴一个创新类别。跨配置重复门槛≥8根、≥2配置且含F未满足。

400个原动作-替代动作对中312个三磁带核心终点完全相同；只有4个对至少一指标有幅度≥0.001的稳定正/负方向，3个对有跨CRN方向翻转。其余可能有单磁带/小幅改变，不写成绝对没有效果。

## 离线probe

whole-configuration留一；同根全部动作/CRN同fold。raw仅public物理/债务/O动作摘要；CC额外合法margin、S、PCI和P2摘要，不加入ID、session终点或未来标签作为输入。线性、小树、小MLP、pairwise ridge四个固定probe，不控制G4、无policy checkpoint。

| 标签 | 稳定样本 | 配置 | 正/负 | raw/CC cross-config准确率 | 可认证 |
|---|---|---|---|---|---|
| worst-flow miss | 4 | 2 | 3/1 | 四模型均0/4；fold多数基线也是0/4 | 否，低于20样本/3配置/各类5 |
| average excess | 1 | 1 | 0/1 | N/A，无法跨配置 | 否 |
| satisfaction | 0 | 0 | 0/0 | N/A | 否 |
| time excess | 0 | 0 | 0/0 | N/A | 否 |

零准确率主要处于类别按配置分离的极小样本条件，不是“合法观测无法预测”的证明；CC没有获得可认证的predictability提升。本轮不从探索性accuracy更换网络/预算。

## 七项准入

| 项 | 本轮判定 | 依据 |
|---|---|---|
| Need | 局部成立，跨区域未认证 | 3个Boundary失误 |
| Freedom | 成立 | 同根至少两个H合法动作 |
| Controllability | 局部成立 | 唯一根动作干预+共同未来CRN+P2续策略 |
| Predictability | 未通过 | 标签数/配置/类平衡均不足 |
| Repetition | 未通过 | 只有一个配置，F样本零 |
| Relevance | 局部成立 | worst-flow改善；非SLA跨界/availability改善 |
| Scale | 未通过 | margin+H解释已发现3/3；没有规则难以处理的重复问题 |

RL-A/B/C均不准入，选择**RL-D：No admissible target**。Gated RL仍须基于当前合法状态构造并验证gate；离线识别根不能直接成为oracle在线gate。本轮不存在合格gated策略训练依据。Route R=No-Go，不建立V3，不进入8C-5设计或训练。
'''
    md('STAGE8C4L_CC_RESIDUAL_REVIEW.md',residual)
    # Every requested final question is answered in the deliverable below.
    answers=[
      ('finite-session与long-run关系','固定终点正分母下M_end/N_end≤ε等价于M_end−εN_end≤0。长期递推只有在N→∞且Z/N→0等充分条件下才能推出长期比例约束；有限1280ms终点不能替代稳定性证明。Class A/B的ε、η均是研究目标，标准业务值与研究时序假设分开登记。'),
      ('原Z单flow语义','正确。Z递推保留平均失期超额债务，不能说packet debt无法表达比例SLA；反射Z不等于每时刻累计净超额，最终比例满足也不要求终点Z必为0。'),
      ('真正错配','跨流raw packet债务的drift、按曝光归一化continuous ratio excess、非平滑threshold satisfaction是不同控制目标；还包括未知最终session exposure与仅四机会均值投影的边界。'),
      ('Z/margin/S定义','Z为packet-equivalent反射历史债务；m=ε−M/N仅用释放报告，N=0未知；outcome S=1/(N+1)，cohort控制敏感度1/(N+q)，固定历史替换敏感度1/N，不混用。'),
      ('是否非冗余','相对单一Z确实存在非冗余摘要，A–E反例成立；但S由N确定、margin由N/M确定，不是对完整合法历史增加独立随机信息，也不互相统计独立。'),
      ('deadline敏感度','success分支M/(N+1)，miss分支(M+1)/(N+1)，两者差1/(N+1)。边界指示为1{M/(N+1)≤ε<(M+1)/(N+1)}；positive-excess边际位于[0,1/(N+1)]。'),
      ('availability敏感度','固定共同观测总长T*时每tick比例敏感度1/T*，time margin=η−U/Tobs。Y的单位是ticks，进入合并压力前以period归一化；未报告gap不猜真值，采用共同未知区间最不利改善。'),
      ('raw guidance目标','P0更接近二次Z/Y势能的一阶债务漂移；不是直接优化worst ratio或满足流数。丢掉二阶漂移项/变动压力后的近似不等同精确全时域Lyapunov最优控制。'),
      ('Geometry Gap','仍成立。精确小树存在债务势能、连续超额和threshold满足数最优动作不同；P2有统一来源也不保证与无权JE一致，红队Case B已证明。'),
      ('P0/P1/P2','P0原raw VQ/H/O；P1用VQ加权自然单位positive deficit改善；P2对同一projected deficit按曝光转换为比例改善。H最高优先；P1/P2不是新VQ或RL，公式见推导文件。'),
      ('P2统一来源','来自冻结VQ压力加权的projected positive ratio-excess目标族；数学来源可审计，但权重族是待验证选择，不由合同唯一确定。positive part of mean只是Jensen surrogate，不能宣称期望JE/threshold概率已精确求出。'),
      ('未来信息','在线P2仅immutable released Observation、公开合同/calendar和冻结exact O。没有最终40/80包数、真实未来TB/arrival、未释放报告或DP Q。离线反事实可以使用CRN真值生成标签，不能将其给调度器。'),
      ('prefix过保护','存在结构风险，不能宣称已经消除：同一当前1miss历史在随后1或99成功后停止，终点分别50%/1%。当前FlowContract未公告最终曝光，prefix不是合同硬门槛。本轮无新增prefix mask/短流bonus，但两次常开跨界仍在。'),
      ('recoverability必要性','需要用于解释高敏感度是否有后续偿债机会；当前只闭合当前已知cohort的共同均值可恢复性，最终session可恢复性未知，不把这个未知量拍成控制权重。'),
      ('联合recoverability','C_O=conv{完整H合法动作的联合(X,U)行}，所有flow共享同一行/同一混合权重。364根中41有纯行可恢复，凸混合仍41；是局部mean/fixed-H-EDF结论，非完整控制容量或最终业务保证。独立maxima(.8,.8)反例被共同资源区域排除。'),
      ('short表现',f"18/18改善，平均失期下降{pp(ra['P2_short']['mean'])}，不是短流固定优先；自然竞争1579次有743次选择其他flow。"),
      ('always-on表现','48个观测12改善、29恶化、7不变；2次满足→违反，0次违反→满足；未达到由2减至≤1的预登记no-harm要求。'),
      ('worst表现','21宏均值P0 36.622024%→P2 28.244048%，18改善/3恶化；相对margin+H 23.913690%则21/21更差。局部正结果不能称全面优越。'),
      ('positive excess','宏均值P0 5.451389%→P2 2.743056%，18改善/3不变；margin+H为1.597222%，P2仍18/21更差。'),
      ('satisfied ratio','P0 69.444444%→P2 66.269841%，两磁带下降1/3流比例、其余不变；margin+H 64.682540%仅宏均值略低，不能据此忽略worst/excess全面劣势。'),
      ('availability','含A的9回放time excess不变，且非普遍满足η。8378自然多动作窗口Y非零320、Y动作差异0；本轮未取得Y独立增量/交互证据，不宣称Y永远不可控。'),
      ('相对margin+H新增价值','预登记稳定新增配置0/7，No-Go；P2提供可审计合同几何映射，但没有认证性能新增价值。'),
      ('Route S','No-Go。常开跨界未减半、相对margin+H未获稳定新增价值；最近邻基础高度已知，组合原创性也未认证。对应Outcome C，不继续第四规则。'),
      ('最合理CC数学形式','保留经典Z/Y，单独记录PCI_avg与PCI_time，用dimensionless VQ压力加权共同O行的projected ratio-excess改善，是本轮最清晰的候选。它不是已验收最终方法；Weighted/Jensen/未知曝光反例限制仍在。'),
      ('ALW-CC数量','新P2自然根调查为3（364概率样本、2292完整续回放），不是引用4K旧B4根。'),
      ('DAW-CC数量','3；两个三CRN总OT完全不变，第三为[+1,0,0]包；均worst改善1/320且其他核心约束不恶化。'),
      ('跨配置重复','没有。三根仅一个A1B1-aligned0-continuous Boundary配置；F的155标注根未发现ALW。不把抽样零当未标注总体零。'),
      ('R1/R2/R3/R4','R4当前局部contract/exposure/tradeoff差异有证据；R3 O窗口外仅待验证解释，不是新缺失状态认证。三ALW无R1双约束或R2恢复模式，也不满足跨配置重复。'),
      ('action controllable','3个局部差异成立：唯一根动作干预、固定已开始TB、共同未来CRN、统一P2续策略至FLUSH。只对这个条件化后续控制成立，不证明任意策略或所有未来随机过程。'),
      ('predictable','未认证。worst仅4稳定正/负标签、2配置、3/1类；其余1/0/0。未满足20/3/各类5要求，不能由低CV准确率推导观测本身无预测信息。'),
      ('CC conditioning提升','未出现可认证提升；raw与CC四模型的worst探索性CV均0/4，跨fold类别分离，多数基线也是0/4。证据不足，不能使用这个结果选新网络。'),
      ('RL-A/B/C/D','选择RL-D：No admissible target。残差action-value/ranking/coefficient都没有跨配置、可预测、规则未解决的证据链。'),
      ('Gated RL依据','目前没有已认证依据；3局部失误均margin+H可解释，oracle根标签不能用作在线gate。将来仍须在合法constraint/gap/H/O/un确定度上先验证gate。'),
      ('七项准入','Need/Freedom/Controllability/Relevance局部成立；Predictability、Repetition、Scale未通过。Scale未通过的直接证据是margin+H选中现有3/3更优动作；不等于证明它解决全部未标注问题。'),
      ('允许RL设计','不允许进入8C-5实质RL设计或训练。Route S的No-Go与Route R证据不足独立记录，不把二者混成VQ定义错误。'),
      ('V3','不允许；本轮没有创建、重生成或接触任何认证场景，也未修改前序开发合同。'),
      ('第二创新点强度','可表述为：面向混合流异构SLA，利用经典VQ记录长期债务，研究合同敏感度与deadline/HARQ/CQF联合机会条件化的结构控制，并审查其长期RL增量准入。目前是机制研究与条件性规则证据，不能写已提出稳定更优CC-VQ-guided RL。'),
      ('第三创新点','可以开始形成约束几何与适用边界分析：平均/有限语义、反射/净债务、均值/非线性目标、未知曝光、联合恢复与稀疏残差。RL剩余动态协调仅候选/负准入结论，不是已证明存在的学习区域或理论稳定性。'),
      ('G8','继续false。G1～G7历史哈希和正式gate复核有效；本轮证据闭合不等于方法创新/独立RL性能验收通过。')]
    assert len(answers)==39
    result=f'''# Stage 8C-4L：有限会话SLA、合同感知VQ与RL剩余学习空间联合审查

课题：《面向6G-TSN混合流的虚拟队列引导强化学习调度研究》

## 正式结论

**Route S = No-Go；Route R = No-Go；Outcome C；RL-D；G8=false。**

本轮完成数学语义、P1/P2规则及新P2轨迹因果审查，没有policy/actor/critic更新，没有V3，没有held-out语义访问。题目保留，尚不能由本轮结果认证题目中的RL独立增量。不能把No-Go解释为Z单flow定义错误，也不能把少量标签解释为整个R20模型无RL空间。

### 关键数字

- 7严格SLA-FNT配置，P1/P2共42完整回放，既有CRN0/1/2。
- 短会话18/18改善、平均miss下降10.486111pp；常开48观测29恶化，2次满足→违反仍在。
- 相对P0连续SLA稳定改善6/7配置；相对margin+H新增配置0/7。
- P2自然轨迹17920决策、2812多动作窗口；概率抽样364根、2292次完整P2续回放。
- ALW-CC=3、DAW-CC=3，全部同一Boundary配置，已有margin+H选中3/3；没有跨FNT重复模式。
- 新增41测试；本轮416项无训练测试全部通过。总登记975项，**没有宣称975项全部本轮重跑**：会触发policy训练的历史smoke不运行，历史产物仍受hash保护。

## 完整39项回答

'''
    for i,(title,body) in enumerate(answers,1):result+=f'### {i}. {title}\n\n{body}\n\n'
    result+='''## 证据入口

- [预登记](STAGE8C4L_PROTOCOL.md)：门槛先于新结果登记，hash复核。
- [唯一P1/P2推导](STAGE8C4L_CC_DERIVATION.md)、[语义合同](STAGE8C4L_CONTRACT_SEMANTICS.md)、[单位矩阵](STAGE8C4L_CONSTRAINT_GEOMETRY_MATRIX.md)。
- [完整规则与负结果](STAGE8C4L_CC_RULE_DIAGNOSTIC.md)。
- [新P2因果残差与七项准入](STAGE8C4L_CC_RESIDUAL_REVIEW.md)。
- [最近邻全文/控制语义比较](STAGE8C4L_NEAREST_WORK_REVIEW.md)。
- artifacts/stage8c4l：42rules、42audits、364private roots、364paired branches、analysis、predictability、joint recoverability、mechanism audit、tests、review及evidence manifest。

## 强反例与证据限制

1. Weighted P2可能与unweighted JE的精确最优选择相反；正部均值不等于期望正部。公式合法不推出方法性能成功。
2. 当前margin来自已释放prefix，不是公告最终session量。一个已发生miss在将来1或99成功后停止，对终点意义不同；最终recoverability仍unknown。
3. 原等历史三包反例的动作改变含EDF tie-break因素；本轮补充固定**有效历史向量**、相同H/mask、严格非零top gap的对照，才把O改变压力/偏好从tie-break区分出来。这个证据修订没有改变P1/P2或全轨迹结果，也未新增正式业务场景。
4. 对某个固定P2续策略的CRN根干预，不等于全局长期最优策略价值，也不等于续策略不变性已证明。3条旧随机磁带不是新seed性能认证。
5. 概率样本不给精确总体ELR/DER；F样本零ALW、Y动作差异0均不可外推全模型无价值。availability的0.001标签门槛本身较η=10^-4粗，低于它的作用没有被本轮稳定标签认证。
6. 文献基础已涵盖debt、normalized/cost-gradient scheduling、跨帧SLA+帧内MDP、VQ+DRL及residual RL；不能以未找到同名/同式宣称首次。完整组合新颖性尚未认证。
7. 单合法动作时跳过重复CC几何计算是本轮诊断wrapper的无决策影响开销优化；364原动作业务终点逐项恢复。没有改冻结H/O/G4。原始source/protocol与前序结果全部保留。

## 下一步边界

本轮停在证据整理与问题准入：不新增规则权重，不以3孤立根启动gated/residual RL，不建立V3，不启动8C-5或held-out。若继续研究，必须先有新的、可独立验证的跨配置重复与可预测性证据，再正式审查准入；本报告没有授权下一次训练。
'''
    md('STAGE8C4L_RESULTS.md',result)
    md('STAGE8C4L_EXECUTION_INDEX.md','''# Stage 8C-4L 执行索引（后继，不回写历史保护文件）

G1～G7=true；G8=false。4L evidence_complete与科学Route S/R Go分开。Route S/R均No-Go，Outcome C，RL-D，不创建V3，不进入8C-5，不训练，不访问held-out。

执行链：common.freeze（预登记/历史hash）→ run_rules（42）→ counterexamples/joint_counterexample（精确红队）→ pairs（P2自然根364/完整续回放2292）→ analyze → external rl_training.stage8c4l_probe（仅离线probe/共同混合LP）→ mechanism_audit → test_run（隔离416非训练测试）→ report → review（正式证据封存）。依赖报告绑定的历史根与磁带，不能改变冻结实验。

| 入口 | 职责 |
|---|---|
| STAGE8C4L_RESULTS.md | 39问、正式判断与局限 |
| STAGE8C4L_CC_DERIVATION.md | 预登记数学候选，hash冻结 |
| STAGE8C4L_PROTOCOL.md | 预登记Go/No-Go、抽样与probe |
| STAGE8C4L_CONTRACT_SEMANTICS.md | 长期/有限合同与公开exposure |
| STAGE8C4L_CONSTRAINT_GEOMETRY_MATRIX.md | 异构单位/敏感度 |
| STAGE8C4L_CC_RULE_DIAGNOSTIC.md | 全规则与Short/Long harm |
| STAGE8C4L_CC_RESIDUAL_REVIEW.md | 新P2 ALW/DAW、probe、七项准入 |
| STAGE8C4L_NEAREST_WORK_REVIEW.md | 最近邻覆盖与新颖性风险 |
| artifacts/stage8c4l/review.json | 独立证据完整性复核 |
| artifacts/stage8c4l/evidence_manifest.json | 新证据/源代码/文档hash |

DOCS_EXECUTION_INDEX.md、MIGRATION_PROGRESS.md与历史receipt受保护，不回写；本索引是明确后继，不改变八阶段编号。
''')
    print('4L reports generated; S/R No-Go, ALW/DAW',a['ALW_count'],a['DAW_count'],'tests',tests['tests'],flush=True)

if __name__=='__main__':main()
