from fractions import Fraction as F
from .common import *
def pct(x):return 'N/A' if x is None else f'{float(F(x))*100:.5f}%'
def pp(x):return 'N/A' if x is None else f'{float(F(x))*100:+.5f}pp'
def doc(name,text):(ROOT/'docs'/name).write_text(text.rstrip()+'\n',encoding='utf-8')

def main():
    a=read(OUT/'analysis.json');tests=read(OUT/'tests.json');rs=read(OUT/'rule_summary.json')
    regs=a['regional'];nd=a['DAW_count'];nr=a['paired_roots'];regional=[]
    solved_margin=f"{a['margin_root_solves']}/{nd}" if nd else 'N/A（未确认DAW）'
    solved_sensitivity=f"{a['sensitivity_root_solves']}/{nd}" if nd else 'N/A（未确认DAW）'
    for k,v in regs.items():
        regional.append(f"| {k} | {v['decisions']} | {v['multi']} | {v['sample']} | {v['ALW']} | {v['DAW']} | {pct(v['DER_confirmed_lower'])} | {pct(v['DER_HT'])} | {pct(v['DER_multi_confirmed_lower'])} |")
    counts='\n'.join(f"| {s['id']} | {a['configs_with_DAW'].get(s['id'],0)} |" for s in strict_configs())
    probes=[]
    for scope,key in (('B4根','predictability'),('局部B6根选择','local_B6_residual_probe')):
        for metric,p in a[key].items():
            probes.append(f"| {scope} | {metric} | {p['labels']} | {p['configs']} | {pct(p['accuracy'])} | {pct(p['majority'])} | {pct(p['balanced_accuracy'])} | {p['pass_threshold']} |")
    scope_diagnostic=read(OUT/'counterfactual_scope_diagnostics.json')
    doc('FNT_DISTRIBUTIONAL_ACTIONABILITY.md',f'''# 严格SLA-FNT分布性因果调查

7点完整自然B4轨迹，17920个UL窗口、2808个多动作窗口；宽框抽样{nr}根、{a['suffix_runs']}个完整后缀。
每根全部合法动作、3条既有CRN、相同begun-attempt prefix、冻结B4续策略、完整FLUSH。原分支全部恢复旧业务终点。
不再要求scalar G tie；{a['strict_G_DAW']}个DAW具有严格G排序。

| 区域 | 全窗口 | 多动作 | 样本 | ALW | DAW | DER确认下界 | DER名义HT估计 | DER_multi确认下界 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(regional)}

整体ALW={a['ALW_count']}、DAW={nd}；三条磁带总按期包数完全不变的DAW={a['same_throughput_DAW']}。
唯一ALW在B区A1B1同相位：worst改善0.3125pp，按期包数[0,0,+2]，excess/satisfied/time均不变。
它因第三条+2包不满足预登记近等吞吐绝对差≤1包条件。若只要求吞吐不下降，它也构成一个分配改善候选；仍只有一个窗口、一个配置。
未为结果修改DAW门槛；零确认数不证明所有未调查窗口不存在DAW。
0.001的改善阈值沿用旧ALW，对time availability比率较保守，不能用零标签证明Y无可控性。
DER不是旧ELR，也不是总体精确普查值。HT仅对应预登记1/8 hash概率样本；不报告未经论证的总体CI。
未调查窗口必须保留上下界，见analysis.json regional；抽中比例不恰好1/8不触发补样。
总体DER的未标注极宽边界：F为[0,{pct(regs['F']['DER_unlabelled_upper'])}]，B为[0,{pct(regs['B']['DER_unlabelled_upper'])}]，不是置信区间。
435个替代动作对中，{scope_diagnostic['three_tape_vector_identical_pairs']}对的五项评价向量在三条续跑中完全不变；1305条配对比较中{scope_diagnostic['vector_identical_branches']}条不变。
这不证明每个flow的history/debt完全相同，也不证明其他续策略无效；只能说明当前目标/续策略下单根稳定标签稀疏。

| 严格SLA-FNT配置 | 确认DAW |
|---|---:|
{counts}

可解释类型计数（多标签、不可相加）：{a['taxonomy']}。
达到8窗口/2配置/包含F重复门槛的类型：{a['repeated_types']}。

## 规则后的剩余问题

margin选择原B4根DAW改善动作：{solved_margin}；B6选择：{solved_sensitivity}。
B6当作根动作再与其他合法动作比较：局部剩余DAW={a['local_B6_residual_count']}。
这仍是B4自然根+B4续策略中的局部比较，**不是B6完整轨迹/续策略的残差普查**。
剩余窗口标签可控不自动证明RL必要；模型输入只用合法public特征，LOconfiguration探针详见analysis.json。
| 探针范围 | 指标 | stable标签 | 配置 | LO配置accuracy | majority | balanced accuracy | 预登记门槛 |
|---|---|---:|---:|---:|---:|---:|---|
{chr(10).join(probes)}

缺失margin一律abstain，不伪造为0；各fold只用其他配置选固定比较器，不能用测试配置选模型。
同phase/会话长度变体不等于独立认证分布；低EV或低符号预测均不证明未来信息必然缺失。
未新增标签磁带、未读认证集、未改训练目标。
''')
    table=[]
    for r in a['rule_comparisons']['rows']:
        c=next(v for v in r['contrasts'] if v['old']=='B4');d=c['deltas']
        table.append(f"| {r['scenario']} | {' / '.join(pp(x) for x in d['worst_flow_miss'])} | {' / '.join(pp(x) for x in d['average_excess'])} | {' / '.join(pp(x) for x in d['on_time_ratio'])} | {' / '.join(pp(x) for x in d['satisfied_ratio'])} |")
    moves=a['rule_comparisons']['flow_moves'];short=[m for m in moves if m['short']]
    crosses=[m for m in moves if not m['short'] and m['satisfied_before'] and not m['satisfied_after']]
    doc('SENSITIVITY_GUIDANCE_DIAGNOSTIC.md',f'''# 曝光条件化VQ控制：唯一B6诊断规则

数学定义与限制见STAGE8C4K_SENSITIVITY_DERIVATION.md。H/observer/O/Z/Y不变；只更换债务到控制压力的映射。
原始债务没有归一化重定义。B6不是policy checkpoint，不是新VQ、RL或原创性认证。
没有使用最终session长度；q只由当前public packet与已释放watermark计算。

H(B1)、Z+H(B2)、Z/Y+H+O(B4)、margin+H(B5)原结果完全复用；新增B6同7点×3既有CRN。

| 配置 | worst改善（CRN0/1/2） | excess改善 | OT变化 | satisfied变化 |
|---|---|---|---|---|
{chr(10).join(table)}

稳定worst/excess改善配置：{a['stable_rule_improvement_configs']}。
短会话逐flow改善：{sum(F(m['delta_miss'])>0 for m in short)}/{len(short)}。
常开flow满足→违反：{len(crosses)}，明细：{crosses}。
不能写“改善短流而完全不损害长流”；F点常开B仍满足平均SLA，但miss通常增加，B点可能跨界。
Y/time终点、整体服务成本均独立列出，不能用均值掩盖反向结果。
本轮Y没有独立终点改善。Z的曝光调理会改变它相对Y的数值压力，当前FNT结果不能认证所有混合约束权衡都合理。

## margin+H为什么有效

在原B4自然状态中，margin动作变化归因计数：{a['full_window_attribution']}。
在抽样因果根中，margin选择已认证安全分布改善动作比例为{solved_margin}。
这些同状态动作标签才具有单根因果含义；完整B5规则的11.25～22.5pp改善是多动作闭环效果，不能把观察标签直接相加为最终增益。
真实原因包括曝光差异、near-boundary保护和共同H约束；margin不是正确长期最优动作的充分统计量。

## 未闭合部分

B6并未稳定提高满足流比例，红队精确反例仍可使其选择降低threshold满足数的动作。
相对B5不是普遍优势，全部对照向量见analysis.json rule_comparisons；不能隐藏不利比较。
推荐Route S进行控制目标与信息合同审查，**不允许立即把B6冻结成最终算法或启动RL**。
''')
    st=a['startup'];lag=st['lag_count'];total=st['session_tapes']
    doc('VQ_STARTUP_LAG_REVIEW.md',f'''# Virtual-Queue Startup Lag假设审查

预登记操作定义：首次多动作竞争后前8个已释放结果中均没有最大raw-Z优先，且首次最大Z晚于session中点。
符合次数：{lag}/{total}。早期缺少最大Z的窗口={sum(r['early_not_max'] for r in st['rows'])}/{sum(r['first_8_outcomes_windows'] for r in st['rows'])}。
首次严格最大Z：约4.25026～13.25026ms；首次实际服务约4.25026～5.67891ms，远早于160/320ms会话结束。
详细Z/N/M、初次优先/服务、剩余包数见analysis.json startup。剩余包数是private离线标签，不进入调度器。

**本轮不支持“Z尚未积累会话就结束”作为主要解释。** 小范围启动延迟存在，不等于主失败的长时间尺度迟滞。
E1证据弱；E2受到数学反例和唯一曝光控制律的跨配置改善支持；E3有合同语义问题但没有通过修改字段做实验。
当前总会话曝光actor未知，不能伪造有限session contract；无需新增Class C。
反射VQ丢弃负债务信用、packet计数与finite-ratio目标不同，见STAGE8C4K_EXPOSURE_BOUND.md。
''')
    doc('CONSTRAINT_GEOMETRY_GAP.md','''# Debt、margin与threshold的几何差异

原始递推与目标分别为：Z+= [Z+M−εN]+；J_Z=ΣZ²/2；J_M=mean positive miss-ratio excess；J_S=satisfied flow ratio。
geometry_counterexamples.json保存两个完整历史、原始Z递推和精确单机会两分支概率树。

第一例：A已释放N99/M21/Z1.2，B N9/M2/Z.2。原始债务偏好A，曝光条件化控制和SLA目标偏好B。
给同一个当前服务机会，在同样.9成功概率下，两动作期望总服务都.9；J_Z最优A，J_M/J_S最优B。
第二例：A N99/M25/Z5.2，B同上。margin与B6仍偏A，但threshold满足目标偏B，揭示B6的不充分性。
相同Z=0和相同miss ratio=.2，N5与N100的新增结果敏感度却分别1/6和1/101。

这些是数学/决策非冗余反例，不是新queue递推，不是VQ优于EWMA的性能认证，不是文献原创性证明。
raw-Z×服务忠于packet-equivalent漂移，但不等价于最小比率超额或最大SLA满足数；三种目标必须分别报告。
曝光条件化仅是控制层一个由明确势函数导出的诊断，不承诺threshold优化、全可行域最优或稳定性。
''')
    answers=[
    'Current exposure是已释放deadline结果N；known contract exposure是业务在启动时明示总量D；future真值不可用。',
    '当前所有A/B合同都没有总session曝光字段，在线S2全部N/A；40/80/320只在离线结果中使用。',
    '新增结果success/miss分支差1/(N+1)，各自相对当前比例变化为(e−p)/(N+1)；固定N替换才是1/N。S3以M≤ε(N+1)<M+1判断跨界。',
    'Z与敏感度非冗余：相同反射Z和比率可以具有不同N；完整精确历史反例已保存。',
    'Margin描述距边界的位置，敏感度描述单位结果变化；二者联合才能判断一次服务是否跨界。',
    f"margin+H保护短流/当前较高miss-ratio流，因果根DAW解决比例{solved_margin}；完整闭环改善不能逐根相加。",
    'Constraint Geometry Gap成立：packet漂移、连续超额、threshold满足数最优动作可相反。',
    f"有限会话配置存在曝光相关分配缺口，计数{a['raw_Z_exposure_association']}；不能提升为对所有高曝光flow的普遍偏置定理。",
    '短暂启动等待存在，但本轮没有支持会话尺度startup lag。',
    f'预登记lag={lag}/{total}；早期窗口未获最大Z是另一个统计，不与lag混同。',
    'E2最强；E1弱；E3值得合同审查，尚未更改业务信息或验证其额外增量。',
    f"宽框ALW={a['ALW_count']}，与4J较窄框2个ALW不能当作同抽样框的趋势比较。",
    f'DAW={nd}，均经过三条既有CRN和完整B4续跑。',
    f"DER确认下界F={pct(regs['F']['DER_confirmed_lower'])}、B={pct(regs['B']['DER_confirmed_lower'])}；名义HT估计见调查表，非总体精确值。",
    f"DAW配置数={len(a['configs_with_DAW'])}，重复类型={a['repeated_types']}；未标注窗口保留未知。",
    f"同吞吐三CRN全相同且改善分布DAW={a['same_throughput_DAW']}。",
    'DAW无类型可统计；唯一ALW是Class A/B重传、联合机会与曝光冲突，没有确认重复的短会话DAW。',
    f"B6解决原B4根DAW比例{solved_sensitivity}；局部B6选择后的残余DAW={a['local_B6_residual_count']}。",
    'B6在六个短会话点三CRN降低worst和excess；不稳定提高满足比例，不稳定优于margin+H。',
    f'短流18/18改善，F常开B仍满足平均SLA；B出现{len(crosses)}次常开满足→违反，不能宣称无代价。',
    '完整B6仍有SLA违约和红队gap，但没有确认重复的安全单动作剩余DAW；B6完整轨迹/续策略下的残差认证未做。',
    '原B4唯一ALW的worst变化可控；没有确认重复的SLA分布可控残差，不能反推全部债务不可控。',
    f"固定合法信息LOconfiguration probe结果见调查artifact；原B4与B6局部剩余分别评估，RL准入={a['RL_admissibility']}。",
    '尚未认证真正RL Learning Region，Scale及新规则闭环残差证据不完备。',
    '优先Route S：控制目标几何与曝光条件化引导审查；暂不走Route R，不继续搜索网络。',
    '不允许建立V3；本轮约束明确禁止，科学准入也未闭合。',
    '第二创新点可推进为曝光/SLA敏感度条件化的VQ/H/O结构引导研究；不是新VQ或已验证RL增量，原创性尚需近邻审查。',
    'G8=false，G1～G7独立凭证与全部历史保护复核。'
    ]
    doc('STAGE8C4K_RESULTS.md',f'''# Stage 8C-4K：曝光敏感度与FNT因果诊断结论

《面向6G-TSN混合流的虚拟队列引导强化学习调度研究》。G1～G7=true，G8=false。
本轮没有policy训练、V3、认证集读取。旧算法/合同/场景/checkpoint保持冻结。

## 28项正式回答

'''+ '\n\n'.join(f'{i}. {s}' for i,s in enumerate(answers,1))+f'''

## 证据与限制

17920完整结构窗口、2808多动作框、{nr}根、{a['suffix_runs']}后缀；28个完整规则诊断回放（7原规则复核+21唯一B6）。
新增{tests['new_tests']}项，本轮fresh {tests['tests']}全部通过，inventory {tests['total_inventory']}；没有运行含policy训练的全部inventory。
预登记协议/推导、全部旧文件保护、G1～G7正式核查及receipt见artifacts/stage8c4k/review.json。
第一次B4复核断言混用内存Fraction和JSON字符串已做序列化比较修正；未改变调度、抽样或验收门槛。
三CRN方向性结果不等于跨seed统计独立认证；B4自然根不等于B6轨迹；有限期可行见证不等于每个随机样本都保证SLA。

主要报告：FNT_DISTRIBUTIONAL_ACTIONABILITY.md、SENSITIVITY_GUIDANCE_DIAGNOSTIC.md、
VQ_STARTUP_LAG_REVIEW.md、CONSTRAINT_GEOMETRY_GAP.md、STAGE8C4K_EXPOSURE_BOUND.md。
''')
    doc('STAGE8C4K_EXECUTION_INDEX.md','''# Stage 8C当前执行索引（4K后继页）

历史执行索引保持byte不变。本页为4J之后的可追溯后继，不回溯改写历史结论。

1. STAGE8C4K_PROTOCOL.md：结果生成前登记的宽调查框、阈值、唯一B6、CRN和禁止事项。
2. STAGE8C4K_SENSITIVITY_DERIVATION.md：S1/S2/S3与控制势函数。
3. STAGE8C4K_EXPOSURE_BOUND.md：有限曝光与队列稳定保证的区别。
4. FNT_DISTRIBUTIONAL_ACTIONABILITY.md：7严格FNT自然轨迹、根反事实、ALW/DAW/DER及未知范围。
5. SENSITIVITY_GUIDANCE_DIAGNOSTIC.md：与H/Z/margin/旧O规则的同信息对照，代价与反例。
6. VQ_STARTUP_LAG_REVIEW.md、CONSTRAINT_GEOMETRY_GAP.md：假设检验与目标差异。
7. STAGE8C4K_RESULTS.md：28问题完整回答。
8. artifacts/stage8c4k/review.json、evidence_manifest.json：完整性及来源绑定。

当前下一路线：Route S目标/信息审查；不训练policy、不建V3、不进认证；G8=false。
本轮未升级正式创新或性能声明，不修改既定课题题目。
''')
    print('4K reports written',flush=True)
if __name__=='__main__':main()
