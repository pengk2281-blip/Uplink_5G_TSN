from statistics import mean
from .common import *
from .analyze import numbers,aggregate,KEYS

def pct(x): return 'N/A' if x is None else f'{100*float(x):.4f}%'
def doc(name,text): (ROOT/'docs'/name).write_text(text.strip()+'\n',encoding='utf-8')
def main():
    a=numbers(read(OUT/'analysis.json'));ss=read(OUT/'grid.json')
    z=read(OUT/'structure_audit.json')['totals'];probe=read(OUT/'history_probe.json')
    tests=read(OUT/'tests.json')
    get=lambda k:[r for r in a['matrix'] if r['controller']==k]
    av={k:{m:aggregate(r['metrics'][m] for r in get(k))['mean'] for m in KEYS} for k in ('C0','C1','C2W','C2E','H')}
    table='|控制器|OT|SLA excess|SLA满足比例|worst-flow miss|availability excess|\n|---|---:|---:|---:|---:|---:|\n'
    for k,r in av.items(): table+=f'|{k}|'+ '|'.join(pct(r[m]) for m in KEYS)+'|\n'
    detail='|配置（三CRN均值）|OT|SLA excess|SLA满足比例|worst-flow miss|availability excess|\n|---|---:|---:|---:|---:|---:|\n'
    for s in ss:
        rr=[r['metrics'] for r in get('C0') if r['scenario']==s['id']]
        detail+=f"|{s['id'].removeprefix('4m-')}|"+'|'.join(pct(aggregate(r[m] for r in rr)['mean']) for m in KEYS)+'|\n'
    hh=[r for r in a['history'] if r['controller']=='C0' and 'nominal' not in r['scenario'] and 'traffic' not in r['scenario']]
    h={k:mean(r[k]['mean'] if isinstance(r[k],dict) else r[k] for r in hh)
       for k in ('nominal_MAE','window_MAE','EWMA_MAE','nominal_class_accuracy','window_class_accuracy','EWMA_class_accuracy')}
    recovery={k:[x for r in a['recovery'] if r['controller']==k and r['factor'] in ('low-high-low','high-low-high') for x in r['rows']]
              for k in ('C0','C2W','C2E')}
    er={k:aggregate(x['estimation_recovery_ms'] for x in rr) for k,rr in recovery.items()}
    lag={q:aggregate(x['lag_ms'][q]['mean'] for x in recovery['C0']) for q in ('Z','Y')}
    overs={q:aggregate(x['overshoot'][q]['maximum'] for x in recovery['C0']) for q in ('Z','Y')}
    vq={m:aggregate(v['deltas'][m] for v in a['VQ_vs_H']) for m in KEYS}
    answers=[
    ('哪些非平稳因素有合法依据？',
     '无线运行条件变化、任务进入退出、业务生成相位重对齐有物理/业务解释。标准移动性/传播变化与在线调度论文只支持背景，不为本轮概率和切换时间背书。详见信息与来源审查。'),
    ('纳入哪些变化？',
     'U1共同标量TB概率；U2混合流活跃集；U3有限会话；U4生成相位。U5报告抖动不纳入，125μs不改。未新增逐流未知信道、相关失败、动态CQF或随机资源协议。'),
    ('regime如何定义？',
     '四个既有业务父配置各三模式：0.1稳定、0.05→0.20→0.05、0.20→0.05→0.20。1280ms，在H/3和2H/3切换。另有三个traffic-only控制。15配置×3CRN×5控制器=225完整FLUSH；清单先于主回放冻结。控制器不知未来切换。'),
    ('Fixed structured性能如何？',
     f"C0五指标均值依次为：{', '.join(pct(av['C0'][m]) for m in KEYS)}。C0为冻结B4 Z/Y+H+O，不声称在所有指标上是最佳静态控制；4L margin+H证据保留。各配置/各tape结果见下表和原始runs。"),
    ('Oracle regime-aware性能如何？',
     'C1在45/45配对终点上五指标均等于C0。C1只知道当前p，是同结构参考，不是全局最优DP oracle；不知未来p/TB/业务。'),
    ('Simple causal adaptive性能如何？',
     'C2W（64 released反馈、Beta(1,9)先验）和C2E（1/16 EWMA）均逐配对等于C0。不搜索窗口/alpha，不按真实切换reset。统计估计不是VQ。'),
    ('AG是多少？',
     f"五终点AG全部精确0；C0/C1的{z['decisions']:,}个对齐UL动作差异为0。这里0是已回放样本结果，不是无限时域鲁棒性定理或所有分布统计认证。"),
    ('RAG是多少？',
     'C1相对C2W、C2E五终点均精确0。不是估计器额外改善了性能，而是模型知识在已观察控制中没有边际动作价值。'),
    ('哪些场景是ALR？',
     '0/15。没有配置达到stable AG，更没有相对两个简单adaptive都有剩余gap。'),
    ('ALR是否跨regime重复？',
     '没有ALR，不能把多个No-Go当成跨regime正证据。'),
    ('history有额外信息吗？',
     f"24个非静态channel回放：constant0.1的p MAE={h['nominal_MAE']:.6f}，window={h['window_MAE']:.6f}，EWMA={h['EWMA_MAE']:.6f}；nearest-regime分类为{pct(h['nominal_class_accuracy'])}/{pct(h['window_class_accuracy'])}/{pct(h['EWMA_class_accuracy'])}。反馈历史包含统计信息，但没有调度增量。constant不是完整instant state。另做整trace/父配置/模式留出的固定ridge解释性probe，未改变准入。"),
    ('VQ自身是否提供隐式适应？',
     f"Z/Y随released违约变化并影响flow排序。相对无VQ H对照，等权worst-flow改善{100*vq['worst_flow_miss']['mean']:.4f}pp、average excess改善{100*vq['average_excess']['mean']:.4f}pp、SLA满足改善{100*vq['satisfied_ratio']['mean']:.4f}pp；OT效应{100*vq['on_time_ratio']['mean']:+.4f}pp、availability excess效应{100*vq['time_excess']['mean']:+.4f}pp（负号为变差）。该对照去除整套债务条件化O引导，测得的是联合引导作用，不能把差异独立归于Z或Y。它支持本轮约束再分配，不证明全面优越或新RL贡献。"),
    ('VQ adaptation lag是多少？',
     f"定义为切换后first released正债务增量。48窗口中，窗口内flow平均Z lag的mean/median={lag['Z']['mean']:.3f}/{lag['Z']['median']:.3f}ms；Y只有7窗口发生增长，mean/median={lag['Y']['mean']:.3f}/{lag['Y']['median']:.3f}ms。不是首次发现regime所需时间，不把无增长/N/A当0。记录债务在切换前已存在。"),
    ('debt overshoot是多少？',
     f"到下一切换前，相对last-known debt的最大新增量：每窗口最大flow Z均值{overs['Z']['mean']:.4f}、最大{overs['Z']['maximum']:.4f} packet-debt；含A的24窗口Y均值{overs['Y']['mean']:.4f}、最大{overs['Y']['maximum']:.4f} ticks。单位不同不相加。四种结构控制轨迹一致，没有估计器/RL缓解贡献。"),
    ('recovery time是多少？',
     f"p估计恢复（误差≤0.03连续8决策且有新released反馈）：window mean/median/P90={er['C2W']['mean']:.3f}/{er['C2W']['median']:.3f}/{er['C2W']['P90']:.3f}ms；EWMA={er['C2E']['mean']:.3f}/{er['C2E']['median']:.3f}/{er['C2E']['P90']:.3f}ms。C0固定0.1不满足该估计条件，全部右删失。相对C1的SLA gap从未出现，不能说C0要224ms才适应；协议3个64ms bin确认均值224ms只是检测/对齐等待。该相对恢复不证明新稳态SLA可行。"),
    ('不同regime需要不同tradeoff吗？',
     f"没有此证据。{z['multi']:,}个多动作窗口中，{z['p_diff']:,}个p不同、{z['g_values_changed']:,}个G数值变化，pairwise排序符号变化0。全部多动作窗口中{z['positive_scaling']:,}个可由正比例（含恒等比例1）对应，其余有保序但非比例/全0；这个计数不等于发生数值变化的子集。不能把这观察写成所有state的共同缩放定理。"),
    ('fixed coefficient无法覆盖全部regime吗？',
     '未发现无法覆盖的证据，也未证明一个固定系数对全部潜在环境全局最优。固定guidance已达到current-regime-aware的45个终点，不具备系数搜索准入。'),
    ('是否存在Regime Tradeoff Conflict？',
     '未识别。AG/AH门槛未通过，未事后扫描alpha制造冲突。alpha*最优性为未测/N/A，不写成已证明不可能。'),
    ('simple contextual rule解决多少？',
     '两种只调belief p的简单因果结构控制均达到C1，注册RAG=0。因为原始AG=0，不计算关闭gap百分比这种0/0指标，不另造contextual priority。'),
    ('Adaptive Headroom是多少？',
     '相对已登记C2W/C2E的C1参考AH=0。它不是全策略oracle-adaptive上界，不证明任何潜在learner的数学收益上限为0。'),
    ('adaptive目标是否可预测？',
     '没有合格action/coordination差异标签，因此未启动最优系数/动作目标模型。已做probe只预测当前p，不能把p预测当成action value可学习证据。'),
    ('cross-regime generalization如何？',
     '简单估计器不训练，直接用于全网格。解释性ridge按整父配置与整变化模式留出，所有split trace-disjoint；无时钟或regime ID特征。history降低p MAE，但留出变化模式分类约31.4%/32.1%，不能认证复杂belief learner。结果是事后诊断。'),
    ('E1/E2/E3还是E4？',
     'E4：No admissible adaptive role。E1无动态协调系数收益证据；E2无历史带来的可控价值差异；E3无偏离结构策略的重复收益窗口。'),
    ('是否仍VQ-guided而非end-to-end？',
     '本轮没有新RL。如果未来独立研究，仍需H硬安全边界、Z/Y业务债务、O结构输入，learner只调已证明有价值的自由度；目前不能包装成已经成立的新算法。'),
    ('是否允许V3？',
     '否。本轮15配置是bounded4M诊断网格，不是V3，没有改V2或认证集。'),
    ('是否进入8C-5？',
     '否。停止当前模型范围内继续寻找RL核心性能增量，不接着换E1/E2/E3、新actor/critic或新随机环境续试。其他物理不确定模型只能列独立future work。'),
    ('第二创新点最终怎样表述？',
     '“面向6G-TSN混合流异构SLA，以虚拟队列表征平均deadline与time-availability长期债务，结合重传余量感知可达性和联合服务机会构建可审计结构化调度引导，并系统研究其强化学习接入与增量价值边界。”不写RL显著提升、VQ稳定击败所有统计或成功自适应RL。既定题目保持，摘要结论必须公开RL开发No-Go；题目描述研究方向不替代性能证据。'),
    ('第三创新点能写自适应RL＋适用边界吗？',
     '可写“时序、联合机会、异构约束及学习适用边界分析”，含非平稳适应价值的负结果检验；不能写已经提出成功自适应RL。关键边界是：历史可估计统计，而注册结构决策排序不受其变化影响。不是所有无线非平稳模型的定理。'),
    ('G8为何状态？',
     f"继续false。负结果闭合与停止决策不等于创新性能验收通过。G1～G7由review独立复核。{tests['new_tests']}新增测试，{tests['tests']}项非训练回归新鲜运行通过；库存{tests['total_inventory']}未全部新鲜执行，避免禁止的policy更新测试。")
    ]
    body='''# Stage 8C-4M结果：模型不确定性与非平稳适应审查

课题：《面向6G-TSN混合流的虚拟队列引导强化学习调度研究》

**Adaptive RL admission = No-Go；RL-E4；AG/RAG/注册结构参考AH=0；ALR=0。**
225次预登记完整FLUSH后，C0/C1/C2W/C2E逐配对动作与终点完全一致。
停止当前模型范围内继续寻找RL核心性能增量；不建V3、不进8C-5、不训练policy；G8=false。
这不是所有非平稳调度或所有RL的普遍不可能性证明。

## 数据解释

主协议/grid/CRN/简单估计器先于主回放冻结。名义p=0.1等价性sanity是实现检查，不用于选择regime。
原G4协议、H/O源码、Z/Y、业务合同、历史结果及checkpoint不改；本轮另设条件独立分段p诊断wrapper。
C1只有当前p，不知道未来切换，是同结构参考，不是全局最优oracle。
AH只表示此结构参考相对登记简单方法的剩余空间。
下表等权平均45个配置/CRN；availability仅平均21个含A回放，无A的24个不填0。
不能凭混合均值宣称全SLA保证。

'''
    body+=table+'\n各配置三CRN均值如下；同一行适用于C0/C1/C2W/C2E，逐CRN也相同。\n\n'+detail+'\n## 29项回答\n\n'
    body+='\n\n'.join(f'### {i}. {title}\n\n{text}' for i,(title,text) in enumerate(answers,1))
    body+='''

## 复现和边界

freeze→run→analyze→structure_audit→history_probe→test_run→report→review。
uniform按配置/CRN/packet/attempt固定，在TX_START锁定，在DECODE一次消费；
不在生成/解码时重新取regime。C0/C2无未来trace/regime能力，125μs报告与FLUSH沿用。
如果动作改变TX所属regime，同uniform可产生不同结果，这是合法物理交互。
JSON Fraction反序列化、测试event字段错误在报告前修正，执行器/主协议/配置/门槛未变。
History ridge为事后诊断，未改准入，不控制G4、不保存policy checkpoint。
限定共同标量p分段条件iid和可见业务切换；未覆盖逐流异构信道、相关失败、动态资源、随机报告协议。
原G1～G7有效不自动认证新增非iid随机分布；只审计旧凭证与协议保护。
'''
    doc('STAGE8C4M_RESULTS.md',body)
    doc('STAGE8C4M_ADAPTATION_GAP_REVIEW.md','# Adaptation gap审查\n\n'+table+'''

主结果：AG/RAG/注册参考AH全部0，ALR0。保留signed方向，不把负效应裁掉。
五终点：OT/SLA满足增加，excess/worst/time-excess减少为好。
H对照保留VQ约束分配收益与availability代价，不能宣称全面优越。
同结构current-p参考不是全局最优上界。alpha*和adaptive action target未准入。
逐CRN向量效应见analysis.json comparisons；完整记录见runs与run_summary。
''')
    pt='|Split|Instant p MAE|History p MAE|Instant class accuracy|History class accuracy|\n|---|---:|---:|---:|---:|\n'
    for r in probe['rows']:
        pt+=f"|{r['split']}/{r['group']}|{r['instantaneous']['MAE']:.5f}|{r['history']['MAE']:.5f}|{pct(r['instantaneous']['classification_accuracy'])}|{pct(r['history']['classification_accuracy'])}|\n"
    doc('STAGE8C4M_HISTORY_RECOVERY_REVIEW.md','# History与恢复审查\n\n'+pt+'''

该probe为事后解释性固定ridge，无policy更新，无时钟/regime ID特征，所有split trace-disjoint。
Instant state含债务和已释放M/N，不能叫“无历史”；history再加ACK window/EWMA。
raw ridge未clip预测美化结果，泛化不够强，不是RL准入证据。
概率估计恢复与SLA恢复不同。相对C1性能gap从未出现；
3×64ms条件的224ms是确认/对齐等待，不是实际损失恢复耗时。
债务first-increment不是隐藏regime detection；raw Z(packet-debt)/Y(ticks)分别解释。
所有分窗与flow统计在analysis.json recovery字段及raw audits；四种结构控制债务轨迹相同。
''')
    doc('STAGE8C4M_RL_ADMISSIBILITY_REVIEW.md',f'''# 最后一次适应RL准入决策

**No-Go / E4**。stable AG配置0，ALR0，注册reference AH0。
{z['p_diff']}个多动作窗口p不同，{z['g_values_changed']}个G数值变化，rank sign changes=0。
历史有统计信息，不等于有可修复的动作/性能缺口。本轮不支持E1/E2/E3。

停止当前模型范围内寻找RL核心性能增量。不继续新actor/critic/Residual PPO、系数搜索或新环境续试。
V3不建，8C-5不进入，policy updates=0，held-out不使用，G8=false。
保留VQ约束建模/策略引导、reachability正证据、O外部性、条件性结果和负结果。
论文RL部分定位系统性探索与适用边界，不宣称已认证性能增强。
题目保持，三层贡献表述按证据收紧。

范围限制：共同标量p分段条件iid、同结构current-p参考；不是全策略/全不确定环境不可能性证明。
其他物理模型只能列独立future work，不作为当前No-Go后的自动续试。
''')
    doc('STAGE8C4M_EXECUTION_INDEX.md','''# Stage 8C-4M执行索引（独立后继）

历史索引与报告不改。

- STAGE8C4M_PROTOCOL.md：先于主回放的协议。
- STAGE8C4M_INFORMATION_AND_SOURCE_REVIEW.md：依据、模型范围、权限。
- STAGE8C4M_HISTORY_PROBE_PROTOCOL.md：事后probe，不改gate。
- STAGE8C4M_RESULTS.md：29项回答及15配置表。
- STAGE8C4M_ADAPTATION_GAP_REVIEW.md：有向向量效应。
- STAGE8C4M_HISTORY_RECOVERY_REVIEW.md：历史/债务/恢复。
- STAGE8C4M_RL_ADMISSIBILITY_REVIEW.md：E4/No-Go与停止。
- artifacts/stage8c4m/entry.json、grid.json：保护与冻结。
- runs/、run_summary.json：225回放。
- analysis.json、structure_audit.json、history_probe.json：分析。
- tests.json、evidence_manifest.json、review.json：验证凭证。

复现：python -m r20_6g_tsn.research.stage8c4m.run
→ analyze → structure_audit → python -m rl_training.stage8c4m_history_probe
→ stage8c4m.test_run → report → review。
初始freeze不得重复覆盖。无policy更新，无认证语义访问，无V3，G8=false。
''')
    write('conclusions.json',dict(Stage8C4M='No-Go',RL_role='E4',stable_AG_configs=0,ALR=0,
        reference_AH=0,global_oracle_AH=None,V3_created=False,Stage8C5_allowed=False,
        stop_searching_RL_core_performance_in_current_model=True,policy_updates=0,held_out_access=False,G8=False,
        averages=av,history=h,estimation_recovery=er,VQ_vs_H=vq))
    print('4M reports written; 29 answers',flush=True)
if __name__=='__main__':main()
