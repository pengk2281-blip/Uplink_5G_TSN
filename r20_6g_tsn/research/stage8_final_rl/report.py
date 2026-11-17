"""Publish evidence-level statements and all 31 requested answers."""
import re
from datetime import datetime,timezone
from .common import *

def table(headers,rows):
    return '\n'.join(['|'+'|'.join(headers)+'|','|'+'|'.join(['---']*len(headers))+'|']+['|'+'|'.join(str(v) for v in r)+'|' for r in rows])
def pct(x):return f'{100*x:.4f}%'
def mean(xs):
    xs=list(xs)
    return sum(xs)/len(xs)

def main():
    sc=read(OUT/'N1_scalability.json');g=read(OUT/'N2_generalization.json');co=read(OUT/'N3_coordination.json')
    comp=read(OUT/'compression.json');d=read(OUT/'decision.json');e=read(OUT/'entry.json');test=read(OUT/'tests.json')
    total={k:sum(r['census'].get(k,0) for r in comp['rows']) for k in ('decisions','nonempty','raw_slots','H_slots','dominance_slots','reasonable_slots','H_multiple','reasonable_multiple','free','raw_log2','H_log2','reasonable_log2')}
    reduction=1-total['reasonable_slots']/total['raw_slots'];answers=[]
    def ans(n,title,body):answers.append(f'### {n}. {title}\n\n{body}\n')
    sr=[]
    for r in sc['rows']:
        tt=r['timing']['rows'];b4=[x for x in tt if x['variant']=='B4']
        sr.append([r['N'],f"{r['A']}:{r['N']-r['A']}",f"{mean(x['teacher']['mean_ns'] for x in b4)/1e6:.4f}",f"{mean(x['student']['mean_ns'] for x in b4)/1e6:.4f}",f"{mean(x['mean_speedup'] for x in b4):.3f}",f"{mean(x['nodes'] for x in r['timing']['work']):.1f}",f"{mean(x['branches'] for x in r['timing']['work']):.1f}",f"{sum(x['NI'] for x in r['students'] if x['variant']=='B4')}/3"])
    scale_table=table(['flows','A:B','teacher ms','B4 ms','mean speedup','O mean nodes','O mean branches','B4 NI seeds'],sr)
    gen_table=table(['方法','train OT','validation OT','validation excess','validation worst','validation time excess'],[[r['variant']]+[pct(x) for x in (r['train']['on_time_ratio'],r['validation']['on_time_ratio'],r['validation']['average_excess'],r['validation']['worst_flow_miss'],r['validation']['time_excess'])] for r in g['rows']])
    compression_table=table(['配置','全部UL','raw slots','H slots','dominance slots','G reasonable slots','remaining multi/UL','slot reduction'],[[r['config'].split('/')[-1],r['census']['decisions'],r['census']['raw_slots'],r['census']['H_slots'],r['census']['dominance_slots'],r['census']['reasonable_slots'],pct(r['census']['reasonable_multiple']/r['census']['decisions']),pct(r['census']['slot_reduction'])] for r in comp['rows']])
    switches=table(['配置','ticks','CRN稳定winner槽位(每状态)','switch','teacher覆盖','BC三seed覆盖'],[[p['config'].split('/')[-1],str(p['ticks']),str([s['winner'] for s in p['states']]),p['stable_switch'],p['teacher_captures_switch'],p['BC_captures_switch']] for p in co['pairs']])
    debtrows=[]
    for v in ('B1','B3','B4','B5'):
        changes=[]
        for seed in (42,7,19):changes.append(sum(p['states'][0]['predicted_slots'][f'{v}/seed{seed}']!=p['states'][1]['predicted_slots'][f'{v}/seed{seed}'] for p in co['pairs']))
        pp=[x for r in comp['rows'] for x in r['policies'] if x['variant']==v]
        debtrows.append([v,f"{mean(x['mean_action_entropy_nats'] for x in pp):.5f}",sum(x.get('H_error',0) for x in pp),sum(x.get('last_error',0) for x in pp),f"{sum(x.get('O_joint_disagreement',0) for x in pp)}/{sum(x.get('O_joint_states',0) for x in pp)}",str(changes)])
    policy_table=table(['方法','等配置/seed entropy nats','同teacher状态H error','last error','joint disagreements/states','债务对动作变化seed42/7/19'],debtrows)
    ans(1,'RL Problem Suitability是否成立？','作为候选方法成立：状态/合同异构、动作改变后续重传与CQF竞争、长期Z/Y债务及报告延迟产生信用分配问题。未证明公开Observation充分Markov；状态字段数量不等于已证高维学习困难。详见RL_PROBLEM_SUITABILITY.md。')
    ans(2,'Learning Usefulness是否成立？','研究合理性成立：共享映射、结构teacher近似及闭环对照值得研究。实际部署收益尚未成立：统一接口可运行不等于性能非劣/泛化/摊销。Level 2按“研究价值”解释，不能把它写为学习已经优于规则。')
    ans(3,'RL Incremental Value为什么未成立？','4N全部三收益为false，B4逐seed/config NI未通过；online O=0但整体推理较teacher慢；RL未通过对BC及reward-free B6的闭环修复判据。总体OT略高不能抵消worst-flow/availability退化，当前强结构已经解决大量决策。')
    ans(4,'是否需要证明绝对不可替代？','不需要，也没有证据。有限反事实不能证明某映射无法用统一解析规则表达。Level 4禁止宣称。')
    ans(5,'N1规模性结果？',scale_table+f"\n\n7点、{sc['runs']}次完整闭环，2/4/8流。Scalability Benefit={sc['Scalability_Benefit']}。资源固定，负载与flow规模同时增长；模板TB相关，不是独立traffic认证。")
    ans(6,'规则计算复杂度怎样变化？',f"2→8流实测平均teacher计算时延比={sc['N2_to_N8_teacher_time_factor']:.3f}。O nodes/branches见表及原始JSON。depth=4固定，根候选增长，分支对深度而非flow数指数化；粗保守上界含(C+1)·2^d·(P·W+F·P)的状态/H/计量工作，并受cache/预算影响，不是紧渐近界。代码AST分支及配置常量计数见N1_scalability.source_complexity；规则系数搜索/重设计均0。源条件分支含调试/包装，不等于人工规则复杂度。")
    ans(7,'RL policy复杂度怎样变化？','2305参数不随本轮flow数改变；每候选27维+27维mean pool，54→32→16→1，pack固定9槽。纯forward和包含observer/H/dominance/features/tensor/selection的时延分开保存。shared网络在支持范围统一，但超过8候选接口不支持，未宣称无限规模能力；非候选flow债务没有完整直接全局表示。')
    ans(8,'真实Scalability Benefit？',f"{sc['Scalability_Benefit']}；B4 all NI={sc['B4_all_NI']}，大规模cost pass={sc['B4_speed_pass']}，BC all NI={sc['BC_all_NI']}、cost pass={sc['BC_speed_pass']}。参数固定本身不能构成优势。")
    ans(9,'N2跨配置结果？',gen_table+'\n\n逐seed train/validation差和teacher/BC配对差在N2_generalization.json。流组合、负载不同，validation−train不是iid泛化误差估计。复用4N已知结果，非新前瞻测试。')
    ans(10,'Structured rule是否需要重设计？','不需要。同一冻结F(Z,Y,H,O)、同一系数、同一H/O契约原样适用六配置；业务合同/状态变化是输入。按预定义要求，该事实直接阻止N2必要性论点。')
    ans(11,'BC泛化如何？','可以原样运行validation，但未满足teacher NI；不能写BC足够复制teacher。表中OT/SLA/worst/time共同报告。')
    ans(12,'VQ-guided RL泛化如何？','B3/B4均可原样运行，NI尚未通过。B4部分validation平均excess较BC低，但worst/availability与自然shift/debt修复条件未共同通过。')
    ans(13,'Generalization Benefit？',f"{g['Generalization_Benefit']}。满足性能门槛配置={g['performance_qualified_configs']}；规则没有实际重设计。")
    ans(14,'局部相似全局不同的稳定policy switch？',switches+f"\n\n自然选择{len(co['pairs'])}对、{co['suffix_runs']}条后缀；稳定switch={co['stable_switches']}。None表示两个CRN未形成过margin且多指标安全的固定两动作winner，不能据此称最优动作不变。")
    ans(15,'VQ是否已解决switch？',f"teacher覆盖{co['teacher_captured_switches']}/{co['stable_switches']}稳定switch；若分母0记无可验switch，不能写VQ已解决所有长期协调。teacher债务响应、student响应见下表，响应不等于正确性。\n\n"+policy_table)
    ans(16,'Dynamic Coordination Benefit？',f"{co['Dynamic_Coordination_Benefit']}；未被teacher/BC覆盖的switch={co['uncovered_switches']}；重复配置={co['repetition_configs']}；跨配置预测accuracy={co['predictability']['accuracy']}（None=N/A，缺合格跨配置标签）。真实历史对的未来arrival/报告可能不同，非债务单因素实验；每状态CRN只改变当前动作。")
    ans(17,'BC是否足以替代RL？','不能说BC已足以替代teacher，两者都未达NI。但当前证据未显示RL相对BC/B6的独立价值，因此没有理由因必须用RL而排除监督学习。学习有研究价值≠RL独立必要。')
    ans(18,'RL是否修复BC闭环误差？','4N注册Closed-loop Benefit=false；本轮复核未增加训练，也未创造新的修复证据。自然state shift本身不是BC累计错误或RL修复的充分证明。')
    ans(19,'VQ/H/O压缩多少有效动作自由度？',compression_table+f"\n\n全部{total['decisions']} UL、非空{total['nonempty']}。raw/H/dominance/reasonable总slot={total['raw_slots']}/{total['H_slots']}/{total['dominance_slots']}/{total['reasonable_slots']}，联合slot减少{pct(reduction)}。H多动作={total['H_multiple']}，G剩余多动作={total['reasonable_multiple']}，后者/全UL={pct(total['reasonable_multiple']/total['decisions'])}。平均log2集合大小raw/H/G={total['raw_log2']/total['decisions']:.4f}/{total['H_log2']/total['decisions']:.4f}/{total['reasonable_log2']/total['decisions']:.4f}。是有限普查，不是统计显著性、真实ELR或增量价值。VQ×O排序共同定义G，不能独立归因到Z输入。\n\n已有4H DFR=1175/15360=7.650%；4I全体ELR仅界0～2.0117%，样本0/36不代表全体零；4J有7严格SLA-FNT（3F/4B），仍非已认证RL learning region，F/B的ELR上下界见原报告。不得把本轮near-tie改称ELR。")
    ans(20,'Guidance是否降低结构错误？','4N真实探索：Vanilla RL H错误3114，其中last1483/retry1631；所有hard-mask方法0。此正面结果归于H安全约束，不能冒充VQ CE或RL独有效果。上表entropy、同teacher状态违规、joint disagreement与自然债务敏感性是本轮计算。关键mask不能保证zero teacher-regret：4N原C1 B4三seed仍3/3高regret错误；joint disagreement本身也不等于结构错误。')
    ans(21,'三条路线哪些通过？',str(d['routes'])+'。本轮是最后一次审查；结束新必要性理由/角色搜索。')
    ans(22,'能否建立Conditional RL Necessity？',f"当前测试范围={d['Conditional_RL_Necessity']}。可以给出条件定义，不能把未通过的定义当正证据。")
    ans(23,'RL必要性适用区域？','本轮未认证任何独立必要区域。规模成本显著、自然长期switch可重复可预测、规则与BC不能等效覆盖，只是必要候选条件；本轮不开放新环境/架构去寻找支持。')
    ans(24,'哪些区域明确不需要RL？','H唯一合法动作、保守strict dominance、结构明确唯一赢家且任务仅遵守该结构选择时，决策可由规则直接给出。整体系统范围只能说当前无独立必要性证据；不能由有限负结果证明所有长期任务均不需要RL。')
    ans(25,'是否进入8C-5？','否；设计/证据闭合不等于方法创新准入。')
    ans(26,'是否创建V3？','否；scale是有限development诊断，不改变原V2或认证集。')
    innovations=['面向R20/6G-TSN混合流，建立统一描述无线发送、反馈—重传、CQF转发、deadline与异构SLA的跨域事件模型，并明确研究假设与标准参数边界。','利用异构VQ表达长期SLA债务，结合deadline可达性H与联合服务机会O，将长期约束状态映射为面向学习型调度器的可审计结构化决策先验。','构建VQ结构引导的强化学习调度框架，通过规则、BC与reward-free自身轨迹监督对照，系统分析RL增量受有效决策自由度、可行域、有限状态规模和环境复杂度限制的适用边界。']
    ans(27,'三个最终创新点？','\n\n'.join(f'{i+1}. {x}' for i,x in enumerate(innovations))+'\n\n第三点是框架与机制/边界证据，不是成功提升、条件性必要性或全局理论创新的认证。是否满足学位创新要求不由这次诊断代替。')
    ans(28,'题目是否建议保留？','可以保留既定题目作为“结构引导RL及其适用边界”的研究题目，但不能保留暗示RL显著提升/必要性的成果叙述。更透明的限定版本为《面向6G-TSN混合流的虚拟队列结构引导强化学习调度及适用边界研究》。题名未自动改写；若学校要求第三点必须提供正向算法收益，则现有证据不足，应转向结构化调度题名并另行审查。')
    abstract='本文面向6G-TSN混合流的异构SLA和反馈—重传—CQF联合机会耦合，建立跨域事件模型，利用虚拟队列债务、deadline可达性及联合服务机会构造显式结构先验，研究结构引导强化学习的学习机制与适用边界。通过冻结规则、行为克隆和闭环学习对照，在有限development范围内检验规模性、跨配置泛化及状态依赖协调。结果表明结构约束压缩了有效策略搜索空间并避免硬合法性错误，但当前模型与规模范围内尚未获得RL相对规则和监督学习的稳定新增价值。'
    conclusion='强化学习是该序贯调度问题的合理候选方法，但其独立价值不能由状态复杂或输入包含虚拟队列推出。在已测试的确定事件模型、冻结信息权限和有限规模中，规则无需跨配置重设计，学习策略未同时通过性能非劣与计算摊销验收，长期状态对未形成满足全部条件的新增协调证据。因此尚无证据证明RL具有独立必要性，亦未建立条件性必要性；该结论限定于本研究范围，不证明所有网络场景均无RL价值。'
    ans(29,'摘要中RL怎样表述？',abstract)
    ans(30,'结论中RL必要性怎样表述？',conclusion)
    ans(31,'G8为何状态？','继续false；G1～G7继承并核验，held-out封存、无V3、无8C-5。三个route审查完成不等于其中任一路线成功。')
    text='# Stage 8C-Final-RL最终方法与必要性审查\n\n2026-10-07。'+f"Routes={d['routes']}；Conditional RL Necessity={d['Conditional_RL_Necessity']}；G8=false。新policy更新0。\n\n"+'\n'.join(answers)
    text+='\n## 凭证与限制\n\n'+f"新检查{test['tests']}、冻结结构回归{test['fresh_regression_tests']}通过；未宣称全测试库存。entry与每个route JSON可独立核查。NI门槛继承4N：OT1pp/excess0.5pp/worst1pp/time0.01pp/satisfied0；没有结果驱动修改。三policy seeds固定checkpoint6、scale7点，state-pair每配置最多2对、两CRN；负结果不是所有architecture/未来复杂网络的否定。\n\n"
    text+='4N旧evidence manifest有且仅有N2_tests.json不一致：该凭证在旧review后重复执行而重写日志/时长，当前内容19新检查+141回归均通过，但旧哈希对应原字节无法重构。entry保留expected/current哈希、旧review和当前tests，原4N未重写；不能宣称旧seal全部一致。新的源/数据/报告清单单独绑定。\n'
    (ROOT/'docs/STAGE8_FINAL_RL_RESULTS.md').write_text(text,encoding='utf-8')
    (ROOT/'docs/STAGE8_FINAL_RL_METHOD_FREEZE.md').write_text('# 最终方法冻结与论文措辞\n\n2026-10-07；G8=false。\n\n'+'\n\n'.join(innovations)+'\n\n## 方法\n\n'+(ROOT/'docs/RL_PROBLEM_SUITABILITY.md').read_text(encoding='utf-8').split('## 结构压缩后的职责\n\n')[1].split('## Level 3')[0]+'\n## 摘要段落\n\n'+abstract+'\n\n## 结论段落\n\n'+conclusion+'\n\n冻结实现=4N full teacher-regularized PPO研究框架；teacher是当前可用性能参考。此冻结只定型已实现/已检验框架，不批准student替代teacher，不开放新搜索。\n',encoding='utf-8')
    (ROOT/'docs/STAGE8_FINAL_RL_EXECUTION_INDEX.md').write_text('# Stage 8C-Final-RL执行索引\n\n2026-10-07。\n\n- RL_PROBLEM_SUITABILITY.md：四级证据及结构职责。\n- STAGE8_FINAL_RL_PROTOCOL.md / configs/stage8_final_rl.json：预注册。\n- STAGE8_FINAL_RL_RESULTS.md：31项回答与三路线表。\n- STAGE8_FINAL_RL_METHOD_FREEZE.md：三个创新点、摘要/结论措辞。\n- artifacts/stage8_final_rl/entry.json：当前保护和旧seal差异。\n- N1_scalability/N2_generalization/N3_coordination/compression.json：有限证据。\n- decision/tests/review/evidence_manifest.json：结论、检查和封存。\n\n复现入口：python -m r20_6g_tsn.research.stage8_final_rl.audit；没有policy更新。冻结后勿覆盖已封存artifact；独立复现应使用隔离副本。\n',encoding='utf-8')
    print('31 answers and final method prose generated',flush=True)

if __name__=='__main__':main()
