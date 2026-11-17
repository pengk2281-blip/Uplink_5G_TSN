from fractions import Fraction as F
from .common import *

def percent(v):return f'{float(F(v))*100:.4f}%' if v is not None else 'N/A'
def main():
    f=read(OUT/'freedom.json');p=read(OUT/'prospective_analysis.json');r=read(OUT/'retrospective_analysis.json');d=read(OUT/'decision.json');c=read(OUT/'core_C1.json')
    answers=[
        'A_H逐状态完整继承 frozen physical legality/H tier/deadline/retry/feedback/CQF/resource mask，与exact O一致。',
        '仅逐flow机会与债务坐标全不劣且至少一项严格优才Pareto删除；既有保守interval certificate另保留。scope限冻结O续策略，不是全时域支配定理。',
        '采用精确Fraction Pareto non-dominated set；无gap/δ备用搜索。',
        '全部场景/合同/时序/TB失败率/O/H均原样；没有为了RL增加负载或删除保护。债务轴与机会轴非负冗余，不能冒称新判别力；VQ显式prior仍需原CE。',
        f"HFR={percent(f['HFR'])}，{f['counts']['H_multi']}/{f['counts']['decisions']}；nonempty分母为{percent(f['HFR_nonempty'])}。",
        f"SFR={percent(f['SFR'])}，{f['counts']['ND_multi']}/{f['counts']['decisions']}；nonempty分母为{percent(f['SFR_nonempty'])}。",
        '旧DFR=1175/15360=7.6497%，是六V2配置soft near-tie指标；本轮16F/B×3CRN的Pareto/SFR分母与定义均不同，不能直接当作自由度提升。',
        f"free-set均值={float(F(f['mean_free_candidates'])) if f['mean_free_candidates'] else None}；全窗口均值={float(F(f['mean_all_candidates']))}。",
        '全部12F+4B配置逐磁带统计见freedom.json；包括全部7 strict-FNT。35I不纳入准入。下表完整列free比例，不选择RL有利配置。',
        f"前瞻样本confirmed RFR={p['confirmed_RFR_roots']}/{p['roots']}；总体精确RFR未知。分层估计/确认下界/未标注上界见下表；可预测性未通过时，确认数0不能解释为总体无学习价值。",
        f"{p['roots']}前瞻根中，{p['long_difference_roots']}存在三CRN稳定五终点差异；{p['actionable_roots']}满足一致安全赢家判据。旧标签另报{r['long_difference_roots']}/{r['roots']}，不混池。",
        f"前瞻actionable配置={p['actionable_configs']}；冻结重复类型={p['repeated_types']}。有限三磁带不是统计认证。",
        f"稳定差异终点根数={p['stable_metric_root_counts']}；availability无A时N/A，不填0。",
        f"同总按期数但flow miss分配不同根={p['same_throughput_reallocation_roots']}，其中具有稳定核心SLA差异={p['same_throughput_stable_SLA_roots']}。",
        f"Z/Y优先次序冲突根={p['Z_Y_conflict_roots']}，标签分布={p['tag_counts']}；冲突不是RL新增价值。",
        f"存在O窗口外及时结果传播的根={p['tail_propagation_roots']}，三CRN均传播的根={p['stable_outside_O_propagation_roots']}；不等同于已证可预测的长期协调收益。",
        f"margin root选择命中安全赢家={p['baseline_resolution']['F1']}。这是单根诊断，不是完整margin部署收益。",
        f"raw VQ root选择命中={p['baseline_resolution']['F2']}；EWMA={p['baseline_resolution']['F3']}。",
        'BC只有重新mask的冻结4N checkpoint6参考，各seed命中见下表；本分支公平BC未训练，不能以旧BC错误证明新RL必要。',
        f"简单F1/F2/F3均未命中的actionable根={p['simple_unresolved_actionable']}；尚不能建立RL独立空间。",
        f"当前观测LOCO预测={p['predictability']}。只针对冻结续策略的有限稳定标签，不称全局最优预测。",
        f"训练准入={d['training_admitted']}；各gate={d['gates']}。",
        'Gated RL未训练；没有新增policy/critic/reward/checkpoint。旧remasked RL只是参考。',
        '拟议接口严格mask到候选集且singleton绕过网络；未部署/未训练，不能声称实际Gated RL已满足此项。实际census续策略始终冻结B4。',
        f"实际B4 census H错误={f['counts']['H_errors']}；Pareto候选的C1全动作安全={c['C1_all_retained_actions_safe']}。失败动作完整保留，训练停止；不得把H=0错误等同C1安全。",
        '没有训练及完整闭环Gated结果，不能宣称优于简单规则。',
        '没有等预算新BC/RL对照，不能宣称优于BC。',
        '未训练，Gated seed稳定性N/A；旧三seed参考不能替代新方法证据。',
        '实际新增完整轨迹仍是原B4，终点/action/event hash精确恢复，无新部署伤害；部分合法候选counterfactual可产生SLA恶化，保留为负证据。',
        'Conditional RL Necessity仍false。自由度、长期差异、可预测性与RL相对简单规则/BC的收益须分别证明。',
        '不允许进入8C-5。',
        '不允许Final Method Freeze v2；回到此前Final-RL冻结方法。',
        '本分支期间held-out语义访问0。分支封存后，按本轮授权另立最终认证协议，不能将认证结果反馈到算法/门槛。',
        '第二创新点：利用异构VQ表达长期SLA债务，结合deadline可达性H与联合服务机会O，构造显式调度先验，并审查其对候选动作空间的约束与边界。',
        '第三创新点可描述为结构引导RL框架及仲裁适用边界审查；不能写成“已验证结构约束下RL仲裁具有独立收益”。',
        '题目未获得更强的RL独立性能/必要性支撑。可保留为机制与适用边界研究，摘要须明确负结果；不应暗示RL优越性。',
        'G1～G7=true，G8=false；旧No-Go不变，不创建V3，最后RL搜索分支结束。'
    ]
    lines=['# Stage 8C-Gated 最后审查结果','','**No-Go。存在候选自由并不等于通过全部安全与学习准入。** 本分支为已有No-Go之后提出的新假设；旧结论保留。','',
        '本次无训练。全部16 development F/B配置、48 census轨迹，最多16同磁带capture轨迹；全部7 strict SLA-FNT覆盖。前瞻标签与旧4K重分类分开。','',
        '## 37项逐项回答','']
    for n,a in enumerate(answers,1):lines.extend([f'{n}. {a}',''])
    lines.extend(['## 完整配置自由度','','|配置|区域|三CRN HFR|三CRN SFR|free候选均值|','|---|---|---:|---:|---:|'])
    for s in configurations():
        rr=[q for q in f['rows'] if q['scenario']==s['id']];n=sum(q['decisions'] for q in rr);h=sum(q['H_multi'] for q in rr);nd=sum(q['ND_multi'] for q in rr);slots=sum(q['free_slots'] for q in rr)
        lines.append(f"|{s['id']}|{s['region']}|{percent(F(h,n))}|{percent(F(nd,n))}|{slots/nd if nd else 'N/A'}|")
    lines.extend(['','## 前瞻RFR范围（CRN0自然轨迹总体）','','|范围|free总体|抽样根|actionable|预测确认|确认下界|分层估计|未标注最坏上界|','|---|---:|---:|---:|---:|---:|---:|---:|'])
    for cls,q in p['regional'].items():lines.append(f"|{cls}|{q['free_population']}|{q['sampled']}|{q['actionable']}|{q['confirmed_RFR_count']}|{percent(q['confirmed_lower'])}|{percent(q['stratified_estimate'])}|{percent(q['unlabelled_upper'])}|")
    lines.extend(['','## C1红队检查','','|动作|H合法|Pareto保留|冻结teacher regret|已知core错误|','|---|---|---|---:|---|'])
    for q in c['rows']:lines.append(f"|{q['action']}|{q['hard']}|{q['retained']}|{q['teacher_regret']}|{q['known_core_error']}|")
    lines.extend(['','## 单根仲裁参考','','|方法|安全赢家命中|actionable根分母|','|---|---:|---:|'])
    for k,v in p['baseline_resolution'].items():lines.append(f"|{k}|{v.get('solved',v.get('expected_solved'))}|{v['denominator']}|")
    lines.extend(['','旧checkpoint未针对本分支训练，仅诊断重新mask后的选择，不据此认证BC/RL部署性能。F0为uniform期望命中。',
        '', '## 失败边界与停止锁','',
        'Pareto支配只能在冻结O目标上删弱动作。不可比较动作可能包括已知C1错误；如硬门槛失败，不能靠新增scalar guard把负结果修好。没有通过训练准入就没有正式Gated RL/BC性能结论。',
        '','旧DFR、HFR/SFR、ALW/actionable与RFR的分母、结构定义、预测条件不同。不能将样本零推广为总体RFR=0，也不能将有限CRN稳定当独立显著性。',
        '','返回封存Final-RL结论，永久停止新RL路线。最终held-out认证是后继独立阶段，须先冻结方法、比较与统计协议，且不能改判历史G8失败。'])
    (ROOT/'docs/STAGE8_GATED_RESULTS.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('37-answer report written',flush=True)
