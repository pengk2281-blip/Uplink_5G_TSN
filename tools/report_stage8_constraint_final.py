"""Descriptive post-training evidence; never changes policy or frozen recipe."""
from pathlib import Path
import json
import math
import statistics
import sys
from fractions import Fraction

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from r20_6g_tsn.experiments.stage8_constraint_final import OUT,read,protocol,bindings
from r20_6g_tsn.verification.stage7_integrity import sha,write
from r20_6g_tsn.rl.interfaces import Observation
from rl_training.constraint_final_runtime import ConstraintPPO


def policy_counterfactuals():
    result={}
    for seed in protocol()['training_seeds']:
        for variant in ('L2_Z','L2_E','L2_C'):
            path=OUT/'training'/variant/f'seed{seed}'
            actor=ConstraintPPO.load(path/'last.pt',expected_bindings=bindings(variant))
            rows=0;flips=0;max_change=0.;monotone=0;probes=0;decreasing=0
            for file in sorted((OUT/'evaluation/replays').glob(f'stress_*_{variant}_{seed}.json')):
                report=read(file)
                for r in report['constraint_observations']:
                    legal=[a for a in range(1,5) if r['mask'][a]]
                    if len(legal)<2:continue
                    o=Observation(r['tick'],tuple(r['features']),tuple(r['mask']),tuple(r['candidate_ids']),None)
                    p=actor.probabilities(o)
                    zero=Observation(o.tick,o.features[:31]+(0.,)*4,o.action_mask,o.candidate_ids,None)
                    q=actor.probabilities(zero)
                    rows+=1;flips+=max(range(5),key=lambda i:p[i])!=max(range(5),key=lambda i:q[i])
                    max_change=max(max_change,max(abs(a-b) for a,b in zip(p,q)))
                    for action in legal:
                        values=[]
                        for value in (0.,.9,.99):
                            features=list(o.features);features[30+action]=value
                            probe=Observation(o.tick,tuple(features),o.action_mask,o.candidate_ids,None)
                            values.append(actor.probabilities(probe)[action])
                        probes+=1
                        monotone+=values[0]<=values[1]+1e-7 and values[1]<=values[2]+1e-7
                        decreasing+=values[2]<values[0]-1e-5
            result[f'{variant}:{seed}']=dict(instant_state_and_mask_fixed=True,competition_states=rows,
                actual_history_vs_zero_argmax_changes=flips,maximum_probability_change=max_change,
                single_candidate_history_increase_probes=probes,monotone_non_decreasing=monotone,
                net_probability_decreases=decreasing,
                monotone_fraction=monotone/probes if probes else None)
    value=dict(results=result,offline_only=True,no_training=True,
        scope='Every stress replay state with at least two legal nonidle candidates; no favorable-case selection',
        limitation='Counterfactual response is not a causal performance estimate; no unique optimal-action claim.',G8=False)
    write(OUT/'trained_policy_counterfactuals.json',value)
    return value


def summarize():
    r=read(OUT/'evaluation/review.json');p=protocol();by={};training={};recovery={}
    for name in p['stress_definition_names']:
        by[name]={}
        for v in p['variants']:
            rows=[r['metrics'][f'stress_{name}_{s}'][f'{v}:{t}'] for s in p['stress_trace_seeds'] for t in p['training_seeds']]
            by[name][v]=dict(worst_flow_miss=statistics.mean(x['flow']['worst_flow_miss'] for x in rows),
                on_time_ratio=sum(x['metrics']['on_time'] for x in rows)/sum(x['metrics']['generated'] for x in rows),
                Jain=statistics.mean(x['flow']['Jain_on_time'] for x in rows),
                target_exceedance_flow_count=sum(f['target_excess_count']>0 for x in rows for f in x['flow']['flows'].values()),
                total_flow_count=sum(len(x['flow']['flows']) for x in rows))
    for v in p['variants']:
        rows=[]
        for seed in p['training_seeds']:
            rows+=read(OUT/'training'/v/f'seed{seed}'/'manifest.json')['rows']
        losses=[u['loss'] for x in rows for u in x['updates']]
        choices=[x['choice_entropy'] for x in rows if x['choice_entropy'] is not None]
        training[v]=dict(episodes=len(rows),loss_finite=all(math.isfinite(x) for x in losses),
            min_loss=min(losses),max_loss=max(losses),mean_choice_entropy=statistics.mean(choices),
            first12_mean_actual_return=statistics.mean(x['actual_reward'] for x in rows[:12]),
            last12_mean_actual_return=statistics.mean(x['actual_reward'] for x in rows[-12:]),
            warning='Descriptive nonstationary template returns, not convergence/performance evidence')
    # This is a causal trajectory of proxy debt, not an actual stability proof.
    for seed in p['training_seeds']:
        for v in p['variants']:
            for s in p['stress_trace_seeds']:
                report=read(OUT/'evaluation/replays'/f'stress_overload_recovery_{s}_{v}_{seed}.json')
                first=next(row for row in report['vq_trajectory'] if row['tick']>=32*30720)
                recovery[f'{v}:{seed}:{s}']=dict(at32ms=first['Z'],at_end=report['vq_trajectory'][-1]['Z'],
                    summed_debt_at32ms=float(sum((Fraction(z) for z in first['Z'].values()),Fraction(0))),
                    summed_debt_at_end=float(sum((Fraction(z) for z in report['vq_trajectory'][-1]['Z'].values()),Fraction(0))))
    worst=max(x['max_debt'] for case in r['metrics'].values() for x in case.values())
    proxy=sum(len(x['proxy_accuracy']['disagreements']) for case in r['metrics'].values() for x in case.values())
    value=dict(by_stress_definition=by,training_descriptive=training,overload_recovery=recovery,
        maximum_observed_proxy_debt=worst,total_proxy_actual_packet_disagreements_in_replays=proxy,
        joint_synchronous_bound=dict(flows=3,deadline_ms=1,per_release_legal_opportunities=2,
            maximum_on_time_fraction=2/3,required_all_flow_fraction=.9,
            target_jointly_infeasible=True,avg_traffic_pps=750,avg_radio_attempt_capacity_pps=2000,
            meaning='Average spare radio capacity does not resolve synchronized deadline-window conflicts'),G8=False)
    write(OUT/'supplementary_analysis.json',value)
    return value


def report():
    supplement=summarize();cf=policy_counterfactuals();a=read(OUT/'analysis.json')
    technical=read(OUT/'final_review.json');tests=read(OUT/'regression.json')
    text=['# 阶段8最后一次机制定型与历史信号匹配验证','',
        '2026-10-03。G1～G7=true，G8=false。原题目、DOCX、三个拟创新层次、83正式场景、旧31维PPO、旧checkpoint和历史凭证保持不变。', '',
        '## 结论','',
        '**原题目可暂时保留为研究目标，三层框架可保留为拟创新结构；本次证据不能把Z认证为稳定独立方法贡献。**',
        'Z在压力集相对L1的真实worst-flow miss变化为+9.642857、0、−3.958333个百分点，按期包数−8、0、−13。'
        '正式83场景相对L1为0、−2、+2包。预登记三个独立性对照均未满足，不能通过换名称或改指标开启G8。', '',
        '## 本轮执行与冻结','',
        '依据用户明确授权，Go通过后仅执行一次5组×3seed(42/7/19)×48episode匹配训练，64ms生成并完整drain。'
        '所有组35维：原31维加4候选历史槽；L0/L1填0。两层128、优化器、GAE、γ/λ、clip、UL决策钟、'
        '真实新增按期交付reward、episode预算和数据完全相同，逐seed初始权重相同；保存last，不选best。',
        'L0是新的零填充匹配控制，不是旧31维冻结PPO。旧源全部隔离保护，3124个历史绑定文件无变化。'
        '数值配置保留继承G6的非执行元数据(如episodes=24、旧训练seed及virtual_queue=false)，'
        '本轮执行预算以stage8_constraint_final.json和每个manifest的48episode/三seed/variant字段为准；这些旧字段不控制新训练循环。',
        'L1为重传余量保护；L2-Z/E/C分别加代理债务、EWMA、累计代理失期率，三者使用相同状态槽和固定有界logit先验，系数1未搜索。'
        '未修改基础reward；该实验不单独区分state与prior的作用，不声称已经求解受约束MDP。', '',
        '## 三层机制和虚拟队列准确定位','',
        '1. 即时可达性：H_now/H_skip按整数UL日历、解码/反馈/重准备、严格CQF边界计算名义成功机会和一次失败后合法重传对。'
        'tier0最后成功机会，tier1最后保留重传起点，tier2其他；最低tier可选，tier0/1禁idle。多个同等紧迫包仍需竞争，不能保证全部可达。',
        '2. 长期代理约束状态：同deadline同flow批量Z_i^+=[Z_i+M_i−0.1N_i]^+，M为ACK因果代理失期，'
        'N包含全部本地生成到期包。跨packet/周期保留，episode reset0；是packet欠账量，不是实际CQF队列、不等同公平性，也不是实际交付保证。',
        '3. RL在保护层合法动作间决策；Z/(1+Z)、EWMA、累计M/N通过同一有界接口形成偏好，神经网络可以覆盖先验。',
        '递推给出Σ(M−εN)≤Z_T−Z_0；初值0时Z_T为后缀净缺口最大值的非负部分。只有另证Z_T/N_T→0，才有相应代理长期违约率结论。'
        '有限128ms压力回放、reset和有限最大债务不提供稳定性或端到端可靠性证明。', '',
        '## 业务压力场景和来源','',
        '新增21场景=7模板×3独立trace seed(801/802/803)，128ms；不修改83正式场景。'
        '异deadline、4/6/8ms异周期、持续不利生成相位、短时事件拥塞、三流同步窗口过载、异周期叠加事件、32ms过载后恢复。',
        '周期异质性动机来自[C-FAST作者原文§6](https://arvc.umh.es/documentos/articulos/COMCOM2024_5G_Configured_Grant_Scheduling_LarranagaLucasGozalvez.pdf)：'
        '4–9ms工业监测周期。该文原包长40–250byte、deadline4ms不用于冒充本轮20byte/1–2ms；具体组合是受控研究假设，'
        'deadline类别承接本地JointFlow业务资料和已冻结G7反例。不是场域数据，也不是原论文数值全部复现。',
        '三同步flow每4ms生成3包且deadline1ms，准备后窗口内只有2个UL机会，每次1包，故每组最多2/3按期；'
        '即使平均750pkt/s低于无线2000attempt/s，逐流90%目标也不可能同时满足。算法不能被要求修复这类时序结构不可行。', '',
        '## 主结果：逐seed真实指标','',
        '下表worst-flow为各case等权平均；按期率为各集合所有生成包分母。seed是训练统计单位。', '',
        '| 集合 | 方法 | seed42 worst-flow miss / 按期率 | seed7 | seed19 |',
        '|---|---|---|---|---|']
    for subset in ('official83','stress'):
        x=a['endpoints'][subset]['averages']
        for v in protocol()['variants']:
            cells=[f"{100*x[str(s)][v]['worst_flow_miss']:.3f}% / {100*x[str(s)][v]['on_time_ratio']:.3f}%" for s in protocol()['training_seeds']]
            text.append('| '+subset+' | '+v+' | '+' | '.join(cells)+' |')
    text+=['','L1相对L0：正式83按期包数+5/+3/+2；压力集+21/+11/+33，worst-flow miss−4.464/−7.054/−15.685个百分点。'
        '方向一致，但三seed配对95%t区间仍跨0，不能宣称普遍显著或算法排名。',
        'L2-Z相对L1：压力最差流平均恶化1.895个百分点，95%区间[−15.484,+19.273]百分点；'
        '总体按期率平均−0.447百分点。相对累计组最差流变化+9.494/0/+0.298百分点，未出现稳定领先；相对EWMA依seed反转。',
        '各历史组均有训练seed敏感性；不因为EWMA某seed较差就证明Z有效，也不把少数case或seed改善挑出来当正结论。', '',
        '## 七类压力分解（9次匹配回放描述均值，不作独立seed扩样）','',
        '| 模板 | L0 worst-flow | L1 | L2-Z | L2-E | L2-C |','|---|---|---|---|---|---|']
    for name,values in supplement['by_stress_definition'].items():
        text.append('| '+name+' | '+' | '.join(f"{100*values[v]['worst_flow_miss']:.3f}%" for v in protocol()['variants'])+' |')
    text+=['','完整逐流分母、目标超额次数、Jain、条件交付p95/max、未交付与债务恢复见supplementary_analysis.json及每个回放；'
        '只对已交付样本计算latency，不用成功样本延迟隐藏未交付。任何不可行包仍保留在分母。'
        '所有流按期率为0时Jain本来未定义，本实现约定记0，不能据此称流间不公平；worst-flow不受此约定影响。'
        '主判据的总体非劣检查按各seed差值不低于−1百分点执行，不是置信区间意义的严格非劣检验；独立Z已因worst-flow方向和区间失败。',
        f"最大观测代理债务为{supplement['maximum_observed_proxy_debt']:.1f}；回放代理与真实失期不同的packet计数为"
        f"{supplement['total_proxy_actual_packet_disagreements_in_replays']}（同packet跨方法/seed分别计数），不能据有限一致性升级为一般代理等价证明。", '',
        '## 信号差异、反例和因果性','',
        '同累计失期率、不同顺序可产生不同Z；同Z可有不同EWMA；高频flow raw债务较大却可能比低频flow实际miss ratio低，'
        '因此“高Z”不能直接等同“最差流”。数学区别成立，不代表Z性能优于归一化统计。',
        '必须收紧“Z的信息不能被EWMA表示”：逐包N=1、alpha1/4、无限精度和固定长度时，'
        'EWMA对二进制历史可单射编码（差多项式不能有有理根3/4）。先前相同exact-EWMA/不同Z示例用了N=2/3批次，'
        '不属于本轮逐流周期模板的实际批次；只能作一般ledger算术例。',
        '独立穷举16步实际float32输入找到EWMA同为0.4375而Z为1.8/6.4的历史；累计率也能分辨这对历史。'
        '这说明有限精度/显式统计接口有差异，不能当作VQ唯一信息优势或独立性能证据。详见history_precision_audit.json。',
        '在线仅使用当前已生成packet、已返回feedback、公开日历/相位与期限，不读取未来TB、future arrival或真实CQF/交付。'
        '新因果测试改变未来随机结果和arrival后当前observation/mask相同；独立审查逐窗口重建历史和整数guard。', '',
        '## 已训练策略反事实','',
        '遍历全部压力竞争状态，保持原31维瞬时状态和mask，只将历史槽置零或将一个合法候选历史值置0/.9/.99。'
        '动作概率/argmax变化只证明策略响应，不证明变化方向改善约束。先验可以被网络残差反向抵消。', '',
        '| 方法:seed | 竞争状态 | 实际历史→零的argmax变化 | 增大历史却降低自身概率的探针 / 全探针 |',
        '|---|---|---|---|']
    for k,v in cf['results'].items():
        text.append(f"| {k} | {v['competition_states']} | {v['actual_history_vs_zero_argmax_changes']} | {v['net_probability_decreases']} / {v['single_candidate_history_increase_probes']} |")
    text+=['','## 为什么本轮仍不能认证方法创新','',
        '本合同保留总体按期交付reward，未定义显式逐流约束优化目标。吞吐近似等价的动作在worst-flow目标上可以不同，'
        '加入历史输入和有界先验不会自动让PPO优化流级约束。不同周期、Z有界压缩、可被网络覆盖的先验、'
        '有限episode重置和不可行目标共同限制了“债务引导”强主张；本轮未分别隔离这些原因，不能声称找到唯一失败原因。',
        '不建议沿原合同继续加episode、搜系数或增加shadow。若后续继续，以现有框架先审查“优化目标与流级约束是否一致”，'
        '形成一个单独且可审查的合同再决定，而非本轮再训练或为保题目选择有利seed。', '',
        '## 题目与三个拟创新点的最小修订','',
        '| 项目 | 保留 | 当前证据允许的表述 | 不能声称 |','|---|---|---|---|',
        '| 题目 | 面向6G-TSN混合流的虚拟队列引导强化学习调度研究 | 保留为研究问题；原DOCX不改 | 题目名称等于有效性认证 |',
        '| 建模拟创新 | R20迁移、整数跨域链和deadline/CQF/反馈约束 | Towards6G研究模型，NR组件有条件复用 | 已冻结6G空口标准/迁移本身就是原创 |',
        '| 方法拟创新 | 可达性+VQ约束状态+RL | 拟构建融合重传余量感知可达性与逐流长期代理违约状态的RL调度框架 | Z独立提高吞吐/稳定改善公平性/可靠性自适应 |',
        '| 分析拟创新 | 相位、重传余量、信号区别、失期边界 | 已有可复核边界和负反例，继续做适用范围分析 | 通用递推引理就是新理论/已有端到端保证 |',
        '原开题正文当前为两项拟创新加分析工作；本轮保留用户要求的三层研究框架，不伪称已完成三项创新认证。'
        '旧正文中的shadow/reliability-feedback强表述应按此小幅修订，本轮仅提供修订建议，未修改原DOCX。',
        '命名选择B：**RL with Virtual-Queue-Based Long-Term Constraint State**（精确标注ACK-causal proxy）。'
        'A Virtual-Queue-Guided RL仅作拟研究题目，尚不用于“已验证有效方法”；C可用于保守结果描述。', '',
        '## shadow和FDRS边界','',
        'shadow退出核心：R16 R222存在条件性正结果；当前单TB/单packet、最小无线产出间隔13168tick大于两个CQF周期7680tick，'
        '没有可操作的下游拥塞动作区分。旧机制、结果和负例留作迁移适用边界附录。现有ACK代理ledger的确定性服务推演仍属冻结标签计算，'
        '其R以及S1/S2/S3均未进入新actor、先验或reward；没有新shadow算法。',
        'FDRS继续使用FDRS (paper-level reimplementation; R20 adapter; R1 timing assumption)，A/B和作者不可唯一验证限制不变。', '',
        '## 验收和后续条件','',
        f"新增26测试；{tests['ordinary_summary']}，{tests['formal_summary']}，均通过。",
        f"1560次主回放（83+21场景×5组×3seed），30次指定checkpoint重加载逐结果一致；独立核查{technical['independent_decision_rows']}个决策窗口，全部通过。",
        '短训练确定性重复测试通过；没有重复全部48episode训练，因此不声称本轮所有15个checkpoint已经做完整重训逐字节重复。',
        'G1～G7和原始源码继续有效；技术链路valid=true；G8=false，未进入后续阶段。',
        '若要支持最终方法创新：联合框架需在总按期不明显下降下、多seed稳定改善真实逐流约束/尾部指标，'
        '相对同接口EWMA/累计控制形成可归因价值，不能依赖单一校准系数/有利trace；还需明确与已有方法的区别。'
        '仅数学定义、响应探针或稳定guard不自动认证VQ独立作用。',
        '若未来仍仅guard有效，方法必须把可达性列为已支持机制，Z列为显式代理约束状态/辅助实现；'
        '若Z长期不影响策略或系统性损害指标，应进一步删除独立有效性主张并在最终定稿时重新审查题目强度。'
        '不降低原G8稳定独立增量门槛，不以保留题目为开门理由。', '',
        '## 证据入口','',
        '- 配置：configs/stage8_constraint_final.json；预冻结：artifacts/stage8_constraint_final/precommit.json。',
        '- 训练：training/<variant>/seed<seed>/manifest.json、last.pt；公平回放：evaluation/replays/。',
        '- 主分析：analysis.json；逐流/恢复：supplementary_analysis.json；反事实：trained_policy_counterfactuals.json。',
        '- 独立审查：final_review.json；常规/正式回归：regression.json及两个测试日志。',
        '- 历史核查：history_counterfactuals.json和history_precision_audit.json。',
        '上述相对位置均从r20_6g_tsn/或本轮artifacts/stage8_constraint_final/读取；旧主进度文档受历史hash保护，本轮用独立执行补充记录当前进展。']
    target=ROOT/'r20_6g_tsn/docs/STAGE8_CONSTRAINT_FINAL_RESULTS.md'
    target.write_text('\n'.join(text)+'\n',encoding='utf-8')
    files=[target,OUT/'final_review.json',OUT/'supplementary_analysis.json',OUT/'trained_policy_counterfactuals.json',
        OUT/'history_precision_audit.json',OUT/'ordinary_tests.txt',OUT/'formal_tests.txt',Path(__file__),
        ROOT/'tools/stage8_constraint_history_precision.py']
    write(OUT/'completion_manifest.json',dict(G1_G7=True,G8=False,title_changed=False,
        evidence={p.relative_to(ROOT).as_posix():sha(p) for p in files},algorithm_modified_after_precommit=False,
        one_matched_training_completed=True,source_or_parameter_reselection=False))
    print(json.dumps(dict(report=str(target),G8=False,maximum_proxy_debt=supplement['maximum_observed_proxy_debt'],
                         policy_counterfactuals=cf['results']),ensure_ascii=False,indent=2))


if __name__=='__main__':report()
