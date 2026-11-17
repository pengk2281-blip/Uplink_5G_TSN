"""Report all fixed arms and seeds; never change the preregistered endpoint."""
import json
import statistics
from r20_6g_tsn.experiments.stage8_constraint_active import OUT,protocol,ARMS
from r20_6g_tsn.experiments.stage8_constraint_final import read
from r20_6g_tsn.verification.stage7_integrity import WORKSPACE,write


def numbers(xs,scale=1):return '['+', '.join(f'{scale*x:+.3f}' for x in xs)+']'


def run():
    p=protocol();analysis=read(OUT/'analysis.json');ev=read(OUT/'evaluation/review.json')
    audit=read(OUT/'output_audit.json');reg=read(OUT/'regression.json');pre=read(OUT/'precommit.json')
    a=analysis['endpoints']['constraint_active']['averages'];seeds=p['seeds'];success=analysis['independent_VQ_supported']
    title='# 阶段8最后一次约束活跃验证结果'
    lines=[title,'','2026-10-03。G1～G7=true；G8=false。一次有限验证已完成，未续训旧方案、未搜索系数，shadow未接入。原标题和历史三层框架文件保持不变。','',
        '## 1. 对失败原因的事实复核','',
        '旧5274窗口/seed中3797为空队列（72.0%），1477非空；非空多报文竞争分别634/633/631（42.9%/42.9%/42.7%），而不是只有13%非空窗口能决策。非空强制窗口794/795/797，剩余还有报文与idle的选择。约87%总窗口forced不支持“几乎没有任何真实自由度”的唯一归因。',
        '旧压力集已包含异质deadline/period，旧Z含状态+logit prior，上一轮已有显式动态成本。客观候选原因包括mask剩余限制、总体reward不区分流级SLA、历史信号排序常重合，以及采样约束梯度/信用分配。没有单一因素的因果认证。','',
        '## 2. 本轮机制和场景','',
        '保持Z_i^+=[Z_i+M_i−epsilon_i*N_i]^+。冻结H保护最后名义首传/重传起点；Z/E/C只在合法动作内引导actor。不同epsilon是松弛研究SLA，不是工业标准可靠性。四核心模板：异质SLA、混合周期/期限、突发恢复、含重传的轻度尝试负载过载。','',
        '| 模板 | Go非空多候选比例 | 无失败按期/生成 |', '|---|---:|---:|']
    for name in p['primary_templates']:
        r=pre['reference'][name];lines.append(f"| {name} | {100*r['freedom']['fraction_of_nonempty']:.2f}% | {r['nofailure_on_time']}/{r['generated']} |")
    lines += ['',
        '额外因果固定预约证据：四核心场景可给每个生成包一次合法首传，p=.1 iid时每流期望失期率=.1，所有目标epsilon>=.1。因此目标并非已知物理不可能；这不证明H附加规则下的联合SLA可行性，也不提供逐样本保证。物理不可行控制和无失败控制分别保留，不混入主终点。','',
        '25次训练（5arm×5seed×24episode×128ms），同初始化、相同trace、只用last。L0是39维匹配控制，不覆盖原31维冻结PPO；L1只加H；L2-Z/E/C各加对应历史输入和同一成本通道。所有组均知道相同epsilon，Z没有专有SLA信息。','',
        '动作前lambda：Z用raw Z；E/C用正的rate−epsilon。实际deadline后结算g；逐流未折扣回报，乘以动作前lambda及过去episode常数baseline。原reward/value/GAE/PPO主体不改，reward/cost共用原优势std，V=1固定单位参考。没有事后Z重定价、未提前读取失败结果、未改reward为固定lambda*Z。','',
        '这是primal-dual/Lyapunov-inspired采样PPO近似，不是CPO、精确DPP或收敛认证。raw Z与有界统计乘子的幅度不同也是差异，不能把任何结果解释为Z信息独有；过去常数baseline跨模板适用性有限，可能增加方差。','',
        '动态乘子显式作用于训练目标；评估时policy参数冻结，Z继续递推并作为输入影响动作，不进行在线policy优化。不能把训练时乘子通道等同于已经证明的部署期约束控制器。','',
        '队列递推给出sum g<=Z_end−Z_start；在连续不重置、N累积发散且Z/累计N→0时才推出长期比率约束。本实验有限episode reset、有限债务峰值均不证明该极限。','',
        '## 3. 主要结果：12核心case，5个训练seed','',
        'primary为case等权、每case内flow等权的正SLA超额；总体按期率按全部生成包加权。表为5seed均值，百分数。不得按下表作最终算法排名。','',
        '| arm | 正SLA超额% ↓ | worst-flow miss% ↓ | 满足SLA流比例% ↑ | 总按期率% ↑ | Jain ↑ |',
        '|---|---:|---:|---:|---:|---:|']
    for arm in ARMS:
        mean=lambda k:statistics.mean(a[str(s)][arm][k] for s in seeds)
        lines.append(f"| {arm} | {100*mean('primary'):.3f} | {100*mean('worst_flow_miss'):.3f} | {100*mean('satisfied_fraction'):.3f} | {100*mean('on_time_ratio'):.3f} | {mean('Jain'):.5f} |")
    lines += ['',
        '本轮确实出现新的条件性正向均值：Z相对L1平均worst-flow miss下降约5.156百分点，SLA满足流比例增加4.167百分点，整体按期率增加0.022百分点。Z相对E/C也有较低超额均值，不能把结果描述为“完全没效果”。但seed42方向相反，primary置信区间均跨零，独立稳定优势仍未认证。',
        'H相对L0在新核心集的总体按期率差（百分点）：'+numbers([a[str(s)]['L1']['on_time_ratio']-a[str(s)]['L0']['on_time_ratio'] for s in seeds],100)+'，五seed方向均为正。H不自动优化逐流SLA：部分seed总体按期增加而约束指标变差。']
    lines += ['','## 4. 预登记归因判据','',f'seed顺序：{seeds}。负的primary差表示改善。t95以5个配对训练seed计算，不把packet视为独立seed。','',
        '| L2-Z minus | primary差 pp | mean [t95] pp | 总按期率差 pp | 判据 |','|---|---|---|---|---|']
    for other,r in analysis['endpoints']['constraint_active']['comparisons'].items():
        low,high=r['paired_seed_t95'];lines.append(f"| {other} | {numbers(r['primary_diffs'],100)} | {100*r['mean']:+.3f} [{100*low:+.3f}, {100*high:+.3f}] | {numbers(r['on_time_ratio_diffs'],100)} | {r['success']} |")
    lines += ['','通过要求：相对L1/E/C分别≥4/5seed改善、平均≥1百分点、t95上端<0、每seed总按期损失≤1百分点。阈值已在训练前固定，不改主终点去挑有利次指标。失败不只因为平均0.960略小于1；即使取消该幅度条件，置信区间和相对L1的方向一致性仍不满足。','',
        '## 5. 分模板全部报告','', '| 模板 | Z−L1正SLA超额 pp | Z−L1总按期率 pp |','|---|---|---|']
    for name in p['primary_templates']+p['negative_controls']:
        ids=[n for n in ev['metrics'] if n.startswith('active_'+name+'_')];delta=[];throughput=[]
        for seed in seeds:
            z=[ev['metrics'][n][f'L2_Z:{seed}'] for n in ids];h=[ev['metrics'][n][f'L1:{seed}'] for n in ids]
            delta.append(statistics.mean(r['primary'] for r in z)-statistics.mean(r['primary'] for r in h))
            ratio=lambda rows:sum(r['metrics']['on_time'] for r in rows)/sum(r['metrics']['generated'] for r in rows)
            throughput.append(ratio(z)-ratio(h))
        lines.append(f'| {name} | {numbers(delta,100)} | {numbers(throughput,100)} |')
    lines += ['','impossible_SLA控制：4包/2ms周期、deadline1ms最多只有2次UL尝试，要求全流90%在物理上无法同时满足；其债务累积不是controller能修复的承诺。无失败控制则检查算法是否制造额外失期。完整逐流率、32ms窗口违约、条件于已交付的p95/max和未交付分母在evaluation/review及完整回放，不能只看已交付样本。','',
        '## 6. 信息差异与策略响应','',
        '反事实已确认：相同恢复后Z可以有不同EWMA；相同float32 EWMA可有不同Z；相同累计率可以有不同近期违约；不同epsilon使债务增长不同。精确无限精度EWMA在特定编码条件下可能编码完整历史，不声称信息论唯一性。Z是目标超额的有序累计/反射债务，EWMA是近期加权率，累计率是全历史比例；结构语义不同不等于性能优势。','',
        '| seed | 非零历史且多候选状态 | Z置零argmax改变 | 概率L1差均值 | max abs constraint loss |','|---|---:|---:|---:|---:|']
    for seed,r in audit['policy_probes'].items():
        lines.append(f"| {seed} | {r['multicandidate_nonzero_history_states']} | {r['history_zero_argmax_flips']} | {r['mean_probability_L1_difference']:.6f} | {r['maximum_observed_constraint_loss']:.3f} |")
    lines += ['','相同actor只置零历史槽，H和epsilon不变。该干预证明输入响应；实际constraint loss非零证明目标通道参与优化。两者都不能单独证明收益归因。','',
        '## 7. 完整性、可重复性及保护','',
        f"101case×25policy共{ev['replays']}主回放；{len(ev['reload_checks'])}次checkpoint重新加载回放一致。{audit['official_environment_input_matches']}次正式场景环境输入哈希与G7逐一一致，{audit['checked_replay_denominators']}次代理分母与radio生成集合一致。",
        f"独立重算{audit['independently_recomputed_decisions']}决策、{audit['independently_recomputed_batches']}结算批次，代理/真实deadline标签差{audit['proxy_disagreements']}。普通discovery {reg['ordinary_tests']}项、正式runner {reg['formal_tests']}项通过。新增加40项（36机制+4无损证据），全部G1～G7与6681个历史保护文件在最终review中重核。",
        '短训练同seed参数/过去baseline重复一致；25次完整训练没有全部再训，不声称全部权重字节重复。保存config、预生成dataset、seed、initial/last参数hash、last checkpoint/训练日志和全部来源绑定。',
        '日志存储使用lossless_prefix_v1，expand可恢复全部原context前缀。串行评估曾因重复记录转为固定scenario分批，既有输出经验证复用，没有改变任何训练或场景选择。','',
        '曾发现重放checker误把JSON列表和内存元组视作不同，差异仅policy_probabilities的表示。保留原false记录，重新加载全部25个checkpoint后，用统一JSON表示核对完整语义哈希均一致；动作篡改反例不能通过。修正的是证据比较方式，不是模型、权重或结果。','',
        '## 8. 有边界的结论与下一步','',
        f'预登记独立贡献判据：{success}。G8仍为false。']
    if success:
        lines += ['当前存在本固定研究SLA集的独立长期约束支持，仍须核对跨工况归因及理论边界，不能据此承诺工业可靠性或自动放行G8。']
    else:
        lines += ['触发本轮停止条件：正式停止继续优化该VQ路线，不加episode、不再搜索固定V或另一个系数。本结果不能由“只有空窗口/缺乏决策自由度”单独解释，也不证明所有VQ控制都没有价值；它不支持当前实现具有稳定、可归因的独立长期约束优势。',
            'Z保留为长期约束建模工具、辅助状态和对照机制；shadow继续支线。方法核心收紧到已有正证据的重传余量感知deadline可达性。原题目本轮不改，但最终如果题目用“虚拟队列引导”暗示已验证的独立方法增量，需要统一评估小幅收紧，不能用保留题目代替证据。']
    lines += ['建模+方法+分析三层框架可以保留，不等于已经认证三个独立创新。方法最小表述：“基于deadline可达性与长期约束状态的强化学习调度方法”；Z是约束状态的一种明确实现。分析保留时序/重传/CQF边界、约束信号差异、物理可行性与负结果适用范围，不写未经证明的稳定性定理。',
        'G8研究通过仍要求：H正证据有效、明确因果约束机制、真实影响策略、多seed可归因长期/尾部收益、与E/C公平消融、总性能代价可接受、正式83保护与完整回归。若Z独立证据失败，不能把方法强度或验收门槛静默降为“技术链跑通”。']
    path=WORKSPACE/'docs/STAGE8_CONSTRAINT_ACTIVE_RESULTS.md'
    path.write_text('\n'.join(lines)+'\n',encoding='utf8',newline='\n')
    print(path)


if __name__=='__main__':run()
